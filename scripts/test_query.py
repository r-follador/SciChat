import psycopg2
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

DB_HOST = "localhost"
DB_PORT = "5433"
DB_NAME = "scichat"
DB_USER = "postgres"
DB_PASSWORD = "my-postgres-password"

# Same model as you used for ingestion
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/allenai-specter",
    model_kwargs={"device": "cuda"},
)

cross_encoder = CrossEncoder(
    "ncbi/MedCPT-Cross-Encoder",
    device="cuda",
)

def embed_query(text: str):
    vec = embeddings.embed_query(text)
    out_vec = "[" + ", ".join(f"{x:.6f}" for x in vec) + "]"
    return out_vec

def search_similar(text_query, k=5):
    emb_str = embed_query(text_query)

    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )
    cur = conn.cursor()

    sql = """
          SELECT
              rd.id,
              rd.paper_id,
              rd.chunk_id,
              rd.content,
              p.title,
              p.abstract,
              1 - (rd.embedding_768 <=> %s::vector) AS cosine_similarity
          FROM rag_documents rd
          JOIN scichat_papers p
            ON p.id = rd.paper_id
          ORDER BY rd.embedding_768 <=> %s::vector
          LIMIT %s; \
          """

    cur.execute(sql, (emb_str, emb_str, k))

    results = cur.fetchall()
    cur.close()
    conn.close()

    if not results:
        return []

    # Rerank the retrieved chunks with a cross-encoder for better precision
    # Use the full document context (title + abstract) for reranking.
    pairs = []
    for _, _, _, _, title, abstract, _ in results:
        doc_text = "\n\n".join(part for part in (title, abstract) if part)
        pairs.append((text_query, doc_text))

    cross_scores = cross_encoder.predict(pairs)

    reranked = [
        (doc_id, paper_id, chunk_id, content, title, abstract, score, cross_score)
        for (doc_id, paper_id, chunk_id, content, title, abstract, score), cross_score in zip(results, cross_scores)
    ]

    reranked.sort(key=lambda x: x[7], reverse=True)
    return reranked


# --- Example usage ---
query = "bacterial toxin"
rows = search_similar(query, k=5)

for row in rows:
    doc_id, paper_id, chunk_id, content, title, abstract, vector_score, cross_score = row
    print("------")
    print(
        f"Paper: {paper_id} | Chunk: {chunk_id} | "
        f"vector score: {vector_score:.4f} | cross score: {cross_score:.4f}"
    )
    print(f"Title: {title}")
    print(f"Abstract: {abstract}")
    print(content)
