import psycopg2
from langchain_huggingface import HuggingFaceEmbeddings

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
              id,
              paper_id,
              chunk_id,
              content,
              1 - (embedding_768 <=> %s::vector) AS cosine_similarity
          FROM rag_documents
          ORDER BY embedding_768 <=> %s::vector
          LIMIT %s; \
          """

    cur.execute(sql, (emb_str, emb_str, k))

    results = cur.fetchall()
    cur.close()
    conn.close()

    return results


# --- Example usage ---
query = ""
rows = search_similar(query, k=5)

for row in rows:
    doc_id, paper_id, chunk_id, content, score = row
    print("------")
    print(f"Paper: {paper_id} | Chunk: {chunk_id} | Score: {score:.4f}")
    print(content)
