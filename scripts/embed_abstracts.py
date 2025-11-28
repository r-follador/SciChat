import json
import psycopg2
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DB_HOST = "localhost"
DB_PORT = "5433"
DB_NAME = "scichat"
DB_USER = "postgres"
DB_PASSWORD = "my-postgres-password"

embeddings = HuggingFaceEmbeddings(
    # https://huggingface.co/allenai/specter2_base
    model_name="sentence-transformers/allenai-specter",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"batch_size": 8},
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=200,
    length_function=len,
)

BATCH_SIZE = 100  # commit after this many papers

conn = psycopg2.connect(
    host=DB_HOST,
    port=DB_PORT,
    dbname=DB_NAME,
    user=DB_USER,
    password=DB_PASSWORD,
)
conn.autocommit = False
cur = conn.cursor()

try:
    # 1) Fetch papers that need embedding (simple version: all with abstract)
    cur.execute("""
                SELECT id, pubmed_id, title, url, abstract, authors, journal, pub_date
                FROM scichat_papers p
                WHERE p.abstract IS NOT NULL
                  AND NOT EXISTS (
                    SELECT 1
                    FROM rag_documents r
                    WHERE r.paper_id = p.id
                );
                """)
    rows = cur.fetchall()

    papers_since_commit = 0

    for row in rows:
        (
            paper_id,   # scichat_papers.id (BIGINT)
            pubmed_id,
            title,
            url,
            abstract,
            authors,
            journal,
            pub_date,
        ) = row

        if abstract is None:
            continue

        print(f"Processing paper {paper_id}: {title}")

        abstract = abstract.strip()
        if not abstract:
            continue

        title_str = (title or "").strip()
        full_text = (title_str + "\n\n" + abstract).strip()
        if not full_text:
            continue

        chunks = text_splitter.split_text(full_text)

        if not chunks:
            continue

        # 3) Embed all chunks at once
        chunk_embeddings = embeddings.embed_documents(chunks)  # list[list[float]]

        # 4) Insert each chunk into rag_documents
        for chunk_idx, (chunk_text, emb_vec) in enumerate(zip(chunks, chunk_embeddings)):
            metadata = {
                "paper_id": paper_id,
                "pubmed_id": pubmed_id,
                "title": title,
                "url": url,
                "journal": journal,
                "authors": authors,
                "pub_date": pub_date.isoformat() if pub_date else None,
            }

            # Turn embedding into a string representation understood by pgvector
            emb_str = "[" + ", ".join(f"{x:.6f}" for x in emb_vec) + "]"

            cur.execute(
                """
                INSERT INTO rag_documents (paper_id, chunk_id, content, metadata, embedding_768)
                VALUES (%s, %s, %s, %s, %s::vector)
                ON CONFLICT (paper_id, chunk_id) DO NOTHING
                """,
                (
                    paper_id,                 # FK to scichat_papers.id
                    chunk_idx,                # chunk_id
                    chunk_text,               # content
                    json.dumps(metadata),     # metadata as JSON
                    emb_str,                  # embedding as vector
                ),
            )

        papers_since_commit += 1

        # Batch commit
        if papers_since_commit >= BATCH_SIZE:
            print(f"-------Committing batch of {papers_since_commit} papers----------")
            conn.commit()
            papers_since_commit = 0

    # Final commit for remaining papers
    if papers_since_commit > 0:
        conn.commit()

except Exception as e:
    # Rollback on error so the transaction doesn't stay open in a bad state
    conn.rollback()
    raise
finally:
    cur.close()
    conn.close()
