\connect scichat

-- Enable pgvector for similarity search.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS scichat_papers (
    id BIGSERIAL PRIMARY KEY,
    pubmed_id TEXT UNIQUE,
    title TEXT,
    url TEXT,
    abstract TEXT,
    authors TEXT[],
    journal TEXT,
    pub_date DATE,
    fetched_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS rag_documents (
    id BIGSERIAL PRIMARY KEY,
    paper_id BIGINT REFERENCES scichat_papers(id),
    chunk_id INTEGER,
    content TEXT NOT NULL,
    metadata JSONB,
    embedding_768 vector(768),
    embedding_384 vector(384)
);

CREATE INDEX IF NOT EXISTS idx_rag_documents_emb768_cosine
    ON rag_documents
        USING ivfflat (embedding_768 vector_cosine_ops)
    WITH (lists = 100);

CREATE INDEX IF NOT EXISTS idx_rag_documents_emb364_cosine
    ON rag_documents
        USING ivfflat (embedding_384 vector_cosine_ops)
    WITH (lists = 100);

CREATE INDEX IF NOT EXISTS paper_id
    ON rag_documents (paper_id);

CREATE UNIQUE INDEX IF NOT EXISTS idx_rag_documents_source_chunk
    ON rag_documents (paper_id, chunk_id);

CREATE UNIQUE INDEX IF NOT EXISTS idx_rag_documents_paper_chunk
    ON rag_documents (paper_id, chunk_id);