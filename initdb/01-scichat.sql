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
    source_id TEXT,   -- filename, URL, etc.
    chunk_id INTEGER,
    content TEXT NOT NULL,
    metadata JSONB,
    embedding vector(768)  -- match your embedding dimension
);
