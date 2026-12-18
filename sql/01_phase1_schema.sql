-- Phase 1: core hybrid text schema. Idempotent. Requires pgvector >= 0.5.0 (HNSW).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS manifest (
    doc_id       TEXT        PRIMARY KEY,
    file_path    TEXT        NOT NULL,
    sha1_hash    CHAR(40)    NOT NULL UNIQUE,      -- duplicate prevention / incremental updates
    page_count   INTEGER,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    metadata     JSONB       NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_uid      TEXT        PRIMARY KEY,
    doc_id         TEXT        NOT NULL REFERENCES manifest(doc_id) ON DELETE CASCADE,
    section_label  TEXT,
    page_range     TEXT,
    content        TEXT        NOT NULL,
    text_hash      CHAR(40)    NOT NULL,            -- chunk-level deduplication
    embedding      VECTOR(384) NOT NULL,            -- L2-normalized all-MiniLM-L6-v2
    content_tsv    TSVECTOR    NOT NULL,            -- 'simple' config, Python-normalized text
    CONSTRAINT chunks_doc_hash_uq UNIQUE (doc_id, text_hash)
);

CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);

-- Dense index: inner product (== cosine for L2-normalized vectors; mirrors FAISS IndexFlatIP).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_ip_ops) WITH (m = 16, ef_construction = 128);
-- IVFFlat alternative (create AFTER loading data):
-- CREATE INDEX chunks_embedding_ivf ON chunks USING ivfflat (embedding vector_ip_ops) WITH (lists = 100);

-- Sparse index
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (content_tsv);