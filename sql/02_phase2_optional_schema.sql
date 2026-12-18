-- Phase 2 (optional): visual pages + lightweight graph/metadata. Requires 01_phase1_schema.sql first.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS visual_pages (
    page_id        BIGSERIAL    PRIMARY KEY,
    doc_id         TEXT         NOT NULL REFERENCES manifest(doc_id) ON DELETE CASCADE,
    page_number    INTEGER      NOT NULL,
    fde_embedding  VECTOR(4096) NOT NULL,   -- MUVERA fixed-dimensional encoding, exact scan
    patch_pt_path  TEXT         NOT NULL,   -- per-page ColSmol-500M patch embeddings (.pt) on disk
    CONSTRAINT visual_pages_doc_page_uq UNIQUE (doc_id, page_number)
);
-- No ANN index on purpose: pgvector HNSW caps vector at 2,000 dims and halfvec at 4,000 dims,
-- so 4,096-d FDEs are scanned exactly (fine for ~40K pages). To index, shrink FDE_OUT_DIM
-- (e.g. 2,000) and add: CREATE INDEX ... USING hnsw (fde_embedding vector_ip_ops);

CREATE TABLE IF NOT EXISTS paper_metadata (
    doc_id    TEXT PRIMARY KEY REFERENCES manifest(doc_id) ON DELETE CASCADE,
    title     TEXT,
    authors   TEXT[],
    year      INTEGER,
    keywords  TEXT[]
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id    BIGSERIAL PRIMARY KEY,
    entity_type  TEXT NOT NULL CHECK (entity_type IN ('topic', 'method', 'metric')),
    name         TEXT NOT NULL,
    idf_weight   REAL NOT NULL DEFAULT 1.0,
    CONSTRAINT entities_type_name_uq UNIQUE (entity_type, name)
);

CREATE TABLE IF NOT EXISTS doc_entities (
    doc_id     TEXT   NOT NULL REFERENCES manifest(doc_id) ON DELETE CASCADE,
    entity_id  BIGINT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    PRIMARY KEY (doc_id, entity_id)
);
CREATE INDEX IF NOT EXISTS doc_entities_entity_idx ON doc_entities (entity_id);

CREATE TABLE IF NOT EXISTS doc_citations (
    citation_id    BIGSERIAL PRIMARY KEY,
    citing_doc_id  TEXT NOT NULL REFERENCES manifest(doc_id) ON DELETE CASCADE,
    cited_title    TEXT NOT NULL,
    cited_doc_id   TEXT REFERENCES manifest(doc_id) ON DELETE SET NULL,  -- NULL = external citation
    CONSTRAINT doc_citations_uq UNIQUE (citing_doc_id, cited_title)
);
CREATE INDEX IF NOT EXISTS doc_citations_cited_idx ON doc_citations (cited_doc_id);