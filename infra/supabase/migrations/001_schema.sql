-- ============================================
-- Migration 001: Schema inicial (pgvector + tablas)
-- ============================================

-- 1. Habilitar pgvector
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================
-- DOCUMENTOS FUENTE
-- ============================================
CREATE TABLE documents (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title       TEXT NOT NULL,
    source_url  TEXT,
    source_type TEXT NOT NULL CHECK (source_type IN (
        'web', 'pdf', 'markdown', 'manual', 'api_doc'
    )),
    metadata    JSONB DEFAULT '{}',
    created_at  TIMESTAMPTZ DEFAULT now()
);

-- ============================================
-- CHUNKS con embeddings (1536 = OpenAI text-embedding-3-small)
-- ============================================
CREATE TABLE embeddings (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id  UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    content      TEXT NOT NULL,
    embedding    VECTOR(1536),
    metadata     JSONB DEFAULT '{}',
    created_at   TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_embeddings_document ON embeddings(document_id);
CREATE INDEX idx_embeddings_vector
    ON embeddings
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- ============================================
-- CONVERSACIONES (para futuro history)
-- ============================================
CREATE TABLE conversations (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id  TEXT NOT NULL,
    messages    JSONB NOT NULL DEFAULT '[]',
    metadata    JSONB DEFAULT '{}',
    created_at  TIMESTAMPTZ DEFAULT now(),
    updated_at  TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_conversations_session ON conversations(session_id);

-- ============================================
-- EVALS HISTORY
-- ============================================
CREATE TABLE evals (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query       TEXT NOT NULL,
    response    TEXT NOT NULL,
    retrieved   JSONB,
    metrics     JSONB NOT NULL,
    model       TEXT,
    latency_ms  INT,
    created_at  TIMESTAMPTZ DEFAULT now()
);

-- ============================================
-- FUNCIÓN DE BÚSQUEMA SEMÁNTICA
-- ============================================
CREATE OR REPLACE FUNCTION match_embeddings(
    query_embedding VECTOR(1536),
    match_threshold FLOAT DEFAULT 0.7,
    match_count     INT DEFAULT 5
)
RETURNS TABLE (
    id          UUID,
    document_id UUID,
    content     TEXT,
    title       TEXT,
    similarity  FLOAT,
    source_url  TEXT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        e.id,
        e.document_id,
        e.content,
        d.title,
        1 - (e.embedding <=> query_embedding) AS similarity,
        d.source_url
    FROM embeddings e
    JOIN documents d ON d.id = e.document_id
    WHERE 1 - (e.embedding <=> query_embedding) > match_threshold
    ORDER BY e.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;