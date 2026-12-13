-- ============================================
-- Migration 003: ingesta idempotente, índice HNSW y metadata en la búsqueda
-- ============================================

-- 1. Deduplicar lo existente: queda el documento más nuevo por URL
--    (los chunks de los demás se borran por ON DELETE CASCADE)
DELETE FROM documents d USING documents d2
WHERE d.source_url = d2.source_url AND (d.created_at, d.id) < (d2.created_at, d2.id);

-- 2. Un documento por URL, con el hash de su contenido
ALTER TABLE documents
    ADD COLUMN content_hash TEXT,
    ADD CONSTRAINT documents_source_url_key UNIQUE (source_url);

-- 3. Un chunk por posición dentro de cada documento
ALTER TABLE embeddings
    ADD CONSTRAINT embeddings_document_chunk_key UNIQUE (document_id, chunk_index);

-- 4. Índice HNSW en lugar de ivfflat
DROP INDEX IF EXISTS idx_embeddings_vector;
CREATE INDEX idx_embeddings_vector
    ON embeddings
    USING hnsw (embedding vector_cosine_ops);

-- 5. Reemplazo atómico de un documento y sus chunks
CREATE OR REPLACE FUNCTION replace_document(
    p_title        TEXT,
    p_source_url   TEXT,
    p_source_type  TEXT,
    p_metadata     JSONB,
    p_content_hash TEXT,
    p_chunks       JSONB  -- [{chunk_index, content, embedding, metadata}]
)
RETURNS UUID
LANGUAGE plpgsql
AS $$
DECLARE
    v_id UUID;
BEGIN
    INSERT INTO documents (title, source_url, source_type, metadata, content_hash)
    VALUES (p_title, p_source_url, p_source_type, p_metadata, p_content_hash)
    ON CONFLICT (source_url) DO UPDATE SET
        title        = EXCLUDED.title,
        source_type  = EXCLUDED.source_type,
        metadata     = EXCLUDED.metadata,
        content_hash = EXCLUDED.content_hash
    RETURNING id INTO v_id;

    DELETE FROM embeddings WHERE document_id = v_id;

    INSERT INTO embeddings (document_id, chunk_index, content, embedding, metadata)
    SELECT
        v_id,
        (t.c->>'chunk_index')::int,
        t.c->>'content',
        (t.c->>'embedding')::vector,
        coalesce(t.c->'metadata', '{}')
    FROM jsonb_array_elements(p_chunks) AS t(c);

    RETURN v_id;
END;
$$;

-- 6. La búsqueda devuelve además la metadata del chunk.
--    Cambia el tipo de retorno, así que hay que borrar la función antes.
DROP FUNCTION match_embeddings(vector, float, int);

CREATE FUNCTION match_embeddings(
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
    source_url  TEXT,
    metadata    JSONB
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
        d.source_url,
        e.metadata
    FROM embeddings e
    JOIN documents d ON d.id = e.document_id
    WHERE 1 - (e.embedding <=> query_embedding) > match_threshold
    ORDER BY e.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;

-- 7. Permisos para service_role
GRANT EXECUTE ON FUNCTION replace_document(text, text, text, jsonb, text, jsonb) TO service_role;
GRANT EXECUTE ON FUNCTION match_embeddings(vector, float, int) TO service_role;

-- 8. Solo el backend (service_role) accede a los datos. PostgreSQL y Supabase dan
--    EXECUTE por defecto a PUBLIC, anon y authenticated: se revoca.
REVOKE EXECUTE ON FUNCTION
    replace_document(text, text, text, jsonb, text, jsonb),
    match_embeddings(vector, float, int)
FROM PUBLIC, anon, authenticated;

-- RLS sin políticas: anon y authenticated no ven ni escriben filas.
-- service_role se saltea RLS.
ALTER TABLE documents     ENABLE ROW LEVEL SECURITY;
ALTER TABLE embeddings    ENABLE ROW LEVEL SECURITY;
ALTER TABLE conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE evals         ENABLE ROW LEVEL SECURITY;
