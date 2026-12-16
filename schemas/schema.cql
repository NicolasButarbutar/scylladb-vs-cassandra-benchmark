CREATE KEYSPACE IF NOT EXISTS ai_benchmark 
WITH replication = {
    'class': 'SimpleStrategy', 
    'replication_factor': 1
};

USE ai_benchmark;

DROP TABLE IF EXISTS document_embeddings;

CREATE TABLE document_embeddings (
    domain text,
    doc_id uuid,
    chunk_index int,
    model_name text,
    token_count int,
    confidence_score float,
    created_at timestamp,
    content_snippet text,
    embedding list<float>,
    PRIMARY KEY ((domain), doc_id, chunk_index)
) WITH CLUSTERING ORDER BY (doc_id ASC, chunk_index ASC);

CREATE INDEX IF NOT EXISTS idx_model_name ON document_embeddings (model_name);
