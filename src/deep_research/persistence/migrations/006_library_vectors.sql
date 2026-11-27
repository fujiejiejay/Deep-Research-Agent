ALTER TABLE research_document_chunks ADD COLUMN embedding vector(512);
ALTER TABLE research_memory ADD COLUMN embedding_local vector(512);
CREATE INDEX research_chunks_vector ON research_document_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX research_memory_vector_local ON research_memory USING hnsw (embedding_local vector_cosine_ops);
CREATE INDEX research_chunks_keywords ON research_document_chunks USING gin (to_tsvector('simple', document));
