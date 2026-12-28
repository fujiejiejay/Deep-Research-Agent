ALTER TABLE knowledge_chunks ADD COLUMN embedding vector(512);
CREATE INDEX document_full_text ON knowledge_chunks USING gin(to_tsvector('simple', keywords));
CREATE INDEX document_knn ON knowledge_chunks USING hnsw(embedding vector_cosine_ops);
