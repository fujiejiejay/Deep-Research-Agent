-- The document-library feature is removed. Drop its empty tables and the
-- legacy provenance column. research_memory.embedding_local stays for general
-- historical evidence retrieval.
DROP TABLE IF EXISTS research_document_chunks;
DROP TABLE IF EXISTS research_documents;
DROP TABLE IF EXISTS research_bookmarks;
ALTER TABLE research_memory DROP COLUMN library_document_id;
