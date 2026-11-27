ALTER TABLE research_documents ADD COLUMN structure TEXT NOT NULL DEFAULT '{}';
ALTER TABLE research_documents ADD COLUMN index_version INTEGER NOT NULL DEFAULT 1;
ALTER TABLE research_documents ADD COLUMN authors TEXT NOT NULL DEFAULT '';
ALTER TABLE research_documents ADD COLUMN publication_year INTEGER;
ALTER TABLE research_document_chunks ADD COLUMN structure TEXT NOT NULL DEFAULT '{}';
ALTER TABLE research_document_chunks ADD COLUMN index_version INTEGER NOT NULL DEFAULT 1;
ALTER TABLE research_document_chunks ADD COLUMN section_type TEXT NOT NULL DEFAULT 'unknown';
CREATE INDEX research_documents_year ON research_documents(owner_id,publication_year);
CREATE INDEX research_chunks_generation ON research_document_chunks(document_id,index_version,section_type);
