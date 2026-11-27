CREATE TABLE research_documents (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    title TEXT NOT NULL,
    document TEXT NOT NULL,
    payload TEXT NOT NULL,
    full_text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    deleted_at TEXT,
    UNIQUE(owner_id, content_hash)
);
ALTER TABLE research_memory ADD COLUMN library_document_id TEXT;
CREATE INDEX research_documents_owner ON research_documents(owner_id, deleted_at, created_at);
CREATE TABLE research_document_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES research_documents(id) ON DELETE CASCADE,
    owner_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL,
    content TEXT NOT NULL,
    document TEXT NOT NULL,
    UNIQUE(document_id, ordinal)
);
CREATE INDEX research_chunks_owner ON research_document_chunks(owner_id, document_id);
CREATE TABLE research_bookmarks (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    identity TEXT NOT NULL,
    document TEXT NOT NULL,
    payload TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(owner_id, identity)
);
