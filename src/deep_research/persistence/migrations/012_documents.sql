CREATE TABLE knowledge_documents (
    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, filename TEXT NOT NULL, digest TEXT NOT NULL,
    uploaded_at TEXT NOT NULL, status TEXT NOT NULL, content BYTEA, chunks INTEGER NOT NULL DEFAULT 0,
    pages INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0, lease TEXT,
    available_at DOUBLE PRECISION NOT NULL DEFAULT 0, error TEXT, model TEXT NOT NULL,
    UNIQUE (owner_id, digest)
);
CREATE INDEX document_jobs ON knowledge_documents(status, available_at);
CREATE TABLE knowledge_chunks (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES knowledge_documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL, page INTEGER NOT NULL, body TEXT NOT NULL, keywords TEXT NOT NULL,
    vector_json TEXT
);
CREATE INDEX document_chunks ON knowledge_chunks(document_id, chunk_index);
