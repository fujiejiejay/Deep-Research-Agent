-- Add provenance, conversation context and worker readiness without rewriting run payloads.
ALTER TABLE research_memory ADD COLUMN run_id TEXT;
ALTER TABLE research_memory ADD COLUMN conversation_id TEXT;
CREATE INDEX research_memory_conversation ON research_memory(owner_id, conversation_id);
CREATE TABLE research_conversation_context (
    conversation_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    constraints_json TEXT NOT NULL DEFAULT '[]',
    memory_enabled INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE research_workers (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    last_seen DOUBLE PRECISION NOT NULL
);
