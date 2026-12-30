ALTER TABLE research_conversation_context ADD COLUMN source_mode TEXT;
CREATE TABLE research_preference_controls (
    owner_id TEXT NOT NULL, actor TEXT NOT NULL, project TEXT NOT NULL,
    slot TEXT NOT NULL, changed_at TEXT NOT NULL, value TEXT NOT NULL,
    PRIMARY KEY(owner_id, actor, project, slot)
);
