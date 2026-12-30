CREATE TABLE research_segments (
    owner_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
    start_id TEXT NOT NULL, digest TEXT NOT NULL, ids TEXT NOT NULL,
    summary TEXT NOT NULL, embedding TEXT, original_tokens INTEGER NOT NULL,
    PRIMARY KEY(owner_id, conversation_id, start_id)
);
CREATE TABLE research_preference_events (
    owner_id TEXT NOT NULL, actor TEXT NOT NULL, project TEXT NOT NULL,
    slot TEXT NOT NULL, value TEXT NOT NULL, run_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL, created_at TEXT NOT NULL, due DOUBLE PRECISION NOT NULL,
    state TEXT NOT NULL, PRIMARY KEY(owner_id, run_id, slot)
);
CREATE INDEX preference_due ON research_preference_events(state, due);
CREATE INDEX preference_scope ON research_preference_events(owner_id, actor, project, slot, created_at);
CREATE INDEX preference_origin ON research_preference_events(owner_id, conversation_id);
