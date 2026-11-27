-- Group existing research records into persistent conversations.
ALTER TABLE research_runs ADD COLUMN conversation_id TEXT;
ALTER TABLE research_runs ADD COLUMN deleted_at TEXT;
UPDATE research_runs SET conversation_id=id WHERE conversation_id IS NULL;
CREATE INDEX IF NOT EXISTS research_runs_conversation ON research_runs(owner_id, conversation_id, deleted_at, changed_at);
