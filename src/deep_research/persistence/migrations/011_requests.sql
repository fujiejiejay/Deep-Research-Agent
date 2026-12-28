CREATE TABLE IF NOT EXISTS research_requests (
    owner_id TEXT NOT NULL,
    request_key TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    run_id TEXT NOT NULL,
    PRIMARY KEY (owner_id, request_key)
);
CREATE TABLE IF NOT EXISTS research_audit (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    resource TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_recent ON research_audit(owner_id, created_at);
