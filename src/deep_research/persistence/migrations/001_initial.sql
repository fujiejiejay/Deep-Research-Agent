-- 初始化调研运行、事件重放、工作区偏好和证据归档所需的业务表。
CREATE TABLE IF NOT EXISTS research_runs (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    changed_at TEXT NOT NULL,
    lease TEXT,
    lease_until DOUBLE PRECISION,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS research_runs_queue ON research_runs (mode, status, lease_until, changed_at);
CREATE INDEX IF NOT EXISTS research_runs_owner ON research_runs (owner_id, changed_at);

-- 同一运行内按递增序号记录事件，支持 SSE 断线重放。
CREATE TABLE IF NOT EXISTS research_events (
    run_id TEXT NOT NULL REFERENCES research_runs(id) ON DELETE CASCADE,
    sequence INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (run_id, sequence)
);
CREATE TABLE IF NOT EXISTS research_preferences (
    owner_id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_memory (
    owner_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    document TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (owner_id, evidence_id)
);
