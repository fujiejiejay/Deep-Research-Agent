-- 来源正文从运行 payload 拆出，按运行和快照单独存储；payload 只保留快照引用。
CREATE TABLE IF NOT EXISTS research_source_texts (
    run_id TEXT NOT NULL REFERENCES research_runs(id) ON DELETE CASCADE,
    snapshot_id TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (run_id, snapshot_id)
);
