CREATE TABLE research_publications (
    run_id TEXT NOT NULL REFERENCES research_runs(id) ON DELETE CASCADE,
    cycle INTEGER NOT NULL,
    published_at TEXT NOT NULL,
    verification TEXT NOT NULL,
    markdown TEXT NOT NULL,
    PRIMARY KEY(run_id,cycle)
);
