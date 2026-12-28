CREATE TABLE research_monthly_usage (
    owner_id TEXT NOT NULL,
    period TEXT NOT NULL,
    tokens BIGINT NOT NULL DEFAULT 0 CHECK (tokens >= 0),
    PRIMARY KEY(owner_id, period)
);
