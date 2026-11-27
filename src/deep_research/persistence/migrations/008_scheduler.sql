ALTER TABLE research_runs ADD COLUMN queue_lane TEXT NOT NULL DEFAULT 'research';
ALTER TABLE research_runs ADD COLUMN available_at DOUBLE PRECISION NOT NULL DEFAULT 0;
CREATE INDEX research_queue_due ON research_runs(owner_id,mode,status,queue_lane,available_at,changed_at);
CREATE TABLE research_queue_owners (owner_id TEXT PRIMARY KEY);
ALTER TABLE research_workers ADD COLUMN lane TEXT NOT NULL DEFAULT 'all';
CREATE TABLE research_provider_limits (resource_key TEXT PRIMARY KEY, next_start DOUBLE PRECISION NOT NULL DEFAULT 0, blocked_until DOUBLE PRECISION NOT NULL DEFAULT 0);
CREATE TABLE research_provider_slots (id TEXT PRIMARY KEY, resource_key TEXT NOT NULL, expires_at DOUBLE PRECISION NOT NULL);
CREATE INDEX research_provider_slots_key ON research_provider_slots(resource_key,expires_at);
