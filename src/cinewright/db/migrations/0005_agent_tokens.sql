-- Cinewright core database, migration 0005: agent tokens, quotas and budgets (#7).
-- `agents` (0001) already holds token_hash, quota_jobs_per_day, budget_eur_per_month and revoked_at. A job now keeps
-- the cost the router estimated when it was queued, so an agent's monthly budget can add up what its jobs cost.
-- Jobs queued before this migration have no recorded cost; they were local and cost EUR 0.

ALTER TABLE jobs ADD COLUMN cost_eur REAL;

-- Quota and budget checks count an agent's jobs since a moment.
CREATE INDEX jobs_agent_created ON jobs (agent_id, created_at);
