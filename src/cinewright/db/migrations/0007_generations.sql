-- Cinewright core database, migration 0007: generations (#139).
-- A request with `count` > 1 queues one job per variation under a shared generation id, with consecutive seeds. A job
-- of a single request, and every earlier job, is a generation of its own: its generation id is its job id.

ALTER TABLE jobs ADD COLUMN generation_id TEXT;
ALTER TABLE jobs ADD COLUMN variation INTEGER NOT NULL DEFAULT 0;
UPDATE jobs SET generation_id = id WHERE generation_id IS NULL;
CREATE INDEX jobs_generation ON jobs (generation_id, variation);
