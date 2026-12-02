-- Cinewright core database, migration 0004: job kinds (#4).
-- A calibration run queues `benchmark` jobs through the same scheduler and worker protocol as generation jobs. They
-- complete with measurements instead of outputs and write `calibration_results` rows, never assets. Every earlier job
-- was a generation job.

ALTER TABLE jobs ADD COLUMN kind TEXT NOT NULL DEFAULT 'generation' CHECK (kind IN ('generation', 'benchmark'));
