-- Cinewright core database, migration 0006: retry backoff (#6).
-- A job that failed with a retryable error waits in the queue until `not_before` (ISO 8601, UTC) before a worker may
-- lease it again. NULL means at once: every job queued before this migration, and jobs queued again for any other
-- reason (an expired or abandoned lease, a shutdown, a preemption by an interactive job).

ALTER TABLE jobs ADD COLUMN not_before TEXT;
