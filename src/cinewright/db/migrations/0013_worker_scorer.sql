-- Cinewright core database, migration 0013: the scorer a worker rates candidates with (#16).
-- NULL for a worker that scores none; the router sends a request with `candidates` above 1 only to a host whose
-- worker names one.

ALTER TABLE workers ADD COLUMN scorer TEXT;
