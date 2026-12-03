-- Cinewright core database, migration 0012: recipe steps (#12).
-- A recipe run queues one job per step under one generation id; `variation` is the step's index and `step` its id in the
-- recipe, `recipe` the recipe reference (JSON RecipeRef: id, version, parameter values) its outputs' provenance names;
-- the step's own `request` is a plain request, so a remix or retry of one step works as for any job. A step that uses
-- the output of another step waits until that step succeeded: `job_needs` names, per step job and input role, the job
-- whose first output fills that input. The scheduler leases a step only once all its needs succeeded.

ALTER TABLE jobs ADD COLUMN step TEXT;
ALTER TABLE jobs ADD COLUMN recipe TEXT;

CREATE TABLE job_needs (
    job_id       TEXT NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    role         TEXT NOT NULL CHECK (role IN ('start', 'end', 'reference')),
    needs_job_id TEXT NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    PRIMARY KEY (job_id, role)
);

CREATE INDEX job_needs_needed ON job_needs (needs_job_id);
