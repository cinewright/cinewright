-- Cinewright core database, migration 0017: likeness scores of images against cast entries (#14).
-- A `likeness` job has the local vision-language model rate how closely each candidate image shows the entry of its
-- reference images. The scores are hints for the person curating the entry; each row names the version and the
-- reference images it was compared with, and every row goes with its entry.

CREATE TABLE cast_likeness (
    id           INTEGER PRIMARY KEY,
    cast_id      TEXT NOT NULL REFERENCES cast_entries (id) ON DELETE CASCADE,
    sha256       TEXT NOT NULL,
    score        REAL NOT NULL,
    cast_version INTEGER NOT NULL,
    refs         TEXT NOT NULL,  -- JSON list of the reference images' SHA-256
    scorer       TEXT NOT NULL,
    job_id       TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE INDEX cast_likeness_entry ON cast_likeness (cast_id, sha256, id);
