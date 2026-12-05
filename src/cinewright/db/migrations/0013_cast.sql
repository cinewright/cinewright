-- Cinewright core database, migration 0013: cast entries (#14).
-- A cast entry is a character, a real person, a product, a pet, a place or a style with reference images and a description; jobs name entries
-- in `JobRequest.cast`. A real person (`person`) is biometric data and needs a consent record: who agreed, when the user
-- confirmed it and which version of the consent text. A consent record outlives its entry (marked revoked), as provenance
-- names it. `jobs.cast_snapshot` keeps, per job, the entries as they were when it was queued (JSON list of `ProvenanceCast`).

CREATE TABLE cast_consents (
    id           TEXT PRIMARY KEY,
    cast_id      TEXT NOT NULL,                 -- no foreign key: the record stays when the entry goes
    subject      TEXT NOT NULL,
    text_version INTEGER NOT NULL,
    confirmed_at TEXT NOT NULL,
    revoked_at   TEXT
);

CREATE TABLE cast_entries (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('person', 'fictional', 'product', 'pet', 'place', 'style')),
    name        TEXT NOT NULL,
    description TEXT,
    data_class  TEXT NOT NULL CHECK (data_class IN ('public', 'private', 'biometric')),
    consent_id  TEXT REFERENCES cast_consents (id),
    version     INTEGER NOT NULL DEFAULT 1,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    CHECK (kind != 'person' OR (data_class = 'biometric' AND consent_id IS NOT NULL))
);

CREATE UNIQUE INDEX cast_entries_name ON cast_entries (name COLLATE NOCASE);

CREATE TABLE cast_references (
    cast_id  TEXT NOT NULL REFERENCES cast_entries (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    sha256   TEXT NOT NULL REFERENCES assets (sha256),
    PRIMARY KEY (cast_id, position)
);

CREATE INDEX cast_references_asset ON cast_references (sha256);

ALTER TABLE jobs ADD COLUMN cast_snapshot TEXT;
