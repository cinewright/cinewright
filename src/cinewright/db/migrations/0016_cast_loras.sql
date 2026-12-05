-- Cinewright core database, migration 0016: LoRAs trained for cast entries (#15).
-- A `lora_training` job trains a LoRA on the reference images of one cast entry for one model family. Its file lives in
-- the model store at `path` (`loras/<Wan2GP LoRA folder of the family>/<name>`), outside `store_files`, so no quota or
-- garbage collection step of the store touches it; it goes with its row, and every row goes with its entry.

CREATE TABLE cast_loras (
    id           TEXT PRIMARY KEY,
    cast_id      TEXT NOT NULL REFERENCES cast_entries (id) ON DELETE CASCADE,
    family       TEXT NOT NULL,
    model_id     TEXT NOT NULL,                 -- the registry model it was trained on
    path         TEXT NOT NULL COLLATE NOCASE UNIQUE,  -- relative to <data dir>/models
    sha256       TEXT NOT NULL,
    size_bytes   INTEGER NOT NULL,
    steps        INTEGER NOT NULL,
    rank         INTEGER NOT NULL,
    images       INTEGER NOT NULL,
    cast_version INTEGER NOT NULL,
    weight       REAL NOT NULL,
    job_id       TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE INDEX cast_loras_entry ON cast_loras (cast_id, family, created_at);
