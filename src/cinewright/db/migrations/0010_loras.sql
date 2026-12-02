-- Cinewright core database, migration 0010: LoRA files in the model store (#45).
-- A registry LoRA installed on the local host. Its one file is a `store_files` row at `path`
-- (`loras/<Wan2GP LoRA folder>/<name>`), registered only after its SHA-256 and size matched the registry.
-- The store keeps the file while the row is `installed` or the install is in progress; quota steps never remove it.

CREATE TABLE installed_loras (
    lora_id      TEXT PRIMARY KEY,
    state        TEXT NOT NULL CHECK (state IN ('downloading', 'installed', 'failed')),
    path         TEXT COLLATE NOCASE,           -- relative to <data dir>/models; null until installed
    size_bytes   INTEGER,
    installed_at TEXT,
    error        TEXT                           -- why the last install failed, in one sentence; null unless `failed`
);
