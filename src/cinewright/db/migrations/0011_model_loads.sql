-- Cinewright core database, migration 0011: model load times (#170).
-- How long a worker on a host took to load a model in a quantization: from the engine's start of the job to the end
-- of the model load (the release of the previous model included), from the latest job, benchmark or generation, that
-- had to load it. The router adds it to the ETA of a job whose model the
-- worker does not hold. A newer measurement replaces the row.

CREATE TABLE model_loads (
    host_id        TEXT NOT NULL REFERENCES hosts (id) ON DELETE CASCADE,
    model_id       TEXT NOT NULL,
    quant          TEXT NOT NULL,
    load_seconds   REAL NOT NULL CHECK (load_seconds > 0),
    engine         TEXT NOT NULL,
    engine_version TEXT,
    measured_at    TEXT NOT NULL,
    PRIMARY KEY (host_id, model_id, quant)
);
