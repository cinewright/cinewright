"""Database: WAL, foreign keys, forward-only migrations tracked in schema_migrations."""

from __future__ import annotations

import json
import sqlite3

import pytest

from cinewright.api.schemas import JobRequest
from cinewright.db.database import Database, bundled_migrations


def test_bundled_migrations_apply_once(tmp_path):
    db = Database(tmp_path / "db" / "test.sqlite3")
    try:
        assert db.migrate() == [
            "0001_initial",
            "0002_job_outputs",
            "0003_model_store",
            "0004_job_kind",
            "0005_agent_tokens",
            "0006_input_roles",
            "0007_generations",
            "0008_library_index",
            "0009_retry_backoff",
            "0010_loras",
            "0011_model_loads",
            "0012_recipe_steps",
            "0013_worker_scorer",
            "0014_last_frames",
            "0015_cast",
            "0016_cast_loras",
            "0017_cast_likeness",
        ]
        assert db.migrate() == []
        assert db.query_one("PRAGMA journal_mode")[0] == "wal"
        assert db.query_one("PRAGMA foreign_keys")[0] == 1
        tables = {row["name"] for row in db.query("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"jobs", "job_events", "job_outputs", "assets", "hosts", "workers", "settings", "schema_migrations"} <= tables
        with pytest.raises(sqlite3.IntegrityError):  # workers.host_id references hosts
            db.execute(
                "INSERT INTO workers (id, host_id, engine, models, health, token_hash, registered_at, last_seen_at) "
                "VALUES ('w', 'missing', 'e', '[]', '{}', 'h', 'now', 'now')"
            )
        with pytest.raises(sqlite3.IntegrityError):  # job_outputs.job_id references jobs
            db.execute(
                "INSERT INTO job_outputs (job_id, name, sha256, media_type, size_bytes, created_at) "
                "VALUES ('missing', 'image.png', 'a', 'image/png', 1, 'now')"
            )
    finally:
        db.close()


def test_failed_migration_rolls_back_and_is_not_recorded(tmp_path):
    migrations = tmp_path / "migrations"
    migrations.mkdir()
    (migrations / "0001_good.sql").write_text("CREATE TABLE a (x INTEGER);", encoding="utf-8")
    (migrations / "0002_bad.sql").write_text("CREATE TABLE b (x INTEGER);\nTHIS IS NOT SQL;", encoding="utf-8")
    (migrations / "notes.txt").write_text("ignored", encoding="utf-8")
    db = Database(tmp_path / "test.sqlite3")
    try:
        with pytest.raises(sqlite3.OperationalError):
            db.migrate(migrations)
        tables = {row["name"] for row in db.query("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert "a" in tables and "b" not in tables
        assert [row["version"] for row in db.query("SELECT version FROM schema_migrations")] == ["0001_good"]
    finally:
        db.close()


def test_transactions_roll_back_on_error_and_nest(tmp_path):
    db = Database.open(tmp_path / "test.sqlite3")
    try:
        with pytest.raises(RuntimeError), db.transaction() as conn:
            conn.execute("INSERT INTO settings (key, value) VALUES ('a', '1')")
            raise RuntimeError
        assert db.query_one("SELECT COUNT(*) FROM settings")[0] == 0
        with db.transaction() as outer:
            outer.execute("INSERT INTO settings (key, value) VALUES ('a', '1')")
            with db.transaction() as inner:
                inner.execute("INSERT INTO settings (key, value) VALUES ('b', '2')")
        assert db.query_one("SELECT COUNT(*) FROM settings")[0] == 2
    finally:
        db.close()


def test_migration_0006_names_every_stored_input_as_the_start_input(tmp_path):
    # A database of release 0.4 (migrations up to 0005) with an image-to-video job whose inputs are bare hashes.
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    for path in sorted(bundled_migrations().glob("*.sql")):
        if path.name < "0006":
            (earlier / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    db = Database(tmp_path / "db" / "test.sqlite3")
    try:
        db.migrate(earlier)
        old = {"capability": "i2v", "prompt": "a lighthouse", "inputs": ["a" * 64, "b" * 64], "params": {}}
        for job_id, request in (("old", old), ("none", {**old, "capability": "t2v", "inputs": []})):
            db.execute(
                "INSERT INTO jobs (id, state, priority, capability, data_class, request, client, created_at) "
                "VALUES (?, 'queued', 'interactive', 'i2v', 'private', ?, 'ui', '2026-12-01T00:00:00Z')",
                (job_id, json.dumps(request)),
            )
        assert db.migrate() == [
            "0006_input_roles",
            "0007_generations",
            "0008_library_index",
            "0009_retry_backoff",
            "0010_loras",
            "0011_model_loads",
            "0012_recipe_steps",
            "0013_worker_scorer",
            "0014_last_frames",
            "0015_cast",
            "0016_cast_loras",
            "0017_cast_likeness",
        ]
        stored = {row["id"]: json.loads(row["request"]) for row in db.query("SELECT id, request FROM jobs")}
        assert stored["old"]["inputs"] == [{"sha256": "a" * 64, "role": "start"}, {"sha256": "b" * 64, "role": "start"}]
        assert stored["none"]["inputs"] == []
        assert JobRequest.model_validate(stored["old"]).input_hashes == ["a" * 64, "b" * 64]
    finally:
        db.close()


def test_migration_0008_indexes_the_prompts_of_existing_assets_and_keeps_the_index_in_step(tmp_path):
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    for path in sorted(bundled_migrations().glob("*.sql")):
        if path.name < "0008":
            (earlier / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    db = Database(tmp_path / "db" / "test.sqlite3")
    try:
        db.migrate(earlier)
        insert = (
            "INSERT INTO assets (sha256, media_type, size_bytes, data_class, provenance, created_at) "
            "VALUES (?, 'image/png', 1, 'private', ?, '2026-12-01T00:00:00Z')"
        )
        db.execute(insert, ("a" * 64, json.dumps({"prompt": "A lighthouse at dusk"})))
        assert db.migrate() == [
            "0008_library_index",
            "0009_retry_backoff",
            "0010_loras",
            "0011_model_loads",
            "0012_recipe_steps",
            "0013_worker_scorer",
            "0014_last_frames",
            "0015_cast",
            "0016_cast_loras",
            "0017_cast_likeness",
        ]
        db.execute(insert, ("b" * 64, json.dumps({"prompt": "Red coupé at sunset"})))
        db.execute(insert, ("c" * 64, json.dumps({})))  # an upload has no prompt

        def found(match: str) -> list[str]:
            return [row["sha256"] for row in db.query("SELECT sha256 FROM assets_fts WHERE assets_fts MATCH ? ORDER BY sha256", (match,))]

        assert found('"light"*') == ["a" * 64]
        assert found('"coupe"') == ["b" * 64]  # diacritics do not matter
        db.execute("DELETE FROM assets WHERE sha256 = ?", ("a" * 64,))
        assert found('"lighthouse"') == []
        row = db.query_one("SELECT favourite, poster_sha256, poster_error FROM assets WHERE sha256 = ?", ("b" * 64,))
        assert tuple(row) == (0, None, None)
    finally:
        db.close()
