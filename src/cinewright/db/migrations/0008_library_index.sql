-- Cinewright core database, migration 0008: the Library index (#141).
-- Favourites, poster frames of videos (a JPEG blob of the asset store; an error keeps a file that ffmpeg could not read
-- from being tried again), and a full-text index over prompts, kept in step with `assets` by triggers.

ALTER TABLE assets ADD COLUMN favourite INTEGER NOT NULL DEFAULT 0 CHECK (favourite IN (0, 1));
ALTER TABLE assets ADD COLUMN poster_sha256 TEXT;
ALTER TABLE assets ADD COLUMN poster_error TEXT;
CREATE INDEX assets_newest ON assets (created_at, sha256);

CREATE VIRTUAL TABLE assets_fts USING fts5 (prompt, sha256 UNINDEXED, tokenize = 'unicode61 remove_diacritics 2');
INSERT INTO assets_fts (prompt, sha256) SELECT COALESCE(json_extract(provenance, '$.prompt'), ''), sha256 FROM assets;

CREATE TRIGGER assets_fts_insert AFTER INSERT ON assets BEGIN
    INSERT INTO assets_fts (prompt, sha256) VALUES (COALESCE(json_extract(new.provenance, '$.prompt'), ''), new.sha256);
END;
CREATE TRIGGER assets_fts_delete AFTER DELETE ON assets BEGIN
    DELETE FROM assets_fts WHERE sha256 = old.sha256;
END;
