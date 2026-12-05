-- Cinewright core database, migration 0013: last frames of clips (#148, extend).
-- An image-to-video job may name a clip as its start input; the clip continues from its last frame. The core makes that
-- frame once with the engine's ffmpeg, as a PNG blob of the asset store (no asset of its own, like a poster frame), and
-- names it here; the worker gets the frame in place of the clip.

ALTER TABLE assets ADD COLUMN last_frame_sha256 TEXT;
