"""Poster frames of video assets (#141): one small JPEG of the first frame, made with the engine environment's ffmpeg,
so the Library grid shows clips without loading them.

The core stores a poster as a blob of the asset store, named by its own SHA-256 in `assets.poster_sha256`; it is no
asset of its own and goes with the video's record. Making one runs ffmpeg as a subprocess on a file of the asset store,
with no network and no shell.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

POSTER_WIDTH = 640  # pixels; the height follows the clip's aspect ratio (even, as JPEG chroma needs)
POSTER_TIMEOUT_S = 60.0
BATCH = 20  # posters made per pass, newest videos first
JPEG_START = bytes((0xFF, 0xD8))  # the start-of-image marker every JPEG begins with


class PosterError(Exception):
    """ffmpeg could not make a poster of this file; the asset keeps the reason and is not tried again."""


def ffmpeg_poster(ffmpeg: Path, video: Path, timeout: float = POSTER_TIMEOUT_S) -> bytes:
    """The first frame of `video` as a JPEG `POSTER_WIDTH` pixels wide."""
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-vf",
        f"scale={POSTER_WIDTH}:-2",
        "-f",
        "image2",
        "-c:v",
        "mjpeg",
        "pipe:1",
    ]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        # An argument list, no shell; the executable is the hash-pinned ffmpeg of the engine environment.
        done = subprocess.run(command, capture_output=True, timeout=timeout, check=False, creationflags=flags)  # noqa: S603
    except subprocess.TimeoutExpired as exc:
        raise PosterError(f"ffmpeg took longer than {timeout:g} s") from exc
    except OSError as exc:
        raise PosterError(f"ffmpeg did not start: {exc}") from exc
    if done.returncode != 0 or not done.stdout.startswith(JPEG_START):
        detail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or [f"exit code {done.returncode}, no JPEG"]
        raise PosterError(f"ffmpeg made no poster: {detail[0][:300]}")
    return done.stdout
