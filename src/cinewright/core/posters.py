"""Frames of video assets, made with the core's ffmpeg (`tools.py`): poster frames (#141), one small JPEG of the first
frame, so the Library grid shows clips without loading them; and last frames (#148), the full-size PNG a continuation of
the clip starts from.

The core stores a poster as a blob of the asset store, named by its own SHA-256 in `assets.poster_sha256`, and a last
frame likewise in `assets.last_frame_sha256`; neither is an asset of its own, and both go with the video's record.
Making one runs ffmpeg as a subprocess on a file of the asset store, with no network and no shell.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

POSTER_WIDTH = 640  # pixels; the height follows the clip's aspect ratio (even, as JPEG chroma needs)
POSTER_TIMEOUT_S = 60.0
BATCH = 20  # posters made per pass, newest videos first
JPEG_START = bytes((0xFF, 0xD8))  # the start-of-image marker every JPEG begins with
PNG_START = b"\x89PNG\r\n\x1a\n"  # the signature every PNG begins with
LAST_SECONDS = 1  # how much of the clip's end ffmpeg decodes to find its last frame


GRAYSCALE_TIMEOUT_S = 600.0  # a long 1080p clip is re-encoded in full


class PosterError(Exception):
    """ffmpeg could not make a frame of this file; for a poster the asset keeps the reason and is not tried again."""


def ffmpeg_poster(ffmpeg: Path, video: Path, timeout: float = POSTER_TIMEOUT_S) -> bytes:
    """The first frame of `video` as a JPEG `POSTER_WIDTH` pixels wide."""
    return _run(_poster_command(ffmpeg, video), JPEG_START, "poster", timeout)


def ffmpeg_last_frame(ffmpeg: Path, video: Path, timeout: float = POSTER_TIMEOUT_S) -> bytes:
    """The last frame of `video` as a PNG at the clip's own size. ffmpeg decodes only the clip's last second (`-sseof`,
    from the start in a shorter clip) and reverses it, so the first frame it writes is the last one of the clip."""
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-sseof",
        f"-{LAST_SECONDS}",
        "-i",
        str(video),
        "-vf",
        "reverse",
        "-frames:v",
        "1",
        "-f",
        "image2",
        "-c:v",
        "png",
        "pipe:1",
    ]
    return _run(command, PNG_START, "last frame", timeout)


def ffmpeg_grayscale(ffmpeg: Path, source: Path, target: Path, *, video: bool, timeout: float = GRAYSCALE_TIMEOUT_S) -> None:
    """Write `source` in grayscale to `target`, whose suffix names the format (#13, Film noir). An image keeps its format;
    a clip is re-encoded as H.264 at high quality and keeps its soundtrack as it is."""
    command = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-vf", "format=gray"]
    if video:
        command += ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-c:a", "copy", "-movflags", "+faststart"]
    else:
        command += ["-frames:v", "1", "-update", "1"]
    command.append(str(target))
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        # An argument list, no shell; the executable is the core's hash-pinned ffmpeg.
        done = subprocess.run(command, capture_output=True, timeout=timeout, check=False, creationflags=flags)  # noqa: S603
    except subprocess.TimeoutExpired as exc:
        raise PosterError(f"ffmpeg took longer than {timeout:g} s") from exc
    except OSError as exc:
        raise PosterError(f"ffmpeg did not start: {exc}") from exc
    if done.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        detail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or [f"exit code {done.returncode}, no file"]
        raise PosterError(f"ffmpeg made no grayscale copy: {detail[0][:300]}")


def _poster_command(ffmpeg: Path, video: Path) -> list[str]:
    return [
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


def _run(command: list[str], signature: bytes, what: str, timeout: float) -> bytes:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        # An argument list, no shell; the executable is the hash-pinned ffmpeg of the engine environment.
        done = subprocess.run(command, capture_output=True, timeout=timeout, check=False, creationflags=flags)  # noqa: S603
    except subprocess.TimeoutExpired as exc:
        raise PosterError(f"ffmpeg took longer than {timeout:g} s") from exc
    except OSError as exc:
        raise PosterError(f"ffmpeg did not start: {exc}") from exc
    if done.returncode != 0 or not done.stdout.startswith(signature):
        detail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or [f"exit code {done.returncode}, no image"]
        raise PosterError(f"ffmpeg made no {what}: {detail[0][:300]}")
    return done.stdout
