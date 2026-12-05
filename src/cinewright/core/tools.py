"""Tools the core uses itself, independent of any engine: ffmpeg for poster frames (#141) and last frames (#148).

`FfmpegTool.path()` answers with the first ffmpeg it finds:

1. the core's own copy in `<data dir>/tools/ffmpeg/`, installed from `registry/tools.yaml`;
2. one a ready engine brings (`Provisioner.ffmpeg`), while the core has none of its own;
3. `ffmpeg` on the `PATH` (development on Linux and macOS, where no pin exists yet).

`FfmpegTool.start()` installs the core's own copy in the background, only where a pin exists (Windows): it copies the
pinned files from an engine that brings the same build, each checked against its pinned SHA-256 and size, or else
downloads the pinned archive (checked, resumable) and extracts the pinned files. A failure is logged and tried again at
the next start; until then the other sources serve, and without any ffmpeg posters and last frames wait.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import sys
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

from cinewright.core.engines import FfmpegBuild, ToolPins, load_tool_pins
from cinewright.core.provisioning import Cancelled, Downloader, DownloadError, HashMismatch, ProvisioningError, file_name, place_ffmpeg
from cinewright.paths import DataPaths

log = logging.getLogger(__name__)

CHUNK = 1024 * 1024
STOP_TIMEOUT_S = 10.0


def _matches(path: Path, sha256: str, size: int) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest() == sha256


class FfmpegTool:
    def __init__(
        self,
        paths: DataPaths,
        *,
        pins: ToolPins | None = None,
        engine_ffmpegs: Callable[[], Iterable[Path | None]] = lambda: (),
        downloader: Downloader | None = None,
        platform: str = sys.platform,
        which: Callable[[str], str | None] = shutil.which,
    ) -> None:
        """`engine_ffmpegs` lists the ffmpeg of each engine (None for one that brings none or is not ready)."""
        self.directory = paths.root / "tools" / "ffmpeg"
        self._downloads = paths.root / "tools" / "downloads"
        self._build: FfmpegBuild | None = (pins or load_tool_pins()).ffmpeg.win_amd64 if platform == "win32" else None
        self._executable = "ffmpeg.exe" if platform == "win32" else "ffmpeg"
        self._engine_ffmpegs = engine_ffmpegs
        self._downloader = downloader or Downloader()
        self._which = which
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    def own(self) -> Path | None:
        """The core's own ffmpeg, once installed."""
        path = self.directory / self._executable
        return path if path.is_file() else None

    def path(self) -> Path | None:
        own = self.own()
        if own is not None:
            return own
        for engine in self._engine_ffmpegs():
            if engine is not None and engine.is_file():
                return engine
        found = self._which("ffmpeg")
        return Path(found) if found else None

    def start(self) -> bool:
        """Install the core's own ffmpeg in the background unless it is installed, running, or has no pin here."""
        with self._lock:
            if self._build is None or self.own() is not None or (self._thread is not None and self._thread.is_alive()):
                return False
            self._cancel.clear()
            self._thread = threading.Thread(target=self._run, name="cinewright-ffmpeg", daemon=True)
            self._thread.start()
        return True

    def stop(self, timeout: float = STOP_TIMEOUT_S) -> None:
        self._cancel.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _run(self) -> None:
        build = self._build
        assert build is not None
        try:
            if self._copy_from_engine(build):
                log.info("Copied the pinned ffmpeg %s from an engine into %s.", build.version, self.directory)
                return
            archive = self._downloader.fetch(
                build.url,
                self._downloads / file_name(build.url),
                sha256=build.sha256,
                size=build.size,
                cancelled=self._cancel.is_set,
            )
            place_ffmpeg(archive, build, self.directory)
            archive.unlink(missing_ok=True)
            log.info("Installed the pinned ffmpeg %s into %s.", build.version, self.directory)
        except Cancelled:
            log.info("Installing ffmpeg stopped; the next start continues it.")
        except (DownloadError, HashMismatch, ProvisioningError, OSError) as exc:
            log.warning("Installing the core's ffmpeg failed, so it uses an engine's or none until the next start: %s", exc)

    def _copy_from_engine(self, build: FfmpegBuild) -> bool:
        """Copy the pinned files from an engine's ffmpeg folder that holds exactly them; False if none does."""
        for engine in self._engine_ffmpegs():
            if engine is None:
                continue
            source = engine.parent
            if not all(_matches(source / name, pinned.sha256, pinned.size) for name, pinned in build.files.items()):
                continue
            self.directory.mkdir(parents=True, exist_ok=True)
            staged = []
            try:
                for name, pinned in build.files.items():
                    part = self.directory / f"{name}.part"
                    staged.append(part)
                    shutil.copyfile(source / name, part)
                    if not _matches(part, pinned.sha256, pinned.size):  # changed while copying
                        return False
                for name in build.files:
                    os.replace(self.directory / f"{name}.part", self.directory / name)
            finally:
                for part in staged:
                    part.unlink(missing_ok=True)
            return True
        return False
