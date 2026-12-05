"""Provisioning of engines that ship as prebuilt binaries in a GitHub release (`ReleasePin`, `kind: release`).

The first is llama.cpp, which runs the vision-language models of the quality loop (#16). `ReleaseProvisioner` meets
`local_engines.Provisioner`: it downloads every archive of the pin (resumable, checked against the release's digest and
size), unpacks them in order into `<data dir>/engines/<engine id>/<release>/` and writes a record; the engine is `ready`
while the record matches the pin and the entry program is there. Windows only, as the pins cover win_amd64.

It brings no worker of its own yet (`worker_launch` is None): the engine's install folder (`root`) is what a scorer
needs. A worker adapter for jobs of the engine (the photo check of #14) adds the launch, on the core's own interpreter.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from cinewright.api.schemas import Progress, SetupError
from cinewright.core.engines import ReleasePin, file_name_of
from cinewright.core.provisioning import (
    CHUNK,
    PROGRESS_INTERVAL_S,
    STOP_TIMEOUT_S,
    Cancelled,
    Downloader,
    DownloadError,
    HashMismatch,
    ProvisioningError,
    ProvisioningStatus,
)
from cinewright.core.supervisor import WorkerLaunch
from cinewright.paths import DataPaths

log = logging.getLogger(__name__)

RECORD = "provisioning.json"  # in <data dir>/engines/<engine id>/
DOWNLOAD_SHARE = 0.9  # of the progress bar; unpacking takes the rest


def _safe_parts(name: str, what: str) -> tuple[str, ...]:
    parts = PurePosixPath(name).parts
    if not parts or "\\" in name or ":" in name or name.startswith("/") or any(part in ("", ".", "..") for part in parts):
        raise ProvisioningError(
            "archive_invalid", f"The {what} archive contains the unsafe path {name!r}, so it was not unpacked.", retry=False
        )
    return parts


def unpack_into(archive: Path, target: Path, what: str, cancelled: Callable[[], bool] = lambda: False) -> None:
    """Unpack a zip archive into `target`, keeping its paths; a later archive's file replaces an earlier one's."""
    try:
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                if cancelled():
                    raise Cancelled
                destination = target.joinpath(*_safe_parts(member.filename.rstrip("/"), what))
                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, destination.open("wb") as out:
                    shutil.copyfileobj(source, out, CHUNK)
    except zipfile.BadZipFile as exc:
        raise ProvisioningError(
            "archive_invalid", f"The {what} archive is not a valid zip file ({exc}), so it was not unpacked.", retry=False
        ) from exc


class ReleaseProvisioner:
    """`not_installed` -> `provisioning` -> `ready` / `failed` for one release pin."""

    def __init__(
        self,
        paths: DataPaths,
        engine_id: str,
        pin: ReleasePin,
        *,
        downloader: Downloader | None = None,
        platform: str = sys.platform,
    ) -> None:
        self.engine_id = engine_id
        self.pin = pin
        self.name = pin.name
        self.notice: str | None = pin.licence.notice
        self.platform = platform
        self.on_change: Callable[[ProvisioningStatus], None] | None = None
        self.driver: Callable[[], str | None] = lambda: None
        self.directory = paths.engines_dir.resolve() / engine_id
        self._downloader = downloader or Downloader()
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._last_emit = 0.0
        self._status = ProvisioningStatus("ready", version=pin.version) if self.installed() else self._idle()

    # ------------------------------------------------------------------ Provisioner

    def status(self) -> ProvisioningStatus:
        with self._lock:
            return self._status

    def start(self) -> bool:
        with self._lock:
            if self._running or self._status.state == "ready" or self.unavailable() is not None:
                return False
            self._running = True
            self._cancel.clear()
            self._status = ProvisioningStatus("provisioning", progress=self._progress(0.0))
            self._last_emit = time.monotonic()
            self._thread = threading.Thread(target=self._run, name=f"{self.engine_id}-provisioning", daemon=True)
            thread = self._thread
        self._emit()
        thread.start()
        return True

    def retry_optional(self) -> bool:
        return False  # a release pin has no optional parts

    def worker_launch(self) -> WorkerLaunch | None:
        return None  # no worker adapter for this kind yet; see the module docstring

    def ffmpeg(self) -> Path | None:
        return None

    def stop(self, timeout: float = STOP_TIMEOUT_S) -> None:
        self._cancel.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)

    # ------------------------------------------------------------------ install

    @property
    def root(self) -> Path:
        """The folder the archives are unpacked into, which holds the entry program."""
        return self.directory / self.pin.release

    @property
    def entry(self) -> Path:
        return self.root / self.pin.entry

    def ready_root(self) -> Path | None:
        """The install folder once the engine is ready, else None."""
        return self.root if self.status().state == "ready" else None

    def unavailable(self) -> SetupError | None:
        if self.platform != "win32":
            return SetupError(
                code="unsupported_platform",
                message=f"{self.name} setup supports only Windows so far (its pins cover win_amd64), so the engine is not installed here.",
            )
        return None

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.pin.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()

    def installed(self) -> bool:
        record = self._read_record()
        if record is None:
            return False
        expected = {"engine": self.engine_id, "release": self.pin.release, "pin": self.fingerprint(), "root": str(self.root)}
        return all(record.get(key) == value for key, value in expected.items()) and self.entry.is_file()

    def _read_record(self) -> dict[str, Any] | None:
        try:
            record = json.loads((self.directory / RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return record if isinstance(record, dict) else None

    # ------------------------------------------------------------------ run

    def _idle(self) -> ProvisioningStatus:
        return ProvisioningStatus("not_installed", error=self.unavailable())

    def _emit(self) -> None:
        callback = self.on_change
        if callback is not None:
            try:
                callback(self.status())
            except Exception:  # noqa: BLE001 - a broken listener must not stop provisioning
                log.exception("Publishing the provisioning state failed")

    def _finish(self, status: ProvisioningStatus) -> None:
        with self._lock:
            self._status = status
            self._running = False
        self._emit()

    def _progress(self, fraction: float) -> Progress:
        phase = "Downloading" if fraction < DOWNLOAD_SHARE else "Unpacking"
        return Progress(phase=f"{phase} {self.name}", step=1, total_steps=1, percent=round(100 * min(max(fraction, 0.0), 1.0), 1))

    def _report(self, fraction: float) -> None:
        if self._cancel.is_set():
            raise Cancelled
        now = time.monotonic()
        with self._lock:
            self._status = ProvisioningStatus("provisioning", progress=self._progress(fraction))
            emit = now - self._last_emit >= PROGRESS_INTERVAL_S
            if emit:
                self._last_emit = now
        if emit:
            self._emit()

    def _run(self) -> None:
        try:
            self._provision()
        except Cancelled:
            log.info("%s provisioning stopped; the next start resumes it.", self.name)
            self._finish(ProvisioningStatus("not_installed"))
        except ProvisioningError as exc:
            log.error("%s provisioning failed: %s", self.name, exc.error.message)
            self._finish(ProvisioningStatus("failed", error=exc.error))
        except OSError as exc:
            log.exception("%s provisioning failed", self.name)
            message = f"Writing the {self.name} files failed ({exc.strerror or exc}), so the engine is not installed."
            self._finish(ProvisioningStatus("failed", error=SetupError(code="io_error", message=message, action="retry")))
        except Exception:  # noqa: BLE001 - any failure is reported in the Setup view
            log.exception("%s provisioning failed", self.name)
            message = f"{self.name} setup stopped with an unexpected error (details in logs/cinewright.log), so it is not installed."
            self._finish(ProvisioningStatus("failed", error=SetupError(code="provisioning_failed", message=message, action="retry")))
        else:
            log.info("%s %s is provisioned in %s.", self.name, self.pin.release, self.root)
            self._finish(ProvisioningStatus("ready", version=self.pin.version))

    def _provision(self) -> None:
        pin = self.pin
        record = self.directory / RECORD
        record.unlink(missing_ok=True)
        downloads = self.directory / "downloads"
        total = sum(archive.size for archive in pin.archives)
        done = 0
        archives: list[Path] = []
        for archive in pin.archives:
            target = downloads / file_name_of(archive.url)
            offset = done

            def progress(received: int, offset: int = offset) -> None:
                self._report(DOWNLOAD_SHARE * (offset + received) / total)

            try:
                archives.append(
                    self._downloader.fetch(
                        archive.url, target, sha256=archive.sha256, size=archive.size, progress=progress, cancelled=self._cancel.is_set
                    )
                )
            except HashMismatch:
                raise ProvisioningError(
                    "hash_mismatch",
                    f"The {self.name} download {target.name} did not match its pinned SHA-256, "
                    "so it was deleted and the engine is not installed.",
                ) from None
            except DownloadError as exc:
                raise ProvisioningError(
                    "download_failed", f"Downloading {target.name} failed ({exc}), so {self.name} is not installed."
                ) from None
            done += archive.size
        staging = self.directory / f"{pin.release}.staging"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        for index, path in enumerate(archives):
            self._report(DOWNLOAD_SHARE + (1 - DOWNLOAD_SHARE) * index / len(archives))
            unpack_into(path, staging, self.name, self._cancel.is_set)
        if not (staging / pin.entry).is_file():
            raise ProvisioningError(
                "archive_invalid",
                f"The {self.name} archives hold no {pin.entry} at their top, so the engine is not installed.",
                retry=False,
            )
        if self.root.exists():
            shutil.rmtree(self.root)
        os.replace(staging, self.root)
        for path in archives:  # the unpacked folder is what counts; the archives would only take space
            path.unlink(missing_ok=True)
        data = {"engine": self.engine_id, "release": pin.release, "pin": self.fingerprint(), "root": str(self.root)}
        record.write_text(json.dumps(data, indent=2), encoding="utf-8")
