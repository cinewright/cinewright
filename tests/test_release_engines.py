"""Release engines (#16): `ReleaseProvisioner` installs an engine that ships as prebuilt binaries (llama.cpp).

Downloads go to an `httpx.MockTransport` that serves small zip stand-ins for the pinned archives; never the network.
"""

from __future__ import annotations

import hashlib
import io
import threading
import zipfile

import httpx
import pytest

from cinewright.core.engines import ReleasePin, load_engine_pins
from cinewright.core.local_engines import default_provisioners
from cinewright.core.provisioning import Downloader, EngineProvisioner
from cinewright.core.release_engines import RECORD, ReleaseProvisioner
from cinewright.paths import DataPaths

TAG = "b1"
BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"


def zipped(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


BINARIES = zipped({"llama-server.exe": b"cli", "ggml-cuda.dll": b"cuda kernels"})
RUNTIME = zipped({"cudart64_13.dll": b"runtime"})


def pin(archives: dict[str, bytes], entry: str = "llama-server.exe") -> ReleasePin:
    return ReleasePin.model_validate(
        {
            "kind": "release",
            "name": "llama.cpp",
            "repo": "https://github.com/ggml-org/llama.cpp",
            "release": TAG,
            "published_at": "2026-11-26T17:36:39Z",
            "commit": "0" * 40,
            "archives": [
                {"url": f"{BASE}/{name}", "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)} for name, data in archives.items()
            ],
            "entry": entry,
            "min_driver": "580",
            "licence": {"name": "MIT", "url": "https://github.com/ggml-org/llama.cpp/blob/master/LICENSE", "notice": "MIT"},
        }
    )


class Server:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.requests: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(str(request.url))
        name = str(request.url).rsplit("/", 1)[1]
        return httpx.Response(200, content=self.files[name]) if name in self.files else httpx.Response(404)


ARCHIVES = {"llama-b1-bin-win-cuda-13.5-x64.zip": BINARIES, "cudart-llama-bin-win-cuda-13.5-x64.zip": RUNTIME}


def provisioner(tmp_path, served: dict[str, bytes] | None = None, *, archives=ARCHIVES, platform="win32", entry="llama-server.exe"):
    server = Server(dict(archives if served is None else served))
    made = ReleaseProvisioner(
        DataPaths(tmp_path / "data"),
        "llamacpp",
        pin(archives, entry),
        downloader=Downloader(httpx.MockTransport(server.handler)),
        platform=platform,
    )
    return made, server


def run(made: ReleaseProvisioner) -> list[str]:
    states: list[str] = []
    done = threading.Event()

    def changed(status) -> None:
        states.append(status.state)
        if status.state in ("ready", "failed", "not_installed"):
            done.set()

    made.on_change = changed
    assert made.start()
    assert done.wait(10)
    made._thread.join(10)
    return states


def test_it_downloads_checks_and_unpacks_every_archive_into_one_folder(tmp_path):
    made, server = provisioner(tmp_path)
    assert made.status().state == "not_installed" and made.ready_root() is None
    states = run(made)
    assert states[0] == "provisioning" and states[-1] == "ready"
    assert made.status().version == TAG
    root = made.ready_root()
    assert root == made.directory / TAG
    assert sorted(path.name for path in root.iterdir()) == ["cudart64_13.dll", "ggml-cuda.dll", "llama-server.exe"]
    assert (made.directory / RECORD).is_file() and not any((made.directory / "downloads").iterdir())
    assert len(server.requests) == 2
    assert made.worker_launch() is None and made.ffmpeg() is None and not made.retry_optional()

    # A new provisioner on the same folder finds the install and needs no network.
    again, server = provisioner(tmp_path)
    assert again.status().state == "ready" and not again.start() and server.requests == []


def test_a_changed_pin_installs_again(tmp_path):
    made, _ = provisioner(tmp_path)
    run(made)
    changed = {**ARCHIVES, "cudart-llama-bin-win-cuda-13.5-x64.zip": zipped({"cudart64_13.dll": b"newer runtime"})}
    newer, server = provisioner(tmp_path, archives=changed)
    assert newer.status().state == "not_installed"
    assert run(newer)[-1] == "ready" and (newer.root / "cudart64_13.dll").read_bytes() == b"newer runtime"


def test_a_download_that_does_not_match_its_pin_fails_and_is_deleted(tmp_path):
    made, _ = provisioner(tmp_path, {**ARCHIVES, "cudart-llama-bin-win-cuda-13.5-x64.zip": zipped({"evil.dll": b"x"})})
    assert run(made)[-1] == "failed"
    assert made.status().error.code == "hash_mismatch"
    assert not (made.directory / "downloads" / "cudart-llama-bin-win-cuda-13.5-x64.zip").exists()
    assert made.ready_root() is None


def test_archives_without_the_entry_program_install_nothing(tmp_path):
    made, _ = provisioner(tmp_path, entry="llama-missing.exe")
    assert run(made)[-1] == "failed"
    assert made.status().error.code == "archive_invalid" and not made.root.exists()


def test_an_archive_with_an_unsafe_path_is_refused(tmp_path):
    archives = {"llama-b1-bin-win-cuda-13.5-x64.zip": zipped({"../outside.exe": b"x", "llama-server.exe": b"cli"})}
    made, _ = provisioner(tmp_path, archives=archives)
    assert run(made)[-1] == "failed"
    assert made.status().error.code == "archive_invalid" and not (tmp_path / "data" / "engines" / "outside.exe").exists()


def test_it_stays_not_installed_off_windows(tmp_path):
    made, server = provisioner(tmp_path, platform="linux")
    assert not made.start()
    assert made.status().state == "not_installed" and made.status().error.code == "unsupported_platform"
    assert server.requests == []


def test_the_core_gets_a_release_provisioner_for_llama_cpp(tmp_path):
    pins = load_engine_pins()
    made = default_provisioners(DataPaths(tmp_path / "data"), pins, clock=lambda: None)
    assert [each.engine_id for each in made] == ["wan2gp", "llamacpp", "musubi_tuner"]
    llama = made[1]
    assert isinstance(llama, ReleaseProvisioner) and llama.name == "llama.cpp" and "MIT" in llama.notice
    musubi = made[2]
    assert isinstance(musubi, EngineProvisioner) and musubi.label == "musubi-tuner" and "Apache" in musubi.notice


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    monkeypatch.setattr(httpx, "HTTPTransport", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
