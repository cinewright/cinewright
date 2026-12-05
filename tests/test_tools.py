"""The core's own ffmpeg (`cinewright.core.tools`): found in order, installed from its pin, independent of any engine."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import pytest

from cinewright.core.engines import ToolPins, load_engine_pins, load_tool_pins
from cinewright.core.tools import FfmpegTool
from cinewright.paths import DataPaths

NAMES = ("ffmpeg.exe", "ffprobe.exe", "ffplay.exe")
CONTENT = {name: f"binary {name}".encode() for name in NAMES}
URL = "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip"


def archive() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name, data in CONTENT.items():
            zipped.writestr(f"ffmpeg-9.1-essentials_build/bin/{name}", data)
    return buffer.getvalue()


def pins(zip_bytes: bytes) -> ToolPins:
    files = {name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)} for name, data in CONTENT.items()}
    build = {
        "version": "9.1",
        "url": URL,
        "sha256": hashlib.sha256(zip_bytes).hexdigest(),
        "size": len(zip_bytes),
        "bin_dir": "ffmpeg-9.1-essentials_build/bin",
        "files": files,
    }
    return ToolPins.model_validate({"ffmpeg": {"win_amd64": build}})


class FakeDownloader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.fetched: list[str] = []

    def fetch(self, url: str, target: Path, **kwargs) -> Path:
        self.fetched.append(url)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.data)
        return target


def tool(tmp_path: Path, **kwargs) -> FfmpegTool:
    zip_bytes = archive()
    kwargs.setdefault("downloader", FakeDownloader(zip_bytes))
    return FfmpegTool(DataPaths(tmp_path / "data"), pins=pins(zip_bytes), platform="win32", **kwargs)


def finish(ffmpeg: FfmpegTool) -> None:
    assert ffmpeg._thread is not None
    ffmpeg._thread.join(10)


def test_the_core_downloads_its_own_ffmpeg_when_no_engine_has_the_pinned_build(tmp_path):
    ffmpeg = tool(tmp_path, which=lambda name: None)
    assert ffmpeg.path() is None
    assert ffmpeg.start()
    finish(ffmpeg)
    assert ffmpeg.path() == ffmpeg.directory / "ffmpeg.exe"
    assert {name: (ffmpeg.directory / name).read_bytes() for name in NAMES} == CONTENT
    assert ffmpeg._downloader.fetched == [URL]
    assert not ffmpeg.start()  # installed: nothing to do


def test_the_core_copies_the_pinned_build_from_an_engine_instead_of_downloading(tmp_path):
    engine_dir = tmp_path / "engine" / "ffmpeg_bins"
    engine_dir.mkdir(parents=True)
    for name, data in CONTENT.items():
        (engine_dir / name).write_bytes(data)
    ffmpeg = tool(tmp_path, engine_ffmpegs=lambda: [None, engine_dir / "ffmpeg.exe"])
    assert ffmpeg.path() == engine_dir / "ffmpeg.exe"  # before its own copy exists
    ffmpeg.start()
    finish(ffmpeg)
    assert ffmpeg.path() == ffmpeg.directory / "ffmpeg.exe"
    assert ffmpeg._downloader.fetched == []


def test_an_engines_other_build_is_not_copied(tmp_path):
    engine_dir = tmp_path / "engine"
    engine_dir.mkdir()
    for name in NAMES:
        (engine_dir / name).write_bytes(b"another build")
    ffmpeg = tool(tmp_path, engine_ffmpegs=lambda: [engine_dir / "ffmpeg.exe"])
    ffmpeg.start()
    finish(ffmpeg)
    assert (ffmpeg.directory / "ffmpeg.exe").read_bytes() == CONTENT["ffmpeg.exe"]
    assert ffmpeg._downloader.fetched == [URL]


def test_a_failed_download_leaves_the_other_sources(tmp_path):
    class Refusing(FakeDownloader):
        def fetch(self, url: str, target: Path, **kwargs) -> Path:
            raise OSError("no network")

    ffmpeg = tool(tmp_path, downloader=Refusing(b""), which=lambda name: "/usr/bin/ffmpeg")
    ffmpeg.start()
    finish(ffmpeg)
    assert ffmpeg.own() is None
    assert ffmpeg.path() == Path("/usr/bin/ffmpeg")


def test_without_a_pin_for_the_platform_only_the_path_serves(tmp_path):
    ffmpeg = FfmpegTool(DataPaths(tmp_path / "data"), platform="linux", which=lambda name: "/usr/bin/ffmpeg")
    assert not ffmpeg.start()
    assert ffmpeg.path() == Path("/usr/bin/ffmpeg")


@pytest.mark.parametrize("engine_id", ["wan2gp"])
def test_the_core_pins_the_same_ffmpeg_build_as_the_engine(engine_id):
    """So the core copies the engine's verified files instead of downloading the archive again."""
    assert load_tool_pins().ffmpeg == load_engine_pins()[engine_id].ffmpeg, "tools.yaml and the engine pin must name the same ffmpeg build"
