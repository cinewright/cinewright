"""Extend (#148, part 2): an i2v job may name a clip as its start input and continues it from its last frame."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from conftest import API, PNG, TEST_INSTALLED, assert_problem, fake_detect, mark_installed, stage
from fastapi.testclient import TestClient
from test_end_frame import FRAMES, PLAIN
from test_recipe_runs import complete, lease

from cinewright.api.schemas import ClientKind, DataClass, JobRequest, Settings, WorkerRegistration
from cinewright.app import create_app
from cinewright.core import posters
from cinewright.core.core import Core
from cinewright.core.registry import Registry

MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
FRAME = PNG + b"last-frame"


class FrameMaker:
    """Stands in for the engine's ffmpeg: counts its calls; None while 'the engine is not ready'."""

    def __init__(self) -> None:
        self.calls: list[Path] = []
        self.ready = True

    def __call__(self, video: Path) -> bytes | None:
        self.calls.append(video)
        if not self.ready:
            return None
        if video.read_bytes().endswith(b"broken"):
            raise posters.PosterError("ffmpeg made no last frame: moov atom not found")
        return FRAME + video.name.encode()[:8]


@pytest.fixture
def frames():
    return FrameMaker()


@pytest.fixture
def extend_core(config, registry_dir, clock, frames):
    base = Registry.load(registry_dir)
    instance = Core(
        config,
        registry=Registry([*base.all(), FRAMES, PLAIN], base.components()),
        detect=fake_detect,
        clock=clock,
        download_transport=httpx.MockTransport(lambda request: httpx.Response(404)),
        frame_maker=frames,
    )
    mark_installed(instance, *TEST_INSTALLED, ("test-frames", "bf16"), ("test-plain", "bf16"))
    instance.update_settings(Settings(country="US"))
    yield instance
    instance.close()


@pytest.fixture
def extend_client(extend_core):
    with TestClient(create_app(extend_core), base_url="http://127.0.0.1:8737") as client:
        yield client


def clip(core: Core, data: bytes = MP4, data_class: DataClass = DataClass.PRIVATE) -> str:
    return core.add_asset(stage(core, data), "video/mp4", data_class).sha256


def register(core: Core) -> str:
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_frames", "test_plain"], health={"state": "ready"})
    return core.register_worker(registration, core.enrollment_token).worker_id


def extend_request(sha256: str, **fields) -> JobRequest:
    return JobRequest.model_validate(
        {"capability": "i2v", "prompt": "the door swings shut", "inputs": [{"sha256": sha256, "role": "start"}], **fields}
    )


def test_a_clip_as_start_continues_from_its_last_frame(extend_core, extend_client, frames):
    worker_id = register(extend_core)
    video = clip(extend_core, data_class=DataClass.BIOMETRIC)
    job = extend_core.submit_job(extend_request(video), ClientKind.UI, None)
    stored = extend_core.db.query_one("SELECT data_class FROM jobs WHERE id = ?", (job.id,))["data_class"]
    assert stored == DataClass.BIOMETRIC  # the clip's class carries over
    frame = extend_core.db.query_one("SELECT last_frame_sha256 FROM assets WHERE sha256 = ?", (video,))["last_frame_sha256"]
    assert frame is not None and len(frames.calls) == 1

    leased = lease(extend_core, worker_id)
    assert [(item.sha256, item.media_type) for item in leased.inputs] == [(frame, "image/png")]
    assert extend_core.worker_input_path(worker_id, frame).read_bytes().startswith(FRAME)

    made = complete(extend_core, worker_id, leased, PNG + b"continuation")
    parents = [(parent.sha256, parent.role) for parent in extend_core.get_asset(made).provenance.parents]
    assert parents == [(video, "start")]  # the clip, not the frame: the continuation names what it continues
    assert extend_core.remix_request(made).inputs[0].sha256 == video

    # A second continuation reuses the frame.
    extend_core.submit_job(extend_request(video), ClientKind.UI, None)
    assert len(frames.calls) == 1


def test_the_last_frame_route_serves_the_frame_once_made(extend_core, extend_client, frames):
    video = clip(extend_core)
    response = extend_client.get(f"{API}/assets/{video}/last-frame")
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    assert response.content.startswith(FRAME)
    assert extend_client.get(f"{API}/assets/{video}/last-frame").content == response.content
    assert len(frames.calls) == 1

    image = extend_core.add_asset(stage(extend_core, PNG), "image/png", DataClass.PRIVATE).sha256
    assert "no clip" in assert_problem(extend_client.get(f"{API}/assets/{image}/last-frame"), 422).detail
    assert_problem(extend_client.get(f"{API}/assets/{'0' * 64}/last-frame"), 404)
    broken = clip(extend_core, MP4 + b"broken")
    assert "could not be read" in assert_problem(extend_client.get(f"{API}/assets/{broken}/last-frame"), 422).detail


def test_without_the_engine_a_clip_cannot_be_continued_yet(extend_core, extend_client, frames):
    register(extend_core)
    frames.ready = False
    video = clip(extend_core)
    body = extend_request(video).model_dump(mode="json", exclude_none=True)
    problem = assert_problem(extend_client.post(f"{API}/jobs", json=body), 409)
    assert "engine is ready" in problem.detail
    assert extend_core.list_jobs(None, None, 10).items == []
    frames.ready = True
    assert extend_client.post(f"{API}/jobs", json=body).status_code == 202


@pytest.mark.parametrize(
    ("capability", "role"),
    [("i2v", "end"), ("i2i", "start"), ("t2v", "start")],
)
def test_a_clip_is_an_input_only_as_the_start_of_image_to_video(extend_core, extend_client, frames, capability, role):
    video = clip(extend_core)
    inputs = [{"sha256": video, "role": role}]
    if role == "end":
        inputs.insert(0, {"sha256": extend_core.add_asset(stage(extend_core, PNG), "image/png", DataClass.PRIVATE).sha256, "role": "start"})
    body = {"capability": capability, "prompt": "a door", "inputs": inputs}
    for path in ("/estimate", "/jobs"):
        assert "only as the start of image-to-video" in assert_problem(extend_client.post(f"{API}{path}", json=body), 422).detail
    assert frames.calls == []  # refused before ffmpeg runs


def test_deleting_the_clip_deletes_its_last_frame(extend_core, extend_client):
    video = clip(extend_core)
    frame = extend_core.last_frame(video)
    # The same bytes as an asset of their own stay when the clip goes, and the asset keeps them.
    kept = clip(extend_core, MP4 + b"other")
    other_frame = extend_core.last_frame(kept)
    assert extend_core.blobs.exists(frame) and extend_core.blobs.exists(other_frame)
    assert extend_client.delete(f"{API}/assets/{video}").status_code == 204
    assert not extend_core.blobs.exists(frame) and extend_core.blobs.exists(other_frame)


def test_an_asset_with_the_bytes_of_a_last_frame_leaves_the_frame_when_deleted(extend_core, extend_client, frames):
    video = clip(extend_core)
    frame = extend_core.last_frame(video)
    same = extend_core.add_asset(stage(extend_core, extend_core.blobs.path(frame).read_bytes()), "image/png", DataClass.PRIVATE)
    assert same.sha256 == frame
    assert extend_client.delete(f"{API}/assets/{frame}").status_code == 204
    assert extend_core.blobs.exists(frame)  # still the clip's last frame
    assert extend_core.last_frame(video) == frame and len(frames.calls) == 1


def test_ffmpeg_last_frame_reports_a_tool_that_makes_no_image():
    # The test interpreter stands in for ffmpeg: it rejects ffmpeg's options and prints no PNG.
    with pytest.raises(posters.PosterError, match="ffmpeg made no last frame"):
        posters.ffmpeg_last_frame(Path(sys.executable), Path("missing.mp4"), timeout=30)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs an ffmpeg on PATH")
def test_ffmpeg_last_frame_is_the_clips_last_frame(tmp_path):
    ffmpeg = Path(shutil.which("ffmpeg") or "ffmpeg")
    video = tmp_path / "clip.mp4"
    # 60 frames, each a different solid grey, so the last one is told apart from its neighbours.
    source = "nullsrc=size=64x48:rate=24:duration=2.5,geq=lum='4*N':cb=128:cr=128"
    subprocess.run(
        [str(ffmpeg), "-loglevel", "error", "-f", "lavfi", "-i", source, "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(video)],
        check=True,
    )
    frame = posters.ffmpeg_last_frame(ffmpeg, video)
    assert frame.startswith(posters.PNG_START)

    def grey(args: list[str], data: bytes | None = None) -> bytes:
        command = [str(ffmpeg), "-loglevel", "error", *args, "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
        return subprocess.run(command, input=data, capture_output=True, check=True).stdout

    size = 64 * 48
    every = grey(["-i", str(video)])
    assert len(every) == 60 * size
    last = grey(["-i", "pipe:0"], frame)
    assert last == every[-size:] and last != every[-2 * size : -size]
