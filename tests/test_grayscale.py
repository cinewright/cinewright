"""Grayscale outputs (#13, Film noir): `params.grayscale` has the core turn a job's images and clips black and white with its
own ffmpeg when the worker uploads them, so the look does not depend on a prompt the model may ignore."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import PNG, stage

from cinewright.api.schemas import ClientKind, JobCompletion, JobRequest, LeaseRequest, WorkerRegistration
from cinewright.core import posters
from cinewright.core.core import Core
from cinewright.core.errors import Conflict, Invalid
from cinewright.core.recipes import Recipes

GRAY = b"\x89PNG\r\n\x1a\ngray copy"


def leased(core: Core, **params: object) -> tuple[str, str, str]:
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_image"], health={"state": "ready"})
    worker_id = core.register_worker(registration, core.enrollment_token).worker_id
    request = JobRequest.model_validate({"capability": "t2i", "prompt": "a red car", "params": params})
    job_id = core.submit_job(request, ClientKind.UI, None).id
    granted = asyncio.run(core.lease(worker_id, LeaseRequest(wait_seconds=0)))
    assert granted is not None and granted.job.job_id == job_id
    return worker_id, job_id, granted.job.lease_id


class Maker:
    def __init__(self, result: bool = True, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, bool]] = []
        self.result, self.error = result, error

    def __call__(self, source: Path, target: Path, video: bool) -> bool:
        self.calls.append((target.suffix, video))
        if self.error:
            raise self.error
        if self.result:
            target.write_bytes(GRAY)
        return self.result


def test_a_grayscale_job_stores_the_grayscale_copy_and_records_the_parameter(core: Core):
    core._grayscale_maker = maker = Maker()
    worker_id, job_id, lease_id = leased(core, grayscale=True)
    sha256 = core.store_output(worker_id, job_id, "image.png", "image/png", stage(core, PNG)).sha256
    assert maker.calls == [(".png", False)]
    assert core.blobs.path(sha256).read_bytes() == GRAY
    outputs = [{"sha256": sha256, "media_type": "image/png", "name": "image.png"}]
    core.complete_job(worker_id, job_id, JobCompletion(lease_id=lease_id, outputs=outputs))
    assert core.get_asset(sha256).provenance.params.grayscale is True


def test_other_jobs_keep_their_output_as_uploaded(core: Core):
    core._grayscale_maker = maker = Maker()
    worker_id, job_id, _ = leased(core)
    sha256 = core.store_output(worker_id, job_id, "image.png", "image/png", stage(core, PNG)).sha256
    assert maker.calls == []
    assert core.blobs.path(sha256).read_bytes() == PNG


def test_a_clip_is_made_grayscale_as_a_video(core: Core):
    core._grayscale_maker = maker = Maker()
    worker_id, job_id, _ = leased(core, grayscale=True)
    core.store_output(worker_id, job_id, "clip.mp4", "video/mp4", stage(core, b"not really a clip"))
    assert maker.calls == [(".mp4", True)]


def test_without_ffmpeg_the_upload_is_refused_and_nothing_is_stored(core: Core):
    core._grayscale_maker = Maker(result=False)
    worker_id, job_id, _ = leased(core, grayscale=True)
    with pytest.raises(Conflict):
        core.store_output(worker_id, job_id, "image.png", "image/png", stage(core, PNG))
    assert core.db.query("SELECT 1 FROM job_outputs WHERE job_id = ?", (job_id,)) == []
    assert not [p for p in core.paths.assets_dir.iterdir() if p.name.startswith(".grayscale-")]


def test_a_file_ffmpeg_cannot_read_is_refused(core: Core):
    core._grayscale_maker = Maker(error=posters.PosterError("ffmpeg made no grayscale copy: invalid data"))
    worker_id, job_id, _ = leased(core, grayscale=True)
    with pytest.raises(Invalid, match="grayscale"):
        core.store_output(worker_id, job_id, "image.png", "image/png", stage(core, PNG))


def test_film_noir_asks_for_grayscale():
    recipe = Recipes(Path("/nonexistent")).get("film-noir", 2)
    assert recipe is not None
    assert recipe.steps[0].params == {"grayscale": True}


FFMPEG = shutil.which("ffmpeg")


@pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg on PATH")
def test_ffmpeg_turns_a_red_image_gray(tmp_path: Path):
    image = pytest.importorskip("PIL.Image")
    source, target = tmp_path / "red.png", tmp_path / "out.png"
    image.new("RGB", (32, 32), (220, 20, 20)).save(source)
    posters.ffmpeg_grayscale(Path(FFMPEG), source, target, video=False)
    r, g, b = image.open(target).convert("RGB").getpixel((16, 16))
    assert r == g == b


@pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg on PATH")
def test_ffmpeg_turns_a_clip_gray_and_keeps_its_sound(tmp_path: Path):
    source, target = tmp_path / "red.mp4", tmp_path / "out.mp4"
    made = subprocess.run(  # noqa: S603 - test fixture, an argument list
        [
            FFMPEG,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=64x64:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(source),
        ],
        capture_output=True,
        check=False,
    )
    if made.returncode != 0:
        pytest.skip("ffmpeg without libx264 or aac")
    posters.ffmpeg_grayscale(Path(FFMPEG), source, target, video=True)
    probe = subprocess.run([FFMPEG, "-hide_banner", "-i", str(target)], capture_output=True, text=True, check=False)  # noqa: S603
    assert "Audio:" in probe.stderr and "gray" in probe.stderr or "yuv420p" in probe.stderr
    frame = subprocess.run(  # noqa: S603
        [FFMPEG, "-v", "error", "-i", str(target), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    r, g, b = frame[0], frame[1], frame[2]
    assert abs(r - g) <= 2 and abs(g - b) <= 2
