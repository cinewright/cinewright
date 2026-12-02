"""One GPU holder per host end to end (#170): two worker loops with mock engines on the local host, over real HTTP.

The first engine serves Z-Image, the second Wan 2.2 T2V. Each records when it loads and releases a model on one shared
timeline. A text-to-video job that waits while the first engine holds Z-Image starts only after the first engine
released it, and the release happens only once the first engine's job ended.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import pytest
from conftest import mark_installed
from test_e2e_mock import LiveCore
from test_e2e_mock import live_core as live_core  # noqa: PLC0414 - the fixture, used by name

from cinewright.api.schemas import Job, JobState
from cinewright_worker.client import WorkerClient
from cinewright_worker.engines.mock import MockAdapter
from cinewright_worker.loop import WorkerLoop

API = "/api/v1"
TIMEOUT_S = 60


class TimelineAdapter(MockAdapter):
    """A mock engine that writes its loads, job ends and releases to a shared timeline."""

    def __init__(self, label: str, timeline: list[tuple[float, str, str]], models: tuple[str, ...]) -> None:
        super().__init__(models=models, engine="wan2gp", step_seconds=0.05, load_seconds=0.1)
        self.label = label
        self.timeline = timeline

    def _run(self, record) -> None:
        self.timeline.append((time.monotonic(), self.label, "start"))
        super()._run(record)
        self.timeline.append((time.monotonic(), self.label, "end"))

    def release(self) -> None:
        held = self.loaded
        super().release()
        if held is not None:
            self.timeline.append((time.monotonic(), self.label, "release"))


@pytest.fixture
def engines(live_core: LiveCore, tmp_path) -> Iterator[list[tuple[float, str, str]]]:
    mark_installed(live_core.core, ("z-image-turbo", "int8"))
    mark_installed(live_core.core, ("wan-2.2-t2v-14b", "int8"))
    timeline: list[tuple[float, str, str]] = []
    stop = threading.Event()
    threads = []
    for label, models in (("image", ("z_image",)), ("video", ("t2v_2_2",))):
        loop = WorkerLoop(
            TimelineAdapter(label, timeline, models),
            WorkerClient(live_core.url, timeout=10),
            live_core.enrollment_token,
            stop_event=stop,
            lease_wait=0.5,
            poll_interval=0.02,
            event_interval=0.05,
            heartbeat_interval=0.1,
            work_dir=str(tmp_path / label),
        )
        (tmp_path / label).mkdir()
        thread = threading.Thread(target=loop.run, daemon=True, name=f"{label}-worker")
        thread.start()
        threads.append(thread)
    deadline = time.monotonic() + TIMEOUT_S
    while len(live_core.core._online_workers()) < 2:
        assert time.monotonic() < deadline, "the workers did not register"
        time.sleep(0.05)
    try:
        yield timeline
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=20)


def submit(live_core: LiveCore, body: dict) -> str:
    response = live_core.http.post(f"{API}/jobs", json={"prompt": "a lighthouse", **body})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def wait_for_end(live_core: LiveCore, *job_ids: str) -> list[Job]:
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        jobs = [Job.model_validate(live_core.http.get(f"{API}/jobs/{job_id}").json()) for job_id in job_ids]
        if all(job.state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED) for job in jobs):
            return jobs
        assert time.monotonic() < deadline, [job.state for job in jobs]
        time.sleep(0.05)


def test_the_second_engine_never_starts_before_the_first_released_the_gpu(live_core, engines):
    timeline = engines
    image = submit(live_core, {"capability": "t2i", "model": "z-image-turbo", "params": {"steps": 6}})
    deadline = time.monotonic() + TIMEOUT_S
    while ("image", "start") not in [(label, what) for _, label, what in timeline]:
        assert time.monotonic() < deadline, "the image job did not start"
        time.sleep(0.01)
    video = submit(live_core, {"capability": "t2v", "model": "wan-2.2-t2v-14b", "params": {"steps": 2}})
    jobs = wait_for_end(live_core, image, video)
    assert [job.state for job in jobs] == [JobState.SUCCEEDED, JobState.SUCCEEDED]
    events = [(label, what) for _, label, what in sorted(timeline)]
    assert events[:4] == [("image", "start"), ("image", "end"), ("image", "release"), ("video", "start")]
