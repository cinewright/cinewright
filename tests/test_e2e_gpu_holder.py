"""One GPU holder per host end to end (#170): two worker loops with mock engines on the local host, over real HTTP.

A worker of a second engine, `vlm` (as the vision-language model of #16 will run), holds its model on the GPU and has
nothing to run. A Wan2GP worker gets a Z-Image job. Both engines write to one shared timeline: the Z-Image job starts
only after the `vlm` engine released its model, which the core asked for in a heartbeat acknowledgement.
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
    """A mock engine that writes its job starts, job ends and releases to a shared timeline."""

    def __init__(self, label: str, timeline: list[tuple[float, str, str]], engine: str, models: tuple[str, ...]) -> None:
        super().__init__(models=models, engine=engine, step_seconds=0.05, load_seconds=0.1)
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
def engines(live_core: LiveCore, tmp_path) -> Iterator[tuple[list[tuple[float, str, str]], TimelineAdapter]]:
    mark_installed(live_core.core, ("z-image-turbo", "int8"))
    timeline: list[tuple[float, str, str]] = []
    vlm = TimelineAdapter("vlm", timeline, "vlm", ())
    vlm.loaded = ("vlm-small", "int4")  # it already holds its model
    wan = TimelineAdapter("wan", timeline, "wan2gp", ("z_image",))
    stop = threading.Event()
    threads = []
    for label, adapter in (("vlm", vlm), ("wan", wan)):
        (tmp_path / label).mkdir()
        loop = WorkerLoop(
            adapter,
            WorkerClient(live_core.url, timeout=10),
            live_core.enrollment_token,
            stop_event=stop,
            lease_wait=0.5,
            poll_interval=0.02,
            event_interval=0.05,
            heartbeat_interval=0.1,
            work_dir=str(tmp_path / label),
        )
        thread = threading.Thread(target=loop.run, daemon=True, name=f"{label}-worker")
        thread.start()
        threads.append(thread)
    core = live_core.core
    deadline = time.monotonic() + TIMEOUT_S
    while len(core._online_workers()) < 2 or not core._holding:  # registered, and the vlm worker reported its model
        assert time.monotonic() < deadline, "the workers did not register"
        time.sleep(0.05)
    try:
        yield timeline, vlm
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=20)


def wait_for_end(live_core: LiveCore, job_id: str) -> Job:
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        job = Job.model_validate(live_core.http.get(f"{API}/jobs/{job_id}").json())
        if job.state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED):
            return job
        assert time.monotonic() < deadline, job.state
        time.sleep(0.05)


def test_an_engine_starts_only_after_the_other_engine_released_the_gpu(live_core, engines):
    timeline, vlm = engines
    body = {"prompt": "a lighthouse", "capability": "t2i", "model": "z-image-turbo", "params": {"steps": 6}}
    response = live_core.http.post(f"{API}/jobs", json=body)
    assert response.status_code == 202, response.text
    job = wait_for_end(live_core, response.json()["id"])
    assert job.state == JobState.SUCCEEDED
    events = [(label, what) for _, label, what in sorted(timeline)]
    assert events[:3] == [("vlm", "release"), ("wan", "start"), ("wan", "end")]
    assert vlm.releases == [("vlm-small", "int4")]
