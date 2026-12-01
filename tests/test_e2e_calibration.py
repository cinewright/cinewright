"""Calibration end to end over real HTTP with the mock engine (#4).

The real app runs on uvicorn with the real registry (`live_core` of `test_e2e_mock`), and an in-process worker loop
drives the mock adapter as a stand-in for Wan2GP. Three quantizations are installed; a run benchmarks each through the
scheduler and worker protocol and writes their `calibration_results` rows, a second run replaces them, and benchmark
jobs cancelled before they ran write none.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import pytest
from conftest import mark_installed
from test_e2e_mock import LiveCore
from test_e2e_mock import live_core as live_core  # noqa: PLC0414 - the fixture, used by name

from cinewright.api.schemas import CalibrationReport, CalibrationRun, Job, JobKind, JobState
from cinewright_worker.__main__ import MOCK_STAND_IN_MODELS
from cinewright_worker.client import WorkerClient
from cinewright_worker.engines.mock import MockAdapter
from cinewright_worker.loop import WorkerLoop

API = "/api/v1"
INSTALLED = (("ltx-2.3-distilled-22b", "int8"), ("wan-2.2-i2v-14b", "int8"), ("z-image-turbo", "int8"))
TIMEOUT_S = 60


@pytest.fixture
def worker(live_core: LiveCore, tmp_path) -> Iterator[tuple[threading.Event, threading.Thread]]:
    stop = threading.Event()
    loop = WorkerLoop(
        MockAdapter(models=MOCK_STAND_IN_MODELS, engine="wan2gp", step_seconds=0.01),
        WorkerClient(live_core.url, timeout=10),
        live_core.enrollment_token,
        stop_event=stop,
        lease_wait=1.0,
        poll_interval=0.02,
        event_interval=0.05,
        heartbeat_interval=1.0,
        work_dir=str(tmp_path),
    )
    thread = threading.Thread(target=loop.run, daemon=True, name="mock-worker")
    thread.start()
    deadline = time.monotonic() + TIMEOUT_S
    while not live_core.core._online_workers():
        assert thread.is_alive() and time.monotonic() < deadline, "the mock worker did not register"
        time.sleep(0.05)
    try:
        yield stop, thread
    finally:
        stop.set()
        thread.join(timeout=20)


def wait_for_end(live_core: LiveCore, job_ids: list[str]) -> list[Job]:
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        jobs = [Job.model_validate(live_core.http.get(f"{API}/jobs/{job_id}").json()) for job_id in job_ids]
        if all(job.state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED) for job in jobs):
            return jobs
        assert time.monotonic() < deadline, [job.state for job in jobs]
        time.sleep(0.05)


def report(live_core: LiveCore) -> CalibrationReport:
    return CalibrationReport.model_validate(live_core.http.get(f"{API}/calibration").json())


def start(live_core: LiveCore) -> CalibrationRun:
    response = live_core.http.post(f"{API}/calibration/runs")
    assert response.status_code == 202, response.text
    return CalibrationRun.model_validate(response.json())


def test_a_calibration_run_benchmarks_every_installed_quantization_with_the_mock_engine(live_core, worker):
    mark_installed(live_core.core, *INSTALLED)

    run = start(live_core)
    assert len(run.jobs) == 3 and run.skipped == []
    queued = {
        (job.route.model_id, job.route.quant): job
        for job in (Job.model_validate(live_core.http.get(f"{API}/jobs/{i}").json()) for i in run.jobs)
    }
    assert set(queued) == set(INSTALLED)
    assert all(job.kind == JobKind.BENCHMARK for job in queued.values())
    i2v = queued[("wan-2.2-i2v-14b", "int8")]
    assert len(i2v.request.inputs) == 1  # the start image
    image = live_core.http.get(f"{API}/assets/{i2v.request.inputs[0]}").json()
    assert image["media_type"] == "image/png" and image["provenance"]["job_id"] is None
    assert [len(job.request.inputs) for key, job in queued.items() if key != ("wan-2.2-i2v-14b", "int8")] == [0, 0]

    jobs = wait_for_end(live_core, run.jobs)
    assert [job.state for job in jobs] == [JobState.SUCCEEDED] * 3
    assert all(job.outputs == [] for job in jobs)
    first = report(live_core)
    assert first.running == []
    by_quant = {(row.model_id, row.quant): row for row in first.items}
    assert set(by_quant) == set(INSTALLED)
    assert {key: row.resolution for key, row in by_quant.items()} == {
        ("ltx-2.3-distilled-22b", "int8"): "1280x704",
        ("wan-2.2-i2v-14b", "int8"): "832x480",
        ("z-image-turbo", "int8"): "1024x1024",
    }
    assert all(row.host_id == "local" and row.engine == "wan2gp" and row.engine_version == "mock-1" for row in first.items)
    assets = live_core.http.get(f"{API}/assets").json()["items"]
    assert [asset["sha256"] for asset in assets] == i2v.request.inputs  # benchmarks create no assets

    second = start(live_core)
    wait_for_end(live_core, second.jobs)
    replaced = report(live_core)
    assert len(replaced.items) == 3
    before = {(row.model_id, row.quant): row.measured_at for row in first.items}
    assert all(row.measured_at > before[(row.model_id, row.quant)] for row in replaced.items)

    # Without a worker taking jobs, a third run waits in the queue; its cancelled jobs write nothing.
    stop, thread = worker
    stop.set()
    thread.join(timeout=20)
    assert not thread.is_alive(), "the mock worker did not stop"
    third = start(live_core)  # the stopped worker still counts as online for two minutes, like any worker
    assert report(live_core).running == third.jobs
    assert live_core.http.post(f"{API}/calibration/runs").status_code == 409  # one run at a time
    for job_id in third.jobs:
        cancelled = live_core.http.post(f"{API}/jobs/{job_id}/cancel")
        assert cancelled.status_code == 200 and cancelled.json()["state"] == "cancelled"
    after = report(live_core)
    assert after.running == []
    assert after.items == replaced.items
