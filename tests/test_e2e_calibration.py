"""Calibration end to end over real HTTP with the mock engine (#4).

The real app runs on uvicorn with the real registry (`live_core` of `test_e2e_mock`), and an in-process worker loop
drives the mock adapter as a stand-in for Wan2GP, with steps slow enough to time and a fake `torch` for the peak VRAM
(as in `test_worker_peak_vram`). The hardware profile is the conftest's fake RTX 5080 with 16 GB. Three quantizations
are installed; a run benchmarks each through the scheduler and worker protocol and writes their `calibration_results`
rows with the worker's measurements, a second run replaces them, a benchmark cancelled while it runs keeps the earlier
row, and benchmark jobs cancelled before they ran write none.
"""

from __future__ import annotations

import sys
import threading
import time
import types
from collections.abc import Iterator

import pytest
from conftest import fake_detect, mark_installed
from test_e2e_mock import LiveCore
from test_e2e_mock import live_core as live_core  # noqa: PLC0414 - the fixture, used by name
from test_worker_peak_vram import MIB, FakeCuda

from cinewright.api.schemas import CalibrationReport, CalibrationRun, CalibrationStatus, Job, JobKind, JobState, QualityTier
from cinewright_worker.__main__ import MOCK_STAND_IN_MODELS
from cinewright_worker.client import WorkerClient
from cinewright_worker.engines.mock import MockAdapter
from cinewright_worker.loop import WorkerLoop

API = "/api/v1"
INSTALLED = (("ltx-2.3-distilled-22b", "int8"), ("wan-2.2-i2v-14b", "int8"), ("z-image-turbo", "int8"))
TIMEOUT_S = 60
# Slow enough that even a 4-step benchmark is timed: 0.75 s between the first and the last step, 3x MIN_TIMED_SPAN_S.
STEP_SECONDS = 0.25
PEAK_VRAM_MB = 1500


@pytest.fixture
def worker(live_core: LiveCore, tmp_path, monkeypatch) -> Iterator[tuple[threading.Event, threading.Thread]]:
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=FakeCuda(peak_bytes=PEAK_VRAM_MB * MIB)))
    live_core.core._detect = fake_detect  # the fake RTX 5080 with 16 GB, not this machine's GPU
    live_core.core.detect_hardware()
    stop = threading.Event()
    loop = WorkerLoop(
        MockAdapter(models=MOCK_STAND_IN_MODELS, engine="wan2gp", step_seconds=STEP_SECONDS),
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
    # One benchmark per quality tier resolution of each installed quantization (#136): 3 x 3.
    assert len(run.jobs) == 9 and run.skipped == []
    queued = [Job.model_validate(live_core.http.get(f"{API}/jobs/{i}").json()) for i in run.jobs]
    assert {(job.route.model_id, job.route.quant) for job in queued} == set(INSTALLED)
    assert all(job.kind == JobKind.BENCHMARK for job in queued)
    i2v_jobs = [job for job in queued if job.route.model_id == "wan-2.2-i2v-14b"]
    assert [job.request.params.resolution for job in i2v_jobs] == ["832x480", "672x384", "1280x720"]
    assert all(len(job.request.inputs) == 1 for job in i2v_jobs)  # the start image, at each benchmark's resolution
    i2v = i2v_jobs[0]
    image = live_core.http.get(f"{API}/assets/{i2v.request.inputs[0].sha256}").json()
    assert image["media_type"] == "image/png" and image["provenance"]["job_id"] is None
    assert all(len(job.request.inputs) == 0 for job in queued if job.route.model_id != "wan-2.2-i2v-14b")

    jobs = wait_for_end(live_core, run.jobs)
    assert [job.state for job in jobs] == [JobState.SUCCEEDED] * 9
    assert all(job.outputs == [] for job in jobs)
    first = report(live_core)
    assert first.running == []
    assert len(first.items) == 9 and all(row.tiers for row in first.items)
    by_quant = {(row.model_id, row.quant): row for row in first.items if QualityTier.BALANCED in row.tiers}
    assert set(by_quant) == set(INSTALLED)
    assert {key: row.resolution for key, row in by_quant.items()} == {
        ("ltx-2.3-distilled-22b", "int8"): "1280x704",
        ("wan-2.2-i2v-14b", "int8"): "832x480",
        ("z-image-turbo", "int8"): "1024x1024",
    }
    assert all(row.host_id == "local" and row.engine == "wan2gp" and row.engine_version == "mock-1" for row in first.items)
    # The worker's measurements reached the rows: seconds per step, peak VRAM and resident memory.
    for row in first.items:
        assert row.seconds_per_step is not None and 0.2 <= row.seconds_per_step < 0.6, row  # a slow machine only adds time
        assert row.peak_vram_mb == PEAK_VRAM_MB
        if sys.platform in ("win32", "linux"):
            assert row.ram_offload_mb is not None and row.ram_offload_mb > 0
    # 18.1 GB of LTX int8 weights exceed the 15.9 GB GPU; Wan 13.9 GB and Z-Image 6.4 GB fit with 1.5 GB working memory.
    assert {key: row.status for key, row in by_quant.items()} == {
        ("ltx-2.3-distilled-22b", "int8"): CalibrationStatus.SLOW,
        ("wan-2.2-i2v-14b", "int8"): CalibrationStatus.RUNS,
        ("z-image-turbo", "int8"): CalibrationStatus.RUNS,
    }
    # Every capability light of an installed quantization shows its balanced tier's measurement.
    lights = live_core.http.get(f"{API}/capabilities").json()["items"]
    for entry in (e for e in lights if (e["model_id"], e["quant"]) in by_quant):
        assert entry["status"] == by_quant[(entry["model_id"], entry["quant"])].status, entry
    # Estimates on LTX at its default resolution get an ETA from the measurement (the locked 8 steps), whatever the
    # capability; a shorter clip is scaled by its frames against the benchmark's 241.
    ltx = by_quant[("ltx-2.3-distilled-22b", "int8")]
    for body, scale in (
        ({"capability": "t2v"}, 1),
        ({"capability": "t2v", "params": {"frames": 121}}, 121 / 241),
        ({"capability": "t2i"}, 1),
    ):
        estimate = live_core.http.post(f"{API}/estimate", json={**body, "prompt": "a bay", "model": ltx.model_id}).json()
        assert estimate["feasible"] and estimate["eta_seconds"] == pytest.approx(ltx.seconds_per_step * 8 * scale), (body, estimate)
    assets = live_core.http.get(f"{API}/assets").json()["items"]
    starts = {job.request.inputs[0].sha256 for job in i2v_jobs}
    assert {asset["sha256"] for asset in assets} == starts and len(assets) == 3  # benchmarks create no assets

    second = start(live_core)
    wait_for_end(live_core, second.jobs)
    replaced = report(live_core)
    assert len(replaced.items) == 9
    before = {(row.model_id, row.quant, row.resolution): row.measured_at for row in first.items}
    assert all(row.measured_at > before[(row.model_id, row.quant, row.resolution)] for row in replaced.items)

    # A benchmark cancelled while the worker runs it: the worker stops the engine and reports `cancelled`, and the core
    # keeps the earlier row of that quantization; the other benchmarks of the run replace theirs.
    cancelled_run = start(live_core)
    # The balanced LTX benchmark, whose 8 locked steps (about 2 s) leave the most time for the cancel to arrive.
    [target_id] = [
        job.id
        for job in (Job.model_validate(live_core.http.get(f"{API}/jobs/{job_id}").json()) for job_id in cancelled_run.jobs)
        if job.route.model_id == "ltx-2.3-distilled-22b" and job.request.params.resolution == "1280x704"
    ]
    deadline = time.monotonic() + TIMEOUT_S
    while (target := Job.model_validate(live_core.http.get(f"{API}/jobs/{target_id}").json())).state != JobState.RUNNING:
        assert target.state in (JobState.QUEUED, JobState.LEASED) and time.monotonic() < deadline, target.state
        time.sleep(0.02)
    assert live_core.http.post(f"{API}/jobs/{target.id}/cancel").status_code == 200
    ended = {job.id: job for job in wait_for_end(live_core, cancelled_run.jobs)}
    assert ended[target.id].state == JobState.CANCELLED
    assert all(job.state == JobState.SUCCEEDED for job_id, job in ended.items() if job_id != target.id)
    latest = report(live_core)
    replaced_by_key = {(row.model_id, row.quant, row.resolution): row for row in replaced.items}
    kept = (target.route.model_id, target.route.quant, target.request.params.resolution)
    for row in latest.items:
        if (row.model_id, row.quant, row.resolution) == kept:
            assert row == replaced_by_key[kept]  # unchanged, measured_at included
        else:
            assert row.measured_at > replaced_by_key[(row.model_id, row.quant, row.resolution)].measured_at
    replaced = latest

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
