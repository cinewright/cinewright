"""Preemption and bundling end to end over real HTTP with the mock engine (#6), including the issue's two CI checks.

The real app runs on uvicorn with the real registry (`live_core` of `test_e2e_mock`), and an in-process worker loop
drives the mock adapter as a stand-in for Wan2GP, with steps slow enough that a job runs for a few seconds. Like
Wan2GP, the adapter stops a cancelled job only once the step that runs ends, and the worker runs with the production
heartbeat interval, so a preemption has to reach it during that step. A batch job runs; an interactive job arrives;
the batch job stops at the end of the step that ran then, goes back to the queue, runs again from its first step
after the interactive job and succeeds, also after being interrupted `MAX_ATTEMPTS` times. Batch jobs of the
quantization the worker runs go before an older batch job of another one.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator

import pytest
from conftest import mark_installed
from test_e2e_mock import LiveCore
from test_e2e_mock import live_core as live_core  # noqa: PLC0414 - the fixture, used by name

from cinewright.api.schemas import Job, JobState
from cinewright.core.scheduler import MAX_ATTEMPTS
from cinewright_worker.__main__ import MOCK_STAND_IN_MODELS
from cinewright_worker.client import WorkerClient
from cinewright_worker.engines.mock import MockAdapter
from cinewright_worker.loop import WorkerLoop

API = "/api/v1"
MODEL, QUANT = "z-image-turbo", "int8"
TIMEOUT_S = 60
STEP_SECONDS = 0.5
BATCH_STEPS = 8  # about 4 s per run of the batch job
INTERACTIVE_STEPS = 2


class StepBoundaryMockAdapter(MockAdapter):
    """Stops a cancelled job only when the step that runs has ended, as Wan2GP does; the plain mock stops at once."""

    def cancel(self, engine_job_id: str) -> None:
        record = self._record(engine_job_id)
        step = record.status.step

        def at_step_end() -> None:
            while record.status.step == step and record.status.state in ("queued", "running"):
                time.sleep(0.005)
            record.cancel.set()

        threading.Thread(target=at_step_end, daemon=True).start()


@pytest.fixture
def worker(live_core: LiveCore, tmp_path) -> Iterator[None]:
    mark_installed(live_core.core, (MODEL, QUANT))
    stop = threading.Event()
    loop = WorkerLoop(
        StepBoundaryMockAdapter(models=MOCK_STAND_IN_MODELS, engine="wan2gp", step_seconds=STEP_SECONDS),
        WorkerClient(live_core.url, timeout=10),
        live_core.enrollment_token,
        stop_event=stop,
        lease_wait=1.0,
        poll_interval=0.02,
        event_interval=0.05,
        heartbeat_interval=10.0,  # the production default: the heartbeat thread cannot carry the preemption in time
        work_dir=str(tmp_path),
    )
    thread = threading.Thread(target=loop.run, daemon=True, name="mock-worker")
    thread.start()
    deadline = time.monotonic() + TIMEOUT_S
    while not live_core.core._online_workers():
        assert thread.is_alive() and time.monotonic() < deadline, "the mock worker did not register"
        time.sleep(0.05)
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=20)


def submit(live_core: LiveCore, priority: str, steps: int, quant: str = QUANT) -> str:
    body = {
        "capability": "t2i",
        "prompt": f"a {priority} lighthouse",
        "model": MODEL,
        "quant": quant,
        "priority": priority,
        "params": {"steps": steps},
    }
    response = live_core.http.post(f"{API}/jobs", json=body)
    assert response.status_code == 202, response.text
    return response.json()["id"]


def get(live_core: LiveCore, job_id: str) -> Job:
    return Job.model_validate(live_core.http.get(f"{API}/jobs/{job_id}").json())


def wait_until_running_at_step(live_core: LiveCore, job_id: str, step: int) -> Job:
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        job = get(live_core, job_id)
        if job.state == JobState.RUNNING and job.progress is not None and (job.progress.step or 0) >= step:
            return job
        assert job.state in (JobState.QUEUED, JobState.LEASED, JobState.RUNNING) and time.monotonic() < deadline, job.state
        time.sleep(0.02)


def wait_for_end(live_core: LiveCore, *job_ids: str) -> list[Job]:
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        jobs = [get(live_core, job_id) for job_id in job_ids]
        if all(job.state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED) for job in jobs):
            return jobs
        assert time.monotonic() < deadline, [job.state for job in jobs]
        time.sleep(0.05)


def stored_events(live_core: LiveCore, job_id: str) -> list[tuple[str, dict]]:
    rows = live_core.core.db.query("SELECT kind, data FROM job_events WHERE job_id = ? ORDER BY seq", (job_id,))
    return [(row["kind"], json.loads(row["data"])) for row in rows]


def runs(events: list[tuple[str, dict]]) -> list[list[int]]:
    """The progress steps of each lease of a job, split at its `leased` state events."""
    result: list[list[int]] = []
    for kind, data in events:
        if kind == "state" and data["state"] == "leased":
            result.append([])
        elif kind == "progress" and data.get("step") and result:
            result[-1].append(data["step"])
    return result


def test_an_interactive_job_preempts_a_running_batch_job_which_then_runs_again_and_succeeds(live_core, worker):
    batch_id = submit(live_core, "batch", BATCH_STEPS)
    at_submit = wait_until_running_at_step(live_core, batch_id, 2).progress.step
    interactive_id = submit(live_core, "interactive", INTERACTIVE_STEPS)

    batch, interactive = wait_for_end(live_core, batch_id, interactive_id)
    assert (batch.state, interactive.state) == (JobState.SUCCEEDED, JobState.SUCCEEDED)
    assert batch.outputs and interactive.outputs
    assert interactive.finished_at < batch.finished_at  # the interactive job ran while the batch job waited

    events = stored_events(live_core, batch_id)
    states = [data["state"] for kind, data in events if kind == "state"]
    assert states == ["queued", "leased", "running", "queued", "leased", "running", "succeeded"]
    assert [data.get("reason") for kind, data in events if kind == "state" and data["state"] == "queued"] == [None, "preempted"]
    first, second = runs(events)
    # The interactive job arrived during step at_submit + 1; the batch job stopped when that step ended.
    assert first[-1] <= at_submit + 1 < BATCH_STEPS
    assert second[0] == 1 and second[-1] == BATCH_STEPS  # from its first step again, to its last
    assert batch.error is None


def test_a_batch_job_interrupted_max_attempts_times_still_runs_again_and_succeeds(live_core, worker):
    batch_id = submit(live_core, "batch", BATCH_STEPS)
    interactive_ids = []
    for _ in range(MAX_ATTEMPTS):
        wait_until_running_at_step(live_core, batch_id, 1)
        interactive_ids.append(submit(live_core, "interactive", 1))
        [interactive] = wait_for_end(live_core, interactive_ids[-1])
        assert interactive.state == JobState.SUCCEEDED

    [batch] = wait_for_end(live_core, batch_id)
    assert batch.state == JobState.SUCCEEDED and batch.outputs
    events = stored_events(live_core, batch_id)
    reasons = [data.get("reason") for kind, data in events if kind == "state" and data["state"] == "queued"]
    assert reasons == [None, *["preempted"] * MAX_ATTEMPTS]
    assert runs(events)[-1][0] == 1 and runs(events)[-1][-1] == BATCH_STEPS
    attempts = live_core.core.db.query_one("SELECT attempts FROM jobs WHERE id = ?", (batch_id,))["attempts"]
    assert attempts == 1  # the interruptions did not count


def test_batch_jobs_of_the_model_the_worker_runs_go_before_older_batch_jobs_of_another_model(live_core, worker):
    # Two quantizations of Z-Image Turbo, which the mock engine serves alike: two models for the engine to switch between.
    mark_installed(live_core.core, (MODEL, "bf16"))
    first_int8 = submit(live_core, "batch", 4)
    wait_until_running_at_step(live_core, first_int8, 1)
    bf16 = submit(live_core, "batch", 2, quant="bf16")
    second_int8 = submit(live_core, "batch", 2)
    jobs = wait_for_end(live_core, first_int8, bf16, second_int8)
    assert all(job.state == JobState.SUCCEEDED for job in jobs)
    order = [job.id for job in sorted(jobs, key=lambda job: job.started_at)]
    assert order == [first_int8, second_int8, bf16]  # int8 stays loaded; the older bf16 job comes after


def test_a_queue_for_models_a_b_a_runs_as_a_a_b_and_the_engine_loads_each_model_once(live_core, tmp_path):
    """#170: bundling follows the model the engine holds, and the load times it reports reach estimates."""
    core = live_core.core
    mark_installed(core, (MODEL, QUANT))
    mark_installed(core, (MODEL, "bf16"))
    adapter = MockAdapter(models=MOCK_STAND_IN_MODELS, engine="wan2gp", step_seconds=0.05, load_seconds=0.3)
    stop = threading.Event()
    loop = WorkerLoop(
        adapter,
        WorkerClient(live_core.url, timeout=10),
        live_core.enrollment_token,
        stop_event=stop,
        lease_wait=1.0,
        poll_interval=0.02,
        event_interval=0.05,
        heartbeat_interval=0.1,
        work_dir=str(tmp_path),
    )
    core._leasing = False  # the worker registers, so jobs can be routed, but leases nothing until all three are queued
    thread = threading.Thread(target=loop.run, daemon=True, name="mock-worker")
    thread.start()
    try:
        deadline = time.monotonic() + TIMEOUT_S
        while not core._online_workers():
            assert thread.is_alive() and time.monotonic() < deadline, "the mock worker did not register"
            time.sleep(0.05)
        a1 = submit(live_core, "batch", 2)
        b = submit(live_core, "batch", 2, quant="bf16")
        a2 = submit(live_core, "batch", 2)
        core._leasing = True
        jobs = wait_for_end(live_core, a1, b, a2)
        assert all(job.state == JobState.SUCCEEDED for job in jobs)
        assert [job.id for job in sorted(jobs, key=lambda job: job.started_at)] == [a1, a2, b]
        engine_model = {quant: core.registry.binding(MODEL, quant, "wan2gp").model_type for quant in (QUANT, "bf16")}
        assert adapter.loads == [(engine_model[QUANT], QUANT), (engine_model["bf16"], "bf16")]
        loads = core.db.query("SELECT quant, load_seconds FROM model_loads WHERE host_id = 'local' AND model_id = ?", (MODEL,))
        assert {row["quant"]: row["load_seconds"] for row in loads} == {QUANT: 0.3, "bf16": 0.3}

        deadline = time.monotonic() + TIMEOUT_S  # the heartbeat reports the model the engine holds: bf16
        while not any(worker.loaded == (engine_model["bf16"], "bf16") for worker in core._online_workers()):
            assert time.monotonic() < deadline, "the heartbeat did not report the loaded model"
            time.sleep(0.05)
        body = {"capability": "t2i", "prompt": "a lighthouse", "model": MODEL, "quant": QUANT}
        estimate = live_core.http.post(f"{API}/estimate", json=body).json()
        assert estimate["reasons"][-1] == (
            f"runtime: the worker on local holds {engine_model['bf16']} bf16, so it loads {MODEL} {QUANT} first (about 0 s more)"
        )
    finally:
        stop.set()
        thread.join(timeout=20)
