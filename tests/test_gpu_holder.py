"""One GPU holder per host (#170), on the Core without HTTP: release requests, hand-over, and the release timeout.

The local host runs a Wan2GP worker and a worker of a second engine, `vlm`, as the vision-language model of #16 will.
The registry binds models to `wan2gp` only, so the tests let the `vlm` worker serve test-image Q8_0 jobs (`Scheduler.serves`).
`test_e2e_gpu_holder.py` runs a hand-over with two worker loops and mock engines.
"""

from __future__ import annotations

import asyncio

import pytest
from conftest import PNG, mark_installed, stage

from cinewright.api.schemas import (
    ClientKind,
    Heartbeat,
    JobCompletion,
    JobRequest,
    JobState,
    LeaseRequest,
    WorkerRegistration,
)
from cinewright.core.core import GPU_RELEASE_TIMEOUT, GPU_RELEASE_TIMEOUT_S, WORKER_STALE_SECONDS

BF16 = {"engine_model": "test_image", "quant": "bf16"}
VLM_MODEL = {"engine_model": "vlm-small", "quant": "int4"}


def register(core, engine: str = "wan2gp", models=("test_image", "test_image_q8")) -> str:
    registration = WorkerRegistration(host_id="local", engine=engine, models=list(models), health={"state": "ready"})
    return core.register_worker(registration, core.enrollment_token).worker_id


def submit(core, quant: str, priority: str = "interactive") -> str:
    request = JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse", "quant": quant, "priority": priority})
    return core.submit_job(request, ClientKind.UI, None).id


def lease(core, worker_id, **fields):
    granted = asyncio.run(core.lease(worker_id, LeaseRequest(wait_seconds=0, **fields)))
    return granted.job if granted is not None else None


def complete(core, worker_id, job) -> None:
    sha256 = core.store_output(worker_id, job.job_id, "image.png", "image/png", stage(core, PNG)).sha256
    outputs = [{"sha256": sha256, "media_type": "image/png", "name": "image.png"}]
    core.complete_job(worker_id, job.job_id, JobCompletion(lease_id=job.lease_id, outputs=outputs))


def heartbeat(core, worker_id, loaded=None, state="ready"):
    return core.heartbeat(worker_id, Heartbeat(health={"state": state, "loaded_model": loaded}))


@pytest.fixture
def engines(core, monkeypatch):
    """A Wan2GP worker that just ran a bf16 job (no heartbeat since), and a `vlm` worker that serves Q8_0 jobs."""
    mark_installed(core, ("test-image", "Q8_0"))
    serves = core.scheduler.serves
    monkeypatch.setattr(
        core.scheduler, "serves", lambda worker, route: (route.quant == "Q8_0") if worker.engine == "vlm" else serves(worker, route)
    )
    wan, vlm = register(core), register(core, "vlm", ())
    submit(core, "bf16")
    complete(core, wan, lease(core, wan))
    return core, wan, vlm


def test_the_second_engine_starts_only_after_the_first_confirmed_its_release(engines):
    core, wan, vlm = engines
    waiting = submit(core, "Q8_0")
    # The short job ended before any heartbeat reported its model: Wan2GP holds the GPU from its lease on.
    assert lease(core, vlm) is None
    assert heartbeat(core, wan, BF16).release  # so the core asks it to free it
    submit(core, "bf16")
    assert lease(core, wan) is None  # asked to release, it cannot take the GPU back first
    assert lease(core, vlm) is None  # nothing confirmed yet
    assert not heartbeat(core, wan, None).release  # the confirmation: it holds no model any more
    job = lease(core, vlm)
    assert job.job_id == waiting
    assert core._release_asked == {}
    assert lease(core, wan) is None  # now the vlm worker runs a job: Wan2GP waits
    assert not heartbeat(core, vlm, VLM_MODEL, state="busy").release  # and the core never asks a worker in a job


def test_a_lease_request_that_reports_no_model_confirms_too(engines):
    core, wan, vlm = engines
    waiting = submit(core, "Q8_0")
    assert lease(core, vlm) is None
    assert lease(core, wan, loaded_model=None) is None  # still asked, but the report clears its hold
    assert lease(core, vlm).job_id == waiting


def test_a_holder_is_asked_only_once_its_job_ended(engines):
    core, wan, vlm = engines
    submit(core, "bf16")
    running = lease(core, wan)
    submit(core, "Q8_0")
    assert lease(core, vlm) is None
    assert not heartbeat(core, wan, BF16, state="busy").release
    complete(core, wan, running)
    assert lease(core, vlm) is None  # the job ended, the model is still loaded: now it is asked
    assert heartbeat(core, wan, BF16).release


def test_a_worker_with_nothing_to_run_asks_no_one(engines):
    core, wan, vlm = engines
    assert lease(core, vlm) is None
    assert not heartbeat(core, wan, BF16).release


def test_a_holder_with_an_interactive_job_is_not_asked_to_make_way_for_a_batch_job(engines):
    core, wan, vlm = engines
    batch = submit(core, "Q8_0", priority="batch")
    own = submit(core, "bf16")  # interactive, for Wan2GP
    # Wan2GP serves Q8_0 too; the vlm worker's next candidate is the batch job, and Wan2GP's own is interactive.
    assert lease(core, vlm) is None
    assert not heartbeat(core, wan, BF16).release
    assert lease(core, wan).job_id == own
    assert core.get_job(batch).state == JobState.QUEUED


def test_a_release_that_is_not_confirmed_in_time_fails_the_waiting_job_visibly(engines, clock):
    core, wan, vlm = engines
    waiting = submit(core, "Q8_0")
    assert lease(core, vlm) is None
    clock.advance(GPU_RELEASE_TIMEOUT_S - 1)
    heartbeat(core, wan, BF16)  # still holds it, and stays online
    heartbeat(core, vlm)
    assert lease(core, vlm) is None
    assert core.get_job(waiting).state == JobState.QUEUED
    clock.advance(1)
    heartbeat(core, wan, BF16)
    heartbeat(core, vlm)
    assert lease(core, vlm) is None
    failed = core.get_job(waiting)
    assert (failed.state, failed.error.code, failed.error.retryable) == (JobState.FAILED, GPU_RELEASE_TIMEOUT, False)
    assert "did not free the GPU within 120 s" in failed.error.message
    # The next job asks again, with a new timeout.
    submit(core, "Q8_0")
    assert lease(core, vlm) is None
    assert heartbeat(core, wan, BF16).release


def test_a_waiting_worker_that_went_away_frees_the_holder(engines, clock):
    core, wan, vlm = engines
    waiting = submit(core, "Q8_0")
    assert lease(core, vlm) is None
    assert heartbeat(core, wan, BF16).release
    clock.advance(WORKER_STALE_SECONDS + 1)  # the vlm worker is no longer seen
    heartbeat(core, wan, BF16)
    assert lease(core, wan).job_id == waiting  # Wan2GP serves Q8_0 too and takes the job itself


def test_a_retired_worker_holds_no_gpu(engines):
    core, wan, vlm = engines
    waiting = submit(core, "Q8_0")
    core._retired.add(wan)  # a restart ends its process, which frees the memory
    assert lease(core, vlm).job_id == waiting


def test_a_restarted_worker_is_not_blocked_by_the_last_report_of_its_predecessor(core):
    crashed = register(core)
    heartbeat(core, crashed, BF16)  # its last report before it crashed
    replacement = register(core)  # the same engine registers again
    job_id = submit(core, "bf16")
    assert lease(core, replacement).job_id == job_id


def test_with_one_worker_per_host_nothing_changes(core):
    worker = register(core)
    heartbeat(core, worker, BF16)
    job_id = submit(core, "bf16")
    assert lease(core, worker).job_id == job_id


def test_a_worker_asked_to_release_for_a_batch_job_may_still_run_its_own_interactive_job(engines):
    core, wan, vlm = engines
    batch = submit(core, "Q8_0", priority="batch")
    assert lease(core, vlm) is None
    assert heartbeat(core, wan, BF16).release  # asked for the batch job
    own = submit(core, "bf16")  # then an interactive job arrives for Wan2GP
    assert lease(core, wan).job_id == own
    assert core._release_asked == {}
    assert core.get_job(batch).state == JobState.QUEUED
