"""One GPU holder per host (#170), on the Core without HTTP: release requests, hand-over, and the release timeout.

Two workers on the local host stand for two engine processes that share its GPU. `test_e2e_gpu_holder.py` runs the
hand-over with two worker loops and mock engines.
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
Q8 = {"engine_model": "test_image_q8", "quant": "Q8_0"}


def register(core, models) -> str:
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=list(models), health={"state": "ready"})
    return core.register_worker(registration, core.enrollment_token).worker_id


def submit(core, quant: str) -> str:
    request = JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse", "quant": quant})
    return core.submit_job(request, ClientKind.UI, None).id


def lease(core, worker_id):
    granted = asyncio.run(core.lease(worker_id, LeaseRequest(wait_seconds=0)))
    return granted.job if granted is not None else None


def complete(core, worker_id, job) -> None:
    sha256 = core.store_output(worker_id, job.job_id, "image.png", "image/png", stage(core, PNG)).sha256
    outputs = [{"sha256": sha256, "media_type": "image/png", "name": "image.png"}]
    core.complete_job(worker_id, job.job_id, JobCompletion(lease_id=job.lease_id, outputs=outputs))


def heartbeat(core, worker_id, loaded=None, state="ready"):
    return core.heartbeat(worker_id, Heartbeat(health={"state": state, "loaded_model": loaded}))


@pytest.fixture
def two_engines(core):
    """Two workers on the local host: `first` serves test-image bf16, `second` Q8_0. It ran a bf16 job and holds bf16."""
    mark_installed(core, ("test-image", "Q8_0"))
    first, second = register(core, ["test_image"]), register(core, ["test_image_q8"])
    submit(core, "bf16")
    complete(core, first, lease(core, first))
    heartbeat(core, first, BF16)
    return core, first, second


def test_the_second_engine_starts_only_after_the_first_confirmed_its_release(two_engines):
    core, first, second = two_engines
    waiting = submit(core, "Q8_0")
    assert lease(core, second) is None  # the first worker holds the GPU
    assert heartbeat(core, first, BF16).release  # so the core asks it to free it
    submit(core, "bf16")
    assert lease(core, first) is None  # asked to release, it cannot take the GPU back first
    assert lease(core, second) is None  # nothing confirmed yet
    assert not heartbeat(core, first, None).release  # the confirmation: it holds no model any more
    job = lease(core, second)
    assert job.job_id == waiting
    assert core._release_asked == {}
    assert lease(core, first) is None  # now the second worker runs a job: the first waits
    assert not heartbeat(core, second, Q8, state="busy").release  # and the core never asks a worker in a job


def test_a_holder_is_asked_only_once_its_job_ended(two_engines):
    core, first, second = two_engines
    submit(core, "bf16")
    running = lease(core, first)
    heartbeat(core, first, BF16, state="busy")
    submit(core, "Q8_0")
    assert lease(core, second) is None
    assert not heartbeat(core, first, BF16, state="busy").release
    complete(core, first, running)
    assert lease(core, second) is None  # the job ended, the model is still loaded: now it is asked
    assert heartbeat(core, first, BF16).release


def test_a_worker_with_nothing_to_run_asks_no_one(two_engines):
    core, first, second = two_engines
    assert lease(core, second) is None
    assert not heartbeat(core, first, BF16).release


def test_a_release_that_is_not_confirmed_in_time_fails_the_waiting_job_visibly(two_engines, clock):
    core, first, second = two_engines
    waiting = submit(core, "Q8_0")
    assert lease(core, second) is None
    clock.advance(GPU_RELEASE_TIMEOUT_S - 1)
    heartbeat(core, first, BF16)  # still holds it, and stays online
    heartbeat(core, second)
    assert lease(core, second) is None
    assert core.get_job(waiting).state == JobState.QUEUED
    clock.advance(1)
    heartbeat(core, first, BF16)
    heartbeat(core, second)
    assert lease(core, second) is None
    failed = core.get_job(waiting)
    assert (failed.state, failed.error.code, failed.error.retryable) == (JobState.FAILED, GPU_RELEASE_TIMEOUT, False)
    assert "did not free the GPU within 120 s" in failed.error.message
    # The next job asks again, with a new timeout.
    submit(core, "Q8_0")
    assert lease(core, second) is None
    assert heartbeat(core, first, BF16).release


def test_a_waiting_worker_that_went_away_frees_the_holder(two_engines, clock):
    core, first, second = two_engines
    submit(core, "Q8_0")
    assert lease(core, second) is None
    assert heartbeat(core, first, BF16).release
    clock.advance(WORKER_STALE_SECONDS + 1)  # the second worker is no longer seen
    heartbeat(core, first, BF16)
    own = submit(core, "bf16")
    assert lease(core, first).job_id == own


def test_a_retired_worker_holds_no_gpu(two_engines):
    core, first, second = two_engines
    waiting = submit(core, "Q8_0")
    core._retired.add(first)  # a restart ends its process, which frees the memory
    assert lease(core, second).job_id == waiting


def test_with_one_worker_per_host_nothing_changes(core):
    worker = register(core, ["test_image"])
    heartbeat(core, worker, BF16)
    job_id = submit(core, "bf16")
    assert lease(core, worker).job_id == job_id
