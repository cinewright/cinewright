"""Preemption, requeue, bundling by model and retry backoff in the scheduler (#6), on the Core without HTTP.

The tests act as the worker: they lease jobs, read the heartbeat and events acknowledgements, and report a preempted
job as the worker loop does (code `preempted`, retryable). `test_e2e_preemption.py` runs preemption and bundling end to
end with the worker loop and the mock engine.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest
from conftest import finish_job, mark_installed

from cinewright.api.schemas import (
    ClientKind,
    Heartbeat,
    JobFailure,
    JobRequest,
    JobState,
    LeaseRequest,
    WorkerEvents,
    WorkerRegistration,
)
from cinewright.core.core import WORKER_STALE_SECONDS
from cinewright.core.scheduler import LEASE_SECONDS, MAX_ATTEMPTS, retry_backoff

BOTH_QUANTS = ["test_image", "test_image_q8"]


def register(core, models=("test_image",)) -> str:
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=list(models), health={"state": "ready"})
    return core.register_worker(registration, core.enrollment_token).worker_id


def submit(core, priority: str = "interactive", quant: str | None = None) -> str:
    body = {"capability": "t2i", "prompt": f"a {priority} lighthouse", "priority": priority}
    if quant is not None:
        body["quant"] = quant
    return core.submit_job(JobRequest.model_validate(body), ClientKind.UI, None).id


def lease(core, worker_id, wait: float = 0.0):
    granted = asyncio.run(core.lease(worker_id, LeaseRequest(wait_seconds=wait)))
    return granted.job if granted is not None else None


def events_ack(core, worker_id, job):
    return core.worker_events(worker_id, job.job_id, WorkerEvents(lease_id=job.lease_id, events=[{"kind": "log", "data": {}}]))


def heartbeat(core, worker_id):
    return core.heartbeat(worker_id, Heartbeat(health={"state": "busy"}))


def fail(core, worker_id, job, code: str, *, retryable: bool) -> None:
    error = {"code": code, "message": f"Stopped ({code}).", "retryable": retryable}
    core.fail_job(worker_id, job.job_id, JobFailure(lease_id=job.lease_id, error=error))


def preempt(core, worker_id, job) -> None:
    """Report `job` as preempted as the worker loop does: after reading an acknowledgement (here the heartbeat)."""
    heartbeat(core, worker_id)
    fail(core, worker_id, job, "preempted", retryable=True)


def attempts(core, job_id) -> int:
    return core.db.query_one("SELECT attempts FROM jobs WHERE id = ?", (job_id,))["attempts"]


def state_events(core, job_id) -> list[dict]:
    rows = core.db.query("SELECT data FROM job_events WHERE job_id = ? AND kind = 'state' ORDER BY seq", (job_id,))
    return [json.loads(row["data"]) for row in rows]


# ---------------------------------------------------------------------- preemption


def test_an_interactive_job_asks_the_worker_running_a_batch_job_to_preempt(core):
    worker = register(core)
    batch_id = submit(core, "batch")
    batch = lease(core, worker)
    assert batch.job_id == batch_id
    assert not events_ack(core, worker, batch).preempt_requested
    assert heartbeat(core, worker).preempt == []

    submit(core, "interactive")
    assert events_ack(core, worker, batch).preempt_requested
    ack = heartbeat(core, worker)
    assert (ack.preempt, ack.cancel) == ([batch_id], [])


def test_a_preempted_batch_job_is_queued_again_without_using_an_attempt_and_the_interactive_job_runs(core):
    worker = register(core)
    batch_id = submit(core, "batch")
    batch = lease(core, worker)
    interactive_id = submit(core, "interactive")
    preempt(core, worker, batch)

    job = core.get_job(batch_id)
    assert (job.state, job.error, job.progress) == (JobState.QUEUED, None, None)
    assert attempts(core, batch_id) == 0
    assert state_events(core, batch_id)[-1] == {"state": "queued", "reason": "preempted"}  # no retry_at: at once
    interactive = lease(core, worker)
    assert interactive.job_id == interactive_id
    assert heartbeat(core, worker).preempt == []  # an interactive job is never preempted
    assert not events_ack(core, worker, interactive).preempt_requested
    finish_job(core, worker, interactive.job_id, interactive.lease_id)
    again = lease(core, worker)
    assert again.job_id == batch_id and again.lease_id != batch.lease_id
    assert attempts(core, batch_id) == 1


def test_a_batch_job_preempted_max_attempts_times_still_runs_and_succeeds(core):
    worker = register(core)
    batch_id = submit(core, "batch")
    for _ in range(MAX_ATTEMPTS):
        batch = lease(core, worker)
        assert batch.job_id == batch_id
        submit(core, "interactive")
        assert events_ack(core, worker, batch).preempt_requested
        preempt(core, worker, batch)
        interactive = lease(core, worker)
        finish_job(core, worker, interactive.job_id, interactive.lease_id)
    batch = lease(core, worker)
    assert batch.job_id == batch_id
    finish_job(core, worker, batch.job_id, batch.lease_id)
    job = core.get_job(batch_id)
    assert job.state == JobState.SUCCEEDED and job.outputs
    assert [e.get("reason") for e in state_events(core, batch_id) if e["state"] == "queued"] == [None, *["preempted"] * MAX_ATTEMPTS]


def test_a_cancel_wins_over_a_preemption(core):
    worker = register(core)
    batch_id = submit(core, "batch")
    batch = lease(core, worker)
    submit(core, "interactive")
    core.cancel_job(batch_id)
    ack = heartbeat(core, worker)
    assert (ack.cancel, ack.preempt) == ([batch_id], [])
    assert not events_ack(core, worker, batch).preempt_requested
    preempt(core, worker, batch)  # a worker that had already stopped it for the preemption
    assert core.get_job(batch_id).state == JobState.CANCELLED


def test_no_preemption_for_an_interactive_job_this_worker_does_not_serve(core):
    mark_installed(core, ("test-image", "Q8_0"))
    worker = register(core, models=("test_image",))
    register(core, models=("test_image_q8",))  # serves the interactive job; busy or not, it is another worker's job
    submit(core, "batch", quant="bf16")
    batch = lease(core, worker)
    submit(core, "interactive", quant="Q8_0")
    assert not events_ack(core, worker, batch).preempt_requested
    assert heartbeat(core, worker).preempt == []


def test_no_preemption_while_the_interactive_job_waits_for_its_retry_backoff(core, clock):
    worker, other = register(core), register(core)
    interactive_id = submit(core, "interactive")
    failed = lease(core, other)
    fail(core, other, failed, "engine_busy", retryable=True)  # queued again, with a backoff
    submit(core, "batch")
    batch = lease(core, worker)
    assert core.get_job(interactive_id).state == JobState.QUEUED
    assert not events_ack(core, worker, batch).preempt_requested
    clock.advance(core.scheduler.retry_backoff_s)
    assert events_ack(core, worker, batch).preempt_requested


def test_preempted_reported_for_an_interactive_job_is_an_ordinary_retryable_failure(core):
    worker = register(core)
    job_id = submit(core, "interactive")
    job = lease(core, worker)
    preempt(core, worker, job)
    assert attempts(core, job_id) == 1  # the attempt counts
    assert "retry_at" in state_events(core, job_id)[-1]


def test_a_preempted_failure_the_core_did_not_ask_for_uses_up_attempts_and_ends_failed(core, clock):
    # A worker or adapter that keeps reporting `preempted` (a bug, or an engine error code that happens to collide) must
    # not keep a batch job in the queue for ever: without a preemption request for that lease it is an ordinary retry.
    worker = register(core)
    batch_id = submit(core, "batch")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        job = lease(core, worker)
        assert job is not None and job.job_id == batch_id
        assert heartbeat(core, worker).preempt == []  # no interactive job waits: the core asks for nothing
        fail(core, worker, job, "preempted", retryable=True)
        assert attempts(core, batch_id) == attempt
        clock.advance(retry_backoff(attempt, core.scheduler.retry_backoff_s))
    job = core.get_job(batch_id)
    assert job.state == JobState.FAILED and job.error.code == "preempted"
    assert [("retry_at" in e) for e in state_events(core, batch_id) if e["state"] == "queued"] == [False, True, True]


def test_a_preemption_asked_for_an_earlier_lease_does_not_spare_the_next_lease_its_attempt(core, clock):
    worker = register(core)
    batch_id = submit(core, "batch")
    first = lease(core, worker)
    interactive_id = submit(core, "interactive")
    assert events_ack(core, worker, first).preempt_requested
    core.cancel_job(interactive_id)  # the interactive job went away before the worker stopped the batch job
    fail(core, worker, first, "engine_busy", retryable=True)  # and the batch job ended for another reason
    assert attempts(core, batch_id) == 1
    clock.advance(retry_backoff(1, core.scheduler.retry_backoff_s))
    second = lease(core, worker)
    assert second.job_id == batch_id
    fail(core, worker, second, "preempted", retryable=True)  # never asked for this lease
    assert attempts(core, batch_id) == 2


def test_a_preempted_failure_marked_not_retryable_ends_the_job_failed(core):
    worker = register(core)
    batch_id = submit(core, "batch")
    batch = lease(core, worker)
    submit(core, "interactive")
    assert events_ack(core, worker, batch).preempt_requested
    fail(core, worker, batch, "preempted", retryable=False)
    assert core.get_job(batch_id).state == JobState.FAILED


def test_a_preempted_batch_job_takes_its_place_by_age_among_batch_jobs(core):
    worker = register(core)
    first = submit(core, "batch")
    second = submit(core, "batch")
    running = lease(core, worker)
    assert running.job_id == first
    interactive_id = submit(core, "interactive")
    preempt(core, worker, running)
    order = []
    for _ in range(3):
        job = lease(core, worker)
        order.append(job.job_id)
        finish_job(core, worker, job.job_id, job.lease_id)
    assert order == [interactive_id, first, second]


# ---------------------------------------------------------------------- bundling by model


@pytest.fixture
def two_quants(core):
    """test-image bf16 and Q8_0 installed, one worker serving both: two models for the engine to switch between."""
    mark_installed(core, ("test-image", "Q8_0"))
    return core, register(core, models=BOTH_QUANTS)


def run(core, worker) -> str:
    job = lease(core, worker)
    finish_job(core, worker, job.job_id, job.lease_id)
    return job.job_id


def test_batch_jobs_of_the_model_the_worker_ran_last_go_first(two_quants):
    core, worker = two_quants
    warm = submit(core, "interactive", quant="Q8_0")
    assert run(core, worker) == warm  # the engine now has Q8_0 loaded
    old_bf16 = submit(core, "batch", quant="bf16")
    q8 = submit(core, "batch", quant="Q8_0")
    assert [run(core, worker), run(core, worker)] == [q8, old_bf16]


def test_bundling_never_delays_an_interactive_job(two_quants):
    core, worker = two_quants
    submit(core, "interactive", quant="Q8_0")
    run(core, worker)  # the engine now has Q8_0 loaded
    batch_q8 = submit(core, "batch", quant="Q8_0")
    interactive_bf16 = submit(core, "interactive", quant="bf16")
    second_interactive_q8 = submit(core, "interactive", quant="Q8_0")
    # Interactive jobs strictly first and oldest first, though Q8_0 is loaded; then the batch job.
    assert [run(core, worker) for _ in range(3)] == [interactive_bf16, second_interactive_q8, batch_q8]


def test_bundling_passes_an_older_batch_job_at_most_max_bundled_times_in_a_row(two_quants):
    core, worker = two_quants
    core.scheduler.max_bundled = 2
    submit(core, "interactive", quant="Q8_0")
    run(core, worker)
    old_bf16 = submit(core, "batch", quant="bf16")
    q8 = [submit(core, "batch", quant="Q8_0") for _ in range(3)]
    assert [run(core, worker) for _ in range(4)] == [q8[0], q8[1], old_bf16, q8[2]]


def test_without_a_model_loaded_batch_jobs_run_oldest_first(two_quants):
    core, worker = two_quants
    old_bf16 = submit(core, "batch", quant="bf16")
    q8 = submit(core, "batch", quant="Q8_0")
    newer_bf16 = submit(core, "batch", quant="bf16")
    assert [run(core, worker) for _ in range(3)] == [old_bf16, newer_bf16, q8]  # bf16 bundled after the oldest


# ---------------------------------------------------------------------- retry backoff


def test_a_retryable_failure_waits_for_its_backoff_which_doubles_per_attempt(core, clock):
    worker = register(core)
    job_id = submit(core)
    for attempt in (1, 2):
        job = lease(core, worker)
        assert job.job_id == job_id
        fail(core, worker, job, "engine_busy", retryable=True)
        backoff = retry_backoff(attempt, core.scheduler.retry_backoff_s)
        assert backoff == core.scheduler.retry_backoff_s * 2 ** (attempt - 1)
        event = state_events(core, job_id)[-1]
        assert (event["state"], event["reason"]) == ("queued", "engine_busy") and "retry_at" in event
        assert lease(core, worker) is None
        clock.advance(backoff - 1)
        assert lease(core, worker) is None
        clock.advance(1)
    job = lease(core, worker)
    assert job.job_id == job_id
    fail(core, worker, job, "engine_busy", retryable=True)  # the last attempt
    final = core.get_job(job_id)
    assert final.state == JobState.FAILED and not final.error.retryable


def test_the_backoff_is_capped():
    assert retry_backoff(1, 10) == 10 and retry_backoff(3, 10) == 40
    assert retry_backoff(20, 10) == 120


def test_expired_and_abandoned_leases_requeue_without_a_backoff(core):
    worker = register(core)
    job_id = submit(core)
    lease(core, worker)
    again = lease(core, worker)  # the worker asks anew without reporting: the job is abandoned, requeued and leased again
    assert again.job_id == job_id
    assert "retry_at" not in state_events(core, job_id)[-2]


def test_an_expired_lease_requeues_without_a_backoff(core, clock):
    worker = register(core)
    job_id = submit(core)
    first = lease(core, worker)
    clock.advance(core.scheduler.lease_seconds + 1)  # the worker went silent
    assert core.expire_leases() == 1
    event = state_events(core, job_id)[-1]
    assert (event["state"], event["reason"]) == ("queued", "lease_expired") and "retry_at" not in event
    other = register(core)  # the silent worker's replacement takes the job at once
    again = lease(core, other)
    assert again is not None and again.job_id == job_id and again.lease_id != first.lease_id


def test_a_job_stopped_by_its_worker_s_shutdown_requeues_without_a_backoff(core):
    # The worker reports `worker_stopped` when it is stopped mid-job (supervisor stop or restart): waiting does not help.
    worker = register(core)
    job_id = submit(core)
    fail(core, worker, lease(core, worker), "worker_stopped", retryable=True)
    event = state_events(core, job_id)[-1]
    assert (event["state"], event["reason"]) == ("queued", "worker_stopped") and "retry_at" not in event
    assert attempts(core, job_id) == 1  # unlike the core's own shutdown, the attempt counts
    again = lease(core, register(core))
    assert again is not None and again.job_id == job_id


# ---------------------------------------------------------------------- in-memory state


def test_maintenance_forgets_preemption_requests_of_leases_that_ended(core):
    worker = register(core)
    batch_id = submit(core, "batch")
    batch = lease(core, worker)
    interactive_id = submit(core, "interactive")
    assert heartbeat(core, worker).preempt == [batch_id]  # the core remembers that it asked for this lease
    core.cancel_job(interactive_id)  # the interactive job went away, so the worker finishes the batch job
    finish_job(core, worker, batch.job_id, batch.lease_id)
    core.expire_leases()  # a maintenance tick
    assert batch_id not in core._preempt_sent


def test_maintenance_keeps_a_preemption_request_of_a_lease_still_running(core):
    worker = register(core)
    batch_id = submit(core, "batch")
    batch = lease(core, worker)
    submit(core, "interactive")
    heartbeat(core, worker)
    core.expire_leases()
    fail(core, worker, batch, "preempted", retryable=True)
    assert attempts(core, batch_id) == 0  # still the asked-for preemption: the attempt is given back


def test_maintenance_forgets_the_bundling_state_of_workers_that_went_away(two_quants, clock):
    core, gone = two_quants
    submit(core, "interactive", quant="Q8_0")
    run(core, gone)
    assert gone in core.scheduler._loaded
    clock.advance(LEASE_SECONDS / 2)
    live = register(core, models=BOTH_QUANTS)
    submit(core, "interactive", quant="Q8_0")
    run(core, live)
    clock.advance(WORKER_STALE_SECONDS / 2 + 1)  # `gone` was last seen more than WORKER_STALE_SECONDS ago, `live` not
    core.expire_leases()
    assert gone not in core.scheduler._loaded and gone not in core.scheduler._bundled
    assert core.scheduler._loaded[live] == ("test_image_q8", "Q8_0")  # the engine model of the route's binding


def test_a_waiting_long_poll_takes_the_job_once_its_backoff_ends(core, clock):
    core.scheduler.retry_backoff_s = 0.5
    worker = register(core)
    job_id = submit(core)
    fail(core, worker, lease(core, worker), "engine_busy", retryable=True)

    def advance_later() -> None:  # the fake clock stands still otherwise; nothing notifies the waiting long-poll
        time.sleep(0.2)
        clock.advance(0.5)

    threading.Thread(target=advance_later, daemon=True).start()
    started = time.monotonic()
    granted = lease(core, worker, wait=25)
    assert granted is not None and granted.job_id == job_id
    assert time.monotonic() - started < 5  # woke once the backoff ended, not after the long-poll's 25 s


def test_a_lease_that_rolls_back_leaves_the_bundling_state_as_it_was(two_quants, monkeypatch):
    core, worker = two_quants
    core.scheduler.max_bundled = 1
    submit(core, "interactive", quant="Q8_0")
    run(core, worker)  # the engine now has Q8_0 loaded
    old_bf16 = submit(core, "batch", quant="bf16")
    q8 = submit(core, "batch", quant="Q8_0")
    worker_job = core._worker_job

    def broken(conn, row):  # e.g. the route's model left the registry: the lease's transaction rolls back
        raise RuntimeError("model gone")

    monkeypatch.setattr(core, "_worker_job", broken)
    with pytest.raises(RuntimeError):
        lease(core, worker)
    monkeypatch.setattr(core, "_worker_job", worker_job)
    assert core.get_job(q8).state == JobState.QUEUED
    # The rolled-back lease used no bundling turn: Q8_0 still passes the older bf16 job once.
    assert [run(core, worker), run(core, worker)] == [q8, old_bf16]
