"""Model switches on one worker (#170), on the Core without HTTP: the model a worker holds, load times and estimates.

`test_e2e_preemption.py` runs a queue for models A, B, A end to end with the worker loop and the mock engine; the router
tests check the reasons in detail.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from conftest import PNG, mark_installed, stage
from test_core_preemption import BOTH_QUANTS, register, submit

from cinewright.api.schemas import (
    CalibrationResult,
    CalibrationStatus,
    Capability,
    Heartbeat,
    JobCompletion,
    JobRequest,
    LeaseRequest,
)
from cinewright.core import calibration


@pytest.fixture
def two_quants(core):
    mark_installed(core, ("test-image", "Q8_0"))
    return core, register(core, models=BOTH_QUANTS)


def lease(core, worker_id, **fields):
    granted = asyncio.run(core.lease(worker_id, LeaseRequest(wait_seconds=0, **fields)))
    assert granted is not None
    return granted.job


def complete(core, worker_id, job, load_seconds: float | None = None) -> None:
    sha256 = core.store_output(worker_id, job.job_id, "image.png", "image/png", stage(core, PNG)).sha256
    outputs = [{"sha256": sha256, "media_type": "image/png", "name": "image.png"}]
    core.complete_job(worker_id, job.job_id, JobCompletion(lease_id=job.lease_id, outputs=outputs, load_seconds=load_seconds))


def load_times(core) -> dict[str, float]:
    return {row["quant"]: row["load_seconds"] for row in core.db.query("SELECT quant, load_seconds FROM model_loads")}


def holds(core, worker_id, engine_model: str | None, quant: str = "bf16") -> None:
    loaded = {"engine_model": engine_model, "quant": quant} if engine_model else None
    core.heartbeat(worker_id, Heartbeat(health={"state": "ready", "loaded_model": loaded}))


def test_a_job_that_loaded_its_model_records_the_load_time_and_one_that_did_not_keeps_it(two_quants):
    core, worker = two_quants
    submit(core, "interactive", quant="bf16")
    complete(core, worker, lease(core, worker), load_seconds=41.26)
    assert load_times(core) == {"bf16": 41.26}
    submit(core, "interactive", quant="bf16")
    complete(core, worker, lease(core, worker))  # held already: no load, the measurement stays
    assert load_times(core) == {"bf16": 41.26}
    submit(core, "interactive", quant="bf16")
    complete(core, worker, lease(core, worker), load_seconds=38.0)  # a newer one replaces it
    assert load_times(core) == {"bf16": 38.0}


def test_a_benchmark_records_the_load_time_of_its_model(two_quants):
    core, worker = two_quants
    run = core.start_calibration()
    job = lease(core, worker)
    measurements = {"seconds_per_step": 2.5, "peak_vram_mb": 900, "ram_offload_mb": 4096}
    core.complete_job(worker, job.job_id, JobCompletion(lease_id=job.lease_id, measurements=measurements, load_seconds=12.0))
    assert job.job_id == run.jobs[0]
    assert load_times(core) == {job.quant: 12.0}


def test_a_completion_refuses_a_load_time_that_is_not_positive():
    with pytest.raises(ValueError, match="greater than 0"):
        JobCompletion(lease_id="l", outputs=[{"sha256": "a" * 64, "media_type": "image/png", "name": "x.png"}], load_seconds=0)


def test_the_estimate_counts_the_load_when_the_heartbeat_reports_another_model(two_quants):
    core, worker = two_quants
    with core.db.transaction() as conn:
        for quant in ("bf16", "Q8_0"):
            calibration.store_result(
                conn,
                CalibrationResult(
                    host_id="local",
                    model_id="test-image",
                    quant=quant,
                    resolution="512x512",
                    status=CalibrationStatus.RUNS,
                    seconds_per_step=2.5,
                    engine="wan2gp",
                    measured_at=datetime(2026, 12, 2, tzinfo=UTC),
                ),
            )
        conn.execute("INSERT INTO model_loads VALUES ('local', 'test-image', 'bf16', 40.0, 'wan2gp', NULL, '2026-12-02T00:00:00+00:00')")
    request = JobRequest(capability=Capability.T2I, prompt="x", quant="bf16", params={"steps": 6})

    holds(core, worker, "test_image_q8", "Q8_0")
    switching = core.estimate(request)
    assert (switching.eta_seconds, switching.load_seconds) == (55.0, 40.0)
    assert "so it loads test-image bf16 first (about 40 s more, about 55 s in all)" in switching.reasons[-1]

    holds(core, worker, "test_image", "bf16")
    warm = core.estimate(request)
    assert (warm.eta_seconds, warm.load_seconds) == (15.0, None)
    assert warm.reasons[-1] == "runtime: the worker on local holds test_image bf16, so no model load"


def test_the_host_view_shows_the_model_the_worker_holds(two_quants):
    core, worker = two_quants
    holds(core, worker, "test_image_q8", "Q8_0")
    local = next(host for host in core.list_hosts().items if host.id == "local")
    assert local.worker_health.loaded_model.model_dump() == {"engine_model": "test_image_q8", "quant": "Q8_0"}


# ---------------------------------------------------------------- bundling by the model the worker reports


def test_batch_jobs_of_the_reported_model_go_first_even_after_a_lease_of_another(two_quants):
    core, worker = two_quants
    submit(core, "interactive", quant="Q8_0")
    complete(core, worker, lease(core, worker))  # the latest lease ran Q8_0 ...
    old_q8 = submit(core, "batch", quant="Q8_0")
    bf16 = submit(core, "batch", quant="bf16")
    # ... but the engine reports bf16 (another engine's turn on the GPU, then a bf16 job, say): bf16 goes first.
    assert lease(core, worker, loaded_model={"engine_model": "test_image", "quant": "bf16"}).job_id == bf16
    complete(core, worker, lease(core, worker))  # the bf16 job
    assert lease(core, worker).job_id == old_q8


def test_a_worker_that_reports_no_model_gets_batch_jobs_oldest_first(two_quants):
    core, worker = two_quants
    submit(core, "interactive", quant="Q8_0")
    complete(core, worker, lease(core, worker))
    old_bf16 = submit(core, "batch", quant="bf16")
    submit(core, "batch", quant="Q8_0")
    assert lease(core, worker, loaded_model=None).job_id == old_bf16  # a failed load or a release left nothing loaded


def test_a_lease_request_without_the_report_keeps_the_model_of_the_latest_lease(two_quants):
    core, worker = two_quants
    submit(core, "interactive", quant="Q8_0")
    complete(core, worker, lease(core, worker))
    submit(core, "batch", quant="bf16")
    q8 = submit(core, "batch", quant="Q8_0")
    assert lease(core, worker).job_id == q8


def test_an_interactive_job_goes_first_though_the_worker_holds_the_model_of_a_batch_job(two_quants):
    core, worker = two_quants
    submit(core, "batch", quant="Q8_0")
    interactive = submit(core, "interactive", quant="bf16")
    assert lease(core, worker, loaded_model={"engine_model": "test_image_q8", "quant": "Q8_0"}).job_id == interactive


def test_a_tiny_load_time_is_stored_as_measured(two_quants):
    core, worker = two_quants
    submit(core, "interactive", quant="bf16")
    complete(core, worker, lease(core, worker), load_seconds=0.001)
    assert load_times(core) == {"bf16": 0.001}


# ---------------------------------------------------------------- remix keeps the model that made the asset


def remix_of(core, worker, quant: str):
    job_id = submit(core, "interactive", quant=quant)
    complete(core, worker, lease(core, worker))
    return core.remix_request(core.get_job(job_id).outputs[0])


def test_a_remix_names_the_model_and_quantization_that_made_the_asset(two_quants):
    """Owner decision (#170): the router prefers a loaded model, so a remix names the original's model and quantization."""
    core, worker = two_quants
    remix = remix_of(core, worker, "Q8_0")
    assert (remix.model, remix.quant) == ("test-image", "Q8_0")
    # Another model loaded now does not move the remix.
    holds(core, worker, "test_image", "bf16")
    assert core.estimate(remix).route.quant == "Q8_0"


def test_a_remix_whose_quantization_is_no_longer_installed_lets_the_router_choose(two_quants):
    core, worker = two_quants
    job_id = submit(core, "interactive")  # the request names no quantization
    complete(core, worker, lease(core, worker))
    made = core.get_job(job_id)
    core.db.execute("DELETE FROM installed_models WHERE model_id = ? AND quant = ?", ("test-image", made.route.quant))
    remix = core.remix_request(made.outputs[0])
    assert (remix.model, remix.quant) == (None, None)


def test_a_worker_of_an_earlier_start_neither_routes_nor_names_its_model_until_it_reports(two_quants):
    core, worker = two_quants
    holds(core, worker, "test_image")
    core.started_at = core.clock()  # as after a restart: the worker's last heartbeat came from the start before
    assert [w.id for w in core._online_workers()] == []
    holds(core, worker, "test_image")  # a worker that lived through the restart counts again once it reports
    assert [w.id for w in core._online_workers()] == [worker]


def test_worker_rows_unseen_for_a_day_are_deleted(two_quants, clock):
    core, worker = two_quants
    clock.advance(23 * 3600)
    core.expire_leases()
    assert core.db.query_one("SELECT id FROM workers WHERE id = ?", (worker,)) is not None
    clock.advance(2 * 3600)
    core.expire_leases()
    assert core.db.query_one("SELECT id FROM workers WHERE id = ?", (worker,)) is None
