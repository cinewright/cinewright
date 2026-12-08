"""Calibration (#4): status classification from recorded measurements, benchmark planning, and calibration runs in the core.

The core tests act as the worker: they lease the benchmark jobs and complete or fail them with recorded measurements,
as the worker loop does (`test_worker_benchmark.py` covers the worker's side, `test_e2e_calibration.py` both together).
"""

from __future__ import annotations

import asyncio

import pytest
from conftest import API, PNG, mark_installed, stage
from pydantic import ValidationError

from cinewright.api.schemas import (
    CalibrationStatus,
    Capability,
    ClientKind,
    InputRole,
    JobCompletion,
    JobFailure,
    JobKind,
    JobRequest,
    JobState,
    LeaseRequest,
    QualityTier,
    TierParams,
    WorkerEvents,
    WorkerRegistration,
)
from cinewright.core import calibration
from cinewright.core.calibration import (
    BENCHMARK_STEPS,
    BENCHMARK_TIME_LIMIT_S,
    benchmark_resolutions,
    benchmark_steps,
    classify_completed,
    classify_failure,
    plan_benchmarks,
)
from cinewright.core.errors import Conflict, Invalid
from cinewright.core.registry import Registry
from cinewright_worker.benchmark import TIME_LIMIT_CODE

GB = 1024**3
MIB = 1024**2
VRAM_16_GB = 16303  # MiB, the reference PC's RTX 5080 as nvidia-smi reports it (conftest's fake hardware)
TEST_WORKER_MODELS = ["test_image", "test_image_q8"]


# ---------------------------------------------------------------------- classification


def test_a_completed_benchmark_runs_when_weights_and_peak_fit_into_vram():
    status, detail = classify_completed(largest_file_bytes=6 * GB, peak_vram_mb=8000, vram_total_mb=VRAM_16_GB, seconds_per_step=1.234)
    assert status == CalibrationStatus.RUNS
    assert detail == "1.23 s per step, peak VRAM 7.8 GB"


def test_a_completed_benchmark_is_slow_when_weights_and_peak_exceed_vram():
    status, detail = classify_completed(largest_file_bytes=19 * GB, peak_vram_mb=4000, vram_total_mb=VRAM_16_GB, seconds_per_step=9.5)
    assert status == CalibrationStatus.SLOW
    assert "exceed the GPU's 15.9 GB" in detail and "streams the weights from RAM" in detail
    assert detail.startswith("9.50 s per step, peak VRAM 3.9 GB; weights of 19.0 GB and 3.9 GB working memory")


def test_the_largest_file_plus_the_peak_decides_not_the_file_alone():
    # 12 GB of weights fit into 16 GB, but not together with 6 GB of working memory.
    fits = classify_completed(largest_file_bytes=12 * GB, peak_vram_mb=1000, vram_total_mb=VRAM_16_GB, seconds_per_step=None)
    exceeds = classify_completed(largest_file_bytes=12 * GB, peak_vram_mb=6000, vram_total_mb=VRAM_16_GB, seconds_per_step=None)
    assert (fits[0], exceeds[0]) == (CalibrationStatus.RUNS, CalibrationStatus.SLOW)


def test_without_measurements_a_completed_benchmark_runs_unless_the_file_alone_exceeds_vram():
    assert classify_completed(largest_file_bytes=6 * GB, peak_vram_mb=None, vram_total_mb=VRAM_16_GB, seconds_per_step=None) == (
        CalibrationStatus.RUNS,
        "completed; nothing measured",
    )
    status, _ = classify_completed(largest_file_bytes=20 * GB, peak_vram_mb=None, vram_total_mb=VRAM_16_GB, seconds_per_step=None)
    assert status == CalibrationStatus.SLOW
    # No GPU in the profile, or no file size in the registry: the fit cannot be checked.
    assert (
        classify_completed(largest_file_bytes=20 * GB, peak_vram_mb=500, vram_total_mb=None, seconds_per_step=2.0)[0]
        == CalibrationStatus.RUNS
    )
    assert (
        classify_completed(largest_file_bytes=None, peak_vram_mb=500, vram_total_mb=1000, seconds_per_step=2.0)[0] == CalibrationStatus.RUNS
    )


def test_a_benchmark_that_ran_out_of_memory_wont_run():
    assert classify_failure("oom", resolution="1280x704", vram_total_mb=VRAM_16_GB, time_limit_s=BENCHMARK_TIME_LIMIT_S) == (
        CalibrationStatus.WONT_RUN,
        "ran out of the GPU's memory of 15.9 GB at 1280x704",
    )


def test_a_benchmark_that_reached_the_time_limit_wont_run_and_the_reason_names_the_limit():
    status, detail = classify_failure(TIME_LIMIT_CODE, resolution="832x480", vram_total_mb=None, time_limit_s=BENCHMARK_TIME_LIMIT_S)
    assert status == CalibrationStatus.WONT_RUN
    assert detail == "stopped at the time limit of 20 min at 832x480"
    assert classify_failure(TIME_LIMIT_CODE, resolution="832x480", vram_total_mb=None, time_limit_s=90)[1].startswith(
        "stopped at the time limit of 90 s"
    )


def test_other_failures_say_nothing_about_the_model():
    for code in ("engine_failed", "model_unavailable", "cancelled"):
        assert classify_failure(code, resolution="512x512", vram_total_mb=VRAM_16_GB, time_limit_s=BENCHMARK_TIME_LIMIT_S) is None


def test_the_bounds_are_small_named_constants():
    assert BENCHMARK_STEPS == 4
    assert BENCHMARK_TIME_LIMIT_S == 1200.0


# ---------------------------------------------------------------------- planning with the real registry


def test_benchmarks_run_the_fixed_steps_or_the_model_s_locked_schedule():
    registry = Registry.load()
    steps = {model.id: benchmark_steps(model) for model in registry.all()}
    assert steps == {
        "ltx-2.3-distilled-22b": 8,  # the distilled pipeline locks 8 steps
        "wan-2.2-i2v-14b": BENCHMARK_STEPS,
        "wan-2.1-fun-inp-14b": BENCHMARK_STEPS,
        "wan-2.2-fun-inp-14b": BENCHMARK_STEPS,
        "wan-2.2-t2v-14b": BENCHMARK_STEPS,
        "wan-2.2-vace-14b": BENCHMARK_STEPS,
        "wan-2.2-ti2v-5b": BENCHMARK_STEPS,
        "longcat-video": BENCHMARK_STEPS,
        "z-image-turbo": BENCHMARK_STEPS,
        "seedvr2-3b": BENCHMARK_STEPS,  # never benchmarked: no capability a benchmark measures
        "seedvr2-7b": BENCHMARK_STEPS,
        "relayvsr": BENCHMARK_STEPS,
        "qwen-image-edit-2511": BENCHMARK_STEPS,
        "flux2-klein-4b": BENCHMARK_STEPS,
        "qwen-3.5-4b": BENCHMARK_STEPS,  # never benchmarked: a vision-language model makes no image or clip
        "qwen-3.5-9b": BENCHMARK_STEPS,
    }
    z_image = registry.get("z-image-turbo").model_copy(update={"defaults": {"steps": 2}})
    assert benchmark_steps(z_image) == 2  # a model whose default is smaller keeps it


def test_a_model_that_needs_reference_images_is_benchmarked_with_the_fixed_image_as_each():
    registry = Registry.load()
    planned, _ = plan_benchmarks(registry, {("wan-2.2-vace-14b", "int8")}, {("wan2gp", "vace_14B_2_2")})
    assert planned and all(b.capability == Capability.T2V and b.needs_image and b.references == 1 for b in planned)
    request = planned[0].request("ab" * 32)
    assert [(item.sha256, item.role) for item in request.inputs] == [("ab" * 32, InputRole.REFERENCE)]
    t2v = plan_benchmarks(registry, {("wan-2.2-t2v-14b", "int8")}, {("wan2gp", "t2v_2_2")})[0][0]
    assert not t2v.needs_image and t2v.request("ab" * 32).inputs == []


def test_a_run_plans_each_installed_quantization_at_each_quality_tier_resolution_balanced_first():
    registry = Registry.load()
    installed = {("ltx-2.3-distilled-22b", "int8"), ("wan-2.2-i2v-14b", "int8"), ("z-image-turbo", "bf16")}
    served = {("wan2gp", "ltx2_22B_distilled"), ("wan2gp", "i2v_2_2"), ("wan2gp", "z_image")}
    planned, skipped = plan_benchmarks(registry, installed, served)
    summary = [(b.model.id, b.quant, b.capability, b.resolution, b.steps, b.needs_image, b.tiers) for b in planned]
    balanced, draft, best = QualityTier.BALANCED, QualityTier.DRAFT, QualityTier.BEST
    assert summary == [
        ("ltx-2.3-distilled-22b", "int8", Capability.T2V, "1280x704", 8, False, (balanced,)),
        ("ltx-2.3-distilled-22b", "int8", Capability.T2V, "960x512", 8, False, (draft,)),
        ("ltx-2.3-distilled-22b", "int8", Capability.T2V, "1920x1088", 8, False, (best,)),
        ("wan-2.2-i2v-14b", "int8", Capability.I2V, "832x480", BENCHMARK_STEPS, True, (balanced,)),
        ("wan-2.2-i2v-14b", "int8", Capability.I2V, "672x384", BENCHMARK_STEPS, True, (draft,)),
        ("wan-2.2-i2v-14b", "int8", Capability.I2V, "1280x720", BENCHMARK_STEPS, True, (best,)),
        ("z-image-turbo", "bf16", Capability.T2I, "1024x1024", BENCHMARK_STEPS, False, (balanced,)),
        ("z-image-turbo", "bf16", Capability.T2I, "720x720", BENCHMARK_STEPS, False, (draft,)),
        ("z-image-turbo", "bf16", Capability.T2I, "1440x1440", BENCHMARK_STEPS, False, (best,)),
    ]
    assert skipped == []
    assert planned[0].label == "LTX-2 2.3 Distilled 1.0 22B int8 (balanced)"
    i2v = planned[3].request("f" * 64)
    assert (i2v.input_hashes, [item.role for item in i2v.inputs], i2v.model, i2v.quant, i2v.params.resolution, i2v.params.steps) == (
        ["f" * 64],
        ["start"],
        "wan-2.2-i2v-14b",
        "int8",
        "832x480",
        4,
    )

    planned, skipped = plan_benchmarks(registry, installed, {("wan2gp", "z_image")})
    assert [b.model.id for b in planned] == ["z-image-turbo"] * 3
    assert skipped == [
        "No worker on this computer serves LTX-2 2.3 Distilled 1.0 22B int8 yet, so it was not benchmarked.",
        "No worker on this computer serves Wan2.2 Image2video 14B int8 yet, so it was not benchmarked.",
    ]


def test_tiers_that_share_a_resolution_share_one_benchmark():
    ltx = Registry.load().get("ltx-2.3-distilled-22b")
    tiers = {**ltx.quality_tiers, QualityTier.DRAFT: TierParams(resolution="1280x704")}
    assert benchmark_resolutions(ltx.model_copy(update={"quality_tiers": tiers})) == [
        ("1280x704", (QualityTier.BALANCED, QualityTier.DRAFT)),
        ("1920x1088", (QualityTier.BEST,)),
    ]


def test_the_start_image_has_the_benchmark_resolution():
    image = calibration.start_image("832x480")
    assert image[:8] == b"\x89PNG\r\n\x1a\n"
    assert (int.from_bytes(image[16:20], "big"), int.from_bytes(image[20:24], "big")) == (832, 480)


# ---------------------------------------------------------------------- runs in the core


def register(core, models=TEST_WORKER_MODELS) -> str:
    registration = WorkerRegistration(host_id="local", engine="wan2gp", engine_version="test-1", models=models, health={"state": "ready"})
    return core.register_worker(registration, core.enrollment_token).worker_id


def lease(core, worker_id):
    granted = asyncio.run(core.lease(worker_id, LeaseRequest(wait_seconds=0)))
    assert granted is not None
    return granted.job


def measured(lease_id: str, seconds_per_step: float | None = 2.5, peak_vram_mb: int | None = 900, ram: int | None = 4096) -> JobCompletion:
    measurements = {"seconds_per_step": seconds_per_step, "peak_vram_mb": peak_vram_mb, "ram_offload_mb": ram}
    return JobCompletion(lease_id=lease_id, measurements=measurements, engine_version="test-2")


def rows(core) -> dict[str, tuple]:
    return {
        r.quant: (r.status, r.resolution, r.seconds_per_step, r.peak_vram_mb, r.ram_offload_mb, r.detail, r.measured_at, r.engine_version)
        for r in core.calibration().items
    }


@pytest.fixture
def calibrating(core):
    core.ensure_hardware()  # as the app's lifespan does at start: the fake RTX 5080 with 16 GB
    mark_installed(core, ("test-image", "Q8_0"))
    return core, register(core)


def test_a_run_queues_one_benchmark_job_per_installed_quantization_with_a_fixed_route(calibrating):
    core, worker_id = calibrating
    run = core.start_calibration()
    assert len(run.jobs) == 2 and run.skipped == []
    jobs = [core.get_job(job_id) for job_id in run.jobs]
    assert [(j.kind, j.state, j.route.model_id, j.route.quant, j.route.host_id) for j in jobs] == [
        (JobKind.BENCHMARK, JobState.QUEUED, "test-image", "bf16", "local"),
        (JobKind.BENCHMARK, JobState.QUEUED, "test-image", "Q8_0", "local"),
    ]
    assert jobs[0].request.params.resolution == "512x512" and jobs[0].request.params.steps == 4
    assert jobs[0].route.reasons == [
        "calibration: benchmark of Test Image 1B bf16 (balanced, draft, best) at 512x512 with 4 steps on local"
    ]
    assert core.calibration().running == run.jobs

    leased = lease(core, worker_id)
    assert (leased.job_id, leased.kind, leased.time_limit_s, leased.params.steps) == (
        run.jobs[0],
        JobKind.BENCHMARK,
        BENCHMARK_TIME_LIMIT_S,
        4,
    )


def test_an_earlier_wont_run_row_does_not_block_a_new_measurement(calibrating):
    core, worker_id = calibrating
    first = core.start_calibration()
    for _ in first.jobs:
        job = lease(core, worker_id)
        core.fail_job(worker_id, job.job_id, JobFailure(lease_id=job.lease_id, error={"code": "oom", "message": "CUDA out of memory"}))
    assert {quant: row[0] for quant, row in rows(core).items()} == {"bf16": CalibrationStatus.WONT_RUN, "Q8_0": CalibrationStatus.WONT_RUN}
    # The router now refuses the model; a benchmark is queued anyway.
    assert not core.estimate(JobRequest(capability=Capability.T2I, prompt="x")).feasible
    second = core.start_calibration()
    assert len(second.jobs) == 2


def test_completed_benchmarks_store_their_results_and_a_second_run_replaces_them(calibrating, clock):
    core, worker_id = calibrating
    for job_id in core.start_calibration().jobs:
        job = lease(core, worker_id)
        assert job.job_id == job_id
        core.complete_job(worker_id, job.job_id, measured(job.lease_id))
    first = rows(core)
    assert first["bf16"][:6] == (CalibrationStatus.RUNS, "512x512", 2.5, 900, 4096, "2.50 s per step, peak VRAM 0.9 GB")
    assert first["bf16"][7] == "test-2"
    assert core.calibration().running == []
    done = core.get_job(core.list_jobs(None, None, 10).items[0].id)
    assert (done.state, done.outputs) == (JobState.SUCCEEDED, [])
    assert core.list_assets(None, 10).items == []  # benchmarks create no assets

    clock.advance(60)
    for _ in core.start_calibration().jobs:
        job = lease(core, worker_id)
        core.complete_job(worker_id, job.job_id, measured(job.lease_id, seconds_per_step=3.0, peak_vram_mb=None))
    second = rows(core)
    assert len(core.calibration().items) == 2  # replaced, not added
    assert second["bf16"][:5] == (CalibrationStatus.RUNS, "512x512", 3.0, None, 4096)
    assert second["bf16"][6] > first["bf16"][6]


def test_a_calibrated_model_gets_an_eta_and_an_uncalibrated_one_none(calibrating, client):
    core, worker_id = calibrating
    body = {"capability": "t2i", "prompt": "a lighthouse", "quant": "bf16"}
    uncalibrated = client.post(f"{API}/estimate", json=body).json()
    assert uncalibrated["feasible"] and uncalibrated["eta_seconds"] is None

    core.start_calibration()
    job = lease(core, worker_id)  # bf16 first
    core.complete_job(worker_id, job.job_id, measured(job.lease_id, seconds_per_step=2.5))
    calibrated = client.post(f"{API}/estimate", json=body).json()
    assert calibrated["eta_seconds"] == 2.5 * 4  # seconds per step x the default 4 steps
    assert client.post(f"{API}/estimate", json={**body, "quant": "Q8_0"}).json()["eta_seconds"] is None  # still running


def test_a_result_counts_for_every_capability_of_its_quantization_at_that_resolution(calibrating, client):
    # One benchmark per quantization, one row per host, model, quantization and resolution (the issue's table): the row
    # lights every capability of that quantization, so after a run no installed model is left without a light.
    core, worker_id = calibrating
    core.start_calibration()
    job = lease(core, worker_id)  # test-image bf16, which offers t2i and i2i
    core.complete_job(worker_id, job.job_id, measured(job.lease_id, seconds_per_step=2.5))

    lights = {(e.capability, e.quant): e.status for e in core.capabilities().items if e.model_id == "test-image"}
    assert lights[(Capability.T2I, "bf16")] == CalibrationStatus.RUNS
    assert lights[(Capability.I2I, "bf16")] == CalibrationStatus.RUNS
    assert client.post(f"{API}/estimate", json={"capability": "t2i", "prompt": "x", "quant": "bf16"}).json()["eta_seconds"] == 10.0
    edit = client.post(f"{API}/estimate", json={"capability": "i2i", "prompt": "x", "quant": "bf16", "inputs": []}).json()
    assert edit["feasible"] and edit["eta_seconds"] == 10.0


def test_the_estimate_reports_the_measured_peak_and_status_and_rows_name_their_tiers(calibrating, client):
    core, worker_id = calibrating
    core.start_calibration()
    job = lease(core, worker_id)  # test-image bf16 at 512x512, the resolution of all its tiers
    core.complete_job(worker_id, job.job_id, measured(job.lease_id, seconds_per_step=2.5, peak_vram_mb=900))
    assert [r.tiers for r in core.calibration().items] == [[QualityTier.DRAFT, QualityTier.BALANCED, QualityTier.BEST]]

    exact = client.post(f"{API}/estimate", json={"capability": "t2i", "prompt": "x", "quant": "bf16"}).json()
    assert (exact["eta_seconds"], exact["peak_vram_mb"], exact["status"]) == (10.0, 900, "runs")
    draft = client.post(f"{API}/estimate", json={"capability": "t2i", "prompt": "x", "quant": "bf16", "params": {"steps": 2}}).json()
    assert draft["eta_seconds"] == 5.0  # the draft tier's 2 steps at the same resolution

    # 1024x1024 was not measured: a runtime estimated by pixel count, no peak, an unknown status, and reasons that say so.
    larger = {"capability": "t2i", "prompt": "x", "quant": "bf16", "params": {"resolution": "1024x1024"}}
    heuristic = client.post(f"{API}/estimate", json=larger).json()
    assert (heuristic["feasible"], heuristic["eta_seconds"], heuristic["peak_vram_mb"], heuristic["status"]) == (True, 40.0, None, None)
    assert "runtime: about 40 s, estimated from the calibration at 512x512 by pixel count" in heuristic["reasons"]


def test_the_traffic_light_shows_the_balanced_tier_s_row(calibrating):
    core, worker_id = calibrating
    core.start_calibration()
    for _ in range(2):
        job = lease(core, worker_id)
        core.complete_job(worker_id, job.job_id, measured(job.lease_id))
    # An extra row at a resolution no tier uses (a measurement from before the tiers) does not change the light.
    with core.db.transaction() as conn:
        conn.execute(
            "INSERT INTO calibration_results (host_id, model_id, quant, resolution, status, engine, measured_at) "
            "VALUES ('local', 'test-image', 'bf16', '1024x1024', 'wont_run', 'wan2gp', '2026-12-01T00:00:00Z')"
        )
    lights = {(e.capability, e.quant): e.status for e in core.capabilities().items if e.model_id == "test-image"}
    assert lights[(Capability.T2I, "bf16")] == CalibrationStatus.RUNS
    assert [r.tiers for r in core.calibration().items if r.resolution == "1024x1024"] == [[]]


def test_a_cancelled_benchmark_stores_nothing_and_finished_results_stay(calibrating):
    core, worker_id = calibrating
    for _ in core.start_calibration().jobs:
        job = lease(core, worker_id)
        core.complete_job(worker_id, job.job_id, measured(job.lease_id))
    before = rows(core)

    run = core.start_calibration()
    running = lease(core, worker_id)
    [queued] = [job_id for job_id in run.jobs if job_id != running.job_id]
    assert core.cancel_job(queued).state == JobState.CANCELLED  # still queued
    core.cancel_job(running.job_id)  # leased: the worker stops it and reports it cancelled
    core.fail_job(worker_id, running.job_id, JobFailure(lease_id=running.lease_id, error={"code": "cancelled", "message": "Cancelled."}))
    assert core.get_job(running.job_id).state == JobState.CANCELLED
    assert rows(core) == before
    assert core.calibration().running == []


def test_cancelling_one_benchmark_keeps_the_result_of_its_finished_sibling_in_the_same_run(calibrating, clock):
    core, worker_id = calibrating
    for _ in core.start_calibration().jobs:
        job = lease(core, worker_id)
        core.complete_job(worker_id, job.job_id, measured(job.lease_id))
    before = rows(core)

    clock.advance(60)
    run = core.start_calibration()
    # The worker ran Q8_0 last, which bundling would lease first; as if it had run bf16, the run's order holds.
    core.scheduler._loaded[worker_id] = ("test_image", "bf16")
    finished = lease(core, worker_id)  # bf16 completes with a new measurement
    core.complete_job(worker_id, finished.job_id, measured(finished.lease_id, seconds_per_step=3.0))
    cancelled = lease(core, worker_id)  # Q8_0 is cancelled while it runs
    assert (finished.job_id, cancelled.job_id) == tuple(run.jobs)
    core.cancel_job(cancelled.job_id)
    error = {"code": "cancelled", "message": "Cancelled."}
    core.fail_job(worker_id, cancelled.job_id, JobFailure(lease_id=cancelled.lease_id, error=error))

    after = rows(core)
    assert after["bf16"][2] == 3.0 and after["bf16"][6] > before["bf16"][6]  # the finished benchmark's new row
    assert after["Q8_0"] == before["Q8_0"]  # the cancelled one keeps the earlier row
    assert core.calibration().running == []


def test_out_of_memory_and_the_time_limit_store_wont_run(calibrating):
    core, worker_id = calibrating
    run = core.start_calibration()
    oom = lease(core, worker_id)
    peak = {"kind": "log", "data": {"message": "Peak VRAM of the job in the worker process: 15800 MB.", "peak_vram_mb": 15800}}
    core.worker_events(worker_id, oom.job_id, WorkerEvents(lease_id=oom.lease_id, events=[peak]))
    error = {"code": "oom", "message": "Out of VRAM at step 2 of 4."}
    core.fail_job(worker_id, oom.job_id, JobFailure(lease_id=oom.lease_id, error=error))
    limited = lease(core, worker_id)
    error = {"code": TIME_LIMIT_CODE, "message": "The benchmark reached its time limit of 1200 s, so the worker stopped it."}
    core.fail_job(worker_id, limited.job_id, JobFailure(lease_id=limited.lease_id, error=error))

    assert [core.get_job(job_id).state for job_id in run.jobs] == [JobState.FAILED, JobState.CANCELLED]
    stored = rows(core)
    assert stored["bf16"][:6] == (
        CalibrationStatus.WONT_RUN,
        "512x512",
        None,
        15800,
        None,
        "ran out of the GPU's memory of 15.9 GB at 512x512",
    )
    assert stored["Q8_0"][0] == CalibrationStatus.WONT_RUN and stored["Q8_0"][5] == "stopped at the time limit of 20 min at 512x512"
    assert stored["Q8_0"][3] is None
    # The router names the reason.
    reasons = core.estimate(JobRequest(capability=Capability.T2I, prompt="x")).reasons
    assert "feasibility: test-image bf16 does not run on local (ran out of the GPU's memory of 15.9 GB at 512x512)" in reasons


def test_other_failures_and_retries_store_nothing(calibrating):
    core, worker_id = calibrating
    run = core.start_calibration()
    failed = lease(core, worker_id)
    core.fail_job(worker_id, failed.job_id, JobFailure(lease_id=failed.lease_id, error={"code": "engine_failed", "message": "Broken."}))
    retried = lease(core, worker_id)
    error = {"code": "engine_busy", "message": "Busy.", "retryable": True}
    core.fail_job(worker_id, retried.job_id, JobFailure(lease_id=retried.lease_id, error=error))
    assert [core.get_job(job_id).state for job_id in run.jobs] == [JobState.FAILED, JobState.QUEUED]
    assert core.calibration().items == []


def test_a_benchmark_stopped_by_its_worker_s_shutdown_requeues_without_a_backoff(calibrating):
    core, worker_id = calibrating
    core.start_calibration()
    stopped = lease(core, worker_id)
    error = {"code": "worker_stopped", "message": "The worker stopped.", "retryable": True}
    core.fail_job(worker_id, stopped.job_id, JobFailure(lease_id=stopped.lease_id, error=error))
    assert core.get_job(stopped.job_id).state == JobState.QUEUED
    assert core.db.query_one("SELECT not_before FROM jobs WHERE id = ?", (stopped.job_id,))["not_before"] is None
    assert lease(core, worker_id).job_id == stopped.job_id  # at once, before the sibling benchmark
    assert core.calibration().items == []


def test_an_interactive_job_preempts_a_benchmark_which_stores_nothing_and_measures_again_from_scratch(calibrating):
    # Benchmarks run at batch priority (#6): a user's job stops a running one, which goes back to the queue. That attempt
    # stores neither a result nor `wont_run`, does not end the job `cancelled`, and does not use up an attempt.
    core, worker_id = calibrating
    run = core.start_calibration()
    benchmark = lease(core, worker_id)
    assert benchmark.time_limit_s == BENCHMARK_TIME_LIMIT_S
    request = JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse", "quant": "bf16"})
    interactive_id = core.submit_job(request, ClientKind.UI, None).id
    ack = core.worker_events(worker_id, benchmark.job_id, WorkerEvents(lease_id=benchmark.lease_id, events=[{"kind": "log", "data": {}}]))
    assert ack.preempt_requested
    error = {"code": "preempted", "message": "The batch job made way for an interactive job.", "retryable": True}
    core.fail_job(worker_id, benchmark.job_id, JobFailure(lease_id=benchmark.lease_id, error=error))

    job = core.get_job(benchmark.job_id)
    assert (job.state, job.error, job.finished_at) == (JobState.QUEUED, None, None)
    assert core.calibration().items == [] and core.calibration().running == run.jobs
    assert core.db.query_one("SELECT attempts FROM jobs WHERE id = ?", (benchmark.job_id,))["attempts"] == 0

    interactive = lease(core, worker_id)
    assert interactive.job_id == interactive_id
    sha256 = core.store_output(worker_id, interactive_id, "image.png", "image/png", stage(core, PNG)).sha256
    outputs = [{"sha256": sha256, "media_type": "image/png", "name": "image.png"}]
    core.complete_job(worker_id, interactive_id, JobCompletion(lease_id=interactive.lease_id, outputs=outputs))
    # The next lease starts the benchmark afresh: the worker counts its whole time limit again from this lease.
    again = lease(core, worker_id)
    assert again.job_id == benchmark.job_id and again.lease_id != benchmark.lease_id
    assert again.time_limit_s == BENCHMARK_TIME_LIMIT_S
    core.complete_job(worker_id, again.job_id, measured(again.lease_id))
    assert core.get_job(again.job_id).state == JobState.SUCCEEDED
    assert rows(core)[again.quant][0] == CalibrationStatus.RUNS


def test_runs_are_refused_while_one_is_going_without_installs_or_without_a_worker(core):
    with pytest.raises(Conflict) as refused:
        core.start_calibration()
    assert refused.value.extensions["code"] == "no_worker"  # test-image bf16 is installed, but no worker serves it

    worker_id = register(core)
    run = core.start_calibration()
    assert len(run.jobs) == 1
    with pytest.raises(Conflict) as refused:
        core.start_calibration()
    assert refused.value.extensions["code"] == "calibration_running"

    job = lease(core, worker_id)
    core.complete_job(worker_id, job.job_id, measured(job.lease_id))
    core.remove_model("test-image", "bf16")
    with pytest.raises(Conflict) as refused:
        core.start_calibration()
    assert refused.value.extensions["code"] == "nothing_installed"


def test_installed_quantizations_no_worker_serves_are_skipped_with_a_reason(core):
    mark_installed(core, ("test-image", "Q8_0"))
    register(core, models=["test_image"])
    run = core.start_calibration()
    assert len(run.jobs) == 1
    assert run.skipped == ["No worker on this computer serves Test Image 1B Q8_0 yet, so it was not benchmarked."]


def test_a_benchmark_completes_with_measurements_only_and_a_generation_job_with_outputs_only(calibrating):
    core, worker_id = calibrating
    with pytest.raises(ValidationError):
        JobCompletion(lease_id="l", outputs=[], measurements=None)
    with pytest.raises(ValidationError):
        JobCompletion(lease_id="l", outputs=[{"sha256": "a" * 64, "media_type": "image/png", "name": "x.png"}], measurements={})

    core.start_calibration()
    job = lease(core, worker_id)
    with pytest.raises(Conflict):
        core.check_output(worker_id, job.job_id)  # a benchmark uploads nothing
    with pytest.raises(Conflict):
        core.store_output(worker_id, job.job_id, "image.png", "image/png", stage(core, PNG))

    generation = core.submit_job(JobRequest(capability=Capability.T2I, prompt="a lighthouse", quant="bf16"), ClientKind.UI, None)
    leased = lease(core, worker_id)  # interactive before the benchmarks' batch priority; releases the abandoned benchmark
    assert leased.job_id == generation.id and leased.kind == JobKind.GENERATION and leased.time_limit_s is None
    with pytest.raises(Invalid):
        core.complete_job(worker_id, generation.id, measured(leased.lease_id))


def test_a_training_only_quantization_is_skipped_with_a_reason():
    registry = Registry.load()
    installed = {("flux2-klein-4b", "base"), ("flux2-klein-4b", "int8")}
    served = {("wan2gp", "flux2_klein_4b"), ("musubi_tuner", "flux2_klein_base_4b")}
    planned, skipped = plan_benchmarks(registry, installed, served)
    assert {(b.model.id, b.quant) for b in planned} == {("flux2-klein-4b", "int8")}
    assert skipped == ["Flux 2 Klein 4B base is only for LoRA training, so it was not benchmarked."]
