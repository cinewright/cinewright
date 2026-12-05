"""Upscale (#147): the `upscale` capability enlarges one input image or clip by `params.scale`, on a registry model that
offers upscale only; the Wan2GP adapter runs it as a media post-processing task of a spatial upsampler plugin."""

from __future__ import annotations

import io

import httpx
import pytest
from conftest import API, PNG, TEST_INSTALLED, TEST_MODELS, assert_problem, fake_detect, mark_installed, report, stage
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from test_core_router import request, run, worker
from test_recipe_runs import complete, lease, steps

from cinewright.api.schemas import (
    Capability,
    ClientKind,
    DataClass,
    EngineBinding,
    JobFailure,
    JobRequest,
    JobState,
    Limits,
    ModelDescriptor,
    ModelFile,
    Quantization,
    Settings,
    WorkerRegistration,
)
from cinewright.app import create_app
from cinewright.core.core import Core
from cinewright.core.modelstore import plan_files
from cinewright.core.registry import Registry
from cinewright.core.scheduler import RECIPE_STEP_FAILED

SCALES = [1.0, 2.0, 4.0]
UPSCALER = TEST_MODELS[0].model_copy(
    update={
        "id": "test-upscaler",
        "name": "Test Upscaler",
        "capabilities": [Capability.UPSCALE],
        "limits": Limits(scales=SCALES),
        "defaults": {"scale": 2.0},
        "quality_tiers": {},
        "quantizations": [
            Quantization(
                id="bf16",
                format="safetensors",
                files=[
                    ModelFile(
                        name="up.safetensors",
                        subfolder="Up/",
                        url="https://huggingface.co/test/up/up.safetensors",
                        sha256="d" * 64,
                        size_bytes=10,
                    )
                ],
            )
        ],
        "engines": [EngineBinding(engine="wan2gp", model_type="test_up", quant="bf16")],
        "lora_dir": None,
    }
)
MODELS = [*TEST_MODELS, UPSCALER]
INSTALLED = frozenset((m.id, q.id) for m in MODELS for q in m.quantizations)
WORKER = worker(models=("test_image", "test_video", "test_up"))
START = {"sha256": "a" * 64, "role": "start"}


def route(**fields):
    return run(request(capability="upscale", inputs=[START], **fields), workers=[WORKER], models=MODELS, installed=INSTALLED)


# ---------------------------------------------------------------------- registry


def test_an_upscale_model_offers_upscale_alone_with_its_scales_and_no_tiers():
    UPSCALER.model_validate(UPSCALER.model_dump())  # valid as it is
    broken = [
        ({"capabilities": ["upscale", "t2i"]}, "an upscale model offers upscale only"),
        ({"quality_tiers": TEST_MODELS[0].model_dump()["quality_tiers"]}, "an upscale model has no quality_tiers"),
        ({"defaults": {"scale": 3.0}}, "a defaults.scale among them"),
        ({"limits": {"scales": []}}, "lists limits.scales"),
    ]
    for change, message in broken:
        with pytest.raises(ValidationError, match=message):
            ModelDescriptor.model_validate({**UPSCALER.model_dump(), **change})
    with pytest.raises(ValidationError, match="limits.scales is for upscale models only"):
        ModelDescriptor.model_validate({**TEST_MODELS[0].model_dump(), "limits": {"resolutions": ["512x512"], "scales": [2.0]}})


def test_a_quantization_file_installs_in_its_subfolder():
    registry = Registry([*TEST_MODELS, UPSCALER])
    assert [file.path for file in plan_files(registry, "test-upscaler", "bf16", "int8")] == ["Up/up.safetensors"]


def test_the_bundled_upscalers_install_their_files_where_wan2gp_looks_them_up():
    registry = Registry.load()
    seedvr2 = registry.get("seedvr2-3b")
    assert seedvr2.upscaler and seedvr2.engines[0].model_type == "seedvr2"
    paths = [file.path for file in plan_files(registry, "seedvr2-3b", "bf16", "int8")]
    names = ["SeedVR2_3B_bf16.safetensors", "SeedVR2_VAE_bf16.safetensors", "SeedVR2_pos_emb_bf16.safetensors"]
    assert paths == [f"SeedVR2/{name}" for name in names]
    seedvr2_7b = registry.get("seedvr2-7b")
    assert seedvr2_7b.upscaler and seedvr2_7b.engines[0].model_type == "seedvr2_7b"
    paths = [file.path for file in plan_files(registry, "seedvr2-7b", "int8", "int8")]
    assert paths == [f"SeedVR2/{name}" for name in ["SeedVR2_7B_int8_convrot.safetensors", *names[1:]]]
    # RelayVSR needs its native x2 files for factors up to x2 and its x4 files above, so both sets are installed.
    relayvsr = registry.get("relayvsr")
    assert relayvsr.upscaler and relayvsr.engines[0].model_type == "relayvsr"
    paths = [file.path for file in plan_files(registry, "relayvsr", "int8", "int8")]
    parts = ("keyframes_int8_convrot.safetensors", "decoder_bf16.safetensors")
    assert paths == [f"RelayVSR/{prefix}_{part}" for prefix in ("RelayVSR_X2", "RelayVSR") for part in parts]


# ---------------------------------------------------------------------- routing


def test_an_upscale_routes_to_the_upscaler_at_its_default_scale():
    plan = route()
    assert (plan.route.model_id, plan.params.scale) == ("test-upscaler", 2.0)
    assert (plan.params.resolution, plan.params.steps, plan.params.frames, plan.params.audio) == (None, None, None, None)
    assert route(params={"scale": 4}).params.scale == 4.0


def test_an_upscale_ignores_tier_and_aspect_and_refuses_a_scale_the_model_lacks():
    assert route(quality="best", aspect="9:16").route.model_id == "test-upscaler"
    assert route(params={"scale": 3}).reasons == ["feasibility: test-upscaler does not upscale by x3 (offered: x1, x2, x4)"]
    assert route(params={"audio": True}).reasons == ["feasibility: upscale keeps the sound of its input, so it cannot run with audio set"]


def test_an_upscaler_offers_nothing_else():
    plan = run(request(model="test-upscaler"), workers=[WORKER], models=MODELS, installed=INSTALLED)
    assert plan.reasons == ["feasibility: test-upscaler does not offer t2i"]


MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32

# ---------------------------------------------------------------------- jobs


@pytest.fixture
def upscale_core(config, registry_dir, clock):
    base = Registry.load(registry_dir)
    instance = Core(
        config,
        registry=Registry([*base.all(), UPSCALER], base.components()),
        detect=fake_detect,
        clock=clock,
        download_transport=httpx.MockTransport(lambda request: httpx.Response(404)),
    )
    mark_installed(instance, *TEST_INSTALLED, ("test-upscaler", "bf16"))
    instance.update_settings(Settings(country="US"))
    yield instance
    instance.close()


@pytest.fixture
def upscale_client(upscale_core):
    with TestClient(create_app(upscale_core), base_url="http://127.0.0.1:8737") as client:
        yield client


def upload(client, data: bytes) -> str:
    return client.post(f"{API}/assets", content=data, headers={"Content-Type": "image/png"}).json()["sha256"]


def test_an_upscale_job_sends_its_input_and_scale_and_records_them(upscale_core, upscale_client):
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_up"], health={"state": "ready"})
    worker_id = upscale_core.register_worker(registration, upscale_core.enrollment_token).worker_id
    source = upload(upscale_client, PNG)
    body = {"capability": "upscale", "prompt": "upscale", "inputs": [{"sha256": source, "role": "start"}], "params": {"scale": 4}}
    job = upscale_core.submit_job(JobRequest.model_validate(body), ClientKind.UI, None)
    assert job.route.model_id == "test-upscaler"
    leased = lease(upscale_core, worker_id)
    assert (leased.capability, [item.sha256 for item in leased.inputs], leased.params.scale) == ("upscale", [source], 4.0)
    made = complete(upscale_core, worker_id, leased, PNG + b"large")
    provenance = upscale_core.get_asset(made).provenance
    assert [(parent.sha256, parent.role) for parent in provenance.parents] == [(source, "start")]
    assert (provenance.params.scale, provenance.params.resolution, provenance.params.quality) == (4.0, None, None)


def test_an_upscale_of_a_clip_sends_the_clip_itself_not_its_last_frame(upscale_core):
    def no_frames(*_args, **_kwargs):
        raise AssertionError("an upscale makes no last frame")

    upscale_core._frame_maker = no_frames
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_up"], health={"state": "ready"})
    worker_id = upscale_core.register_worker(registration, upscale_core.enrollment_token).worker_id
    source = upscale_core.add_asset(stage(upscale_core, MP4), "video/mp4", DataClass.PRIVATE).sha256
    body = {"capability": "upscale", "prompt": "upscale", "inputs": [{"sha256": source, "role": "start"}]}
    upscale_core.submit_job(JobRequest.model_validate(body), ClientKind.UI, None)
    leased = lease(upscale_core, worker_id)
    assert [(item.sha256, item.media_type) for item in leased.inputs] == [(source, "video/mp4")]


@pytest.mark.parametrize(
    ("fields", "detail"),
    [
        ({}, "An upscale job needs the image or clip to enlarge, as one input with the role start."),
        ({"loras": [{"id": "some-lora"}]}, "An upscale job takes no LoRAs."),
    ],
)
def test_an_upscale_without_its_input_or_with_loras_is_refused(upscale_client, fields, detail):
    inputs = [] if not fields else [{"sha256": upload(upscale_client, PNG), "role": "start"}]
    response = upscale_client.post(f"{API}/estimate", json={"capability": "upscale", "prompt": "upscale", "inputs": inputs, **fields})
    assert assert_problem(response, 422).detail == detail


# ---------------------------------------------------------------------- tier best ends with an upscale (#147, part 2)


def best(**fields) -> JobRequest:
    return JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse", "quality": "best", **fields})


@pytest.fixture
def both_worker(upscale_core):
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_image", "test_up"], health={"state": "ready"})
    return upscale_core.register_worker(registration, upscale_core.enrollment_token).worker_id


def test_best_renders_then_upscales_the_render_and_returns_the_upscale(upscale_core, both_worker):
    job = upscale_core.submit_job(best(), ClientKind.UI, None)
    assert (job.route.model_id, job.step, job.variation, job.state) == ("test-upscaler", "upscale", 1, "queued")
    jobs = steps(upscale_core, job)
    assert [(item.step, item.variation, item.request.capability) for item in jobs] == [("render", 0, "t2i"), ("upscale", 1, "upscale")]
    render = lease(upscale_core, both_worker)
    assert render.job_id == jobs[0].id
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_up"], health={"state": "ready"})
    other = upscale_core.register_worker(registration, upscale_core.enrollment_token).worker_id
    assert lease(upscale_core, other) is None  # the upscale waits for the render
    rendered = complete(upscale_core, both_worker, render, PNG)
    upscale = lease(upscale_core, both_worker)
    assert (upscale.job_id, [item.sha256 for item in upscale.inputs], upscale.params.scale) == (job.id, [rendered], 2.0)
    made = complete(upscale_core, both_worker, upscale, PNG + b"large")
    assert upscale_core.get_job(job.id).outputs == [made]
    assert [(parent.sha256, parent.role) for parent in upscale_core.get_asset(made).provenance.parents] == [(rendered, "start")]


def test_each_variation_of_best_gets_its_own_upscale_step(upscale_core, both_worker):
    job = upscale_core.submit_job(best(count=2), ClientKind.UI, None)
    jobs = steps(upscale_core, job)
    assert [(item.step, item.variation) for item in jobs] == [("render", 0), ("render", 1), ("upscale", 2), ("upscale", 3)]
    assert job.id == jobs[2].id
    needs = upscale_core.db.query("SELECT job_id, needs_job_id FROM job_needs")
    assert sorted((row["job_id"], row["needs_job_id"]) for row in needs) == sorted([(jobs[2].id, jobs[0].id), (jobs[3].id, jobs[1].id)])


@pytest.mark.parametrize(
    "fields",
    [{"quality": "balanced"}, {"params": {"resolution": "512x512"}}],
    ids=["another tier", "explicit resolution"],
)
def test_other_tiers_and_an_explicit_resolution_get_no_upscale_step(upscale_core, both_worker, fields):
    job = upscale_core.submit_job(best(**fields), ClientKind.UI, None)
    assert (job.route.model_id, job.step) == ("test-image", None)
    assert len(steps(upscale_core, job)) == 1


def test_best_without_an_upscaler_renders_alone_and_the_estimate_says_why(core):
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_image"], health={"state": "ready"})
    core.register_worker(registration, core.enrollment_token)
    job = core.submit_job(best(), ClientKind.UI, None)
    assert (job.route.model_id, job.step) == ("test-image", None)
    assert "upscale step: no upscaler can run here, so best renders without one" in core.estimate(best()).reasons


def test_the_estimate_of_best_names_the_upscale_step_and_its_unmeasured_time(upscale_core, both_worker):
    estimate = upscale_core.estimate(best(), tiers=True)
    assert estimate.route.model_id == "test-image"
    assert "upscale step: best ends with test-upscaler bf16 at x2" in estimate.reasons
    assert "upscale step: its time is not measured, so the ETA covers the render only" in estimate.reasons
    by_tier = {tier.quality: tier for tier in estimate.tiers}
    assert any(reason.startswith("upscale step:") for reason in by_tier["best"].reasons)
    assert not any(reason.startswith("upscale step:") for reason in by_tier["balanced"].reasons)


def test_a_failed_render_fails_its_upscale_step_with_the_renders_ways_out(upscale_core, both_worker):
    job = upscale_core.submit_job(best(), ClientKind.UI, None)
    render = lease(upscale_core, both_worker)
    error = {"code": "oom", "message": "Out of VRAM at step 2.", "retryable": False}
    upscale_core.fail_job(both_worker, render.job_id, JobFailure(lease_id=render.lease_id, error=error))
    failed = upscale_core.get_job(job.id)
    assert (failed.state, failed.error.code) == (JobState.FAILED, RECIPE_STEP_FAILED)
    assert failed.error.message == "Step render failed (oom: Out of VRAM at step 2.), so step upscale, which uses its output, did not run."
    assert "Retry as Balanced" in [alternative.label for alternative in failed.error.alternatives]


def test_an_upscale_step_out_of_memory_offers_the_renders_ways_out(upscale_core, both_worker):
    job = upscale_core.submit_job(best(), ClientKind.UI, None)
    complete(upscale_core, both_worker, lease(upscale_core, both_worker), PNG)
    upscale = lease(upscale_core, both_worker)
    error = {"code": "oom", "message": "Out of VRAM.", "retryable": False}
    upscale_core.fail_job(both_worker, upscale.job_id, JobFailure(lease_id=upscale.lease_id, error=error))
    labels = [alternative.label for alternative in upscale_core.get_job(job.id).error.alternatives]
    assert "Retry as Balanced" in labels
    assert not any("Upscaler" in label for label in labels)


def png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height)).save(buffer, format="PNG")
    return buffer.getvalue()


def started(core, worker_id, job) -> None:
    report(core, worker_id, job.job_id, job.lease_id, {"kind": "log", "data": {"message": "started"}})


def test_the_estimate_reads_a_busy_workers_model_from_the_job_it_runs(upscale_core, both_worker):
    balanced = JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse"})
    assert "runtime: the worker on local holds no model, so it loads test-image bf16 first" in " ".join(
        upscale_core.estimate(balanced).reasons
    )
    started(upscale_core, both_worker, lease_or_submit(upscale_core, both_worker, balanced))
    # The heartbeat still reports no model (Wan2GP mid-load); the running job says what the worker holds next.
    assert "runtime: the worker on local holds test_image bf16, so no model load" in upscale_core.estimate(balanced).reasons


def lease_or_submit(core, worker_id, request):
    core.submit_job(request, ClientKind.UI, None)
    return lease(core, worker_id)


def test_the_estimate_of_best_scales_the_latest_upscale_on_this_pc(upscale_core, both_worker, clock):
    upscale_core.submit_job(best(), ClientKind.UI, None)
    complete(upscale_core, both_worker, lease(upscale_core, both_worker), PNG)
    upscale = lease(upscale_core, both_worker)
    started(upscale_core, both_worker, upscale)
    clock.advance(30)
    complete(upscale_core, both_worker, upscale, png(100, 100))  # 10,000 output pixels in about 30 s

    estimate = upscale_core.estimate(best())
    width, height = (int(side) for side in estimate.params.resolution.split("x"))
    expected = 30 * (width * height * 4) / 10_000  # x2: four times the render's pixels
    reason = next(reason for reason in estimate.reasons if reason.startswith("upscale step: runtime: about"))
    assert reason == f"upscale step: runtime: about {expected:.0f} s, scaled by output size from the latest image upscale on local (30 s)"
    assert "upscale step: runtime: unknown until calibrated" not in estimate.reasons  # the measurement replaces it
    queued = upscale_core.submit_job(best(), ClientKind.UI, None)  # the upscale step carries the time as well
    assert queued.eta_seconds == pytest.approx(expected, rel=0.01)
