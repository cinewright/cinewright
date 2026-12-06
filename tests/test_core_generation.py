"""The core side of the generation path (#5): routing to installed quantizations, the prompt dialect and provenance.

The core runs on the bundled registry (the four MVP models) without a network; a worker registered on the core stands
in for the local Wan2GP worker, and installs are rows of `installed_models` (`mark_installed`), without files.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

import httpx
import pytest
from conftest import API, BASE_URL, PNG, fake_detect, mark_installed, no_network, stage
from fastapi.testclient import TestClient

from cinewright.api.schemas import (
    ClientKind,
    DataClass,
    JobCompletion,
    JobFailure,
    JobRequest,
    LeaseRequest,
    PromptDialect,
    Provenance,
    WorkerJob,
    WorkerRegistration,
)
from cinewright.app import create_app
from cinewright.core import dialect
from cinewright.core.core import Core, _merge_patch
from cinewright.core.errors import CoreError
from cinewright.core.registry import Registry

LTX, LTX_TYPE = "ltx-2.3-distilled-22b", "ltx2_22B_distilled"
PROMPT = "A lighthouse on a cliff at dusk, waves breaking below"


@pytest.fixture
def mvp(config, clock) -> Core:
    instance = Core(config, registry=Registry.load(), detect=fake_detect, clock=clock, download_transport=httpx.MockTransport(no_network))
    yield instance
    instance.close()


def register(core: Core, *models: str) -> str:
    registration = WorkerRegistration(
        host_id="local", engine="wan2gp", engine_version="38758d3", models=list(models), health={"state": "ready"}
    )
    return core.register_worker(registration, core.enrollment_token).worker_id


def submit(core: Core, **fields: Any) -> str:
    request = JobRequest.model_validate({"prompt": PROMPT, **fields})
    return core.submit_job(request, ClientKind.UI, None).id


def lease(core: Core, worker_id: str) -> WorkerJob:
    granted = asyncio.run(core.lease(worker_id, LeaseRequest(wait_seconds=0)))
    assert granted is not None
    return granted.job


def complete(core: Core, worker_id: str, job: WorkerJob, accepted_extra: list[str] | None = None) -> Provenance:
    """Upload a stand-in output, complete the job and return its provenance as the asset records it."""
    sha256 = core.store_output(worker_id, job.job_id, "out.png", "image/png", stage(core, PNG + job.job_id.encode())).sha256
    outputs = [{"sha256": sha256, "media_type": "image/png", "name": "out.png"}]
    core.complete_job(worker_id, job.job_id, JobCompletion(lease_id=job.lease_id, outputs=outputs, accepted_extra=accepted_extra))
    return core.get_asset(sha256).provenance


def expected_files(registry: Registry, model_id: str, quant: str, variant: str) -> list[str]:
    """The transformer files of the quantization, then the shared files of every required component with `variant`."""
    model = registry.get(model_id)
    transformer = next(q for q in model.quantizations if q.id == quant).files
    shared = [file for component in registry.requirements(model_id) for file in component.files if file.variant in (None, variant)]
    return [file.sha256 for file in transformer] + [file.sha256 for file in shared]


def test_an_i2v_job_routes_to_the_installed_int8_and_records_what_it_ran_with(mvp):
    mark_installed(mvp, (LTX, "int8"))
    worker_id = register(mvp, LTX_TYPE)
    image = mvp.add_asset(stage(mvp, PNG), "image/png", DataClass.PRIVATE).sha256
    extra = {"denoising_strength": 0.7, "flow_shift": 5}

    job_id = submit(mvp, capability="i2v", model=LTX, inputs=[{"sha256": image, "role": "start"}], params={"extra": extra})
    assert mvp.get_job(job_id).route.quant == "int8"  # although bf16 comes first in the registry
    job = lease(mvp, worker_id)
    assert (job.quant, job.engine_model) == ("int8", LTX_TYPE)

    # The worker passed one of the two extras on (Wan2GP resets denoising_strength without a control image) and names
    # a key the job does not have, which is not recorded.
    provenance = complete(mvp, worker_id, job, accepted_extra=["flow_shift", "guidance_phases"])

    assert provenance.model.quant == "int8"
    assert provenance.model.file_sha256 == expected_files(mvp.registry, LTX, "int8", "int8")
    int8_transformer = mvp.registry.get(LTX).quantizations[1].files[0].sha256
    assert provenance.model.file_sha256[0] == int8_transformer
    assert provenance.params.model_dump() == {
        "resolution": "1280x704",
        "steps": 8,
        "frames": 241,
        "fps": 24,
        "guidance": None,
        "scale": None,
        "audio": True,
        "grayscale": None,
        "extra": {"flow_shift": 5},
        "quality": "balanced",
        "aspect": None,
    }


def test_a_request_with_only_prompt_capability_quality_and_aspect_runs_and_records_tier_and_resolved_params(mvp):
    mark_installed(mvp, (LTX, "int8"))
    worker_id = register(mvp, LTX_TYPE)

    job_id = submit(mvp, capability="t2v", quality="draft", aspect="9:16")
    job = lease(mvp, worker_id)
    assert job.job_id == job_id and job.params.resolution == "512x960"  # the draft tier's 960x512, turned to 9:16
    provenance = complete(mvp, worker_id, job)
    assert provenance.params.model_dump() == {
        "resolution": "512x960",
        "steps": 8,
        "frames": 241,
        "fps": 24,
        "guidance": None,
        "scale": None,
        "audio": True,
        "grayscale": None,
        "extra": None,
        "quality": "draft",
        "aspect": "9:16",
    }


def test_explicit_params_win_over_tier_and_aspect(mvp):
    mark_installed(mvp, (LTX, "int8"))
    worker_id = register(mvp, LTX_TYPE)
    submit(mvp, capability="t2v", quality="best", aspect="1:1", params={"resolution": "832x448"})
    assert lease(mvp, worker_id).params.resolution == "832x448"


def test_estimate_with_tiers_returns_one_estimate_per_tier_with_its_parameters(mvp):
    mark_installed(mvp, (LTX, "int8"))
    register(mvp, LTX_TYPE)
    estimate = mvp.estimate(JobRequest(capability="t2v", prompt=PROMPT, aspect="16:9"), tiers=True)
    assert estimate.params.resolution == "1280x704"
    assert [(t.quality, t.feasible, t.params.resolution, t.params.steps) for t in estimate.tiers] == [
        ("draft", True, "960x512", 8),
        ("balanced", True, "1280x704", 8),
        ("best", True, "1920x1088", 8),
    ]
    assert mvp.estimate(JobRequest(capability="t2v", prompt=PROMPT)).tiers == []  # only when asked


def test_provenance_lists_the_shared_files_of_the_hosts_text_encoder_variant(mvp):
    mark_installed(mvp, ("z-image-turbo", "bf16"))
    mvp.db.execute("UPDATE hosts SET text_encoder_variant = 'bf16' WHERE id = 'local'")
    worker_id = register(mvp, "z_image")

    submit(mvp, capability="t2i", model="z-image-turbo")
    provenance = complete(mvp, worker_id, lease(mvp, worker_id))

    files = provenance.model.file_sha256
    assert files == expected_files(mvp.registry, "z-image-turbo", "bf16", "bf16")
    encoders = {file.variant: file.sha256 for c in mvp.registry.requirements("z-image-turbo") for file in c.files if file.variant}
    assert encoders["bf16"] in files and encoders["int8"] not in files


def test_a_job_leased_before_the_worker_restarted_after_a_switch_records_the_previous_variant(mvp, monkeypatch):
    mark_installed(mvp, ("z-image-turbo", "int8"))
    worker_id = register(mvp, "z_image")
    submit(mvp, capability="t2i", model="z-image-turbo")
    job = lease(mvp, worker_id)
    # The switch to bf16 ended while the job ran; the worker restarts only once the job ended (`worker_variant`).
    mvp.db.execute("UPDATE hosts SET text_encoder_variant = 'bf16' WHERE id = 'local'")
    monkeypatch.setattr(mvp.models, "_previous_variant", "int8")

    provenance = complete(mvp, worker_id, job)

    assert provenance.model.file_sha256 == expected_files(mvp.registry, "z-image-turbo", "int8", "int8")


def test_an_image_job_on_a_video_model_records_no_frames_or_fps(mvp):
    mark_installed(mvp, (LTX, "int8"))
    worker_id = register(mvp, LTX_TYPE)

    submit(mvp, capability="t2i", model=LTX, params={"steps": 6})
    provenance = complete(mvp, worker_id, lease(mvp, worker_id), accepted_extra=[])

    params = provenance.params
    assert (params.resolution, params.steps, params.frames, params.fps, params.extra) == ("1280x704", 6, None, None, {})


def test_the_prompt_is_translated_once_per_lease_and_natural_prompts_pass_unchanged(mvp, monkeypatch):
    mark_installed(mvp, ("z-image-turbo", "int8"))
    worker_id = register(mvp, "z_image")
    calls: list[tuple[str, str]] = []
    original = dialect.translate_prompt

    def counted(prompt, prompt_dialect):
        calls.append((prompt, prompt_dialect.style))
        return original(prompt, prompt_dialect)

    monkeypatch.setattr(dialect, "translate_prompt", counted)
    submit(mvp, capability="t2i", model="z-image-turbo")
    assert calls == []  # not at submission: the core translates when it hands the job to a worker

    job = lease(mvp, worker_id)

    assert job.prompt == PROMPT
    assert calls == [(PROMPT, "natural")]


def test_tags_prompts_pass_unchanged_until_the_first_tags_model():
    assert dialect.translate_prompt("a lighthouse, dusk", PromptDialect(style="tags")) == "a lighthouse, dusk"


def test_an_estimate_pinned_to_a_quantization_that_is_not_installed_names_it(mvp):
    mark_installed(mvp, (LTX, "int8"))
    register(mvp, LTX_TYPE)

    estimate = mvp.estimate(JobRequest.model_validate({"capability": "t2v", "prompt": PROMPT, "model": LTX, "quant": "bf16"}))

    assert not estimate.feasible
    assert estimate.reasons == [f"feasibility: {LTX} bf16 is not installed on local"]


def test_a_removal_waits_until_the_job_routed_to_the_quantization_is_queued(mvp, monkeypatch):
    mark_installed(mvp, (LTX, "int8"))
    register(mvp, LTX_TYPE)
    plan, refusals = mvp._plan, []

    def remove() -> None:
        try:
            mvp.remove_model(LTX, "int8")
        except CoreError as exc:
            refusals.append(exc)

    remover = threading.Thread(target=remove, daemon=True)

    def plan_then_remove(request: JobRequest):
        planned = plan(request)  # routed to int8, the job not yet queued
        remover.start()
        remover.join(timeout=0.3)
        assert remover.is_alive(), "the removal did not wait for the job to be queued"
        return planned

    monkeypatch.setattr(mvp, "_plan", plan_then_remove)
    job_id = submit(mvp, capability="t2v", model=LTX)
    remover.join(timeout=5)

    assert mvp.get_job(job_id).route.quant == "int8"
    assert [refusal.extensions.get("code") for refusal in refusals] == ["in_use"]  # the queued job needs it
    assert (LTX, "int8") in mvp.models.installed()


def test_a_t2i_estimate_with_every_mvp_model_installed_picks_z_image_turbo(mvp):
    models = mvp.registry.all()
    mark_installed(mvp, *((model.id, quant.id) for model in models for quant in model.quantizations))
    register(mvp, *{binding.model_type for model in models for binding in model.engines})

    estimate = mvp.estimate(JobRequest.model_validate({"capability": "t2i", "prompt": PROMPT}))

    assert estimate.feasible
    assert estimate.route.model_id == "z-image-turbo"
    # Not because the video models could not run it: LTX-2.3 comes first in registry order.
    for video_model in (LTX, "wan-2.2-t2v-14b"):
        assert mvp.estimate(JobRequest.model_validate({"capability": "t2i", "prompt": PROMPT, "model": video_model})).feasible


def test_an_asset_with_provenance_stored_in_the_0_0_1_format_still_loads(mvp):
    sha256 = "e" * 64
    # A record as release 0.0.1 stored it: no `params`, every field it knew.
    record = {
        "schema": "cinewright.provenance/1",
        "asset": {"sha256": sha256, "media_type": "image/png", "size_bytes": 1234},
        "model": {
            "id": "z-image-turbo",
            "name": "Z-Image Turbo 6B",
            "quant": "bf16",
            "engine": "wan2gp",
            "engine_version": "mock-1",
            "file_sha256": ["1ef8d2c0d15c5727c3e824d93e259669cdf292e9eb4f9deb9a8c56f7245a2fa0"],
        },
        "recipe": None,
        "prompt": "a lighthouse",
        "negative_prompt": None,
        "seed": 1234,
        "loras": [],
        "host": {"id": "local", "name": "Local", "kind": "local", "gpu": None},
        "created_at": "2026-11-22T12:00:00+00:00",
        "parents": [],
        "job_id": "0123456789abcdef0123456789abcdef",
        "client": {"kind": "ui", "agent": None},
    }
    mvp.db.execute(
        "INSERT INTO assets (sha256, media_type, size_bytes, data_class, job_id, provenance, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (sha256, "image/png", 1234, "private", None, json.dumps(record), "2026-11-22T12:00:00+00:00"),
    )

    with TestClient(create_app(mvp), base_url=BASE_URL) as client:
        response = client.get(f"{API}/assets/{sha256}")
        assert response.status_code == 200, response.text
        provenance = response.json()["provenance"]
        assert provenance["params"] is None and provenance["model"]["quant"] == "bf16" and provenance["seed"] == 1234
        assert client.get(f"{API}/assets/{sha256}/provenance").status_code == 200
        assert any(item["sha256"] == sha256 for item in client.get(f"{API}/assets").json()["items"])


def calibrate(core: Core, resolution: str, status: str, seconds_per_step: float | None = None) -> None:
    """Store a calibration row of LTX-2.3 int8 on the local host, as a calibration run would."""
    with core.db.transaction() as conn:
        conn.execute(
            "INSERT INTO calibration_results (host_id, model_id, quant, resolution, status, seconds_per_step, detail, engine, measured_at) "
            "VALUES ('local', ?, 'int8', ?, ?, ?, ?, 'wan2gp', '2026-12-02T00:00:00Z')",
            (LTX, resolution, status, seconds_per_step, f"ran out of the GPU's memory at {resolution}" if status == "wont_run" else None),
        )


def test_an_out_of_memory_failure_at_best_offers_retry_as_balanced_with_its_eta(mvp):
    mark_installed(mvp, (LTX, "int8"))
    worker_id = register(mvp, LTX_TYPE)
    calibrate(mvp, "1280x704", "runs", 12.5)
    calibrate(mvp, "960x512", "runs", 6.0)

    job_id = submit(mvp, capability="t2v", quality="best")
    job = lease(mvp, worker_id)
    error = {"code": "oom", "message": "Out of VRAM at step 3 of 8."}
    mvp.fail_job(worker_id, job.job_id, JobFailure(lease_id=job.lease_id, error=error))

    failed = mvp.get_job(job_id)
    assert failed.state == "failed"
    alternatives = failed.error.alternatives
    assert [(a.label, a.patch) for a in alternatives] == [
        ("Retry as Balanced", {"quality": "balanced"}),
        ("Retry as Draft", {"quality": "draft"}),
        ("Shorter clip: 113 frames", {"params": {"frames": 113}}),  # about half of 241 on the 17 + 8n grid
    ]
    assert (alternatives[0].eta_seconds, alternatives[0].params.resolution) == (100.0, "1280x704")
    assert alternatives[1].eta_seconds == 48.0
    # The patch applied to the request is a request that runs as is.
    retried = JobRequest.model_validate({**failed.request.model_dump(mode="json"), **alternatives[0].patch})
    assert mvp.estimate(retried).feasible


def test_an_infeasible_estimate_lists_local_alternatives_and_other_failures_none(mvp):
    mark_installed(mvp, (LTX, "int8"))
    worker_id = register(mvp, LTX_TYPE)
    calibrate(mvp, "1920x1088", "wont_run")
    calibrate(mvp, "1280x704", "runs", 12.5)

    best = mvp.estimate(JobRequest(capability="t2v", prompt=PROMPT, quality="best"))
    assert not best.feasible
    assert [a.label for a in best.alternatives][:1] == ["Retry as Balanced"]
    assert mvp.estimate(JobRequest(capability="t2v", prompt=PROMPT)).alternatives == []  # feasible: nothing to offer

    job_id = submit(mvp, capability="t2v")
    job = lease(mvp, worker_id)
    mvp.fail_job(worker_id, job.job_id, JobFailure(lease_id=job.lease_id, error={"code": "engine_failed", "message": "Broken."}))
    assert mvp.get_job(job_id).error.alternatives == []


def test_merge_patch_follows_rfc_7396():
    request = {"quality": "best", "params": {"frames": 241, "seed": 4}, "model": "x"}
    assert _merge_patch(request, {"params": {"frames": 121}, "model": None}) == {"quality": "best", "params": {"frames": 121, "seed": 4}}
