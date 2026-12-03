"""Running recipes (#12) on the Core without HTTP: one job per step, graph order, provenance chaining, failure and cancel.

`test_e2e_recipes.py` runs the bundled sample recipe end to end with the mock engine, over HTTP and MCP.
"""

from __future__ import annotations

import asyncio

import pytest
from conftest import PNG, mark_installed, stage

from cinewright.api.schemas import (
    ClientKind,
    Heartbeat,
    InputRole,
    JobCompletion,
    JobFailure,
    JobRequest,
    JobState,
    LeaseRequest,
    Provenance,
    RecipeRef,
    WorkerRegistration,
)
from cinewright.core.errors import Invalid, NotFound
from cinewright.core.scheduler import RECIPE_STEP_FAILED

RECIPE = """
schema: cinewright.recipe/1
id: still-and-variant
version: 1
name: Still and variant
parameters:
  style: {default: watercolor}
steps:
  - id: still
    capability: t2i
    params: {steps: 2}
  - id: variant
    capability: i2i
    prompt: "{prompt}, {style}"
    inputs: [{step: still, role: start}]
"""


@pytest.fixture
def worker(core):
    (core.paths.recipes_dir / "still-and-variant.yaml").write_text(RECIPE, encoding="utf-8")
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_image"], health={"state": "ready"})
    return core.register_worker(registration, core.enrollment_token).worker_id


def run_request(**fields) -> JobRequest:
    body = {"capability": "i2i", "prompt": "a lighthouse", "recipe": {"id": "still-and-variant", "version": 1}, **fields}
    return JobRequest.model_validate(body)


def lease(core, worker_id):
    granted = asyncio.run(core.lease(worker_id, LeaseRequest(wait_seconds=0)))
    return granted.job if granted is not None else None


def complete(core, worker_id, job, data: bytes) -> str:
    sha256 = core.store_output(worker_id, job.job_id, "image.png", "image/png", stage(core, data)).sha256
    outputs = [{"sha256": sha256, "media_type": "image/png", "name": "image.png"}]
    core.complete_job(worker_id, job.job_id, JobCompletion(lease_id=job.lease_id, outputs=outputs))
    return sha256


def steps(core, job):
    return sorted(core.list_jobs(None, None, 10, generation_id=job.generation_id).items, key=lambda item: item.variation)


def own_provenance(core, job_id: str) -> Provenance:
    row = core.db.query_one("SELECT provenance FROM job_outputs WHERE job_id = ?", (job_id,))
    return Provenance.model_validate_json(row["provenance"])


def test_a_recipe_runs_its_steps_in_graph_order_and_chains_their_provenance(core, worker):
    ref = {"id": "still-and-variant", "version": 1, "params": {"style": "ink"}}
    job = core.submit_job(run_request(params={"seed": 100}, recipe=ref), ClientKind.UI, None)
    still, variant = steps(core, job)
    assert job.id == variant.id  # the response is the output step's job
    assert [(s.step, s.variation, s.generation_id) for s in (still, variant)] == [("still", 0, still.id), ("variant", 1, still.id)]
    assert variant.recipe == RecipeRef(id="still-and-variant", version=1, params={"style": "ink"}) == still.recipe
    assert variant.request.recipe is None  # a step's own request is a plain request
    assert (still.request.capability, still.request.params.steps, variant.request.prompt) == ("t2i", 2, "a lighthouse, ink")
    assert variant.request.inputs == []  # its start image is the still's output, which does not exist yet

    first = lease(core, worker)
    assert first.job_id == still.id
    other = core.register_worker(
        WorkerRegistration(host_id="local", engine="wan2gp", models=["test_image"], health={"state": "ready"}), core.enrollment_token
    ).worker_id
    assert lease(core, other) is None  # the variant waits for the still, although a second worker is free
    keyframe = complete(core, worker, first, PNG + b"still")
    waiting = core.get_job(variant.id)
    assert [(item.sha256, item.role) for item in waiting.request.inputs] == [(keyframe, InputRole.START)]

    second = lease(core, worker)
    assert second.job_id == variant.id
    result = complete(core, worker, second, PNG + b"variant")
    assert core.get_job(job.id).state == JobState.SUCCEEDED
    assert core.get_job(job.id).outputs == [result]

    seeds = {row["id"]: row["seed"] for row in core.db.query("SELECT id, seed FROM jobs")}
    assert (seeds[still.id], seeds[variant.id]) == (100, 101)  # step i runs with the seed plus i
    made = own_provenance(core, variant.id)
    assert made.recipe == RecipeRef(id="still-and-variant", version=1, params={"style": "ink"})
    assert [(parent.sha256, parent.role) for parent in made.parents] == [(keyframe, InputRole.START)]
    assert (made.job_id, made.seed) == (variant.id, 101)
    assert own_provenance(core, still.id).recipe == made.recipe
    assert own_provenance(core, still.id).parents == []
    assert core.get_asset(result).provenance.parents[0].sha256 == keyframe


def test_a_failed_step_fails_the_steps_that_use_its_output(core, worker):
    job = core.submit_job(run_request(), ClientKind.UI, None)
    first = lease(core, worker)
    error = {"code": "engine_failed", "message": "It broke.", "retryable": False}
    core.fail_job(worker, first.job_id, JobFailure(lease_id=first.lease_id, error=error))
    failed = core.get_job(job.id)
    assert (failed.state, failed.error.code) == (JobState.FAILED, RECIPE_STEP_FAILED)
    assert failed.error.message == (
        "Step still of the recipe failed (engine_failed: It broke.), so step variant, which uses its output, did not run."
    )
    assert lease(core, worker) is None


def test_cancelling_a_step_cancels_the_steps_that_use_its_output(core, worker):
    job = core.submit_job(run_request(), ClientKind.UI, None)
    still, _ = steps(core, job)
    core.cancel_job(still.id)
    assert core.get_job(job.id).state == JobState.CANCELLED
    assert lease(core, worker) is None


def test_cancelling_the_generation_cancels_the_whole_run(core, worker):
    job = core.submit_job(run_request(), ClientKind.UI, None)
    core.cancel_generation(job.generation_id)
    assert {item.state for item in steps(core, job)} == {JobState.CANCELLED}


def test_a_remix_of_a_step_output_is_that_step_alone(core, worker):
    core.submit_job(run_request(), ClientKind.UI, None)
    first = lease(core, worker)
    keyframe = complete(core, worker, first, PNG + b"still")
    remix = core.remix_request(keyframe)
    assert (remix.recipe, remix.capability, remix.params.steps) == (None, "t2i", 2)


def test_the_estimate_adds_up_the_steps_and_names_them(core, worker):
    estimate = core.estimate(run_request())
    assert estimate.feasible and estimate.route.model_id == "test-image"
    assert estimate.tiers == [] and estimate.alternatives == []
    assert any(reason.startswith("step still: ") for reason in estimate.reasons)
    assert any(reason.startswith("step variant: ") for reason in estimate.reasons)
    assert estimate.cost_eur == 0


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"capability": "t2i"}, "Recipe still-and-variant makes i2i (its step variant); send capability i2i."),
        ({"count": 2}, "A recipe of several steps runs once per request; send count 1"),
        ({"loras": [{"id": "some-lora"}]}, "send no loras with a recipe"),
        ({"inputs": [{"sha256": "0" * 64, "role": "start"}]}, "takes inputs with the roles none; this request sends start"),
        ({"recipe": {"id": "still-and-variant", "version": 1, "params": {"speed": 2}}}, "has no parameter speed"),
        ({"prompt": "x" * 3990}, "Step variant of recipe still-and-variant"),
    ],
)
def test_requests_that_do_not_fit_the_recipe_are_refused(core, worker, fields, message):
    with pytest.raises(Invalid, match=message.replace("(", r"\(").replace(")", r"\)")):
        core.submit_job(run_request(**fields), ClientKind.UI, None)


def test_an_unknown_recipe_version_is_not_found(core, worker):
    with pytest.raises(NotFound, match="Recipe still-and-variant version 2 does not exist"):
        core.estimate(run_request(recipe={"id": "still-and-variant", "version": 2}))


def test_recipe_steps_ignore_the_model_a_worker_holds_while_a_plain_job_prefers_it(core, worker):
    """#12 against the tie of #170: the same recipe picks the same quantization whatever the worker holds."""
    mark_installed(core, ("test-image", "Q8_0"))
    registration = WorkerRegistration(
        host_id="local", engine="wan2gp", models=["test_image", "test_image_q8"], health={"state": "ready", "loaded_model": None}
    )
    holder = core.register_worker(registration, core.enrollment_token).worker_id
    core.heartbeat(holder, Heartbeat(health={"state": "ready", "loaded_model": {"engine_model": "test_image_q8", "quant": "Q8_0"}}))
    plain = core.submit_job(JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse"}), ClientKind.UI, None)
    assert plain.route.quant == "Q8_0"
    run = core.submit_job(run_request(), ClientKind.UI, None)
    assert [item.route.quant for item in steps(core, run)] == ["bf16", "bf16"]


def test_a_waiting_interactive_step_preempts_no_batch_job(core, worker):
    """A step that waits for another step is not leasable, so it must not stop a batch job on another worker."""
    other = core.register_worker(
        WorkerRegistration(host_id="local", engine="wan2gp", models=["test_image"], health={"state": "ready"}), core.enrollment_token
    ).worker_id
    batch = JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse", "priority": "batch"})
    core.submit_job(batch, ClientKind.UI, None)
    assert lease(core, other) is not None
    run = core.submit_job(run_request(), ClientKind.UI, None)  # interactive
    assert lease(core, worker).job_id == steps(core, run)[0].id  # the still runs; the variant waits for it
    assert core.heartbeat(other, Heartbeat(health={"state": "busy"})).preempt == []


def test_the_requests_model_pin_and_params_apply_to_the_output_step_where_it_names_none(core, worker):
    """#13: a preset (a one-step recipe) takes the Create form's settings; the step's own values win."""
    run = core.submit_job(run_request(model="test-image", params={"steps": 3, "seed": 5}), ClientKind.UI, None)
    still, variant = steps(core, run)
    assert (still.request.model, still.request.params.steps) == (None, 2)  # not the output step, and its own steps win
    assert (variant.request.model, variant.request.params.steps) == ("test-image", 3)


def one_step(core, recipe_id: str, step: str) -> None:
    lines = ["schema: cinewright.recipe/1", f"id: {recipe_id}", "version: 1", f"name: {recipe_id}", "steps:", f"  - {step}", ""]
    text = "\n".join(lines)
    (core.paths.recipes_dir / f"{recipe_id}.yaml").write_text(text, encoding="utf-8")


def test_a_one_step_recipe_takes_variations_with_consecutive_seeds(core, worker):
    one_step(core, "one", "{id: only, capability: t2i}")
    request = JobRequest.model_validate(
        {"capability": "t2i", "prompt": "a lighthouse", "recipe": {"id": "one", "version": 1}, "count": 3, "params": {"seed": 10}}
    )
    first = core.submit_job(request, ClientKind.UI, None)
    jobs = steps(core, first)
    assert [(job.step, job.variation) for job in jobs] == [("only", 0), ("only", 1), ("only", 2)]
    assert first.id == jobs[0].id
    seeds = {row["id"]: row["seed"] for row in core.db.query("SELECT id, seed FROM jobs")}
    assert [seeds[job.id] for job in jobs] == [10, 11, 12]


def test_a_pin_of_another_model_than_the_steps_own_is_refused(core, worker):
    one_step(core, "pinned", "{id: only, capability: t2i, model: test-image}")
    request = JobRequest.model_validate(
        {"capability": "t2i", "prompt": "a lighthouse", "recipe": {"id": "pinned", "version": 1}, "model": "test-video"}
    )
    with pytest.raises(Invalid, match="Step only of recipe pinned runs on test-image; pin no other model."):
        core.submit_job(request, ClientKind.UI, None)
