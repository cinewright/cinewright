"""Recipes end to end (#12): the bundled sample recipe runs with the mock engine over real HTTP and over MCP.

Running it twice with the same seed yields byte-identical outputs (the mock's output depends only on seed and resolution),
both runs list their outputs, each job's own provenance names that job, and every field of "reproducible" in #12 matches.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator

import anyio
import pytest
from conftest import mark_installed
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from test_e2e_mock import JOB_TIMEOUT_S, LiveCore, agent_token, mcp_http
from test_e2e_mock import live_core as live_core  # noqa: PLC0414 - the fixture, used by name

from cinewright.api.schemas import Job, JobState, Provenance
from cinewright_worker.__main__ import MOCK_STAND_IN_MODELS
from cinewright_worker.client import WorkerClient
from cinewright_worker.engines.mock import MockAdapter
from cinewright_worker.loop import WorkerLoop

API = "/api/v1"
RECIPE = {"id": "keyframe-to-clip", "version": 1}
SEED = 4242
REQUEST = {"capability": "i2v", "prompt": "A lighthouse on a cliff at dusk", "recipe": RECIPE, "params": {"seed": SEED}}


@pytest.fixture
def worker(live_core: LiveCore, tmp_path) -> Iterator[None]:
    mark_installed(live_core.core, ("z-image-turbo", "int8"), ("wan-2.2-i2v-14b", "int8"))
    loop = WorkerLoop(
        MockAdapter(models=MOCK_STAND_IN_MODELS, engine="wan2gp"),
        WorkerClient(live_core.url, timeout=10),
        live_core.enrollment_token,
        lease_wait=0.5,
        poll_interval=0.02,
        event_interval=0.05,
        work_dir=str(tmp_path),
    )
    thread = threading.Thread(target=loop.run, daemon=True, name="recipe-worker")
    thread.start()
    deadline = time.monotonic() + JOB_TIMEOUT_S
    while not live_core.core._online_workers():
        assert time.monotonic() < deadline, "the worker did not register"
        time.sleep(0.05)
    try:
        yield
    finally:
        loop.stop.set()
        thread.join(timeout=20)


def wait_for_end(live_core: LiveCore, job_id: str) -> Job:
    deadline = time.monotonic() + JOB_TIMEOUT_S
    while True:
        job = Job.model_validate(live_core.http.get(f"{API}/jobs/{job_id}").json())
        if job.state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED):
            return job
        assert time.monotonic() < deadline, job.state
        time.sleep(0.05)


def run_steps(live_core: LiveCore, job: Job) -> list[Job]:
    listed = live_core.http.get(f"{API}/jobs", params={"generation_id": job.generation_id}).json()["items"]
    return sorted((Job.model_validate(item) for item in listed), key=lambda item: item.variation)


def own_provenance(live_core: LiveCore, job_id: str) -> Provenance:
    row = live_core.core.db.query_one("SELECT provenance FROM job_outputs WHERE job_id = ?", (job_id,))
    return Provenance.model_validate_json(row["provenance"])


def reproducible(record: Provenance) -> tuple:
    """The fields that "reproducible" in #12 lists: recipe, model, quantization, file hashes, LoRAs, seed, parameters."""
    model = record.model
    assert model is not None and record.params is not None
    return (record.recipe, model.id, model.quant, model.file_sha256, record.loras, record.seed, record.params.model_dump())


def test_the_sample_recipe_runs_twice_over_http_with_identical_outputs(live_core: LiveCore, worker):
    listed = live_core.http.get(f"{API}/recipes").json()["items"]
    assert any((item["id"], item["version"]) == ("keyframe-to-clip", 1) for item in listed)
    runs = []
    for _ in range(2):
        response = live_core.http.post(f"{API}/jobs", json=REQUEST)
        assert response.status_code == 202, response.text
        job = wait_for_end(live_core, response.json()["id"])
        assert job.state == JobState.SUCCEEDED, job.error
        assert job.step == "clip" and job.outputs
        runs.append(run_steps(live_core, job))
    first, second = runs
    assert [step.step for step in first] == [step.step for step in second] == ["keyframe", "clip"]
    keyframe, clip = first
    assert clip.request.inputs[0].sha256 == keyframe.outputs[0]  # the clip starts on the keyframe
    for one, two in zip(first, second, strict=True):
        assert one.outputs == two.outputs  # byte-identical: the same hashes
        mine, theirs = own_provenance(live_core, one.id), own_provenance(live_core, two.id)
        assert (mine.job_id, theirs.job_id) == (one.id, two.id)  # each job's own record names that job
        assert reproducible(mine) == reproducible(theirs)
        assert mine.recipe.id == "keyframe-to-clip" and mine.recipe.version == 1
    assert own_provenance(live_core, clip.id).parents[0].sha256 == keyframe.outputs[0]
    assert (own_provenance(live_core, keyframe.id).seed, own_provenance(live_core, clip.id).seed) == (SEED, SEED + 1)


async def mcp_recipe(url: str, token: str) -> dict:
    seen: dict = {}
    async with (
        mcp_http(token) as http,
        streamable_http_client(f"{url}/mcp", http_client=http) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        recipes = await session.call_tool("list_recipes", {})
        assert not recipes.is_error, recipes.content
        seen["recipes"] = json.loads(recipes.content[0].text)
        submitted = await session.call_tool("submit", {"request": REQUEST})
        assert not submitted.is_error, submitted.content
        job_id = submitted.structured_content["job_id"]
        seen["job_ids"] = submitted.structured_content["job_ids"]
        deadline = time.monotonic() + JOB_TIMEOUT_S
        while True:
            status = await session.call_tool("job_status", {"job_id": job_id})
            assert not status.is_error, status.content
            if status.structured_content["state"] in ("succeeded", "failed", "cancelled"):
                break
            assert time.monotonic() < deadline, status.structured_content
            await anyio.sleep(0.05)
        seen["status"] = status.structured_content
    return seen


def test_an_mcp_agent_lists_and_runs_the_sample_recipe(live_core: LiveCore, worker):
    seen = anyio.run(mcp_recipe, live_core.url, agent_token(live_core.http))
    assert "keyframe-to-clip" in [item["id"] for item in seen["recipes"]["items"]]
    assert seen["status"]["state"] == "succeeded", seen["status"]
    assert seen["status"]["step"] == "clip" and seen["status"]["outputs"]
    steps = [live_core.http.get(f"{API}/jobs/{job_id}").json()["step"] for job_id in seen["job_ids"]]
    assert steps == ["keyframe", "clip"]  # in the recipe's order


def test_a_bundled_preset_is_listed_and_its_outputs_record_it(live_core: LiveCore, worker):
    listed = live_core.http.get(f"{API}/presets").json()["items"]
    noir = next(item for item in listed if item["id"] == "film-noir")
    assert (noir["recipe"]["id"], noir["recipe"]["version"], noir["runs_here"]) == ("film-noir", 1, True)
    request = {"capability": "t2i", "prompt": "A harbour at night", "recipe": noir["recipe"], "count": 2}
    response = live_core.http.post(f"{API}/jobs", json=request)
    assert response.status_code == 202, response.text
    first = Job.model_validate(response.json())
    jobs = run_steps(live_core, first)
    assert len(jobs) == 2
    for job in jobs:
        ended = wait_for_end(live_core, job.id)
        assert ended.state == JobState.SUCCEEDED, ended.error
        for sha256 in ended.outputs:
            record = Provenance.model_validate(live_core.http.get(f"{API}/assets/{sha256}/provenance").json())
            assert (record.recipe.id, record.recipe.version) == ("film-noir", 1)
