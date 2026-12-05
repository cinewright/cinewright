"""Likeness checks (#14): the local vision-language model rates how closely images show a cast entry.

The scorer is a fake or the mock engine's `MockScorer`; tests never run a vision-language model.
"""

from __future__ import annotations

import pytest
from conftest import API, PNG, assert_problem, mark_installed, stage
from fastapi.testclient import TestClient
from test_quality_loop import llama_scorer, scorer_core  # noqa: F401 - the fixture, used by name
from test_recipe_runs import lease
from test_worker_loop import FakeCore, make_job, start_loop, wait_closed

from cinewright.api.schemas import (
    Capability,
    CastCreate,
    DataClass,
    InputRole,
    JobCompletion,
    JobState,
    LikenessRequest,
    WorkerRegistration,
)
from cinewright.app import create_app
from cinewright.core.core import Core
from cinewright.core.errors import Conflict, Invalid
from cinewright_worker.engines.mock import render_png
from cinewright_worker.scoring import MockScorer, ScorerError

QWEN = ("qwen-3.5-4b", "Q8_0")


def image(core: Core, seed: int) -> str:
    return core.add_asset(stage(core, render_png(seed, 8, 8)), "image/png", DataClass.PRIVATE).sha256


def entry(core: Core, references: list[str]) -> str:
    return core.create_cast(CastCreate(kind="fictional", name="Rook", references=references)).id


def register(core: Core, scorer: str | None) -> str:
    fields = {"host_id": "local", "engine": "wan2gp", "models": ["test_image"], "health": {"state": "ready"}}
    if scorer is not None:
        fields["scorer"] = scorer
    return core.register_worker(WorkerRegistration(**fields), core.enrollment_token).worker_id


@pytest.fixture
def likeness_core(scorer_core: Core, tmp_path, monkeypatch) -> Core:  # noqa: F811 - the fixture of test_quality_loop
    monkeypatch.setattr(scorer_core.engines["llamacpp"].provisioner, "ready_root", lambda: tmp_path / "llama")
    monkeypatch.setattr(scorer_core.ffmpeg, "path", lambda: None)
    mark_installed(scorer_core, QWEN)
    return scorer_core


def test_a_likeness_check_needs_the_local_vision_language_model(scorer_core: Core):  # noqa: F811
    cast_id = entry(scorer_core, [image(scorer_core, 1)])
    with pytest.raises(Conflict, match="install Qwen3.5"):
        scorer_core.check_likeness(cast_id, LikenessRequest(candidates=[image(scorer_core, 2)]))


def test_a_scoring_worker_rates_the_candidates_against_the_references_and_the_scores_are_kept(likeness_core: Core):
    core = likeness_core
    refs = [image(core, seed) for seed in (1, 2, 3, 4, 5)]
    candidates = [image(core, 10), image(core, 11)]
    cast_id = entry(core, refs)
    job = core.check_likeness(cast_id, LikenessRequest(candidates=candidates))
    assert job.request.capability == "understand" and job.state == JobState.QUEUED and job.route.host_id == "local"

    assert lease(core, register(core, None)) is None  # a worker without a scorer does not take it
    worker_id = register(core, "Qwen3.5 4B Q8_0")
    leased = lease(core, worker_id)
    assert leased is not None and leased.capability == "understand"
    roles = [(item.sha256, item.role) for item in leased.inputs]
    assert roles == [*((sha, InputRole.CANDIDATE) for sha in candidates), *((sha, InputRole.REFERENCE) for sha in refs[:4])]
    for item in leased.inputs:
        assert core.worker_input_path(worker_id, item.sha256).is_file()

    with pytest.raises(Invalid, match="2 image"):
        core.complete_job(worker_id, leased.job_id, JobCompletion(lease_id=leased.lease_id, likeness=[0.5]))
    core.complete_job(worker_id, leased.job_id, JobCompletion(lease_id=leased.lease_id, likeness=[0.25, 0.875]))
    done = core.get_job(leased.job_id)
    assert done.state == JobState.SUCCEEDED and done.outputs == []
    scores = core.cast_likeness(cast_id).items
    assert [(item.sha256, item.score) for item in scores] == [(candidates[1], 0.875), (candidates[0], 0.25)]
    assert scores[0].references == refs[:4] and scores[0].cast_version == 1 and scores[0].scorer == "Qwen3.5 4B Q8_0"


def test_the_api_queues_a_check_refuses_clips_and_lists_the_latest_scores(likeness_core: Core):
    core = likeness_core
    with TestClient(create_app(core), base_url="http://127.0.0.1:8737") as client:
        ref = client.post(f"{API}/assets", content=PNG, params={"data_class": "private"}, headers={"Content-Type": "image/png"}).json()
        cast_id = client.post(f"{API}/cast", json={"kind": "fictional", "name": "Rook", "references": [ref["sha256"]]}).json()["id"]
        clip = core.add_asset(stage(core, b"\x00\x00\x00\x18ftypmp42"), "video/mp4", DataClass.PRIVATE).sha256
        refused = client.post(f"{API}/cast/{cast_id}/likeness", json={"candidates": [clip]})
        assert "rates images only" in assert_problem(refused, 422).detail
        twice = client.post(f"{API}/cast/{cast_id}/likeness", json={"candidates": [ref["sha256"], ref["sha256"]]})
        assert_problem(twice, 422)
        queued = client.post(f"{API}/cast/{cast_id}/likeness", json={"candidates": [ref["sha256"]]})
        assert queued.status_code == 202, queued.text
        assert queued.json()["request"]["capability"] == "understand"
        assert client.get(f"{API}/cast/{cast_id}/likeness").json() == {"items": []}
        understand = client.post(f"{API}/jobs", json={"capability": "understand", "prompt": "rate"})
        assert "likeness check" in assert_problem(understand, 422).detail


def test_a_completion_carries_one_kind_of_result():
    JobCompletion(lease_id="l", likeness=[0.0, 1.0])
    with pytest.raises(ValueError, match="exactly one"):
        JobCompletion(lease_id="l", likeness=[0.5], measurements={"seconds_per_step": 1.0})
    with pytest.raises(ValueError, match="exactly one"):
        JobCompletion(lease_id="l")


def test_the_worker_rates_a_likeness_check_with_its_scorer(tmp_path):
    core = FakeCore()
    try:
        reference = core.add_input(render_png(1, 8, 8))
        same = reference
        other = core.add_input(render_png(2, 8, 8))
        job = make_job(inputs=[reference, other])
        inputs = [
            job.inputs[0].model_copy(update={"role": InputRole.REFERENCE}),
            job.inputs[1].model_copy(update={"role": InputRole.CANDIDATE}),
        ]
        candidates = [*inputs, inputs[0].model_copy(update={"role": InputRole.CANDIDATE})]
        job = job.model_copy(update={"capability": Capability.UNDERSTAND, "inputs": candidates})
        core.queue.append(job)
        _, thread, _ = start_loop(core, tmp_path, once=True, scorer=MockScorer())
        wait_closed(core, thread)
        assert core.failed == [] and core.uploads == {}
        scores = core.completed[0].likeness
        assert scores is not None and len(scores) == 2
        assert scores[1] == 1.0 and scores[0] < 0.9  # the reference itself is the same subject
        assert same == reference
    finally:
        core.shutdown()


def test_without_a_scorer_the_worker_fails_a_likeness_check(tmp_path):
    core = FakeCore()
    try:
        job = make_job().model_copy(update={"capability": Capability.UNDERSTAND})
        core.queue.append(job)
        _, thread, _ = start_loop(core, tmp_path, once=True)
        wait_closed(core, thread)
        assert core.failed[0].error.code == "scorer_unavailable"
    finally:
        core.shutdown()


def test_the_llama_cpp_scorer_shows_the_references_before_each_candidate(tmp_path):
    scorer = llama_scorer(tmp_path)
    refs = []
    for index in (1, 2):
        path = tmp_path / f"ref-{index}.png"
        path.write_text("digit:0", encoding="ascii")
        refs.append((str(path), "image/png"))
    candidate = tmp_path / "candidate.png"
    candidate.write_text("digit:8", encoding="ascii")
    scores = scorer.likeness(refs, [(str(candidate), "image/png")])
    assert scores == pytest.approx([(0.75 * 8 + 0.25 * 9) / 9])  # the candidate, shown last, is the one rated
    with pytest.raises(ScorerError, match="images only"):
        scorer.likeness(refs, [(str(candidate), "video/mp4")])
