"""Quality loop (#16): a job generates N candidates, a scorer on the worker rates them against the prompt, the best one stays.

The scorer is a fake here (fixed scores, or the mock engine's `MockScorer`), as tests never run a vision-language model.
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import anyio
import httpx
import pytest
from conftest import fake_detect, mark_installed, no_network, stage
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import ValidationError
from test_core_router import calibration, request, run, worker
from test_e2e_mock import JOB_TIMEOUT_S, LiveCore, agent_token, mcp_http
from test_e2e_mock import live_core as live_core  # noqa: PLC0414 - the fixture, used by name
from test_recipe_runs import lease
from test_worker_loop import FakeCore, make_job, start_loop, wait_closed

import cinewright.core.registry
from cinewright.api.schemas import CalibrationStatus, Job, JobCompletion, JobRequest, JobState, Provenance
from cinewright.core.core import Core, candidate_seeds, kept_seed
from cinewright.core.errors import Invalid
from cinewright.core.registry import Registry
from cinewright.core.router import WorkerInfo
from cinewright_worker.client import WorkerClient
from cinewright_worker.engines import MOCK_STAND_IN_MODELS
from cinewright_worker.engines.mock import MAX_SIDE, MockAdapter, fit_resolution, render_png
from cinewright_worker.loop import WorkerLoop
from cinewright_worker.scoring import Candidate, LlamaCppScorer, MockScorer, ScorerError, best, rating

API = "/api/v1"
MODEL, QUANT = "z-image-turbo", "int8"
SEED = 1000
PROMPT = "A lighthouse on a cliff at dusk"
SCORES = [0.2, 0.9, 0.5, 0.1]  # the second candidate wins


class FixedScorer:
    """Scores the candidates with fixed values and records what it was asked."""

    name = "fixed-test-scorer"

    def __init__(self, scores: Sequence[float] = SCORES, error: Exception | None = None) -> None:
        self.scores = list(scores)
        self.error = error
        self.calls: list[tuple[str, list[Candidate]]] = []

    def score(self, prompt: str, candidates: Sequence[Candidate]) -> list[float]:
        self.calls.append((prompt, list(candidates)))
        if self.error is not None:
            raise self.error
        return self.scores[: len(candidates)]


# ---------------------------------------------------------------------- contract and seeds


def test_candidates_are_one_to_four_and_not_with_a_recipe():
    assert request().candidates == 1
    assert request(candidates=4).candidates == 4
    for value in (0, 5):
        with pytest.raises(ValidationError):
            request(candidates=value)
    with pytest.raises(ValidationError, match="not available for a recipe"):
        JobRequest.model_validate(
            {"capability": "i2v", "prompt": PROMPT, "candidates": 2, "recipe": {"id": "keyframe-to-clip", "version": 1}}
        )


def test_candidate_seeds_step_past_the_other_variations():
    assert candidate_seeds(SEED, 1) == []
    assert candidate_seeds(SEED, 4) == [SEED, SEED + 4, SEED + 8, SEED + 12]
    variations = [set(candidate_seeds(SEED + variation, 4)) for variation in range(4)]
    assert len(set().union(*variations)) == 16  # no two candidates of four variations share a seed
    assert kept_seed(SEED, 4, 2) == SEED + 8
    assert kept_seed(SEED, 1, None) == SEED
    for candidates, candidate in ((4, None), (4, 4), (1, 1)):
        with pytest.raises(Invalid):
            kept_seed(SEED, candidates, candidate)


def test_best_takes_the_highest_score_and_the_first_of_a_tie():
    assert best(SCORES) == 1
    assert best([0.5, 0.7, 0.7]) == 1


# ---------------------------------------------------------------------- router


def scoring_worker(scorer: str | None = "fixed-test-scorer") -> WorkerInfo:
    plain = worker()
    return WorkerInfo(id=plain.id, host_id=plain.host_id, engine=plain.engine, models=plain.models, scorer=scorer)


def test_candidates_route_only_to_a_worker_that_scores():
    refused = run(request(candidates=4), workers=[scoring_worker(None)])
    assert not refused.feasible
    assert any("scores candidates" in reason for reason in refused.reasons)
    single = run(request(), workers=[scoring_worker(None)])
    assert single.feasible  # one candidate needs no scorer

    routed = run(request(candidates=4), workers=[scoring_worker()])
    assert routed.feasible
    assert "feasibility: the worker scores 4 candidates with fixed-test-scorer" in routed.reasons


def test_the_eta_counts_one_generation_per_candidate():
    calib = [calibration(CalibrationStatus.RUNS, seconds_per_step=2.5)]
    one = run(request(params={"steps": 6}), workers=[scoring_worker()], calib=calib)
    four = run(request(params={"steps": 6}, candidates=4), workers=[scoring_worker()], calib=calib)
    assert (one.eta_seconds, four.eta_seconds) == (15.0, 60.0)
    assert any("4 candidates" in reason and "scoring not included" in reason for reason in four.reasons)


# ---------------------------------------------------------------------- worker against a fake core


def test_the_worker_uploads_only_the_best_candidate_and_logs_every_score(tmp_path):
    core = FakeCore()
    try:
        scorer = FixedScorer()
        job = make_job(params={"steps": 2}, seed=SEED).model_copy(update={"candidate_seeds": candidate_seeds(SEED, 4)})
        core.queue.append(job)
        _, thread, _ = start_loop(core, tmp_path, once=True, scorer=scorer)
        wait_closed(core, thread)
        assert core.violations == [] and core.failed == []
        assert core.registrations[0].scorer == "fixed-test-scorer"
        prompt, rated = scorer.calls[0]
        assert prompt == "A lighthouse at dusk" and [c.seed for c in rated] == [SEED, SEED + 4, SEED + 8, SEED + 12]
        completion = core.completed[0]
        assert completion.candidate == 1
        assert list(core.uploads) == ["image.png"]  # one upload: the other candidates never reach the core
        assert core.uploads["image.png"][1] == render_png(SEED + 4, 256, 256)
        logs = [event.data for event in core.events if event.kind == "log"]
        assert [entry["score"] for entry in logs if "score" in entry] == SCORES
        summary = next(entry for entry in logs if "candidate_scores" in entry)
        assert (summary["candidate_scores"], summary["kept_candidate"], summary["scorer"]) == (SCORES, 1, "fixed-test-scorer")
        progress = [event.data for event in core.events if event.kind == "progress"]
        assert any(p["phase"].startswith("candidate 4/4") for p in progress) and progress[-1]["phase"] == "scoring"
        percents = [p["percent"] for p in progress]
        assert percents == sorted(percents)  # the candidates' shares add up instead of restarting at 0
        assert list(tmp_path.iterdir()) == []
    finally:
        core.shutdown()


@pytest.mark.parametrize(
    ("scorer", "code"),
    [
        (None, "scorer_unavailable"),
        (FixedScorer(error=ScorerError("the model is not installed", code="scorer_model_missing")), "scorer_model_missing"),
        (FixedScorer(error=RuntimeError("boom")), "scoring_failed"),
        (FixedScorer(scores=[0.5]), "scoring_failed"),  # fewer scores than candidates
    ],
)
def test_a_job_whose_candidates_cannot_be_scored_fails_without_outputs(tmp_path, scorer, code):
    core = FakeCore()
    try:
        core.queue.append(make_job(params={"steps": 1}).model_copy(update={"candidate_seeds": [1, 5]}))
        _, thread, _ = start_loop(core, tmp_path, once=True, scorer=scorer)
        wait_closed(core, thread)
        assert core.completed == [] and core.uploads == {}
        assert core.failed[0].error.code == code and not core.failed[0].error.retryable
    finally:
        core.shutdown()


def test_a_failed_candidate_fails_the_whole_job(tmp_path):
    core = FakeCore()
    try:
        scorer = FixedScorer()
        job = make_job(params={"steps": 2, "extra": {"mock_fail": "oom"}}).model_copy(update={"candidate_seeds": [1, 5, 9]})
        core.queue.append(job)
        _, thread, _ = start_loop(core, tmp_path, once=True, scorer=scorer)
        wait_closed(core, thread)
        assert core.failed[0].error.code == "oom" and scorer.calls == [] and core.uploads == {}
    finally:
        core.shutdown()


# ---------------------------------------------------------------------- core


def test_the_core_hands_out_candidate_seeds_and_records_the_kept_candidates_seed(core: Core, client):
    mark_installed(core, ("test-image", "bf16"))
    registered = client.post(
        f"{API}/worker/register",
        json={"host_id": "local", "engine": "wan2gp", "models": ["test_image"], "health": {"state": "ready"}, "scorer": "fake"},
        headers={"Authorization": f"Bearer {client.app.state.enrollment_token}"},
    )
    assert registered.status_code == 201, registered.text
    worker_id = registered.json()["worker_id"]
    assert core.db.query_one("SELECT scorer FROM workers WHERE id = ?", (worker_id,))["scorer"] == "fake"
    submitted = client.post(f"{API}/jobs", json={"capability": "t2i", "prompt": PROMPT, "candidates": 3, "params": {"seed": 7}})
    assert submitted.status_code == 202, submitted.text
    job = lease(core, worker_id)
    assert job.candidate_seeds == [7, 11, 15]

    sha256 = core.store_output(worker_id, job.job_id, "image.png", "image/png", stage(core, render_png(11, 4, 4))).sha256
    outputs = [{"sha256": sha256, "media_type": "image/png", "name": "image.png"}]
    with pytest.raises(Invalid, match="names the kept one"):
        core.complete_job(worker_id, job.job_id, JobCompletion(lease_id=job.lease_id, outputs=outputs))
    core.complete_job(worker_id, job.job_id, JobCompletion(lease_id=job.lease_id, outputs=outputs, candidate=1))
    provenance = Provenance.model_validate(client.get(f"{API}/assets/{sha256}/provenance").json())
    assert provenance.seed == 11


# ---------------------------------------------------------------------- end to end over MCP


@pytest.fixture
def scorer() -> FixedScorer:
    return FixedScorer()


@pytest.fixture
def scoring_mock_worker(live_core: LiveCore, tmp_path, scorer: FixedScorer) -> Iterator[None]:
    mark_installed(live_core.core, (MODEL, QUANT))
    loop = WorkerLoop(
        MockAdapter(models=MOCK_STAND_IN_MODELS, engine="wan2gp"),
        WorkerClient(live_core.url, timeout=10),
        live_core.enrollment_token,
        lease_wait=0.5,
        poll_interval=0.02,
        event_interval=0.05,
        work_dir=str(tmp_path),
        scorer=scorer,
    )
    thread = threading.Thread(target=loop.run, daemon=True, name="scoring-worker")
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


async def mcp_submit(url: str, token: str, job_request: dict) -> dict:
    async with (
        mcp_http(token) as http,
        streamable_http_client(f"{url}/mcp", http_client=http) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        submitted = await session.call_tool("submit", {"request": job_request})
        assert not submitted.is_error, submitted.content
        job_id = submitted.structured_content["job_id"]
        deadline = time.monotonic() + JOB_TIMEOUT_S
        while True:
            status = await session.call_tool("job_status", {"job_id": job_id})
            assert not status.is_error, status.content
            if status.structured_content["state"] in ("succeeded", "failed", "cancelled"):
                return {"job_id": job_id, **status.structured_content}
            assert time.monotonic() < deadline, status.structured_content
            await anyio.sleep(0.05)


def test_an_mcp_job_with_four_candidates_returns_the_best_scored_one(live_core: LiveCore, scoring_mock_worker, scorer):
    job_request = {"capability": "t2i", "prompt": PROMPT, "model": MODEL, "candidates": 4, "params": {"seed": SEED}}
    status = anyio.run(mcp_submit, live_core.url, agent_token(live_core.http), job_request)
    assert status["state"] == "succeeded", status
    job = Job.model_validate(live_core.http.get(f"{API}/jobs/{status['job_id']}").json())
    assert job.state == JobState.SUCCEEDED and job.request.candidates == 4
    assert len(job.outputs) == 1  # the best-scored candidate is the job's only output

    provenance = Provenance.model_validate(live_core.http.get(f"{API}/assets/{job.outputs[0]}/provenance").json())
    assert provenance.seed == SEED + 4  # the second candidate's seed
    content = live_core.http.get(f"{API}/assets/{job.outputs[0]}/content")
    assert content.content == render_png(SEED + 4, *fit_resolution(provenance.params.resolution, MAX_SIDE))
    assets = live_core.core.db.query("SELECT sha256 FROM assets")
    assert [row["sha256"] for row in assets] == job.outputs  # no asset for the other three

    rows = live_core.core.db.query("SELECT data FROM job_events WHERE job_id = ? AND kind = 'log' ORDER BY seq", (job.id,))
    logs = [json.loads(row["data"]) for row in rows]
    assert [entry["score"] for entry in logs if "score" in entry] == SCORES  # all four scores
    assert next(entry for entry in logs if "candidate_scores" in entry)["kept_candidate"] == 1
    assert [c.seed for c in scorer.calls[0][1]] == [SEED, SEED + 4, SEED + 8, SEED + 12]


def test_the_mock_scorer_is_deterministic(tmp_path):
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    first.write_bytes(render_png(1, 8, 8))
    second.write_bytes(render_png(2, 8, 8))
    candidates = [Candidate(0, 1, ((str(first), "image/png"),)), Candidate(1, 2, ((str(second), "image/png"),))]
    scores = MockScorer().score(PROMPT, candidates)
    assert scores == MockScorer().score("another prompt", candidates)
    assert all(0 <= score < 1 for score in scores) and scores[0] != scores[1]


# ---------------------------------------------------------------------- llama.cpp scorer (#16, part 2b)

FAKE_SERVER = Path(__file__).parent / "data" / "fake_llama_server.py"


def llama_scorer(tmp_path, mode: str = "logprobs") -> LlamaCppScorer:
    model, mmproj = tmp_path / "model.gguf", tmp_path / "mmproj.gguf"
    model.write_text(mode, encoding="utf-8")
    mmproj.write_bytes(b"projector")
    return LlamaCppScorer("Qwen3.5 4B Q8_0", [sys.executable, str(FAKE_SERVER)], str(model), str(mmproj), log_dir=str(tmp_path))


def image_candidates(tmp_path, digits: Sequence[int]) -> list[Candidate]:
    candidates = []
    for index, digit in enumerate(digits):
        path = tmp_path / f"candidate-{index}.png"
        path.write_text(f"digit:{digit}", encoding="ascii")
        candidates.append(Candidate(index, index * 4, ((str(path), "image/png"),)))
    return candidates


def test_the_llama_cpp_scorer_rates_each_candidate_with_the_expected_digit(tmp_path):
    scorer = llama_scorer(tmp_path)
    scores = scorer.score(PROMPT, image_candidates(tmp_path, [3, 8, 0]))
    # 75 % on the digit, 25 % on the next one, over 9.
    assert scores == pytest.approx([(0.75 * 3 + 0.25 * 4) / 9, (0.75 * 8 + 0.25 * 9) / 9, (0.25 * 1) / 9])
    assert best(scores) == 1
    assert scorer.needs_gpu and (tmp_path / "llama-server.log").is_file()


def test_without_log_probabilities_the_answered_digit_counts(tmp_path):
    assert llama_scorer(tmp_path, "text").score(PROMPT, image_candidates(tmp_path, [9, 2])) == pytest.approx([1.0, 2 / 9])


def test_an_answer_that_is_no_digit_fails_the_scoring():
    with pytest.raises(ScorerError, match="instead of a rating"):
        rating({"choices": [{"message": {"content": "The image shows a lighthouse."}}]})
    assert rating({"choices": [{"message": {"content": " 7"}}]}) == pytest.approx(7 / 9)


def test_a_server_that_stops_while_loading_fails_the_scoring(tmp_path):
    model, mmproj = tmp_path / "model.gguf", tmp_path / "mmproj.gguf"
    model.write_text("x")
    mmproj.write_text("x")
    scorer = LlamaCppScorer("broken", [sys.executable, "-c", "raise SystemExit(3)"], str(model), str(mmproj), log_dir=str(tmp_path))
    with pytest.raises(ScorerError, match="exit code 3"):
        scorer.score(PROMPT, image_candidates(tmp_path, [1]))


def test_the_worker_reads_the_scorer_the_core_configured(tmp_path):
    server, model, mmproj = (tmp_path / name for name in ("llama-server.exe", "m.gguf", "p.gguf"))
    for path in (server, model, mmproj):
        path.write_bytes(b"x")
    config = tmp_path / "scorer.json"
    config.write_text(
        json.dumps({"name": "Qwen3.5 9B Q4_K_M", "server": str(server), "model": str(model), "mmproj": str(mmproj), "ffmpeg": None})
    )
    scorer = LlamaCppScorer.from_config(str(config))
    assert scorer is not None and scorer.name == "Qwen3.5 9B Q4_K_M" and scorer.server == [str(server)]
    model.unlink()
    assert LlamaCppScorer.from_config(str(config)) is None  # a file went missing: no scorer rather than a broken one
    assert LlamaCppScorer.from_config(str(tmp_path / "absent.json")) is None


class ReleasingAdapter(MockAdapter):
    def __init__(self) -> None:
        super().__init__(step_seconds=0.002)
        self.released_before_scoring = False


class GpuScorer(FixedScorer):
    needs_gpu = True

    def __init__(self, adapter: ReleasingAdapter) -> None:
        super().__init__(scores=[0.1, 0.2])
        self.adapter = adapter

    def score(self, prompt, candidates):
        self.adapter.released_before_scoring = self.adapter.loaded is None
        return super().score(prompt, candidates)


def test_the_worker_frees_the_engines_model_before_a_gpu_scorer_runs(tmp_path):
    core = FakeCore()
    try:
        adapter = ReleasingAdapter()
        core.queue.append(make_job(params={"steps": 1}).model_copy(update={"candidate_seeds": [1, 5]}))
        _, thread, _ = start_loop(core, tmp_path, adapter=adapter, once=True, scorer=GpuScorer(adapter))
        wait_closed(core, thread)
        assert core.completed[0].candidate == 1
        assert adapter.released_before_scoring and adapter.releases
    finally:
        core.shutdown()


# ---------------------------------------------------------------------- the core's scorer configuration


@pytest.fixture
def scorer_core(config, registry_dir: Path, clock, tmp_path: Path) -> Iterator[Core]:
    """A test core whose registry also holds the bundled Qwen3.5 models and their projectors."""
    bundled = Path(cinewright.core.registry.DEFAULT_DIRECTORY)
    shared = tmp_path / "shared"
    shared.mkdir()
    for model_id in ("qwen-3.5-4b", "qwen-3.5-9b"):
        shutil.copy(bundled / f"{model_id}.yaml", registry_dir / f"{model_id}.yaml")
        shutil.copy(Path(cinewright.core.registry.DEFAULT_SHARED_DIRECTORY) / f"{model_id}-mmproj.yaml", shared)
    instance = Core(
        config,
        registry=Registry.load(registry_dir, shared_directory=shared),
        detect=fake_detect,
        clock=clock,
        download_transport=httpx.MockTransport(no_network),
    )
    yield instance
    instance.close()


def test_the_core_configures_the_largest_installed_scorer_once_llama_cpp_is_ready(scorer_core: Core, tmp_path, monkeypatch):
    core = scorer_core
    llama = core.engines["llamacpp"].provisioner
    monkeypatch.setattr(llama, "ready_root", lambda: tmp_path / "llama")
    monkeypatch.setattr(core.ffmpeg, "path", lambda: None)
    path = core.paths.engines_dir / "scorer.json"

    core._write_scorer_config()
    assert not path.exists()  # no scorer model installed

    mark_installed(core, ("qwen-3.5-4b", "Q8_0"), ("qwen-3.5-9b", "Q4_K_M"))
    core._write_scorer_config()
    config = json.loads(path.read_text(encoding="utf-8"))
    assert config["name"] == "Qwen3.5 9B Q4_K_M"  # 6.2 GB beats 4.6 GB
    assert config["server"] == str(tmp_path / "llama" / "llama-server.exe")
    assert config["model"].endswith("Qwen_Qwen3.5-9B-Q4_K_M.gguf") and config["mmproj"].endswith("mmproj-Qwen_Qwen3.5-9B-bf16.gguf")
    assert config["ffmpeg"] is None

    monkeypatch.setattr(llama, "ready_root", lambda: None)
    core._write_scorer_config()
    assert not path.exists()  # llama.cpp not ready: no scorer
