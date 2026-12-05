"""LoRA training for cast entries (#15): the `lora_training` job, its trainer binding, the trained LoRA kept with its entry
and applied by later generation jobs.

The trainer is the mock engine registered as engine `musubi_tuner`; the generation engine is the mock as `wan2gp`. The
models here are fixtures. The issue's CI check runs over real HTTP with in-process worker loops: a training reports
progress and can be cancelled; a finished one keeps its LoRA with the entry and its family, and a following generation
job applies it and lists its hash in provenance.
"""

from __future__ import annotations

import asyncio
import hashlib
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from conftest import API, PNG, TEST_IMAGE, TEST_INSTALLED, assert_problem, fake_detect, mark_installed, stage
from fastapi.testclient import TestClient
from pydantic import ValidationError
from test_core_router import LOCAL, REMOTE

from cinewright.api.schemas import (
    Capability,
    DataClass,
    Heartbeat,
    JobCompletion,
    JobRequest,
    JobState,
    LeaseRequest,
    ModelDescriptor,
    Priority,
    Settings,
    WorkerRegistration,
)
from cinewright.app import create_app
from cinewright.config import Config
from cinewright.core import router, training
from cinewright.core.core import Core
from cinewright.core.registry import Registry
from cinewright.core.router import WorkerInfo
from cinewright_worker.client import WorkerClient
from cinewright_worker.engines.mock import MockAdapter, render_lora
from cinewright_worker.loop import WorkerLoop

TRAINER = "musubi_tuner"
TRAINABLE: dict[str, Any] = {
    **TEST_IMAGE,
    "id": "test-trainable",
    "name": "Test Trainable",
    "family": "Trainable",
    "capabilities": ["t2i", "lora_training"],
    "preference": -1,  # Auto prefers test-image unless the cast has a LoRA for this family
    "quantizations": TEST_IMAGE["quantizations"][:1],
    "engines": [
        {"engine": "wan2gp", "model_type": "test_trainable", "quant": "bf16"},
        {"engine": TRAINER, "model_type": "test_trainable_train", "quant": "bf16", "capabilities": ["lora_training"]},
    ],
    "lora_dir": "trainable",
    "training": {"resolution": "512x512", "steps": 6, "max_steps": 50, "rank": 8, "min_images": 2, "weight": 0.9},
}
US = Settings(country="US")


def trainable(**changes: Any) -> dict[str, Any]:
    return {**TRAINABLE, **changes}


@pytest.fixture
def tcore(config, registry_dir) -> Iterator[Core]:
    instance = trainable_core(config, registry_dir)
    yield instance
    instance.close()


@pytest.fixture
def tclient(tcore) -> Iterator[TestClient]:
    with TestClient(create_app(tcore), base_url="http://127.0.0.1:8737") as client:
        yield client


def upload(client: TestClient, data: bytes) -> str:
    response = client.post(f"{API}/assets", content=data, headers={"Content-Type": "image/png"})
    assert response.status_code == 201, response.text
    return response.json()["sha256"]


def entry(client: TestClient, images: int = 3, name: str = "Rook") -> dict[str, Any]:
    references = [upload(client, PNG + f"{name} {index}".encode()) for index in range(images)]
    made = client.post(f"{API}/cast", json={"kind": "fictional", "name": name, "references": references, "description": "a raven"})
    assert made.status_code == 201, made.text
    return made.json()


def register(core: Core, engine: str, *models: str) -> str:
    registration = WorkerRegistration(host_id="local", engine=engine, models=list(models), health={"state": "ready"})
    return core.register_worker(registration, core.enrollment_token).worker_id


def train_request(cast_id: str, **fields: Any) -> dict[str, Any]:
    return {"capability": "lora_training", "prompt": "rook, a raven", "cast": [cast_id], **fields}


def lease(core: Core, worker_id: str):
    granted = asyncio.run(core.lease(worker_id, LeaseRequest(wait_seconds=0)))
    assert granted is not None
    return granted.job


# ---------------------------------------------------------------------- registry


def test_a_model_offers_lora_training_with_a_training_block_a_lora_folder_and_a_trainer_binding():
    ModelDescriptor.model_validate(TRAINABLE)
    with pytest.raises(ValidationError, match="exactly when it has a training block"):
        ModelDescriptor.model_validate(trainable(training=None))
    with pytest.raises(ValidationError, match="takes LoRAs"):
        ModelDescriptor.model_validate(trainable(lora_dir=None))
    with pytest.raises(ValidationError, match="names a binding that serves it"):
        ModelDescriptor.model_validate(trainable(engines=TRAINABLE["engines"][:1]))
    with pytest.raises(ValidationError, match="also generates"):
        ModelDescriptor.model_validate(trainable(capabilities=["lora_training"]))
    with pytest.raises(ValidationError, match="which the model does not offer"):
        engines = [*TRAINABLE["engines"], {"engine": TRAINER, "model_type": "x", "quant": "bf16", "capabilities": ["t2v"]}]
        ModelDescriptor.model_validate(trainable(engines=engines))
    with pytest.raises(ValidationError, match="exceed max_steps"):
        ModelDescriptor.model_validate(trainable(training={**TRAINABLE["training"], "steps": 60}))


def test_a_binding_without_capabilities_serves_everything_but_training():
    model = ModelDescriptor.model_validate(TRAINABLE)
    generate, train = model.engines
    assert generate.serves(Capability.T2I) and not generate.serves(Capability.LORA_TRAINING)
    assert train.serves(Capability.LORA_TRAINING) and not train.serves(Capability.T2I)


# ---------------------------------------------------------------------- requests and routing


def test_a_training_names_one_entry_and_nothing_a_generation_carries(tclient):
    rook = entry(tclient)
    for body, detail in [
        (train_request(rook["id"]) | {"cast": []}, "exactly one cast entry"),
        (train_request(rook["id"]) | {"inputs": [{"sha256": rook["references"][0], "role": "start"}]}, "takes no inputs"),
        (train_request(rook["id"]) | {"count": 2}, "runs once"),
        ({"capability": "t2i", "prompt": "x", "training": {"steps": 5}}, "lora_training job only"),
    ]:
        assert detail in assert_problem(tclient.post(f"{API}/estimate", json=body), 422).detail


def test_a_training_routes_to_the_trainer_and_a_generation_never_does(tcore, tclient):
    rook = entry(tclient)
    register(tcore, TRAINER, "test_trainable_train")
    estimate = tclient.post(f"{API}/estimate", json=train_request(rook["id"])).json()
    assert estimate["feasible"] and estimate["route"]["engine"] == TRAINER and estimate["route"]["model_id"] == "test-trainable"
    assert estimate["tiers"] == [] and estimate["eta_seconds"] is None
    # Only the trainer is online: a generation on the trainable model finds no worker, although the trainer serves it.
    generation = tclient.post(f"{API}/estimate", json={"capability": "t2i", "prompt": "x", "model": "test-trainable"}).json()
    assert not generation["feasible"]
    assert "feasibility: no online worker on local serves wan2gp test_trainable" in generation["reasons"]


def test_a_training_needs_enough_images_and_steps_within_the_limit(tcore, tclient):
    register(tcore, TRAINER, "test_trainable_train")
    single = entry(tclient, images=1, name="Single")
    few = tclient.post(f"{API}/estimate", json=train_request(single["id"])).json()
    assert (
        "feasibility: training test-trainable needs at least 2 reference photos of the entry; it has 1 "
        "(images made with it count only once they are reference photos)"
    ) in few["reasons"]
    rook = entry(tclient)
    long = tclient.post(f"{API}/estimate", json=train_request(rook["id"], training={"steps": 51})).json()
    assert "feasibility: test-trainable trains at most 50 steps" in long["reasons"]


def test_a_training_runs_only_on_a_local_host():
    # A LoRA is kept where it is trained, so a remote host never takes a training, whatever data classes it accepts.
    model = ModelDescriptor.model_validate(TRAINABLE)
    req = JobRequest.model_validate(train_request("0" * 32))
    workers = [
        WorkerInfo(id=f"w-{host.id}", host_id=host.id, engine=TRAINER, models=frozenset({"test_trainable_train"}))
        for host in (LOCAL, REMOTE)
    ]
    plan = router.plan_training(req, DataClass.PUBLIC, [model], [REMOTE, LOCAL], workers, US, installed={}, references=3)
    assert plan.route is not None and plan.route.host_id == "local"
    assert "policy: a LoRA is trained where it is kept, on the local host, so remote-1 is excluded" not in plan.reasons
    remote_only = router.plan_training(req, DataClass.PUBLIC, [model], [REMOTE], workers, US, installed={}, references=3)
    assert remote_only.route is None
    assert "policy: a LoRA is trained where it is kept, on the local host, so remote-1 is excluded" in remote_only.reasons


# ---------------------------------------------------------------------- the job and its result


def trained(tcore: Core, tclient: TestClient, rook: dict[str, Any], **request: Any) -> tuple[str, bytes]:
    """Run a training through the core's worker protocol with the mock trainer's file; returns (job id, LoRA bytes)."""
    trainer = register(tcore, TRAINER, "test_trainable_train")
    submitted = tclient.post(f"{API}/jobs", json=train_request(rook["id"], **request))
    assert submitted.status_code == 202, submitted.text
    job = lease(tcore, trainer)
    assert job.capability == Capability.LORA_TRAINING and job.engine_model == "test_trainable_train"
    data = render_lora(job.seed, job.prompt, job.training.rank, ())
    sha256 = tcore.store_output(trainer, job.job_id, "lora.safetensors", "application/octet-stream", stage(tcore, data)).sha256
    outputs = [{"sha256": sha256, "media_type": "application/octet-stream", "name": "lora.safetensors"}]
    tcore.complete_job(trainer, job.job_id, JobCompletion(lease_id=job.lease_id, outputs=outputs))
    tcore.heartbeat(trainer, Heartbeat(health={"state": "ready"}))  # the trainer frees the GPU for the generation engine (#170)
    return job.job_id, data


def test_a_training_leases_every_reference_image_at_batch_priority(tcore, tclient):
    rook = entry(tclient, images=3)
    worker = register(tcore, TRAINER, "test_trainable_train")
    submitted = tclient.post(f"{API}/jobs", json=train_request(rook["id"], training={"steps": 12})).json()
    assert submitted["request"]["priority"] == Priority.BATCH
    job = lease(tcore, worker)
    assert [item.sha256 for item in job.inputs] == rook["references"]
    assert {item.role for item in job.inputs} == {"reference"}
    assert (job.training.steps, job.training.rank, job.training.resolution) == (12, 8, "512x512")
    assert job.loras == []
    assert job.prompt.startswith("rook, a raven")


def test_a_finished_training_keeps_its_lora_with_the_entry_and_not_in_the_library(tcore, tclient):
    rook = entry(tclient)
    job_id, data = trained(tcore, tclient, rook)
    job = tclient.get(f"{API}/jobs/{job_id}").json()
    assert job["state"] == JobState.SUCCEEDED and job["outputs"] == []
    sha256 = hashlib.sha256(data).hexdigest()
    loras = tclient.get(f"{API}/cast/{rook['id']}").json()["loras"]
    assert len(loras) == 1
    lora = loras[0]
    assert (lora["family"], lora["model_id"], lora["models"], lora["sha256"]) == ("Trainable", "test-trainable", ["test-trainable"], sha256)
    assert (lora["steps"], lora["rank"], lora["images"], lora["cast_version"], lora["weight"], lora["job_id"]) == (6, 8, 3, 1, 0.9, job_id)
    path = tcore.models.root / training.store_relative_path(tcore.registry.get("test-trainable"), rook["id"], sha256)
    assert path.read_bytes() == data and path.parent.name == "trainable"
    assert not tcore.blobs.exists(sha256)  # no Library asset
    assert sha256 not in [asset["sha256"] for asset in tclient.get(f"{API}/assets").json()["items"]]


def test_an_output_that_is_no_safetensors_file_fails_the_training(tcore, tclient):
    rook = entry(tclient)
    trainer = register(tcore, TRAINER, "test_trainable_train")
    tclient.post(f"{API}/jobs", json=train_request(rook["id"]))
    job = lease(tcore, trainer)
    sha256 = tcore.store_output(trainer, job.job_id, "lora.safetensors", "application/octet-stream", stage(tcore, PNG)).sha256
    outputs = [{"sha256": sha256, "media_type": "application/octet-stream", "name": "lora.safetensors"}]
    tcore.complete_job(trainer, job.job_id, JobCompletion(lease_id=job.lease_id, outputs=outputs))
    done = tclient.get(f"{API}/jobs/{job.job_id}").json()
    assert done["state"] == JobState.FAILED and "no LoRA" in done["error"]["message"]
    assert tclient.get(f"{API}/cast/{rook['id']}").json()["loras"] == []
    assert not tcore.blobs.exists(sha256)


def test_a_generation_with_the_entry_applies_its_lora_and_lists_its_hash(tcore, tclient):
    rook = entry(tclient)
    _, data = trained(tcore, tclient, rook)
    sha256 = hashlib.sha256(data).hexdigest()
    generator = register(tcore, "wan2gp", "test_image", "test_trainable")
    estimate = tclient.post(f"{API}/estimate", json={"capability": "t2i", "prompt": "rook on a fence", "cast": [rook["id"]]}).json()
    assert estimate["route"]["model_id"] == "test-trainable"  # before test-image, which Auto prefers otherwise
    assert "feasibility: the cast's trained LoRA fits test-trainable" in estimate["reasons"]
    submitted = tclient.post(f"{API}/jobs", json={"capability": "t2i", "prompt": "rook on a fence", "cast": [rook["id"]]}).json()
    job = lease(tcore, generator)
    name = training.store_relative_path(tcore.registry.get("test-trainable"), rook["id"], sha256).rsplit("/", 1)[1]
    assert [(lora.name, lora.sha256, lora.weight) for lora in job.loras] == [(name, sha256, 0.9)]
    output = tcore.store_output(generator, job.job_id, "image.png", "image/png", stage(tcore, PNG + b"out")).sha256
    tcore.complete_job(
        generator,
        job.job_id,
        JobCompletion(lease_id=job.lease_id, outputs=[{"sha256": output, "media_type": "image/png", "name": "image.png"}]),
    )
    provenance = tclient.get(f"{API}/assets/{output}/provenance").json()
    assert provenance["loras"] == [{"name": "Rook (trained)", "sha256": sha256, "weight": 0.9, "cast_id": rook["id"]}]
    assert provenance["cast"][0]["lora"] == sha256
    assert submitted["id"] == job.job_id


def test_cast_loras_false_runs_the_cast_without_its_lora(tcore, tclient):
    rook = entry(tclient)
    trained(tcore, tclient, rook)
    generator = register(tcore, "wan2gp", "test_image", "test_trainable")
    body = {"capability": "t2i", "prompt": "rook", "cast": [rook["id"]], "cast_loras": False}
    assert tclient.post(f"{API}/estimate", json=body).json()["route"]["model_id"] == "test-image"
    tclient.post(f"{API}/jobs", json=body | {"model": "test-trainable"})
    assert lease(tcore, generator).loras == []


def test_deleting_a_lora_or_its_entry_deletes_the_file(tcore, tclient):
    rook = entry(tclient)
    _, data = trained(tcore, tclient, rook)
    sha256 = hashlib.sha256(data).hexdigest()
    path = tcore.models.root / training.store_relative_path(tcore.registry.get("test-trainable"), rook["id"], sha256)
    lora_id = tclient.get(f"{API}/cast/{rook['id']}").json()["loras"][0]["id"]
    assert tclient.delete(f"{API}/cast/{rook['id']}/loras/{'0' * 32}").status_code == 404
    assert tclient.delete(f"{API}/cast/{rook['id']}/loras/{lora_id}").status_code == 204
    assert not path.exists() and tclient.get(f"{API}/cast/{rook['id']}").json()["loras"] == []
    _, data = trained(tcore, tclient, rook, params={"seed": 7})
    path = tcore.models.root / training.store_relative_path(
        tcore.registry.get("test-trainable"), rook["id"], hashlib.sha256(data).hexdigest()
    )
    assert path.exists()
    assert tclient.delete(f"{API}/cast/{rook['id']}").status_code == 204
    assert not path.exists()
    assert tcore.db.query("SELECT * FROM cast_loras") == []


def test_a_training_whose_entry_was_deleted_keeps_nothing(tcore, tclient):
    rook = entry(tclient)
    trainer = register(tcore, TRAINER, "test_trainable_train")
    tclient.post(f"{API}/jobs", json=train_request(rook["id"]))
    job = lease(tcore, trainer)
    data = render_lora(job.seed, job.prompt, 8, ())
    sha256 = tcore.store_output(trainer, job.job_id, "lora.safetensors", "application/octet-stream", stage(tcore, data)).sha256
    assert tclient.delete(f"{API}/cast/{rook['id']}").status_code == 204
    outputs = [{"sha256": sha256, "media_type": "application/octet-stream", "name": "lora.safetensors"}]
    tcore.complete_job(trainer, job.job_id, JobCompletion(lease_id=job.lease_id, outputs=outputs))
    done = tclient.get(f"{API}/jobs/{job.job_id}").json()
    assert done["state"] == JobState.FAILED and done["error"]["code"] == "cast_deleted"
    assert not list((tcore.models.root).rglob("cw-cast-*"))


def test_check_safetensors_refuses_broken_files(tmp_path):
    good = tmp_path / "good.safetensors"
    good.write_bytes(render_lora(1, "x", 4, ()))
    training.check_safetensors(good)
    for name, data in [
        ("short", b"abc"),
        ("huge", (2**40).to_bytes(8, "little") + b"{}"),
        ("list", (2).to_bytes(8, "little") + b"[]"),
        ("empty", (2).to_bytes(8, "little") + b"{}"),
        ("truncated", render_lora(1, "x", 4, ())[:-4]),
    ]:
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(training.TrainedFileError):
            training.check_safetensors(path)


# ---------------------------------------------------------------------- end to end over HTTP


def trainable_core(config: Config, registry_dir: Path) -> Core:
    base = Registry.load(registry_dir)
    core = Core(
        config,
        registry=Registry([*base.all(), ModelDescriptor.model_validate(TRAINABLE)], base.components()),
        detect=fake_detect,
        download_transport=httpx.MockTransport(lambda request: httpx.Response(404)),
    )
    mark_installed(core, *TEST_INSTALLED, ("test-trainable", "bf16"))
    core.update_settings(US)
    return core


class Live:
    def __init__(self, home: Path, registry_dir: Path) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        self.sock = sock
        port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.core = trainable_core(Config(home=home, port=port), registry_dir)
        self.app = create_app(self.core)
        self.server = uvicorn.Server(uvicorn.Config(self.app, log_config=None, lifespan="on", timeout_graceful_shutdown=2))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]}, daemon=True)
        self.http = httpx.Client(base_url=self.url, timeout=30, trust_env=False)

    def __enter__(self) -> Live:
        self.thread.start()
        deadline = time.monotonic() + 30
        while not self.server.started:
            assert self.thread.is_alive() and time.monotonic() < deadline
            time.sleep(0.05)
        return self

    def __exit__(self, *exc: object) -> None:
        self.http.close()
        self.server.should_exit = True
        self.thread.join(timeout=15)
        self.sock.close()
        self.core.close()

    def worker(self, adapter: MockAdapter, stop: threading.Event, work_dir: Path) -> threading.Thread:
        work_dir.mkdir(parents=True, exist_ok=True)
        loop = WorkerLoop(
            adapter,
            WorkerClient(self.url, timeout=10),
            self.app.state.enrollment_token,
            stop_event=stop,
            lease_wait=1.0,
            poll_interval=0.02,
            event_interval=0.05,
            heartbeat_interval=0.2,
            work_dir=str(work_dir),
        )
        thread = threading.Thread(target=loop.run, daemon=True)
        thread.start()
        return thread

    def wait(self, job_id: str, done: Any) -> dict[str, Any]:
        deadline = time.monotonic() + 60
        while True:
            job = self.http.get(f"{API}/jobs/{job_id}").json()
            if done(job):
                return job
            assert time.monotonic() < deadline, job
            time.sleep(0.05)


def test_ci_check_a_training_reports_progress_can_be_cancelled_and_its_lora_reaches_the_next_generation(home, registry_dir, tmp_path):
    stop = threading.Event()
    with Live(home, registry_dir) as live:
        tcore = live.core
        trainer = live.worker(MockAdapter(models=("test_trainable_train",), engine=TRAINER, step_seconds=0.1), stop, tmp_path / "t")
        generator = live.worker(MockAdapter(models=("test_image", "test_trainable"), engine="wan2gp"), stop, tmp_path / "g")
        try:
            references = []
            for index in range(3):
                response = live.http.post(f"{API}/assets", content=PNG + bytes([index]), headers={"Content-Type": "image/png"})
                assert response.status_code == 201, response.text
                references.append(response.json()["sha256"])
            rook = live.http.post(f"{API}/cast", json={"kind": "fictional", "name": "Rook", "references": references}).json()
            deadline = time.monotonic() + 30
            while len(tcore._online_workers()) < 2:
                assert time.monotonic() < deadline
                time.sleep(0.05)

            # Progress, then a cancel.
            cancelled = live.http.post(f"{API}/jobs", json=train_request(rook["id"], training={"steps": 40})).json()
            live.wait(cancelled["id"], lambda job: job["progress"] is not None and job["progress"]["phase"] == "training")
            assert live.http.post(f"{API}/jobs/{cancelled['id']}/cancel").status_code == 200
            assert live.wait(cancelled["id"], lambda job: job["state"] in ("cancelled", "failed", "succeeded"))["state"] == "cancelled"

            # A finished training keeps its LoRA; the next generation applies it.
            done = live.http.post(f"{API}/jobs", json=train_request(rook["id"], training={"steps": 4})).json()
            assert live.wait(done["id"], lambda job: job["state"] in ("cancelled", "failed", "succeeded"))["state"] == "succeeded"
            lora = live.http.get(f"{API}/cast/{rook['id']}").json()["loras"][0]
            generation = live.http.post(f"{API}/jobs", json={"capability": "t2i", "prompt": "rook", "cast": [rook["id"]]}).json()
            finished = live.wait(generation["id"], lambda job: job["state"] in ("cancelled", "failed", "succeeded"))
            assert finished["state"] == "succeeded", finished
            provenance = live.http.get(f"{API}/assets/{finished['outputs'][0]}/provenance").json()
            assert provenance["model"]["id"] == "test-trainable"
            assert [item["sha256"] for item in provenance["loras"]] == [lora["sha256"]]
        finally:
            stop.set()
            trainer.join(timeout=20)
            generator.join(timeout=20)


def test_job_request_keeps_training_out_of_other_capabilities():
    JobRequest.model_validate({"capability": "lora_training", "prompt": "x", "cast": ["0" * 32], "training": {"steps": 10, "rank": 16}})
    with pytest.raises(ValidationError):
        JobRequest.model_validate({"capability": "lora_training", "prompt": "x", "training": {"rank": 1}})
