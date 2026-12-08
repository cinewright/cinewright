"""End frames (#148): an i2v job may name an `end` input, which runs only on a model whose registry entry has `end_frame`."""

from __future__ import annotations

import httpx
import pytest
from conftest import API, PNG, TEST_INSTALLED, TEST_MODELS, assert_problem, fake_detect, mark_installed
from fastapi.testclient import TestClient
from test_core_router import request, run, worker
from test_recipe_runs import complete, lease

from cinewright.api.schemas import (
    Capability,
    CapabilityList,
    ClientKind,
    EngineBinding,
    JobRequest,
    License,
    Settings,
    WorkerRegistration,
)
from cinewright.app import create_app
from cinewright.core.core import Core
from cinewright.core.registry import DEFAULT_DIRECTORY, Registry

US = Settings(country="US")
OPEN = License(name="Test Open License", commercial_use=True)


def i2v_model(model_id: str, model_type: str, end_frame: bool, preference: int = 0):
    return TEST_MODELS[1].model_copy(
        update={
            "id": model_id,
            "name": model_id,
            "capabilities": [Capability.I2V],
            "end_frame": end_frame,
            "preference": preference,
            "license": OPEN,
            "engines": [EngineBinding(engine="wan2gp", model_type=model_type, quant="bf16")],
        }
    )


FRAMES = i2v_model("test-frames", "test_frames", True, preference=-1)  # Auto prefers the other one when it can choose
PLAIN = i2v_model("test-plain", "test_plain", False)
MODELS = [*TEST_MODELS, FRAMES, PLAIN]
INSTALLED = frozenset((m.id, q.id) for m in MODELS for q in m.quantizations)
WORKER = worker(models=("test_image", "test_video", "test_frames", "test_plain"))
START = {"sha256": "a" * 64, "role": "start"}
END = {"sha256": "b" * 64, "role": "end"}


def route(**fields):
    return run(request(capability="i2v", **fields), workers=[WORKER], settings=US, models=MODELS, installed=INSTALLED)


def test_an_end_frame_routes_to_a_model_that_takes_one():
    assert route(inputs=[START]).route.model_id == "test-plain"
    assert route(inputs=[START, END]).route.model_id == "test-frames"
    pinned = route(model="test-plain", inputs=[START, END])
    assert pinned.reasons == ["feasibility: test-plain takes no end frame"]


def test_the_bundled_registry_takes_end_frames_on_the_i2v_models():
    registry = Registry.load(DEFAULT_DIRECTORY)
    assert sorted(model.id for model in registry.all() if model.end_frame) == [
        "ltx-2.3-distilled-22b",
        "wan-2.1-fun-inp-14b",
        "wan-2.2-fun-inp-14b",
        "wan-2.2-i2v-14b",
    ]


@pytest.fixture
def frames_core(config, registry_dir, clock):
    base = Registry.load(registry_dir)
    instance = Core(
        config,
        registry=Registry([*base.all(), FRAMES, PLAIN], base.components()),
        detect=fake_detect,
        clock=clock,
        download_transport=httpx.MockTransport(lambda request: httpx.Response(404)),
    )
    mark_installed(instance, *TEST_INSTALLED, ("test-frames", "bf16"), ("test-plain", "bf16"))
    instance.update_settings(Settings(country="US"))
    yield instance
    instance.close()


@pytest.fixture
def frames_client(frames_core):
    with TestClient(create_app(frames_core), base_url="http://127.0.0.1:8737") as client:
        yield client


def upload(client, data: bytes) -> str:
    return client.post(f"{API}/assets", content=data, headers={"Content-Type": "image/png"}).json()["sha256"]


def test_an_end_frame_reaches_the_worker_after_the_start_frame(frames_core, frames_client):
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_frames", "test_plain"], health={"state": "ready"})
    worker_id = frames_core.register_worker(registration, frames_core.enrollment_token).worker_id
    start, end = upload(frames_client, PNG), upload(frames_client, PNG + b"end")
    body = {"capability": "i2v", "prompt": "a door opens", "inputs": [{"sha256": end, "role": "end"}, {"sha256": start, "role": "start"}]}
    job = frames_core.submit_job(JobRequest.model_validate(body), ClientKind.UI, None)
    assert job.route.model_id == "test-frames"
    leased = lease(frames_core, worker_id)
    assert [item.sha256 for item in leased.inputs] == [start, end]  # listed end first, sent start first
    made = complete(frames_core, worker_id, leased, PNG + b"clip")
    parents = {(parent.sha256, parent.role) for parent in frames_core.get_asset(made).provenance.parents}
    assert parents == {(start, "start"), (end, "end")}
    # The same image as start and end (a loop) is two inputs.
    loop = {**body, "inputs": [{"sha256": start, "role": "start"}, {"sha256": start, "role": "end"}]}
    frames_core.submit_job(JobRequest.model_validate(loop), ClientKind.UI, None)
    assert [item.sha256 for item in lease(frames_core, worker_id).inputs] == [start, start]


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        (
            {"capability": "i2v", "inputs": ["end"]},
            "An end frame needs a start image: the clip runs from the start image to the end frame.",
        ),
        ({"capability": "i2v", "inputs": ["start", "end", "end"]}, "A job takes at most one end input; name one asset with the role end."),
        ({"capability": "t2v", "inputs": ["end"]}, "Only image-to-video takes an end frame; t2v takes none."),
    ],
)
def test_end_frames_are_refused_where_they_make_no_clip(frames_client, body, detail):
    sha = upload(frames_client, PNG)
    inputs = [{"sha256": sha, "role": role} for role in body["inputs"]]
    response = frames_client.post(f"{API}/estimate", json={"capability": body["capability"], "prompt": "a door", "inputs": inputs})
    assert assert_problem(response, 422).detail == detail


def test_capabilities_say_which_i2v_models_take_an_end_frame(frames_client):
    entries = CapabilityList.model_validate(frames_client.get(f"{API}/capabilities").json()).items
    flags = {(entry.model_id, entry.capability): entry.end_frame for entry in entries}
    assert flags[("test-frames", Capability.I2V)] is True
    assert flags[("test-plain", Capability.I2V)] is False
    assert flags[("test-video", Capability.T2V)] is False
    experimental = {entry.model_id for entry in entries if entry.end_frame_experimental}
    assert "test-frames" in experimental and "test-plain" not in experimental  # its end frames never passed the QA (#241)
