"""Sound with video (#149): `params.audio` routes to models whose clips carry a soundtrack, or to silent ones."""

from __future__ import annotations

import httpx
import pytest
from conftest import API, TEST_INSTALLED, TEST_MODELS, fake_detect, mark_installed, register_worker
from fastapi.testclient import TestClient
from test_core_router import request, run, worker

from cinewright.api.schemas import Capability, CapabilityList, EngineBinding, Estimate, License, Settings
from cinewright.app import create_app
from cinewright.core.core import Core
from cinewright.core.registry import DEFAULT_DIRECTORY, Registry
from cinewright.core.router import effective_params

US = Settings(country="US")  # the test video model's licence excludes the EU
SOUND_VIDEO = TEST_MODELS[1].model_copy(
    update={
        "id": "test-sound",
        "name": "Test Sound Video",
        "sound": True,
        "capabilities": [Capability.T2V],
        "preference": -1,  # Auto picks the silent model when the request leaves sound open
        "license": License(name="Test Open License", commercial_use=True),
        "engines": [EngineBinding(engine="wan2gp", model_type="test_sound", quant="bf16")],
    }
)
MODELS = [*TEST_MODELS, SOUND_VIDEO]
WORKER = worker(models=("test_image", "test_image_q8", "test_video", "test_sound"))


INSTALLED = frozenset((m.id, q.id) for m in MODELS for q in m.quantizations)


def route(**fields):
    return run(request(**fields), workers=[WORKER], settings=US, models=MODELS, installed=INSTALLED)


def test_audio_true_routes_to_a_model_with_sound():
    assert route(capability="t2v").route.model_id == "test-video"  # open: preference decides
    sound = route(capability="t2v", params={"audio": True})
    assert sound.route.model_id == "test-sound"


def test_audio_false_routes_to_a_silent_model():
    silent = route(capability="t2v", model="test-sound", params={"audio": False})
    assert not silent.feasible
    assert silent.reasons == ["feasibility: test-sound always adds sound to its clips"]
    assert route(capability="t2v", params={"audio": False}).route.model_id == "test-video"


def test_a_pinned_silent_model_says_why_it_cannot_make_sound():
    result = route(capability="t2v", model="test-video", params={"audio": True})
    assert result.reasons == ["feasibility: test-video makes clips without sound"]


def test_an_image_has_no_sound():
    result = route(params={"audio": True})
    assert not result.feasible
    assert result.reasons == ["feasibility: an image has no sound, so t2i cannot run with audio"]
    assert route(params={"audio": False}).feasible  # asking for no sound on an image asks for nothing


def test_the_parameters_say_what_the_clip_gets():
    assert effective_params(request(capability="t2v"), SOUND_VIDEO).audio is True
    assert effective_params(request(capability="t2v"), TEST_MODELS[1]).audio is False
    assert effective_params(request(), TEST_MODELS[0]).audio is None


def test_the_bundled_registry_makes_sound_with_ltx_only_and_offers_no_audio_capability():
    registry = Registry.load(DEFAULT_DIRECTORY)
    assert sorted(model.id for model in registry.all() if model.sound) == ["ltx-2.3-dev-22b", "ltx-2.3-distilled-22b"]
    assert not [model.id for model in registry.all() if Capability.AUDIO in model.capabilities]
    result = run(request(capability="audio"), workers=[WORKER], settings=US, models=registry.all())
    assert result.reasons == ["feasibility: no registry model offers audio"]


@pytest.fixture
def sound_core(config, registry_dir, clock):
    base = Registry.load(registry_dir)
    instance = Core(
        config,
        registry=Registry([*base.all(), SOUND_VIDEO], base.components()),
        detect=fake_detect,
        clock=clock,
        download_transport=httpx.MockTransport(lambda request: httpx.Response(404)),
    )
    mark_installed(instance, *TEST_INSTALLED, ("test-video", "bf16"), ("test-sound", "bf16"))
    yield instance
    instance.close()


@pytest.fixture
def sound_client(sound_core):
    with TestClient(create_app(sound_core), base_url="http://127.0.0.1:8737") as client:
        yield client


def test_capabilities_and_estimates_say_whether_a_clip_has_sound(sound_client):
    assert sound_client.patch(f"{API}/settings", json={"country": "US"}).status_code == 200
    register_worker(sound_client, models=("test_image", "test_video", "test_sound"))
    entries = CapabilityList.model_validate(sound_client.get(f"{API}/capabilities").json()).items
    assert {(entry.model_id, entry.capability, entry.sound) for entry in entries} >= {
        ("test-sound", Capability.T2V, True),
        ("test-video", Capability.T2V, False),
        ("test-image", Capability.T2I, False),
    }
    response = sound_client.post(f"{API}/estimate", json={"capability": "t2v", "prompt": "rain", "params": {"audio": True}})
    estimate = Estimate.model_validate(response.json())
    assert (estimate.route.model_id, estimate.params.audio) == ("test-sound", True)
    job = sound_client.post(f"{API}/jobs", json={"capability": "t2v", "prompt": "rain", "params": {"audio": True}})
    assert job.status_code == 202, job.text
    assert job.json()["request"]["params"]["audio"] is True
    image = sound_client.post(f"{API}/estimate", json={"capability": "t2i", "prompt": "rain", "params": {"audio": True}})
    assert Estimate.model_validate(image.json()).feasible is False


def test_a_preset_request_with_audio_runs_on_a_model_with_sound(sound_core, sound_client):
    assert sound_client.patch(f"{API}/settings", json={"country": "US"}).status_code == 200
    register_worker(sound_client, models=("test_image", "test_video", "test_sound"))
    text = "\n".join(
        [
            "schema: cinewright.recipe/1",
            "id: rain",
            "version: 1",
            "name: Rain",
            "preset: {category: effect}",
            "steps:",
            "  - {id: clip, capability: t2v, prompt: '{prompt}, heavy rain'}",
            "",
        ]
    )
    (sound_core.paths.recipes_dir / "rain.yaml").write_text(text, encoding="utf-8")
    body = {"capability": "t2v", "prompt": "a street", "params": {"audio": True}, "recipe": {"id": "rain", "version": 1}}
    estimate = Estimate.model_validate(sound_client.post(f"{API}/estimate", json=body).json())
    assert (estimate.route.model_id, estimate.params.audio) == ("test-sound", True)


def test_the_provenance_of_a_clip_says_whether_it_has_sound():
    from cinewright.api.schemas import Capability as Cap
    from cinewright.core.assets import provenance_params

    clip = effective_params(request(capability="t2v", params={"audio": True}), SOUND_VIDEO)
    assert provenance_params(clip, Cap.T2V, None).audio is True
    assert provenance_params(effective_params(request(capability="t2v"), TEST_MODELS[1]), Cap.T2V, None).audio is False
    assert provenance_params(effective_params(request(), TEST_MODELS[0]), Cap.T2I, None).audio is None
