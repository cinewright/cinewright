"""Presets (#13): one-step recipes marked as presets, listed with their models, and recipe import and export.

`test_recipe_runs.py` covers how a preset's request runs (the Create form's model pin, params and variations).
"""

from __future__ import annotations

import httpx
import pytest
import yaml
from conftest import API, PNG, TEST_INSTALLED, assert_problem, fake_detect, mark_installed, register_worker
from fastapi.testclient import TestClient
from test_loras import make_lora
from test_recipe_runs import complete, lease

from cinewright.api.schemas import (
    ClientKind,
    JobRequest,
    PresetCategory,
    PresetList,
    RecipeImported,
    WorkerRegistration,
)
from cinewright.app import create_app
from cinewright.core.core import Core, LibraryQuery
from cinewright.core.recipes import RecipeError, parse
from cinewright.core.registry import DEFAULT_DIRECTORY, Registry

STYLE_LORA = make_lora("test-style", "test", "test-style.safetensors")
OTHER_LORA = make_lora("test-other", "other", "test-other.safetensors")


def preset(recipe_id: str, step: str, *, category: str = "style", version: int = 1) -> str:
    lines = [
        "schema: cinewright.recipe/1",
        f"id: {recipe_id}",
        f"version: {version}",
        f"name: {recipe_id.title()}",
        "description: A test preset",
        "preset: {category: " + category + ", icon: brush}",
        "steps:",
        f"  - {step}",
        "",
    ]
    return "\n".join(lines)


@pytest.fixture
def core(config, registry_dir, clock):
    registry = Registry.load(registry_dir)
    folders = {"test-image": {"lora_dir": "test"}, "test-video": {"family": "other", "lora_dir": "other"}}
    models = [model.model_copy(update=folders[model.id]) for model in registry.all()]  # families that take LoRAs
    instance = Core(
        config,
        registry=Registry(models, registry.components(), [STYLE_LORA, OTHER_LORA]),
        detect=fake_detect,
        clock=clock,
        download_transport=httpx.MockTransport(lambda request: httpx.Response(404)),
    )
    mark_installed(instance, *TEST_INSTALLED)
    yield instance
    instance.close()


@pytest.fixture
def worker(core):
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_image"], health={"state": "ready"})
    return core.register_worker(registration, core.enrollment_token).worker_id


@pytest.fixture
def client(core):
    with TestClient(create_app(core), base_url="http://127.0.0.1:8737") as test_client:
        yield test_client


def presets(core) -> dict:
    return {item.id: item for item in core.list_presets().items}


def test_a_preset_lists_the_models_it_runs_with_and_whether_it_runs_here(core):
    folder = core.paths.recipes_dir
    (folder / "ink.yaml").write_text(preset("ink", "{id: look, capability: t2i, prompt: '{prompt}, ink'}"), encoding="utf-8")
    (folder / "styled.yaml").write_text(preset("styled", "{id: look, capability: t2i, loras: [{id: test-style}]}"), encoding="utf-8")
    (folder / "foreign.yaml").write_text(preset("foreign", "{id: look, capability: t2i, loras: [{id: test-other}]}"), encoding="utf-8")
    (folder / "clip.yaml").write_text(preset("clip", "{id: move, capability: t2v}", category="camera"), encoding="utf-8")
    listed = presets(core)
    ink = listed["ink"]
    assert (ink.category, ink.icon, ink.capability, ink.description) == (PresetCategory.STYLE, "brush", "t2i", "A test preset")
    assert (ink.models, ink.runs_here, ink.bundled, ink.needs_start_frame, ink.usage_count) == (["test-image"], True, False, False, 0)
    assert listed["styled"].models == ["test-image"] and listed["styled"].loras == ["test-style"]
    assert (listed["styled"].model_here, listed["styled"].runs_here) == (True, False)  # its LoRA is not installed
    core.db.execute("INSERT INTO installed_loras (lora_id, state) VALUES ('test-style', 'installed')")
    assert presets(core)["styled"].runs_here is True
    assert listed["foreign"].models == []  # its LoRA is for another model family
    clip = listed["clip"]
    assert (clip.models, clip.model_here, clip.runs_here) == (["test-video"], False, False)  # test-video is not installed


def test_plain_recipes_are_no_presets_and_the_bundled_presets_are_listed(core):
    listed = presets(core)
    assert "keyframe-to-clip" not in listed
    assert {"dolly-in", "crane-up", "film-noir", "watercolor"} <= set(listed)
    dolly = listed["dolly-in"]
    assert (dolly.category, dolly.capability, dolly.needs_start_frame, dolly.bundled) == (PresetCategory.CAMERA, "i2v", True, True)
    assert dolly.loras == []


def test_the_bundled_presets_name_registry_loras_of_their_models_family():
    registry = Registry.load(DEFAULT_DIRECTORY)
    folder = DEFAULT_DIRECTORY.parent / "recipes"
    for path in sorted(folder.glob("*.yaml")):
        recipe = parse(path.read_text(encoding="utf-8"))
        if recipe.preset is None:
            continue
        step = recipe.steps[0]
        models = [model for model in registry.all() if step.capability in model.capabilities]
        assert models, path.name
        for lora in step.loras:
            descriptor = registry.lora(lora.id)
            assert descriptor is not None, (path.name, lora.id)
            assert any(model.family == descriptor.family for model in models), (path.name, lora.id)


def test_only_the_newest_version_of_a_preset_is_listed_and_an_earlier_one_still_runs(core, worker):
    folder = core.paths.recipes_dir
    (folder / "ink-v1.yaml").write_text(preset("ink", "{id: look, capability: t2i}"), encoding="utf-8")
    (folder / "ink-v2.yaml").write_text(preset("ink", "{id: look, capability: t2i}", version=2), encoding="utf-8")
    assert [item.recipe.version for item in core.list_presets().items if item.id == "ink"] == [2]
    assert presets(core)["crane-up"].recipe.version == 2  # bundled: version 1 replaced on the reference PC
    assert presets(core)["dolly-in"].recipe.version == 2
    request = JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse", "recipe": {"id": "ink", "version": 1}})
    assert core.submit_job(request, ClientKind.UI, None).recipe.version == 1


def test_a_preset_counts_its_runs(core, worker):
    folder = core.paths.recipes_dir
    (folder / "ink.yaml").write_text(preset("ink", "{id: look, capability: t2i}"), encoding="utf-8")
    request = JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse", "recipe": {"id": "ink", "version": 1}, "count": 2})
    core.submit_job(request, ClientKind.UI, None)
    core.submit_job(request.model_copy(update={"count": 1}), ClientKind.UI, None)
    assert presets(core)["ink"].usage_count == 2  # runs, not jobs


def test_a_preset_has_exactly_one_step():
    text = preset("two", "{id: a, capability: t2i}").replace(
        "  - {id: a, capability: t2i}", "  - {id: a, capability: t2i}\n  - {id: b, capability: t2i}\noutput: b"
    )
    with pytest.raises(RecipeError, match="a preset is a recipe of one step"):
        parse(text)


def test_a_recipe_file_imports_once_and_exports_as_stored(client, core):
    text = preset("ink", "{id: look, capability: t2i}") + "# shared by a friend\n"
    response = client.post(f"{API}/recipes", json={"text": text})
    assert response.status_code == 201, response.text
    imported = RecipeImported.model_validate(response.json())
    assert (imported.file, imported.recipe.id, imported.recipe.bundled) == ("ink-v1.yaml", "ink", False)
    assert (core.paths.recipes_dir / "ink-v1.yaml").read_text(encoding="utf-8") == text
    assert "ink" in [item.id for item in PresetList.model_validate(client.get(f"{API}/presets").json()).items]
    assert assert_problem(client.post(f"{API}/recipes", json={"text": text}), 409).model_extra["code"] == "recipe_exists"
    exported = client.get(f"{API}/recipes/ink/versions/1/file")
    assert exported.status_code == 200
    assert exported.headers["content-type"].startswith("application/yaml")
    assert "ink-v1.yaml" in exported.headers["content-disposition"]
    assert exported.text == text
    bundled = client.get(f"{API}/recipes/keyframe-to-clip/versions/1/file")
    assert yaml.safe_load(bundled.text)["id"] == "keyframe-to-clip"
    assert client.get(f"{API}/recipes/ink/versions/2/file").status_code == 404


@pytest.mark.parametrize("text", ["- just a list\n", "schema: cinewright.recipe/1\nid: x\n"])
def test_an_invalid_recipe_file_is_refused_on_import(client, core, text):
    response = client.post(f"{API}/recipes", json={"text": text})
    assert response.status_code == 422, response.text
    assert "not a valid recipe file" in response.text
    assert list(core.paths.recipes_dir.glob("*.yaml")) == []


def test_a_recipe_estimate_lists_its_tiers(core, worker):
    (core.paths.recipes_dir / "ink.yaml").write_text(preset("ink", "{id: look, capability: t2i}"), encoding="utf-8")
    request = JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse", "recipe": {"id": "ink", "version": 1}})
    estimate = core.estimate(request, tiers=True)
    assert [tier.quality for tier in estimate.tiers] == ["draft", "balanced", "best"]
    assert all(tier.feasible for tier in estimate.tiers)


def test_the_library_lists_the_outputs_of_a_preset(core, worker):
    (core.paths.recipes_dir / "ink.yaml").write_text(preset("ink", "{id: look, capability: t2i}"), encoding="utf-8")
    request = JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse", "recipe": {"id": "ink", "version": 1}})
    job = core.submit_job(request, ClientKind.UI, None)
    plain = core.submit_job(JobRequest.model_validate({"capability": "t2i", "prompt": "a boat"}), ClientKind.UI, None)
    made = {}
    for data in (PNG, PNG + b"other"):
        leased = lease(core, worker)
        made[leased.job_id] = complete(core, worker, leased, data)
    assert set(made) == {job.id, plain.id}
    listed = core.list_assets(None, 10, LibraryQuery(preset="ink")).items
    assert [asset.sha256 for asset in listed] == [made[job.id]]
    assert core.list_assets(None, 10, LibraryQuery(preset="other")).items == []


def test_a_recipe_file_whose_id_is_a_path_is_refused(client, core):
    text = preset("ink", "{id: look, capability: t2i}").replace("id: ink", "id: ../ink")
    assert client.post(f"{API}/recipes", json={"text": text}).status_code == 422
    assert list(core.paths.recipes_dir.parent.glob("*.yaml")) == []


def test_the_request_create_builds_for_a_bundled_preset_runs(client):
    register_worker(client)
    body = {
        "capability": "t2i",
        "prompt": "A harbour at night",
        "model": "test-image",
        "quant": None,
        "priority": "interactive",
        "data_class": "private",
        "inputs": [],
        "params": {"seed": None, "resolution": "512x512"},
        "quality": "balanced",
        "aspect": None,
        "count": 2,
        "recipe": {"id": "film-noir", "version": 1},
    }
    estimate = client.post(f"{API}/estimate", params={"tiers": "true"}, json=body)
    assert estimate.status_code == 200, estimate.text
    assert estimate.json()["feasible"] and len(estimate.json()["tiers"]) == 3
    submitted = client.post(f"{API}/jobs", json=body)
    assert submitted.status_code == 202, submitted.text
    job = submitted.json()
    assert (job["recipe"]["id"], job["request"]["model"], job["request"]["params"]["resolution"]) == ("film-noir", "test-image", "512x512")
    assert "film noir" in job["request"]["prompt"].lower()
    listed = client.get(f"{API}/jobs", params={"generation_id": job["generation_id"]}).json()["items"]
    assert sorted(item["variation"] for item in listed) == [0, 1]
    # A preset that starts on an image is refused without one; Create estimates it only once the image is there.
    dolly = {**body, "capability": "i2v", "model": None, "params": {"seed": None}, "count": 1, "recipe": {"id": "dolly-in", "version": 1}}
    assert client.post(f"{API}/estimate", json=dolly).status_code == 422
