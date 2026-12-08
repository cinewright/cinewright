"""LoRA files in the model store (#45): registry entries, install and removal, routing, the lease and provenance.

The LoRAs here are fixtures: small stand-in files pinned by their own SHA-256 and size, served by the fake hub of the
model store tests. Nothing touches the network.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import pytest
import test_api_models
import yaml
from conftest import API, assert_problem, finish_job
from pydantic import ValidationError
from test_api_models import Store
from test_core_modelstore import Env, fixture_registry

from cinewright.api.schemas import (
    ClientKind,
    JobRequest,
    LeaseRequest,
    LoraDescriptor,
    SharedComponent,
    SystemEventKind,
    WorkerLora,
    WorkerRegistration,
)
from cinewright.core.modelstore import STAGING_DIR, ModelStoreError
from cinewright.core.registry import DEFAULT_DIRECTORY, Registry, RegistryError

REVISION = "0123456789abcdef0123456789abcdef01234567"
WEIGHTS = b"stand-in LoRA weights\n" * 4


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lora_data(lora_id: str, family: str, name: str, data: bytes = WEIGHTS, **fields: Any) -> dict[str, Any]:
    return {
        "id": lora_id,
        "name": f"Test {lora_id}",
        "vendor": "Test",
        "family": family,
        "default_weight": 0.8,
        "license": {"name": "Apache-2.0", "commercial_use": True},
        "source": {"provider": "huggingface", "repo": "test/loras", "revision": REVISION},
        "files": [
            {
                "name": name,
                "url": f"https://huggingface.co/test/loras/resolve/{REVISION}/{name}",
                "sha256": sha256(data),
                "size_bytes": len(data),
            }
        ],
        **fields,
    }


def make_lora(lora_id: str, family: str, name: str, data: bytes = WEIGHTS, **fields: Any) -> LoraDescriptor:
    return LoraDescriptor.model_validate(lora_data(lora_id, family, name, data, **fields))


# Z-Image Turbo's LoRA folder is z_image, Wan 2.2's (both T2V and I2V) wan.
STYLE = make_lora("test-style", "Z-Image", "test-style.safetensors")
CAMERA = make_lora("test-dolly-in", "Wan2.2", "dolly-in.safetensors", b"camera weights\n" * 3)
STYLE_PATH = "loras/z_image/test-style.safetensors"


def with_loras(registry: Registry, contents: dict[str, bytes], *loras: LoraDescriptor) -> Registry:
    """`registry` with `loras` added; their stand-in files join `contents`."""
    for lora in loras:
        contents[lora.files[0].url] = WEIGHTS if lora.id == STYLE.id else b"camera weights\n" * 3
    return Registry(registry.all(), registry.components(), loras)


# ---------------------------------------------------------------------- registry


def test_a_lora_fits_the_registry_models_of_its_family_and_lives_in_their_wan2gp_lora_folder():
    bundled = Registry.load()
    registry = Registry(bundled.all(), bundled.components(), [STYLE, CAMERA])

    assert [m.id for m in registry.lora_models(CAMERA)] == ["wan-2.2-fun-inp-14b", "wan-2.2-i2v-14b", "wan-2.2-t2v-14b", "wan-2.2-vace-14b"]
    assert registry.lora_path(CAMERA) == "loras/wan/dolly-in.safetensors"
    assert registry.lora_path(STYLE) == STYLE_PATH
    assert registry.lora("test-style") == STYLE and registry.lora("unknown") is None


def test_the_registry_loads_lora_descriptors_from_their_folder(tmp_path):
    (tmp_path / "test-style.yaml").write_text(yaml.safe_dump(lora_data("test-style", "Z-Image", "s.safetensors")), encoding="utf-8")
    assert [lora.id for lora in Registry.load(DEFAULT_DIRECTORY, lora_directory=tmp_path).loras()] == ["test-style"]

    (tmp_path / "other-name.yaml").write_text(yaml.safe_dump(lora_data("test-other", "Z-Image", "o.safetensors")), encoding="utf-8")
    with pytest.raises(RegistryError, match="differs from the file name"):
        Registry.load(DEFAULT_DIRECTORY, lora_directory=tmp_path)


@pytest.mark.parametrize(
    "loras, message",
    [
        ([make_lora("test-a", "Flux", "a.safetensors")], "has no registry model that takes LoRAs"),
        ([STYLE, STYLE], "appears twice"),
        ([STYLE, make_lora("test-b", "Z-Image", "TEST-STYLE.safetensors")], "name one file"),
    ],
)
def test_the_registry_refuses_a_lora_it_cannot_place(loras, message):
    bundled = Registry.load()
    with pytest.raises(RegistryError, match=message):
        Registry(bundled.all(), bundled.components(), loras)


def test_a_family_whose_models_take_no_loras_has_no_loras():
    bundled = Registry.load()
    models = [m.model_copy(update={"lora_dir": None}) if m.family == "Z-Image" else m for m in bundled.all()]
    with pytest.raises(RegistryError, match="has no registry model that takes LoRAs"):
        Registry(models, bundled.components(), [STYLE])


@pytest.mark.parametrize(
    "change, message",
    [
        ({"files": [{**lora_data("x", "Z-Image", "x.safetensors")["files"][0], "name": "x.ckpt"}]}, "LoRA weights are .safetensors"),
        ({"files": [{**lora_data("x", "Z-Image", "x.safetensors")["files"][0], "name": "CON.safetensors"}]}, "reserved device name"),
        ({"source": {"provider": "huggingface", "repo": "test/loras", "revision": "main"}}, "is not a commit"),
        ({"files": [{**lora_data("x", "Z-Image", "x.safetensors")["files"][0], "url": "https://evil.example/x.safetensors"}]}, "download"),
        ({"default_weight": 5}, "less than or equal to 4"),
    ],
)
def test_a_lora_descriptor_pins_one_safetensors_file_at_a_commit(change, message):
    with pytest.raises(ValidationError, match=message):
        LoraDescriptor.model_validate({**lora_data("x", "Z-Image", "x.safetensors"), **change})


def test_no_shared_file_may_sit_in_the_loras_folder():
    bundled = Registry.load()
    component = bundled.components()[0]
    file = component.files[0]
    revision = component.source.revision
    moved = file.model_copy(
        update={"subfolder": "loras/", "url": f"https://huggingface.co/{component.source.repo}/resolve/{revision}/loras/{file.name}"}
    )
    clash = SharedComponent.model_validate({**component.model_dump(), "id": "clash", "files": [moved.model_dump()]})
    with pytest.raises(RegistryError, match="LoRA folder"):
        Registry(bundled.all(), [*bundled.components(), clash])


def test_a_job_names_each_lora_once_with_a_weight_in_range():
    with pytest.raises(ValidationError, match="name each LoRA once"):
        JobRequest.model_validate({"capability": "t2i", "prompt": "x", "loras": [{"id": "a"}, {"id": "a"}]})
    with pytest.raises(ValidationError):
        JobRequest.model_validate({"capability": "t2i", "prompt": "x", "loras": [{"id": "a", "weight": 4.5}]})
    with pytest.raises(ValidationError):
        JobRequest.model_validate({"capability": "t2i", "prompt": "x", "loras": [{"id": f"l{n}"} for n in range(5)]})


# ---------------------------------------------------------------------- model store


@pytest.fixture
def lenv(tmp_path: Path) -> Env:
    environment = Env(tmp_path)
    environment.registry = with_loras(environment.registry, environment.hub.files, STYLE, CAMERA)
    environment.store = environment.new_store()
    yield environment
    environment.db.close()


def install_lora(env: Env, lora_id: str) -> str:
    return env.store.run_lora_install(env.store.prepare_lora_install(lora_id))


def test_a_lora_installs_into_wan2gps_lora_folder_of_its_family(lenv):
    lenv.write_config({"checkpoints_paths": ["ckpts"], "save_path": "outputs"})
    seen = []

    assert lenv.store.run_lora_install(lenv.store.prepare_lora_install(STYLE.id), progress=seen.append) == "updated"

    assert lenv.placed() == {STYLE_PATH}
    assert (lenv.root / STYLE_PATH).read_bytes() == WEIGHTS
    assert not any((lenv.root / STAGING_DIR).glob("*"))
    [row] = lenv.rows("SELECT * FROM installed_loras")
    assert (row["lora_id"], row["state"], row["path"], row["size_bytes"], row["error"]) == (
        STYLE.id,
        "installed",
        STYLE_PATH,
        len(WEIGHTS),
        None,
    )
    assert lenv.rows("SELECT path, sha256 FROM store_files") == [{"path": STYLE_PATH, "sha256": sha256(WEIGHTS)}]
    assert lenv.store.installed_loras() == {STYLE.id}
    assert lenv.config()["loras_root"] == str(lenv.root.resolve() / "loras")
    assert seen[-1].done_bytes == seen[-1].total_bytes == len(WEIGHTS)


def test_a_lora_whose_download_does_not_match_its_hash_is_not_installed(lenv):
    lenv.hub.files[STYLE.files[0].url] = b"tampered"
    with pytest.raises(ModelStoreError) as failure:
        install_lora(lenv, STYLE.id)
    assert failure.value.code == "hash_mismatch"
    assert lenv.placed() == set() and lenv.rows("SELECT * FROM store_files") == []
    assert [(r["state"], r["error"]) for r in lenv.rows("SELECT * FROM installed_loras")] == [("failed", failure.value.message)]
    assert lenv.store.installed_loras() == set()


def test_an_unknown_lora_is_refused(lenv):
    with pytest.raises(ModelStoreError) as failure:
        lenv.store.prepare_lora_install("not-a-lora")
    assert failure.value.code == "unknown_lora"


def test_a_lora_over_the_quota_is_refused_and_removes_no_model(lenv):
    lenv.store.install("z-image-turbo", "int8")
    lenv.quota = lenv.size("z-image-turbo", "int8") + len(WEIGHTS) - 1
    with pytest.raises(ModelStoreError) as failure:
        lenv.store.prepare_lora_install(STYLE.id)
    assert failure.value.code == "quota_exceeded"
    assert lenv.store.installed() == {("z-image-turbo", "int8")} and lenv.rows("SELECT * FROM installed_loras") == []


def test_a_lora_that_does_not_fit_on_the_drive_is_refused_before_its_download(lenv):
    lenv.free = len(WEIGHTS) - 1
    with pytest.raises(ModelStoreError) as failure:
        lenv.store.prepare_lora_install(STYLE.id)
    assert failure.value.code == "not_enough_space" and lenv.hub.requests == []


def test_no_removal_eviction_switch_or_restart_of_the_store_deletes_an_installed_lora(lenv):
    install_lora(lenv, STYLE.id)
    lenv.store.install("z-image-turbo", "int8")

    lenv.store.remove("z-image-turbo")  # collects every unreferenced file nothing keeps
    assert STYLE_PATH in lenv.placed()

    lenv.store.install("z-image-turbo", "int8")
    switch = lenv.store.prepare_switch("bf16")
    lenv.store.run_switch(switch)
    assert lenv.store.collect_garbage() is False  # the previous variant's files go, the LoRA stays
    assert STYLE_PATH in lenv.placed()

    # A quota that removing Z-Image meets: the quota step removes it, and neither counts nor deletes the LoRA's file.
    lenv.quota = lenv.size("ltx-2.3-distilled-22b", "Q4_K_M", "bf16") + len(WEIGHTS) + 16
    lenv.store.install("ltx-2.3-distilled-22b", "Q4_K_M")
    assert ("z-image-turbo", "int8") not in lenv.store.installed()
    assert STYLE_PATH in lenv.placed() and lenv.store.installed_loras() == {STYLE.id}

    restarted = lenv.new_store()  # a new core start counts unreferenced files as undeletable leftovers
    assert restarted.collect_garbage() is False
    assert STYLE_PATH in lenv.placed()


def test_removing_a_lora_deletes_its_file_unless_a_waiting_job_uses_it(lenv):
    install_lora(lenv, STYLE.id)
    job_id = lenv.add_job("z-image-turbo", "int8")
    lenv.db.execute("UPDATE jobs SET request = ? WHERE id = ?", (f'{{"loras": [{{"id": "{STYLE.id}"}}]}}', job_id))
    with pytest.raises(ModelStoreError) as failure:
        lenv.store.remove_lora(STYLE.id)
    assert failure.value.code == "in_use" and STYLE_PATH in lenv.placed()

    lenv.db.execute("UPDATE jobs SET state = 'succeeded' WHERE id = ?", (job_id,))
    lenv.store.remove_lora(STYLE.id)
    assert lenv.placed() == set() and lenv.rows("SELECT * FROM installed_loras") == []
    assert lenv.rows("SELECT * FROM store_files") == []
    with pytest.raises(ModelStoreError) as again:
        lenv.store.remove_lora(STYLE.id)
    assert again.value.code == "not_installed"


def test_a_lora_install_left_downloading_by_the_last_start_is_failed(lenv):
    lenv.store.prepare_lora_install(STYLE.id)
    lenv.new_store()
    assert [r["state"] for r in lenv.rows("SELECT state FROM installed_loras")] == ["failed"]


# ---------------------------------------------------------------------- API, routing, lease and provenance


@pytest.fixture
def lstore(config, clock, monkeypatch) -> Store:
    def registry_with_loras() -> tuple[Registry, dict[str, bytes]]:
        registry, contents = fixture_registry()
        return with_loras(registry, contents, STYLE, CAMERA), contents

    monkeypatch.setattr(test_api_models, "fixture_registry", registry_with_loras)
    environment = Store(config, clock)
    events: list[Any] = []
    publish = environment.core.event_log.publish_system

    def record(event: Any) -> None:
        if event.kind == SystemEventKind.LORA:
            events.append(event.lora)
        publish(event)

    environment.core.event_log.publish_system = record
    environment.lora_events = events
    with environment.client:
        yield environment
    environment.core.close()


def lora_item(store: Store, lora_id: str) -> dict[str, Any]:
    response = store.client.get(f"{API}/loras")
    assert response.status_code == 200, response.text
    return next(item for item in response.json()["items"] if item["id"] == lora_id)


def lease_request(store: Store, request: dict[str, Any], engine_model: str = "z_image"):
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=[engine_model], health={"state": "ready"})
    worker_id = store.core.register_worker(registration, store.core.enrollment_token).worker_id
    job_id = store.core.submit_job(JobRequest.model_validate(request), ClientKind.UI, None).id
    granted = asyncio.run(store.core.lease(worker_id, LeaseRequest(wait_seconds=0)))
    assert granted is not None and granted.job.job_id == job_id
    return worker_id, granted.job


def test_the_api_lists_installs_and_removes_a_lora(lstore):
    item = lora_item(lstore, STYLE.id)
    assert item | {"license": None} == {
        "id": STYLE.id,
        "name": STYLE.name,
        "vendor": "Test",
        "family": "Z-Image",
        "models": ["z-image-turbo"],
        "description": None,
        "default_weight": 0.8,
        "license": None,
        "size_bytes": len(WEIGHTS),
        "install_state": "absent",
        "error": None,
    }
    assert lora_item(lstore, CAMERA.id)["models"] == ["wan-2.2-fun-inp-14b", "wan-2.2-i2v-14b", "wan-2.2-t2v-14b", "wan-2.2-vace-14b"]

    response = lstore.client.post(f"{API}/loras/{STYLE.id}/install")
    assert response.status_code == 202, response.text
    lstore.idle()
    assert lora_item(lstore, STYLE.id)["install_state"] == "installed"
    assert lstore.lora_events[-1].install_state == "installed"
    assert STYLE_PATH in lstore.placed()

    assert lstore.client.delete(f"{API}/loras/{STYLE.id}").status_code == 204
    assert lora_item(lstore, STYLE.id)["install_state"] == "absent" and STYLE_PATH not in lstore.placed()
    assert lstore.lora_events[-1].install_state == "absent"
    assert assert_problem(lstore.client.delete(f"{API}/loras/{STYLE.id}"), 404).model_extra["code"] == "not_installed"
    assert assert_problem(lstore.client.post(f"{API}/loras/not-a-lora/install"), 404).model_extra["code"] == "unknown_lora"


def test_a_job_with_a_lora_carries_it_to_the_worker_and_lists_its_hash_in_provenance(lstore):
    lstore.install("z-image-turbo", "int8")
    assert lstore.client.post(f"{API}/loras/{STYLE.id}/install").status_code == 202
    lstore.idle()

    worker_id, job = lease_request(lstore, {"capability": "t2i", "prompt": "a lighthouse", "loras": [{"id": STYLE.id, "weight": 0.6}]})

    assert job.loras == [WorkerLora(name="test-style.safetensors", sha256=sha256(WEIGHTS), weight=0.6)]
    finish_job(lstore.core, worker_id, job.job_id, job.lease_id)
    [output] = lstore.core.get_job(job.job_id).outputs
    provenance = lstore.core.get_asset(output).provenance
    assert [lora.model_dump() for lora in provenance.loras] == [
        {"name": STYLE.name, "sha256": sha256(WEIGHTS), "weight": 0.6, "cast_id": None}
    ]
    # Remix runs the same request again, its LoRAs included.
    assert lstore.core.remix_request(output).loras[0].id == STYLE.id


def test_a_lora_without_a_weight_runs_at_its_default_weight(lstore):
    lstore.install("z-image-turbo", "int8")
    lstore.client.post(f"{API}/loras/{STYLE.id}/install")
    lstore.idle()
    _, job = lease_request(lstore, {"capability": "t2i", "prompt": "a lighthouse", "loras": [{"id": STYLE.id}]})
    assert job.loras[0].weight == STYLE.default_weight


def test_a_job_with_a_lora_of_another_family_or_one_not_installed_is_refused_before_it_is_queued(lstore):
    lstore.install("z-image-turbo", "int8")
    body = {"capability": "t2i", "prompt": "a lighthouse"}

    other = lstore.client.post(f"{API}/estimate", json={**body, "model": "z-image-turbo", "loras": [{"id": CAMERA.id}]})
    assert other.status_code == 200 and other.json()["feasible"] is False
    assert f"feasibility: LoRA {CAMERA.id} is made for Wan2.2 models, not for z-image-turbo" in other.json()["reasons"]
    refused = lstore.client.post(f"{API}/jobs", json={**body, "model": "z-image-turbo", "loras": [{"id": CAMERA.id}]})
    assert assert_problem(refused, 409).model_extra["reasons"] == [
        f"feasibility: LoRA {CAMERA.id} is made for Wan2.2 models, not for z-image-turbo"
    ]

    absent = lstore.client.post(f"{API}/estimate", json={**body, "loras": [{"id": STYLE.id}]})
    assert f"feasibility: LoRA {STYLE.id} is not installed on local" in absent.json()["reasons"]

    unknown = lstore.client.post(f"{API}/jobs", json={**body, "loras": [{"id": "not-a-lora"}]})
    assert assert_problem(unknown, 422).model_extra["code"] == "unknown_lora"
    assert lstore.rows("SELECT id FROM jobs") == []


def test_without_a_model_pin_the_lora_picks_the_models_of_its_family(lstore):
    lstore.install("z-image-turbo", "int8")
    lstore.client.post(f"{API}/loras/{STYLE.id}/install")
    lstore.idle()
    lease_request(lstore, {"capability": "t2i", "prompt": "a lighthouse"})  # registers a worker serving z_image
    estimate = lstore.client.post(f"{API}/estimate", json={"capability": "t2i", "prompt": "x", "loras": [{"id": STYLE.id}]})
    assert estimate.json()["route"]["model_id"] == "z-image-turbo"
    assert f"feasibility: LoRA {STYLE.id} fits z-image-turbo and is installed on local" in estimate.json()["route"]["reasons"]


def test_a_lora_a_queued_job_uses_cannot_be_removed(lstore):
    lstore.install("z-image-turbo", "int8")
    lstore.client.post(f"{API}/loras/{STYLE.id}/install")
    lstore.idle()
    lease_request(lstore, {"capability": "t2i", "prompt": "a lighthouse", "loras": [{"id": STYLE.id}]})
    assert assert_problem(lstore.client.delete(f"{API}/loras/{STYLE.id}"), 409).model_extra["code"] == "in_use"


def test_a_recipe_step_with_a_lora_lists_its_hash_and_weight_with_the_recipe_in_provenance(lstore):
    """#12: a step names a LoRA by registry id; its output's provenance lists the LoRA's hash and weight and the recipe."""
    lstore.install("z-image-turbo", "int8")
    assert lstore.client.post(f"{API}/loras/{STYLE.id}/install").status_code == 202
    lstore.idle()
    recipe = f"""
schema: cinewright.recipe/1
id: styled-still
version: 1
name: Styled still
steps:
  - id: still
    capability: t2i
    loras: [{{id: {STYLE.id}, weight: 0.5}}]
"""
    (lstore.core.paths.recipes_dir / "styled-still.yaml").write_text(recipe, encoding="utf-8")
    request = {"capability": "t2i", "prompt": "a lighthouse", "recipe": {"id": "styled-still", "version": 1}}
    worker_id, job = lease_request(lstore, request)
    assert job.loras == [WorkerLora(name="test-style.safetensors", sha256=sha256(WEIGHTS), weight=0.5)]
    finish_job(lstore.core, worker_id, job.job_id, job.lease_id)
    provenance = lstore.core.get_asset(lstore.core.get_job(job.job_id).outputs[0]).provenance
    assert [lora.model_dump() for lora in provenance.loras] == [
        {"name": STYLE.name, "sha256": sha256(WEIGHTS), "weight": 0.5, "cast_id": None}
    ]
    assert (provenance.recipe.id, provenance.recipe.version) == ("styled-still", 1)
