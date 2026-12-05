"""Cast entries (#14): characters, real people, products and pets with reference images, used across jobs."""

from __future__ import annotations

import httpx
import pytest
from conftest import API, PNG, TEST_INSTALLED, TEST_MODELS, assert_problem, fake_detect, mark_installed
from fastapi.testclient import TestClient
from test_core_router import LOCAL, REMOTE, request, run, worker
from test_recipe_runs import complete, lease

from cinewright.api.schemas import ClientKind, DataClass, JobRequest, Settings, WorkerRegistration
from cinewright.app import create_app
from cinewright.core import cast as casting
from cinewright.core.core import Core
from cinewright.core.registry import DEFAULT_DIRECTORY, Registry
from cinewright.core.router import strictest

US = Settings(country="US")
REFS = TEST_MODELS[
    0
].model_copy(
    update={
        "id": "test-refs",
        "name": "Test Refs",
        "reference_images": 2,
        "preference": -1,  # Auto prefers test-image unless the cast has reference images
        "engines": [TEST_MODELS[0].engines[0].model_copy(update={"model_type": "test_refs"})],
        "quantizations": TEST_MODELS[0].quantizations[:1],
    }
)
CONSENT = {"subject": "Mara Schmidt", "text_version": casting.CONSENT_TEXT_VERSION, "confirmed": True}


@pytest.fixture
def cast_core(config, registry_dir, clock):
    base = Registry.load(registry_dir)
    instance = Core(
        config,
        registry=Registry([*base.all(), REFS], base.components()),
        detect=fake_detect,
        clock=clock,
        download_transport=httpx.MockTransport(lambda request: httpx.Response(404)),
    )
    mark_installed(instance, *TEST_INSTALLED, ("test-refs", "bf16"))
    instance.update_settings(US)
    yield instance
    instance.close()


@pytest.fixture
def cast_client(cast_core):
    with TestClient(create_app(cast_core), base_url="http://127.0.0.1:8737") as client:
        yield client


def upload(client, data: bytes, data_class: str = "private") -> str:
    response = client.post(f"{API}/assets", content=data, params={"data_class": data_class}, headers={"Content-Type": "image/png"})
    return response.json()["sha256"]


def create(client, **fields):
    return client.post(f"{API}/cast", json={"kind": "fictional", "name": "Rook", **fields})


def register(core, *models: str) -> str:
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=list(models), health={"state": "ready"})
    return core.register_worker(registration, core.enrollment_token).worker_id


def test_a_real_person_needs_consent_and_is_biometric(cast_client):
    face = upload(cast_client, PNG)
    missing = cast_client.post(f"{API}/cast", json={"kind": "person", "name": "Mara", "references": [face]})
    assert "needs their consent" in assert_problem(missing, 422).detail
    stale = {**CONSENT, "text_version": casting.CONSENT_TEXT_VERSION + 1}
    changed = cast_client.post(f"{API}/cast", json={"kind": "person", "name": "Mara", "references": [face], "consent": stale})
    assert "consent text changed" in assert_problem(changed, 422).detail
    unconfirmed = {**CONSENT, "confirmed": False}
    body = {"kind": "person", "name": "Mara", "references": [face], "consent": unconfirmed}
    assert_problem(cast_client.post(f"{API}/cast", json=body), 422)
    public = cast_client.post(
        f"{API}/cast", json={"kind": "person", "name": "Mara", "references": [face], "consent": CONSENT, "data_class": "public"}
    )
    assert assert_problem(public, 422).detail == "A real person's entry is always biometric; send no other data class."

    made = cast_client.post(f"{API}/cast", json={"kind": "person", "name": "Mara", "references": [face], "consent": CONSENT})
    assert made.status_code == 201, made.text
    entry = made.json()
    assert entry["data_class"] == "biometric"
    assert entry["consent"]["subject"] == "Mara Schmidt"
    assert entry["consent"]["text_version"] == casting.CONSENT_TEXT_VERSION
    assert entry["consent"]["revoked_at"] is None
    # The photo takes the entry's data class.
    assert cast_client.get(f"{API}/assets/{face}").json()["data_class"] == "biometric"
    assert cast_client.get(f"{API}/cast/consent").json() == {"version": casting.CONSENT_TEXT_VERSION, "text": casting.CONSENT_TEXT}
    refused = cast_client.patch(f"{API}/cast/{entry['id']}", json={"data_class": "private"})
    assert assert_problem(refused, 422).detail == "A real person's entry is always biometric."


def test_other_kinds_take_no_consent_and_default_to_private(cast_client):
    image = upload(cast_client, PNG, "public")
    refused = create(cast_client, references=[image], consent=CONSENT)
    assert assert_problem(refused, 422).detail == "Only a real person's entry takes a consent record; a fictional needs none."
    entry = create(cast_client, references=[image], description="a raven-haired thief in a grey coat").json()
    assert (entry["kind"], entry["data_class"], entry["consent"], entry["version"]) == ("fictional", "private", None, 1)
    assert cast_client.get(f"{API}/assets/{image}").json()["data_class"] == "private"
    # Names are unique, whatever the case.
    assert_problem(create(cast_client, name="rook", references=[image]), 409)
    assert [item["name"] for item in cast_client.get(f"{API}/cast").json()["items"]] == ["Rook"]


def test_references_must_be_uploaded_images(cast_client):
    assert "upload it first" in assert_problem(create(cast_client, references=["c" * 64]), 422).detail
    video = cast_client.post(f"{API}/assets", content=b"\x00\x00\x00\x18ftypmp42", headers={"Content-Type": "video/mp4"}).json()
    assert "no image" in assert_problem(create(cast_client, references=[video["sha256"]]), 422).detail
    assert_problem(create(cast_client, references=[]), 422)
    image = upload(cast_client, PNG)
    assert_problem(create(cast_client, references=[image, image]), 422)


def test_a_biometric_image_is_a_reference_of_a_persons_entry_only(cast_client):
    face = upload(cast_client, PNG, "biometric")  # e.g. a shot made with a person's entry
    refused = create(cast_client, references=[face])
    assert "only a person's entry, with their consent, may use it" in assert_problem(refused, 422).detail
    person = cast_client.post(f"{API}/cast", json={"kind": "person", "name": "Mara", "references": [face], "consent": CONSENT})
    assert person.status_code == 201
    rook = create(cast_client, references=[upload(cast_client, PNG + b"r")]).json()
    patched = cast_client.patch(f"{API}/cast/{rook['id']}", json={"references": [face]})
    assert_problem(patched, 422)


def test_a_change_counts_the_version_up_and_delete_revokes_the_consent(cast_client):
    first, second = upload(cast_client, PNG), upload(cast_client, PNG + b"2")
    entry = create(cast_client, references=[first]).json()
    same = cast_client.patch(f"{API}/cast/{entry['id']}", json={"name": "Rook"}).json()
    assert same["version"] == 1
    changed = cast_client.patch(f"{API}/cast/{entry['id']}", json={"references": [second, first], "description": "tall"}).json()
    assert (changed["version"], changed["references"], changed["description"]) == (2, [second, first], "tall")
    # A reference image cannot leave the Library while an entry uses it.
    blocked = cast_client.delete(f"{API}/assets/{first}")
    assert "reference image of the cast entry Rook" in assert_problem(blocked, 409).detail

    face = upload(cast_client, PNG + b"face")
    person = cast_client.post(f"{API}/cast", json={"kind": "person", "name": "Mara", "references": [face], "consent": CONSENT}).json()
    assert cast_client.delete(f"{API}/cast/{person['id']}").status_code == 204
    assert_problem(cast_client.get(f"{API}/cast/{person['id']}"), 404)
    consent = cast_client.app.state.core.db.query_one("SELECT * FROM cast_consents WHERE id = ?", (person["consent"]["id"],))
    assert consent["revoked_at"] is not None  # the record stays for the provenance that names it
    assert cast_client.delete(f"{API}/assets/{face}").status_code == 204  # the photo is free again


def test_a_character_in_two_clips_is_recorded_in_both_provenances(cast_core, cast_client):
    worker_id = register(cast_core, "test_image", "test_refs")
    face = upload(cast_client, PNG)
    rook = create(cast_client, references=[face], description="a raven-haired thief in a grey coat").json()
    made = []
    for seed in (1, 2):
        body = {"capability": "t2i", "prompt": "Rook on a rooftop", "model": "test-image", "cast": [rook["id"]], "params": {"seed": seed}}
        cast_core.submit_job(JobRequest.model_validate(body), ClientKind.UI, None)
        job = lease(cast_core, worker_id)
        assert job.prompt == "Rook on a rooftop\n\nRook: a raven-haired thief in a grey coat"
        assert job.inputs == []  # test-image takes no reference images
        made.append(complete(cast_core, worker_id, job, PNG + bytes([seed])))
    for sha256 in made:
        provenance = cast_core.get_asset(sha256).provenance
        assert provenance.prompt == "Rook on a rooftop"  # the request's prompt; the cast's description is in `cast`
        [used] = provenance.cast
        assert (used.id, used.name, used.version, used.references, used.conditioning) == (rook["id"], "Rook", 1, [face], "prompt")
    assert cast_client.get(f"{API}/cast/{rook['id']}").json()["shots"] == 2
    library = cast_client.get(f"{API}/assets", params={"cast": rook["id"]}).json()
    assert sorted(item["sha256"] for item in library["items"]) == sorted([*made, face])  # the shots and the reference image


def test_an_entry_without_a_description_is_a_warning_on_a_reference_model_only(cast_core, cast_client):
    register(cast_core, "test_image", "test_refs")
    rook = create(cast_client, references=[upload(cast_client, PNG)]).json()
    juno = create(cast_client, kind="pet", name="Juno", references=[upload(cast_client, PNG + b"j")], description="a grey cat").json()
    body = {"capability": "t2i", "prompt": "Rook and Juno", "cast": [rook["id"], juno["id"]]}
    reasons = cast_client.post(f"{API}/estimate", json=body).json()["reasons"]
    assert any(
        reason.endswith("; warning: Rook has no description, and a reference model may lose its look without one: describe it in Cast")
        for reason in reasons
    )
    pinned = cast_client.post(f"{API}/estimate", json={**body, "model": "test-image"}).json()["reasons"]
    assert not any("warning" in reason for reason in pinned)  # the cast reaches it through the prompt anyway
    cast_client.patch(f"{API}/cast/{rook['id']}", json={"description": "a raven-haired thief"})
    assert not any("warning" in reason for reason in cast_client.post(f"{API}/estimate", json=body).json()["reasons"])


def test_a_model_that_takes_reference_images_gets_them(cast_core, cast_client):
    worker_id = register(cast_core, "test_image", "test_refs")
    images = [upload(cast_client, PNG + bytes([n])) for n in range(3)]
    rook = create(cast_client, references=images[:2]).json()
    juno = create(cast_client, kind="pet", name="Juno", references=[images[2]]).json()
    body = {"capability": "t2i", "prompt": "Rook and Juno", "cast": [rook["id"], juno["id"]]}
    estimate = cast_client.post(f"{API}/estimate", json=body).json()
    assert estimate["route"]["model_id"] == "test-refs"  # ranks before a model that takes none, despite its preference
    warning = "; warning: Rook, Juno has no description, and a reference model may lose its look without one: describe it in Cast"
    assert f"feasibility: test-refs takes 2 of the cast's 3 reference images{warning}" in estimate["reasons"]
    cast_core.submit_job(JobRequest.model_validate(body), ClientKind.UI, None)
    # A change after queueing leaves the job alone.
    cast_client.patch(f"{API}/cast/{rook['id']}", json={"references": [images[1]]})
    job = lease(cast_core, worker_id)
    assert job.prompt == "Rook and Juno"  # no descriptions
    # The cover of each entry first, then the next images, up to the model's limit.
    assert [(item.sha256, item.role) for item in job.inputs] == [(images[0], "reference"), (images[2], "reference")]
    assert cast_core.worker_input_path(worker_id, images[2]).exists()  # the worker may download them
    made = complete(cast_core, worker_id, job, PNG + b"out")
    provenance = cast_core.get_asset(made).provenance
    assert [(entry.name, entry.version, entry.references, entry.conditioning) for entry in provenance.cast] == [
        ("Rook", 1, images[:2], "reference_images"),
        ("Juno", 1, [images[2]], "reference_images"),
    ]
    assert [(parent.sha256, parent.role) for parent in provenance.parents] == [(images[0], "reference"), (images[2], "reference")]


def test_a_job_takes_the_strictest_class_of_its_cast(cast_core, cast_client):
    face = upload(cast_client, PNG)
    mara = cast_client.post(f"{API}/cast", json={"kind": "person", "name": "Mara", "references": [face], "consent": CONSENT}).json()
    bottle = upload(cast_client, PNG + b"b", "public")
    product = create(cast_client, kind="product", name="Verde bottle", references=[bottle], data_class="public")
    assert product.json()["data_class"] == "public"
    request_ = JobRequest.model_validate({"capability": "t2i", "prompt": "Mara", "data_class": "public", "cast": [mara["id"]]})
    assert cast_core._data_class(request_) == DataClass.BIOMETRIC
    unknown = cast_client.post(f"{API}/estimate", json={"capability": "t2i", "prompt": "x", "cast": ["f" * 32]})
    assert "does not exist" in assert_problem(unknown, 422).detail
    twice = cast_client.post(f"{API}/estimate", json={"capability": "t2i", "prompt": "x", "cast": [mara["id"], mara["id"]]})
    assert_problem(twice, 422)


def test_biometric_cast_never_routes_to_a_remote_host():
    # A remote host that accepts every data class still gets no job of a real person's entry: the data class of the cast
    # (`Core._data_class`) is biometric, and the router keeps biometric jobs on local hosts.
    data_class = strictest([DataClass.PUBLIC, DataClass.BIOMETRIC])
    remote_only = run(request(), data_class, hosts=(REMOTE,), workers=[worker("remote-1")])
    assert remote_only.route is None
    assert "policy: biometric data stays on local hosts, so remote-1 is excluded" in remote_only.reasons
    both = run(request(), data_class, hosts=(REMOTE, LOCAL), workers=[worker("remote-1"), worker("local")])
    assert both.route is not None and both.route.host_id == "local"


def test_a_recipe_takes_the_cast_in_every_step(cast_core, cast_client):
    worker_id = register(cast_core, "test_image", "test_refs")
    rook = create(cast_client, references=[upload(cast_client, PNG)], description="a thief").json()
    presets = cast_client.get(f"{API}/presets").json()["items"]
    t2i = next(item for item in presets if item["capability"] == "t2i")
    body = {"capability": "t2i", "prompt": "Rook", "model": "test-image", "cast": [rook["id"]], "recipe": t2i["recipe"]}
    cast_core.submit_job(JobRequest.model_validate(body), ClientKind.UI, None)
    job = lease(cast_core, worker_id)
    assert job.prompt.endswith("Rook: a thief")
    made = complete(cast_core, worker_id, job, PNG + b"preset")
    provenance = cast_core.get_asset(made).provenance
    assert provenance.recipe is not None and [entry.id for entry in provenance.cast] == [rook["id"]]


def test_a_model_that_needs_reference_images_runs_only_with_enough():
    needy = REFS.model_copy(update={"reference_images": 5, "reference_images_min": 2, "preference": 0})
    workers = [worker(models=("test_refs",))]
    installed = frozenset({("test-refs", "bf16")})
    few = run(request(model="test-refs"), workers=workers, settings=US, models=[needy], installed=installed)
    assert few.reasons == ["feasibility: test-refs needs at least 2 reference images of the cast"]


def test_the_bundled_reference_models_need_a_casts_images():
    # At the Wan2GP pin only separate model types take subject references; of those, VACE 14B 2.2 met the licence criteria.
    models = [model for model in Registry.load(DEFAULT_DIRECTORY).all() if model.reference_images]
    assert [(m.id, m.reference_images, m.reference_images_min) for m in models] == [("wan-2.2-vace-14b", 4, 1)]
