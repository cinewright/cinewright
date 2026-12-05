"""Apps (#150): recipes with an `app` block (typed inputs, the prompt they ask for, typed parameters, an output), listed by
`GET /apps` and MCP `list_apps`, and run as recipes. The four bundled apps run with the models the registry offers."""

from __future__ import annotations

import httpx
import pytest
from conftest import API, PNG, TEST_INSTALLED, assert_problem, fake_detect, mark_installed
from fastapi.testclient import TestClient
from test_end_frame import FRAMES, PLAIN, upload
from test_recipe_runs import lease

from cinewright.api.schemas import AppList, Capability, ClientKind, InputRole, JobRequest, Settings, WorkerRegistration
from cinewright.app import create_app
from cinewright.core.core import Core
from cinewright.core.recipes import RecipeError, Recipes, parse
from cinewright.core.registry import Registry

BUNDLED = {"photo-to-clip", "loop-for-socials", "upscale-and-restore", "character-sheet"}


def app_file(*, steps: str, app: str, parameters: str = "") -> str:
    return "\n".join(
        [
            "schema: cinewright.recipe/1",
            "id: test-app",
            "version: 1",
            "name: Test app",
            parameters,
            "app:",
            app,
            "steps:",
            steps,
            "",
        ]
    )


APP = """  category: film
  prompt: {label: What happens, default: motion}
  inputs: [{role: start, label: Photo}]
  output: {description: A clip}"""
I2V = "  - {id: clip, capability: i2v, inputs: [{input: start, role: start}]}"


@pytest.fixture
def frames_core(config, registry_dir, clock):
    """A core with two installed image-to-video models, one of which takes an end frame (as in `test_end_frame.py`)."""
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


def apps(core) -> dict:
    return {item.id: item for item in core.list_apps().items}


def test_the_bundled_apps_are_recipes_with_typed_inputs_and_an_output():
    entries = {entry.recipe.id: entry.recipe for entry in Recipes(None).all() if entry.recipe.app is not None}
    assert set(entries) == BUNDLED
    assert [recipe.id for recipe in entries.values() if recipe.app.featured] == ["photo-to-clip"]
    loop = entries["loop-for-socials"]
    assert [(item.input, item.role) for item in loop.steps[0].inputs] == [
        (InputRole.START, InputRole.START),
        (InputRole.START, InputRole.END),
    ]
    assert loop.request_inputs == [InputRole.START]  # one photo is both ends of the loop
    upscale = entries["upscale-and-restore"]
    assert upscale.app_output_media() == ["image", "video"]  # an upscale makes what it was given
    _, inputs, parameters, _ = upscale.app_parts()
    assert inputs[0].media == ["image", "video"]
    assert [(p.name, p.kind, p.default, p.choices) for p in parameters] == [("scale", "choice", 2.0, [2.0, 3.0, 4.0])]


def test_list_apps_lists_the_featured_app_first_with_what_runs_here(core):
    listed = core.list_apps().items
    assert {item.id for item in listed} == BUNDLED
    assert listed[0].id == "photo-to-clip" and listed[0].featured
    by_id = apps(core)
    sheet = by_id["character-sheet"]
    assert (sheet.capability, sheet.category, sheet.output.media) == (Capability.I2I, "film", ["image"])
    assert sheet.inputs[0].cast is True and sheet.prompt.default
    # The test core has test-image (t2i, i2i) installed and nothing for video or upscale.
    assert (sheet.runs_here, sheet.missing) == (True, [])
    assert (by_id["photo-to-clip"].runs_here, by_id["photo-to-clip"].missing) == (False, [Capability.I2V])
    assert by_id["upscale-and-restore"].missing == [Capability.UPSCALE]
    motion = by_id["photo-to-clip"].parameters[0]
    assert (motion.name, motion.label, motion.kind) == ("motion", "Camera", "choice")


def test_the_loop_app_runs_only_where_a_model_takes_an_end_frame(frames_core):
    loop = apps(frames_core)["loop-for-socials"]
    assert (loop.runs_here, loop.output.media) == (True, ["video"])  # test-frames takes an end frame
    assert apps(frames_core)["photo-to-clip"].runs_here


def test_get_apps_and_running_an_app_as_its_recipe(frames_core, frames_client):
    listed = AppList.model_validate(frames_client.get(f"{API}/apps").json())
    assert {item.id for item in listed.items} == BUNDLED
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_frames"], health={"state": "ready"})
    worker_id = frames_core.register_worker(registration, frames_core.enrollment_token).worker_id
    photo = upload(frames_client, PNG)
    body = {
        "capability": "i2v",
        "prompt": "steam rises",
        "inputs": [{"sha256": photo, "role": "start"}],
        "recipe": {"id": "loop-for-socials", "version": 1},
    }
    # The test models list no 9:16 resolution, so the loop's step request is checked before routing.
    _, [(_, step)], _ = frames_core._recipe_steps(JobRequest.model_validate(body))
    assert [(item.sha256, item.role) for item in step.inputs] == [(photo, InputRole.START), (photo, InputRole.END)]
    assert step.aspect == "9:16" and step.prompt.startswith("steam rises, the camera stays still")
    clip = {**body, "recipe": {"id": "photo-to-clip", "version": 1}}
    job = frames_core.submit_job(JobRequest.model_validate(clip), ClientKind.UI, None)
    assert job.route.model_id == "test-frames"
    assert job.request.prompt == "steam rises, the camera slowly pushes in toward the subject"
    assert [item.sha256 for item in lease(frames_core, worker_id).inputs] == [photo]


def test_an_app_parameter_takes_only_its_type_and_choices(frames_client):
    photo = upload(frames_client, PNG)
    body = {
        "capability": "i2v",
        "prompt": "a door opens",
        "inputs": [{"sha256": photo, "role": "start"}],
        "recipe": {"id": "photo-to-clip", "version": 1, "params": {"motion": "a barrel roll"}},
    }
    problem = assert_problem(frames_client.post(f"{API}/estimate", json=body), 422)
    assert "the parameter motion: 'a barrel roll' is none of" in problem.detail
    chosen = {**body, "recipe": {**body["recipe"], "params": {"motion": "the camera stays still"}}}
    assert frames_client.post(f"{API}/estimate", json=chosen).status_code == 200


def test_a_shared_app_file_imports_and_lists(core):
    with TestClient(create_app(core), base_url="http://127.0.0.1:8737") as client:
        text = app_file(steps="  - {id: edit, capability: i2i, inputs: [{input: start, role: start}]}", app=APP)
        assert client.post(f"{API}/recipes", json={"text": text}).status_code == 201
        shared = apps(core)["test-app"]
        assert (shared.bundled, shared.runs_here, shared.output.media) == (False, True, ["image"])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (app_file(steps=I2V, app=APP.replace("inputs: [{role: start, label: Photo}]", "inputs: []")), "must describe the inputs"),
        (
            app_file(
                steps="  - {id: edit, capability: i2i, inputs: [{input: start, role: start}]}",
                app=APP.replace("label: Photo", "label: Photo, media: [video]"),
            ),
            "a clip is only the start of i2v or upscale",
        ),
        (app_file(steps=I2V, app=APP.replace("{label: What happens, default: motion}", "{placeholder: x}")), "names the prompt it sends"),
        (app_file(steps=I2V, app=APP, parameters="parameters: {speed: {default: 2, choices: [1, 3]}}"), "the default 2 is none of"),
        (app_file(steps=I2V, app=APP, parameters="parameters: {speed: {default: 2, choices: [1, fast]}}"), "not of the default's type"),
        (app_file(steps=I2V, app=APP, parameters="parameters: {speed: {default: fast, minimum: 1}}"), "apply to numbers only"),
        (app_file(steps=I2V, app=APP + "\npreset: {category: camera}"), "a preset or an app, not both"),
    ],
    ids=["inputs", "clip-on-i2i", "no-prompt", "default-choice", "choice-type", "bounds-on-text", "preset-and-app"],
)
def test_invalid_app_files_are_refused(text, message):
    with pytest.raises(RecipeError, match=message):
        parse(text)


def test_parameter_values_keep_their_type_and_bounds():
    recipe = parse(app_file(steps=I2V, app=APP, parameters="parameters: {strength: {default: 0.5, minimum: 0, maximum: 1}}"))
    assert recipe.values({"strength": 1}) == {"strength": 1}  # an integer where a float is
    for value, message in [(1.5, "above 1"), ("high", "not of the type float"), (True, "not of the type float")]:
        with pytest.raises(RecipeError, match=message):
            recipe.values({"strength": value})
