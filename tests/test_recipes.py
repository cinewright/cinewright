"""Recipe definitions (#12): the file format, its validation, the bundled and shared recipes, and their listing."""

from __future__ import annotations

import logging

import pytest

from cinewright.api.schemas import Capability, InputRole, RecipeList
from cinewright.core.recipes import MAX_RECIPE_BYTES, Recipe, RecipeError, Recipes, parse

API = "/api/v1"

BASE = """
schema: cinewright.recipe/1
id: still-and-clip
version: 2
name: Still and clip
parameters:
  motion: {default: slow pan, description: How the clip moves}
  frames: {default: 33}
steps:
  - id: still
    capability: t2i
    params: {seed: 7}
  - id: clip
    capability: i2v
    prompt: "{prompt}, {motion}"
    negative_prompt: "blurry, {motion} too fast"
    model: wan-2.2-i2v-14b
    quant: int8
    params: {frames: "{frames}", steps: 4}
    loras: [{id: some-camera-lora, weight: 0.8}]
    inputs:
      - {step: still, role: start}
"""


def recipe_with(**changes: str) -> str:
    text = BASE
    for old, new in changes.items():
        assert old in text
        text = text.replace(old, new)
    return text


def refused(text: str) -> str:
    with pytest.raises(RecipeError) as raised:
        parse(text)
    return str(raised.value)


def test_a_recipe_reads_into_steps_with_parameters_and_a_result():
    recipe = parse(BASE)
    assert (recipe.id, recipe.version, [step.id for step in recipe.steps]) == ("still-and-clip", 2, ["still", "clip"])
    assert recipe.output_step.id == "clip"  # the one step no other step uses
    clip = recipe.steps[1]
    values = recipe.values({"motion": "fast dolly"})
    assert values == {"motion": "fast dolly", "frames": 33}
    assert recipe.step_prompt(clip, "a lighthouse", values) == "a lighthouse, fast dolly"
    assert recipe.step_negative_prompt(clip, "a lighthouse", values) == "blurry, fast dolly too fast"
    params = recipe.step_params(clip, values)
    assert (params.frames, params.steps) == (33, 4)
    assert recipe.step_prompt(recipe.steps[0], "a lighthouse", values) == "a lighthouse"  # the default prompt is {prompt}
    assert [lora.id for lora in clip.loras] == ["some-camera-lora"]  # a LoRA by registry id, never a path


def test_unknown_parameter_values_are_refused():
    with pytest.raises(RecipeError, match="no parameter speed"):
        parse(BASE).values({"speed": 2})


def test_the_summary_lists_steps_inputs_parameters_and_the_result():
    text = recipe_with(**{"- {step: still, role: start}": "- {step: still, role: start}\n      - {input: end, role: end}"})
    summary = parse(text).summary(bundled=False)
    assert summary.capability == Capability.I2V
    assert summary.inputs == [InputRole.END]
    assert [(p.name, p.default) for p in summary.parameters] == [("motion", "slow pan"), ("frames", 33)]
    assert [(s.id, s.uses, s.model) for s in summary.steps] == [("still", [], None), ("clip", ["still"], "wan-2.2-i2v-14b")]
    assert (summary.output, summary.bundled) == ("clip", False)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"schema: cinewright.recipe/1": "schema: cinewright.recipe/9"}, "schema"),
        ({"version: 2": "version: 0"}, "version"),
        ({"id: clip": "id: still"}, "step id still appears more than once"),
        ({"{step: still, role: start}": "{step: later, role: start}"}, "uses later, which is not a step listed before it"),
        ({"{step: still, role: start}": "{step: clip, role: start}"}, "uses clip, which is not a step listed before it"),
        ({"{step: still, role: start}": "{step: still, input: start, role: start}"}, "either `step`"),
        ({"{step: still, role: start}": "{role: start}"}, "either `step`"),
        ({"{prompt}, {motion}": "{prompt}, {speed}"}, "names {speed}, which is neither"),
        ({"{prompt}, {motion}": "{prompt!r}"}, "must be a plain name"),
        ({"{prompt}, {motion}": "{prompt:>10}"}, "must be a plain name"),
        ({"{prompt}, {motion}": "{prompt"}, "not a valid template"),
        ({'frames: "{frames}"': 'frames: "{length}"'}, "names {length}, which is not a parameter"),
        ({"frames: {default: 33}": "frames: {default: many}"}, "invalid params"),
        ({"    quant: int8\n": "    quant: int8\n    extra_key: 1\n"}, "extra_key"),
        ({"    model: wan-2.2-i2v-14b\n": ""}, "quantization without a model"),
        ({"loras: [{id: some-camera-lora, weight: 0.8}]": "loras: [{id: C:/loras/camera.safetensors}]"}, "loras"),
        ({"  frames: {default: 33}": "  prompt: {default: x}"}, "cannot be a parameter"),
        (
            {"      - {step: still, role: start}": "      - {step: still, role: start}\n      - {step: still, role: start}"},
            "more than one input",
        ),
    ],
)
def test_invalid_recipes_are_refused_with_the_reason(changes, reason):
    assert reason in refused(recipe_with(**changes))


def test_a_graph_with_two_results_must_name_its_output():
    text = recipe_with(**{"      - {step: still, role: start}\n": "      - {input: start, role: start}\n"})
    assert "steps still, clip are used by no other step" in refused(text)
    named = parse(text + "output: clip\n")
    assert named.output_step.id == "clip"
    assert "output other is not a step" in refused(text + "output: other\n")


def test_a_file_that_is_no_mapping_or_no_yaml_is_refused():
    assert "one mapping" in refused("- just\n- a list\n")
    assert "not valid YAML" in refused("steps: [unclosed\n")


def test_the_bundled_sample_recipe_is_valid_and_listed(core):
    items = core.list_recipes().items
    sample = next(item for item in items if item.id == "keyframe-to-clip")
    assert (sample.version, sample.capability, sample.bundled, sample.output) == (1, Capability.I2V, True, "clip")
    assert [(step.id, step.capability, step.uses) for step in sample.steps] == [
        ("keyframe", Capability.T2I, []),
        ("clip", Capability.I2V, ["keyframe"]),
    ]


def test_shared_recipe_files_are_listed_and_invalid_or_duplicate_ones_skipped(core, caplog):
    folder = core.paths.recipes_dir
    assert folder.is_dir()  # created with the data folder, so people find where to put shared files
    (folder / "mine.yaml").write_text(BASE, encoding="utf-8")
    (folder / "broken.yaml").write_text(recipe_with(**{"id: clip": "id: still"}), encoding="utf-8")
    (folder / "copy.yaml").write_text(BASE, encoding="utf-8")  # same id and version as mine.yaml, read before it
    (folder / "sample.yaml").write_text(recipe_with(**{"id: still-and-clip": "id: keyframe-to-clip", "version: 2": "version: 1"}))
    (folder / "huge.yaml").write_text(BASE + "#" * MAX_RECIPE_BYTES, encoding="utf-8")
    (folder / "notes.txt").write_text("not a recipe", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        items = core.list_recipes().items
    assert [(item.id, item.version) for item in items if not item.bundled] == [("still-and-clip", 2)]
    assert ("keyframe-to-clip", 1) in [(item.id, item.version) for item in items if item.bundled]
    warnings = " ".join(record.getMessage() for record in caplog.records)
    for name in ("broken.yaml", "mine.yaml", "sample.yaml", "huge.yaml"):
        assert f"Skipped the recipe file {name}" in warnings  # copy.yaml sorts first and wins over mine.yaml
    assert core.recipes.get("still-and-clip", 2) is not None
    assert core.recipes.get("still-and-clip", 1) is None


def test_an_invalid_bundled_recipe_stops_the_core(tmp_path):
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    (bundled / "bad.yaml").write_text(recipe_with(**{"version: 2": "version: 0"}), encoding="utf-8")
    with pytest.raises(RecipeError, match="Invalid bundled recipe bad.yaml"):
        Recipes(None, bundled)
    (bundled / "bad.yaml").write_text(BASE, encoding="utf-8")
    (bundled / "again.yaml").write_text(BASE, encoding="utf-8")
    with pytest.raises(RecipeError, match="repeats still-and-clip version 2"):
        Recipes(None, bundled)


def test_get_recipes_lists_them_over_http(client):
    response = client.get(f"{API}/recipes")
    assert response.status_code == 200
    listed = RecipeList.model_validate(response.json())
    assert "keyframe-to-clip" in [item.id for item in listed.items]


def test_the_recipe_model_is_strict():
    assert Recipe.model_config["extra"] == "forbid"
