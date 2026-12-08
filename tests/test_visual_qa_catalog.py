"""The visual QA test catalog (.claude/visual-qa/catalog) is sound: inputs pinned, rubrics exist, every scenario runs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / ".claude" / "visual-qa" / "catalog.py"


@pytest.fixture(scope="module")
def catalog():
    spec = importlib.util.spec_from_file_location("visual_qa_catalog", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_catalog_checks_clean(catalog):
    cat = catalog.load()
    assert catalog.check(cat) == []


def test_regression_issues_have_scenarios_and_calibration(catalog):
    cat = catalog.load()
    guarded = {issue for s in cat.scenarios.values() for issue in s.regression}
    assert {"#237", "#238", "#239"} <= guarded
    failing = {c.issue for c in cat.calibration if c.expect == "FAIL"}
    assert {"#237", "#238", "#239", "#240"} <= failing


def test_request_pins_inputs_and_model(catalog):
    cat = catalog.load()
    req = cat.request("edit-sky-stormy", "qwen-image-edit-2511")
    assert req["model"] == "qwen-image-edit-2511"
    assert req["inputs"] == [{"sha256": cat.inputs["lighthouse"]["sha256"], "role": "start"}]
    assert req["params"]["seed"] == 7201


def test_scenarios_follow_the_registry(catalog):
    cat = catalog.load()
    assert set(cat.models_for(cat.scenario("endframe-park-walker"))) == {
        "wan-2.2-i2v-14b",
        "wan-2.1-fun-inp-14b",
        "ltx-2.3-distilled-22b",
        "ltx-2.3-dev-22b",
    }
    assert sorted(cat.models_for(cat.scenario("sound-surf-gulls"))) == ["ltx-2.3-dev-22b", "ltx-2.3-distilled-22b"]
    assert "qwen-image-edit-2511" in cat.models_for(cat.scenario("edit-sky-stormy"))


def test_section_numbers_scenario_criteria(catalog):
    text = catalog.load().section("edit-sky-stormy")
    assert text.startswith("## scenario edit-sky-stormy")
    assert "1. *must* The sea stays as calm" in text


def test_plan_tiers(catalog):
    cat = catalog.load()
    smoke = cat.plan("smoke", features=["image-edit"])
    assert {m for _, m in smoke} == {"qwen-image-edit-2511", "flux2-klein-4b"}
    full = cat.plan("full")
    assert len(full) > len(cat.plan("smoke"))
    assert any(s.heavy for s, _ in full)
    assert not any(s.heavy for s, _ in cat.plan("smoke"))
