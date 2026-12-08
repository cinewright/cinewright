"""End frames that passed the visual QA (#241): Auto takes such a model first for a job with an end frame and runs it at no
lower tier than the one that passed; the other end-frame models are marked experimental."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from test_core_router import request, run, worker
from test_end_frame import END, START, US, i2v_model

from cinewright.api.schemas import ModelDescriptor, QualityTier
from cinewright.core.registry import DEFAULT_DIRECTORY, Registry

FAKED = i2v_model("test-faked", "test_faked", True, preference=5)  # Auto would take it first on preference alone
CHECKED = i2v_model("test-checked", "test_checked", True, preference=-3).model_copy(update={"end_frame_qa": QualityTier.BALANCED})
MODELS = [FAKED, CHECKED]
INSTALLED = frozenset((m.id, q.id) for m in MODELS for q in m.quantizations)
WORKER = worker(models=("test_faked", "test_checked"))


def route(**fields):
    return run(request(capability="i2v", **fields), workers=[WORKER], settings=US, models=MODELS, installed=INSTALLED)


def test_a_job_with_an_end_frame_takes_the_model_whose_end_frames_passed_the_qa():
    plan = route(inputs=[START, END])
    assert plan.route.model_id == "test-checked"
    assert "quality: the end frames of test-checked passed the visual QA at balanced" in plan.reasons
    # Without an end frame preference decides as before.
    assert route(inputs=[START]).route.model_id == "test-faked"


def test_a_draft_job_with_an_end_frame_runs_at_the_tier_that_passed():
    plan = route(inputs=[START, END], quality="draft")
    assert plan.route.model_id == "test-checked"
    assert plan.params.steps == 10  # balanced: the registry default, not the draft tier's 5
    assert (
        "quality: the end frames of test-checked passed the visual QA at balanced, so the job runs at balanced, not draft" in plan.reasons
    )
    # Resolution and steps set by the request itself win.
    explicit = route(inputs=[START, END], quality="draft", params={"resolution": "832x480", "steps": 3})
    assert explicit.params.steps == 3


def test_a_pinned_model_whose_end_frames_did_not_pass_is_marked_experimental():
    plan = route(model="test-faked", inputs=[START, END], quality="draft")
    assert plan.route.model_id == "test-faked"
    assert plan.params.steps == 5  # no tier is raised on an experimental model
    assert any(reason.startswith("quality: the end frames of test-faked are experimental") for reason in plan.reasons)


def test_end_frame_qa_needs_an_end_frame_model():
    data = CHECKED.model_dump()
    with pytest.raises(ValidationError, match="end_frame_qa"):
        ModelDescriptor.model_validate({**data, "end_frame": False})


def test_the_bundled_registry_has_end_frames_checked_only_on_fun_inp():
    registry = Registry.load(DEFAULT_DIRECTORY)
    checked = {model.id: model.end_frame_qa for model in registry.all() if model.end_frame}
    assert checked == {
        "wan-2.1-fun-inp-14b": QualityTier.BALANCED,
        "wan-2.2-fun-inp-14b": None,  # until its end-frame QA passes (#244)
        "ltx-2.3-distilled-22b": None,
        "wan-2.2-i2v-14b": None,
    }
