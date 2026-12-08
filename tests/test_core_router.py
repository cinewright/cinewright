"""Router: check order policy -> feasibility -> cost -> runtime, as pure functions."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from conftest import TEST_MODELS

from cinewright.api.schemas import (
    Aspect,
    CalibrationResult,
    CalibrationStatus,
    DataClass,
    HostKind,
    JobRequest,
    Limits,
    QualityTier,
    Settings,
)
from cinewright.core.registry import Registry
from cinewright.core.router import HostInfo, WorkerInfo, aspect_resolution, effective_params, geo_excluded, plan

ALL = frozenset(DataClass)
EVERY_QUANT = frozenset((m.id, q.id) for m in TEST_MODELS for q in m.quantizations)
LOCAL = HostInfo(id="local", name="Local", kind=HostKind.LOCAL, allowed_data_classes=ALL)
REMOTE = HostInfo(id="remote-1", name="Remote", kind=HostKind.REMOTE_OWN, allowed_data_classes=ALL)
REMOTE_PUBLIC = HostInfo(id="remote-2", name="Remote public", kind=HostKind.REMOTE_OWN, allowed_data_classes=frozenset({DataClass.PUBLIC}))


def worker(host: str = "local", models: tuple[str, ...] = ("test_image", "test_image_q8", "test_video")) -> WorkerInfo:
    return WorkerInfo(id=f"w-{host}", host_id=host, engine="wan2gp", models=frozenset(models))


def request(**fields) -> JobRequest:
    return JobRequest.model_validate({"capability": "t2i", "prompt": "a lighthouse at dusk", **fields})


def calibration(status: CalibrationStatus, quant: str = "bf16", seconds_per_step: float | None = None, detail: str | None = None):
    return CalibrationResult(
        host_id="local",
        model_id="test-image",
        quant=quant,
        resolution="512x512",
        status=status,
        seconds_per_step=seconds_per_step,
        detail=detail,
        engine="wan2gp",
        measured_at=datetime(2026, 11, 22, tzinfo=UTC),
    )


def run(
    req: JobRequest,
    data_class: DataClass | None = None,
    hosts=(LOCAL,),
    workers=(),
    calib=(),
    settings: Settings | None = None,
    installed=EVERY_QUANT,
    models=TEST_MODELS,
):
    """Plan with every test quantization installed on the local host, unless `installed` says otherwise."""
    args = (req, data_class or req.data_class, models, list(hosts), list(workers), list(calib), settings or Settings())
    return plan(*args, installed={"local": installed})


def test_routes_to_local_with_reasons_in_check_order():
    result = run(request(), workers=[worker()])
    assert result.feasible
    assert (result.route.model_id, result.route.quant, result.route.host_id, result.route.engine) == (
        "test-image",
        "bf16",
        "local",
        "wan2gp",
    )
    assert result.cost_eur == 0.0
    assert result.eta_seconds is None
    assert not result.requires_approval
    assert [reason.split(":")[0] for reason in result.reasons] == [
        "policy",
        "policy",
        "feasibility",
        "feasibility",
        "feasibility",
        "cost",
        "runtime",
        "runtime",
    ]
    assert result.reasons[2] == "feasibility: test-image bf16 is installed on local"
    assert result.reasons == result.route.reasons


def test_biometric_data_stays_local_even_when_a_remote_host_allows_it():
    only_remote = run(request(data_class="biometric"), hosts=[REMOTE], workers=[worker("remote-1")])
    assert not only_remote.feasible
    assert any("biometric data stays on local hosts" in reason for reason in only_remote.reasons)

    both = run(request(data_class="biometric"), hosts=[REMOTE, LOCAL], workers=[worker("remote-1"), worker("local")])
    assert both.route.host_id == "local"


def test_host_policy_excludes_data_classes_it_does_not_accept():
    result = run(request(data_class="private"), hosts=[REMOTE_PUBLIC], workers=[worker("remote-2")])
    assert not result.feasible
    assert result.reasons[0] == "policy: host remote-2 does not accept private data"
    assert result.reasons[-1] == "policy: no host accepts private data"


def test_eu_geo_exclusion_applies_to_eu_countries_only():
    video = request(capability="t2v")
    excluded = run(video, workers=[worker()], settings=Settings(country="DE"))
    assert not excluded.feasible
    assert excluded.reasons == ["policy: the licence of test-video (Test Community License) excludes DE"]
    assert run(video, workers=[worker()], settings=Settings(country="CH")).feasible
    assert geo_excluded(["US"], "US") and not geo_excluded(["US"], "DE") and geo_excluded(["EU"], "FR")


def test_policy_is_checked_before_feasibility():
    # Both the licence (policy) and the missing worker (feasibility) fail; policy is reported.
    result = run(request(capability="t2v"), workers=[], settings=Settings(country="AT"))
    assert result.reasons == ["policy: the licence of test-video (Test Community License) excludes AT"]


def test_feasibility_reasons():
    assert run(request(), workers=[]).reasons == ["feasibility: no online worker on local serves wan2gp test_image"] + [
        "feasibility: no online worker on local serves wan2gp test_image_q8"
    ]
    assert run(request(model="nope"), workers=[worker()]).reasons == ["feasibility: model nope is not in the registry"]
    assert run(request(model="test-video", capability="t2i"), workers=[worker()], settings=Settings(country="US")).reasons == [
        "feasibility: test-video does not offer t2i"
    ]
    assert run(request(capability="audio"), workers=[worker()]).reasons == ["feasibility: no registry model offers audio"]
    assert run(request(quant="fp8"), workers=[worker()]).reasons == ["feasibility: test-image has no quantization fp8"]
    limited = run(request(params={"resolution": "640x640"}), workers=[worker()])
    assert limited.reasons == ["feasibility: test-image does not support 640x640 (supported: 512x512, 1024x1024)"]


GRID_VIDEO = TEST_MODELS[1].model_copy(
    update={
        "capabilities": ["t2v", "i2v", "t2i", "i2i"],
        "license": TEST_MODELS[0].license,  # no geo exclusion, so Settings() routes it
        "limits": Limits(resolutions=["832x480"], max_frames=81, min_frames=17, frames_step=8, fps=[16]),
        "defaults": {"steps": 10, "frames": 41, "fps": 16, "resolution": "832x480"},
    }
)


def run_grid(capability: str, frames: int | None):
    params = {} if frames is None else {"frames": frames}
    return run(request(capability=capability, model="test-video", params=params), workers=[worker()], models=[GRID_VIDEO])


def test_video_frame_counts_on_the_grid_route():
    for frames in (17, 25, 41, 81, None):  # None: the registry default (41) fills it
        assert run_grid("t2v", frames).feasible, frames
    assert run_grid("i2v", 73).feasible


def test_video_frame_counts_off_the_grid_are_refused_with_a_reason():
    assert run_grid("t2v", 9).reasons == ["feasibility: test-video renders at least 17 frames, 9 requested"]
    assert run_grid("i2v", 30).reasons == ["feasibility: test-video renders 17 + a multiple of 8 frames, 30 requested (nearest: 25 or 33)"]
    # When the upper neighbour exceeds max_frames, only the lower one is named.
    edge = GRID_VIDEO.model_copy(update={"limits": GRID_VIDEO.limits.model_copy(update={"max_frames": 75})})
    off = run(request(capability="t2v", model="test-video", params={"frames": 74}), workers=[worker()], models=[edge])
    assert off.reasons == ["feasibility: test-video renders 17 + a multiple of 8 frames, 74 requested (nearest: 73)"]
    # max_frames is checked first, as before.
    assert run_grid("t2v", 89).reasons == ["feasibility: test-video renders at most 81 frames, 89 requested"]


def test_a_duration_becomes_the_nearest_frame_count_on_the_grid():
    # 16 fps on 17 + 8n: 3 s = 48 frames -> 49; 1 s = 16 -> 17 (the minimum); 10 s = 160 -> 81 (max_frames)
    for duration, frames in ((3, 49), (1, 17), (10, 81), (2.5, 41)):
        req = request(capability="t2v", model="test-video", params={"duration_s": duration})
        assert effective_params(req, GRID_VIDEO).frames == frames, duration
    # Explicit frames win, and a still image takes no frames from a duration.
    assert effective_params(request(capability="t2v", params={"duration_s": 3, "frames": 25}), GRID_VIDEO).frames == 25
    assert effective_params(request(capability="t2i", params={"duration_s": 3}), GRID_VIDEO).frames == 41  # the default, unused
    assert run(request(capability="t2v", model="test-video", params={"duration_s": 3}), workers=[worker()], models=[GRID_VIDEO]).feasible


def test_still_images_are_not_checked_against_the_frame_grid():
    # Wan2GP's image mode ignores frames (it renders the shortest clip and keeps its first frame).
    for capability in ("t2i", "i2i"):
        for frames in (1, 30, None):
            assert run_grid(capability, frames).feasible, (capability, frames)


def test_still_images_skip_frame_fps_and_duration_limits_but_not_the_resolution():
    # Image mode ignores frames, fps and duration, so limits on them cannot refuse a still image; a clip keeps them.
    timed = GRID_VIDEO.model_copy(update={"limits": GRID_VIDEO.limits.model_copy(update={"max_duration_s": 5.0})})

    def limited(capability: str, params: dict):
        return run(request(capability=capability, model="test-video", params=params), workers=[worker()], models=[timed])

    ignored = {"frames": 2000, "fps": 30, "duration_s": 99.0}
    for capability in ("t2i", "i2i"):
        assert limited(capability, ignored).feasible, (capability, limited(capability, ignored).reasons)
        for key, value in ignored.items():
            assert limited(capability, {key: value}).feasible, (capability, key)
        assert limited(capability, {"resolution": "640x640"}).reasons == [
            "feasibility: test-video does not support 640x640 (supported: 832x480)"
        ]
    assert limited("t2v", {"frames": 2000}).reasons == ["feasibility: test-video renders at most 81 frames, 2000 requested"]
    assert limited("i2v", {"fps": 30}).reasons == ["feasibility: test-video does not support 30 fps"]
    assert limited("i2v", {"duration_s": 99.0}).reasons == ["feasibility: test-video renders at most 5 s, 99 s requested"]


def test_ltx_frame_grid_from_the_registry_applies_to_clips_only():
    models = Registry.load().all()
    ltx = next(m for m in models if m.id == "ltx-2.3-distilled-22b")
    installed = frozenset(("ltx-2.3-distilled-22b", q.id) for q in ltx.quantizations)
    served = tuple(b.model_type for b in ltx.engines)

    def ltx_run(capability: str, frames: int):
        req = request(capability=capability, model="ltx-2.3-distilled-22b", params={"frames": frames})
        return run(req, workers=[worker(models=served)], installed=installed, models=models)

    assert ltx_run("t2v", 121).feasible and ltx_run("i2v", 17).feasible
    assert ltx_run("t2v", 1).reasons == ["feasibility: ltx-2.3-distilled-22b renders at least 17 frames, 1 requested"]
    assert ltx_run("i2v", 120).reasons == [
        "feasibility: ltx-2.3-distilled-22b renders 17 + a multiple of 8 frames, 120 requested (nearest: 113 or 121)"
    ]
    assert ltx_run("t2i", 1).feasible and ltx_run("t2i", 120).feasible
    # Beyond max_frames (737), with an fps and a duration LTX-2.3 does not offer: image mode ignores all three.
    still = request(capability="t2i", model="ltx-2.3-distilled-22b", params={"frames": 2000, "fps": 30, "duration_s": 99.0})
    assert run(still, workers=[worker(models=served)], installed=installed, models=models).feasible
    # LTX-2.3 cannot edit an image, so it offers no i2i.
    assert ltx_run("i2i", 1).reasons == ["feasibility: ltx-2.3-distilled-22b does not offer i2i"]
    assert ltx_run("t2v", 745).reasons == ["feasibility: ltx-2.3-distilled-22b renders at most 737 frames, 745 requested"]


def test_models_without_frames_are_unaffected_by_the_frame_grid():
    assert TEST_MODELS[0].limits.min_frames is None
    assert run(request(params={"frames": 3}), workers=[worker()]).feasible
    # A video model without a grid keeps only its max_frames check.
    assert run(request(capability="t2v", params={"frames": 30}), workers=[worker()], settings=Settings(country="US")).feasible


def test_worker_must_serve_the_engine_model_of_the_pinned_quant():
    result = run(request(quant="Q8_0"), workers=[worker(models=("test_image",))])
    assert not result.feasible
    assert result.reasons == ["feasibility: no online worker on local serves wan2gp test_image_q8"]
    assert run(request(quant="Q8_0"), workers=[worker()]).route.quant == "Q8_0"


def test_calibration_wont_run_is_infeasible_and_runtime_comes_from_calibration():
    wont = run(request(quant="bf16"), workers=[worker()], calib=[calibration(CalibrationStatus.WONT_RUN, detail="needs 52 GB VRAM")])
    assert wont.reasons == ["feasibility: test-image bf16 does not run on local (needs 52 GB VRAM)"]

    timed = run(request(params={"steps": 6}), workers=[worker()], calib=[calibration(CalibrationStatus.RUNS, seconds_per_step=2.5)])
    assert timed.eta_seconds == 15.0
    assert timed.reasons[-2] == "runtime: 15 s"


def ltx_benchmark_row(status: CalibrationStatus, seconds_per_step: float | None = None, detail: str | None = None) -> CalibrationResult:
    """The row a calibration run stores for LTX-2.3 int8 at its default resolution 1280x704."""
    return CalibrationResult(
        host_id="local",
        model_id="ltx-2.3-distilled-22b",
        quant="int8",
        resolution="1280x704",
        status=status,
        seconds_per_step=seconds_per_step,
        detail=detail,
        engine="wan2gp",
        measured_at=datetime(2026, 12, 1, tzinfo=UTC),
    )


def ltx_plan(row: CalibrationResult, capability: str, **params):
    models = Registry.load().all()
    ltx = next(m for m in models if m.id == "ltx-2.3-distilled-22b")
    req = request(capability=capability, model=ltx.id, quant="int8", params=params)
    served = tuple(b.model_type for b in ltx.engines)
    return run(req, workers=[worker(models=served)], calib=[row], installed=frozenset({(ltx.id, "int8")}), models=models)


def test_a_benchmark_row_applies_to_every_job_of_its_quantization_at_its_resolution():
    # One row per host, model, quantization and resolution (#4): a measured LTX row gives every capability and clip
    # length at 1280x704 an ETA (the locked 8 steps).
    runs = ltx_benchmark_row(CalibrationStatus.RUNS, seconds_per_step=12.5)
    for capability, params in (("t2v", {}), ("t2v", {"frames": 241}), ("t2i", {}), ("i2v", {})):
        assert ltx_plan(runs, capability, **params).eta_seconds == 12.5 * 8, (capability, params)
    # A shorter clip is scaled by its frames against the benchmark's 241 (#137), and the reasons say so.
    short = ltx_plan(runs, "t2v", frames=121)
    assert short.eta_seconds == pytest.approx(12.5 * 8 * 121 / 241)
    assert short.reasons[-2] == "runtime: about 50 s, scaled from the benchmark's 241 frames to 121"

    # The known limit of one benchmark per quantization: a `wont_run` row blocks every job at that resolution.
    oom = ltx_benchmark_row(CalibrationStatus.WONT_RUN, detail="ran out of the GPU's memory of 15.9 GB at 1280x704")
    for capability, params in (("t2v", {}), ("t2v", {"frames": 121}), ("t2i", {})):
        assert ltx_plan(oom, capability, **params).reasons == [
            "feasibility: ltx-2.3-distilled-22b int8 does not run on local (ran out of the GPU's memory of 15.9 GB at 1280x704)"
        ], (capability, params)


def ltx_tier_rows() -> list[CalibrationResult]:
    """A calibration run of LTX-2.3 int8 at its three tier resolutions: draft and balanced run, best ran out of memory."""
    draft = ltx_benchmark_row(CalibrationStatus.RUNS, seconds_per_step=6.0).model_copy(update={"resolution": "960x512"})
    balanced = ltx_benchmark_row(CalibrationStatus.RUNS, seconds_per_step=12.5).model_copy(update={"peak_vram_mb": 9000})
    best = ltx_benchmark_row(CalibrationStatus.WONT_RUN, detail="ran out of the GPU's memory of 15.9 GB at 1920x1088")
    return [draft, balanced, best.model_copy(update={"resolution": "1920x1088"})]


def ltx_tier_plan(resolution: str):
    models = Registry.load().all()
    ltx = next(m for m in models if m.id == "ltx-2.3-distilled-22b")
    req = request(capability="t2v", model=ltx.id, quant="int8", params={"resolution": resolution})
    served = tuple(b.model_type for b in ltx.engines)
    return run(req, workers=[worker(models=served)], calib=ltx_tier_rows(), installed=frozenset({(ltx.id, "int8")}), models=models)


def test_a_tier_resolution_uses_its_own_row_with_status_eta_and_peak():
    balanced = ltx_tier_plan("1280x704")
    assert (balanced.eta_seconds, balanced.peak_vram_mb, balanced.status) == (100.0, 9000, CalibrationStatus.RUNS)
    assert "feasibility: calibration on local: runs" in balanced.reasons and balanced.reasons[-2] == "runtime: 100 s"
    draft = ltx_tier_plan("960x512")
    assert (draft.eta_seconds, draft.peak_vram_mb) == (48.0, None)  # the draft row has no peak reading
    best = ltx_tier_plan("1920x1088")
    assert best.reasons == [
        "feasibility: ltx-2.3-distilled-22b int8 does not run on local (ran out of the GPU's memory of 15.9 GB at 1920x1088)"
    ]


def test_another_resolution_is_judged_from_the_nearest_row_and_the_reasons_say_so():
    # 9:16 at the balanced pixel count: the balanced row's numbers, no peak (not measured there).
    portrait = ltx_tier_plan("704x1280")
    assert (portrait.feasible, portrait.eta_seconds, portrait.peak_vram_mb, portrait.status) == (True, 100.0, None, CalibrationStatus.RUNS)
    assert portrait.reasons[-2] == "runtime: about 100 s, estimated from the calibration at 1280x704 by pixel count"
    assert (
        "feasibility: calibration on local: runs, judged from the measurement at 1280x704 (runs); 704x1280 was not measured"
        in portrait.reasons
    )
    # At least as many pixels as a resolution that ran out of memory: refused.
    tall = ltx_tier_plan("1088x1920")
    assert tall.reasons == [
        "feasibility: ltx-2.3-distilled-22b int8 does not run on local at 1088x1920, as it did not run at 1920x1088 "
        "(ran out of the GPU's memory of 15.9 GB at 1920x1088)"
    ]
    # Between balanced and best, above every usable row: scaled up from balanced, status unknown.
    square = ltx_tier_plan("1408x1408")
    assert (square.feasible, round(square.eta_seconds), square.status) == (True, 220, None)
    assert "feasibility: calibration on local: unknown, judged from the measurement at 1280x704 (runs); 1408x1408 was not measured" in (
        square.reasons
    )


def test_a_request_without_tier_or_resolution_resolves_to_today_s_defaults_on_every_registry_model():
    # Gate 1 runs the default request; the balanced tier must not change what it renders.
    for model in (m for m in Registry.load().all() if not m.input_sized):  # upscalers and scorers have no tiers
        capability = model.capabilities[0]
        params = effective_params(request(capability=capability), model)
        assert (params.resolution, params.steps) == model.tier_params(QualityTier.BALANCED), model.id
        assert (params.resolution, params.steps) == (model.defaults["resolution"], model.defaults["steps"]), model.id


@pytest.mark.parametrize("model", [m for m in Registry.load().all() if not m.input_sized], ids=lambda m: m.id)
def test_every_tier_and_aspect_resolves_to_a_listed_resolution_and_the_native_aspect_keeps_the_tier_s_own(model):
    for tier in QualityTier:
        base, _ = model.tier_params(tier)
        for aspect in Aspect:
            resolved = aspect_resolution(model, base, aspect)
            assert resolved in model.limits.resolutions, (tier, aspect, resolved)
            width, height = (int(n) for n in resolved.split("x"))
            assert abs(width / height - aspect.ratio) / aspect.ratio <= 0.08, (tier, aspect, resolved)
        assert aspect_resolution(model, base, None) == base
    width, height = (int(n) for n in model.tier_params(QualityTier.BALANCED)[0].split("x"))
    native = Aspect.SQUARE if width == height else Aspect.LANDSCAPE
    assert [aspect_resolution(model, model.tier_params(t)[0], native) for t in QualityTier] == [
        model.tier_params(t)[0] for t in QualityTier
    ]


def test_effective_params_take_explicit_params_then_tier_and_aspect_then_defaults():
    wan = Registry.load().get("wan-2.2-t2v-14b")
    draft = effective_params(request(capability="t2v", quality="draft"), wan)
    assert (draft.resolution, draft.steps, draft.frames) == ("672x384", 20, 81)
    portrait = effective_params(request(capability="t2v", quality="best", aspect="9:16"), wan)
    assert (portrait.resolution, portrait.steps) == ("720x1280", 30)
    explicit = effective_params(
        request(capability="t2v", quality="draft", aspect="9:16", params={"resolution": "832x480", "steps": 12}), wan
    )
    assert (explicit.resolution, explicit.steps) == ("832x480", 12)


def test_an_aspect_a_model_does_not_list_is_refused_with_a_reason():
    # The test image model lists 512x512 and 1024x1024 only: no 16:9 resolution.
    result = run(request(aspect="16:9"), workers=[worker()])
    assert not result.feasible
    assert "feasibility: test-image lists no 16:9 resolution near its balanced tier's 512x512" in result.reasons
    assert run(request(aspect="1:1"), workers=[worker()]).feasible


def test_ranking_prefers_measured_runs_over_uncalibrated():
    result = run(request(), workers=[worker()], calib=[calibration(CalibrationStatus.RUNS, quant="Q8_0", seconds_per_step=1.0)])
    assert result.route.quant == "Q8_0"
    assert result.eta_seconds == 4.0  # registry default of 4 steps


def test_remote_hosts_need_approval_and_have_unknown_cost():
    result = run(request(data_class="public"), hosts=[REMOTE], workers=[worker("remote-1")])
    assert result.route.host_id == "remote-1"
    assert result.cost_eur is None
    assert result.requires_approval
    over_budget = run(request(data_class="public", budget_eur=1.0), hosts=[REMOTE], workers=[worker("remote-1")])
    assert over_budget.reasons == ["cost: remote-1 has no price within the budget of €1.00"]


def test_effective_params_fill_registry_defaults():
    params = effective_params(request(params={"steps": 2, "extra": {"tile": 1}}), TEST_MODELS[0], seed=7)
    assert (params.steps, params.resolution, params.seed, params.extra) == (2, "512x512", 7, {"tile": 1})


def test_only_installed_quantizations_route_and_the_rest_name_model_and_quantization():
    only_q8 = run(request(), workers=[worker()], installed={("test-image", "Q8_0")})
    assert only_q8.route.quant == "Q8_0"  # although bf16 comes first in the registry

    nothing = run(request(), workers=[worker()], installed=set())
    assert not nothing.feasible
    assert nothing.reasons == [
        "feasibility: test-image bf16 is not installed on local",
        "feasibility: test-image Q8_0 is not installed on local",
    ]

    # A failed or unfinished install is not installed: the core passes only complete installs.
    pinned = run(request(quant="bf16"), workers=[worker()], installed={("test-image", "Q8_0")})
    assert pinned.reasons == ["feasibility: test-image bf16 is not installed on local"]


def test_hosts_without_a_known_model_store_are_not_checked_for_installs():
    # The core knows only the local model store; a remote host it does not name keeps routing as before (#17, #18).
    result = run(request(data_class="public"), hosts=[LOCAL, REMOTE], workers=[worker("remote-1")], installed=set())
    assert result.route.host_id == "remote-1"
    assert not any("installed" in reason for reason in result.reasons)


def test_preference_ranks_after_cost_and_before_calibration_and_registry_order():
    preferred = TEST_MODELS[1].model_copy(update={"capabilities": ["t2i"], "preference": 1, "license": TEST_MODELS[0].license})
    models = [TEST_MODELS[0], preferred]
    result = run(request(), workers=[worker()], models=models)
    assert result.route.model_id == "test-video"  # registry order alone would pick test-image

    measured = [calibration(CalibrationStatus.RUNS, seconds_per_step=1.0)]  # test-image bf16 runs, test-video is not measured
    assert run(request(), workers=[worker()], models=models, calib=measured).route.model_id == "test-video"

    remote_preferred = run(
        request(data_class="public", model=None),
        hosts=[LOCAL, REMOTE],
        workers=[worker("local", models=("test_image",)), worker("remote-1", models=("test_video",))],
        models=models,
    )
    assert (remote_preferred.route.model_id, remote_preferred.route.host_id) == ("test-image", "local")  # cost first


def test_t2i_with_every_mvp_model_installed_prefers_z_image_turbo():
    registry = Registry.load()
    models = registry.all()
    installed = frozenset((m.id, q.id) for m in models for q in m.quantizations)
    served = frozenset(b.model_type for m in models for b in m.engines)
    result = run(request(), workers=[worker(models=tuple(served))], installed=installed, models=models)
    assert result.route.model_id == "z-image-turbo"
    candidates = {m.id for m in models if "t2i" in m.capabilities}
    assert candidates == {"ltx-2.3-distilled-22b", "ltx-2.3-dev-22b", "wan-2.2-t2v-14b", "z-image-turbo", "flux2-klein-4b"}


# ---------------------------------------------------------------- model switches (#170)


def holding(loaded: tuple[str, str] | None) -> WorkerInfo:
    return WorkerInfo(id="w-local", host_id="local", engine="wan2gp", models=frozenset(("test_image", "test_image_q8")), loaded=loaded)


def switch_plan(loaded: tuple[str, str] | None, load_times=None, **fields):
    req = request(params={"steps": 6}, **fields)
    calib = [calibration(CalibrationStatus.RUNS, seconds_per_step=2.5), calibration(CalibrationStatus.RUNS, "Q8_0", seconds_per_step=2.5)]
    args = (req, req.data_class, TEST_MODELS, [LOCAL], [holding(loaded)], calib, Settings())
    return plan(*args, installed={"local": EVERY_QUANT}, load_times=load_times)


def test_the_estimate_adds_the_load_time_when_the_worker_holds_another_model():
    result = switch_plan(("test_image_q8", "Q8_0"), {("local", "test-image", "bf16"): 40.0}, quant="bf16")
    assert (result.eta_seconds, result.load_seconds) == (55.0, 40.0)
    assert result.reasons[-2:] == [
        "runtime: 15 s",
        "runtime: the worker on local holds test_image_q8 Q8_0, so it loads test-image bf16 first (about 40 s more, about 55 s in all)",
    ]


def test_the_estimate_leaves_the_load_time_out_when_the_worker_holds_the_model():
    result = switch_plan(("test_image", "bf16"), {("local", "test-image", "bf16"): 40.0}, quant="bf16")
    assert (result.eta_seconds, result.load_seconds) == (15.0, None)
    assert result.reasons[-1] == "runtime: the worker on local holds test_image bf16, so no model load"


def test_a_load_time_not_measured_yet_keeps_the_steps_estimate_and_says_so():
    result = switch_plan(None, quant="bf16")
    assert (result.eta_seconds, result.load_seconds) == (15.0, None)
    assert result.reasons[-1] == (
        "runtime: the worker on local holds no model, so it loads test-image bf16 first; its load time is not measured yet"
    )


def test_the_same_model_in_another_quantization_is_a_switch():
    result = switch_plan(("test_image", "bf16"), {("local", "test-image", "Q8_0"): 30.0}, quant="Q8_0")
    assert (result.eta_seconds, result.load_seconds) == (45.0, 30.0)


def test_the_held_model_wins_an_otherwise_equal_choice():
    """Owner decision (#170): of equal candidates the one a worker holds goes first, with or without a measured load."""
    times = {("local", "test-image", "bf16"): 40.0}
    held_q8 = switch_plan(("test_image_q8", "Q8_0"), times)
    assert (held_q8.route.quant, held_q8.eta_seconds, held_q8.load_seconds) == ("Q8_0", 15.0, None)
    assert switch_plan(("test_image", "bf16"), times).route.quant == "bf16"
    assert switch_plan(None, times).route.quant == "bf16"  # nothing held: registry order; an unmeasured Q8_0 gains nothing


def test_the_held_model_does_not_beat_a_better_calibration_status():
    req = request(params={"steps": 6})
    calib = [calibration(CalibrationStatus.RUNS, seconds_per_step=2.5), calibration(CalibrationStatus.SLOW, "Q8_0", seconds_per_step=2.5)]
    args = (req, req.data_class, TEST_MODELS, [LOCAL], [holding(("test_image_q8", "Q8_0"))], calib, Settings())
    assert plan(*args, installed={"local": EVERY_QUANT}).route.quant == "bf16"


def test_recipe_steps_ignore_the_held_model_so_a_recipe_picks_the_same_route_whatever_ran_before():
    """#12: without `prefer_held` the tie of #170 falls to registry order, held model or not."""
    req = request(params={"steps": 6})
    calib = [calibration(CalibrationStatus.RUNS, seconds_per_step=2.5), calibration(CalibrationStatus.RUNS, "Q8_0", seconds_per_step=2.5)]
    for loaded in (("test_image_q8", "Q8_0"), ("test_image", "bf16"), None):
        args = (req, req.data_class, TEST_MODELS, [LOCAL], [holding(loaded)], calib, Settings())
        assert plan(*args, installed={"local": EVERY_QUANT}, prefer_held=False).route.quant == "bf16"
