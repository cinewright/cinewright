"""Router: map a `JobRequest` to model, quantization and host.

Pure functions over snapshots the core passes in. Check order for every candidate
(model, quantization, host):

1. policy: the host accepts the job's data class (biometric data never leaves local hosts), and
   the model licence has no geo exclusion for the configured country (`EU` covers EU members)
2. feasibility: capability, an `end` input only on a model with `end_frame` (#148), sound (`params.audio`, #149: true
   needs a clip on a model with `sound`, false one without; an image has none), pinned quantization, model limits
   (resolution; for a clip also frames, on the model's grid, fps and duration, which a still image skips), every LoRA
   of the request fits the model (its family, #45), the quantization and every LoRA installed on the host (only for
   hosts whose installs the core passes in: the local model store), an online worker on the host that serves the
   engine model, calibration not `wont_run` (see "Calibration lookup")
3. cost: local hosts cost 0 EUR; other hosts have no price yet, so their cost is unknown
4. runtime: `seconds_per_step * steps` when calibrated, else unknown; a clip's runtime is scaled by its frame count
   against the benchmark's (the registry default), which the reasons say. When no worker on the host that serves the
   engine model holds it in the quantization (`WorkerInfo.loaded`, from the worker's heartbeat), the worker loads it
   first: its measured load time (`load_times`, #170) is added to the ETA, or the reasons say it is not measured yet.
   Among candidates of equal cost, preference and calibration status, one whose model a worker holds goes first (owner
   decision, 2026-12-02); the rest rank by the runtime without the load, so a measured load does not count against a
   model whose load was never measured

Parameters (`effective_params`, #137): explicit `params` win; then the request's quality tier (`quality_tiers`:
resolution and steps) and aspect ratio (`aspect_resolution`); then the registry defaults. A request that names neither
tier nor aspect gets the balanced tier, which equals the registry defaults.

The first failing check is the candidate's reason. Feasible candidates are ranked by cost, then (for a job with an `end`
input, #241) whether the model's end frames passed the visual QA (`end_frame_qa`; such a model also runs the job at no
lower tier than the one that passed), the model's registry `preference` (higher first), calibration status, whether a
worker holds the model, and runtime (without a model load), then by registry order.

Calibration lookup (#136): calibration measures each quality tier's resolution of a model (`quality_tiers`), so a
request at one of those resolutions uses its row: status, peak VRAM and `seconds_per_step * steps`. A request at another
resolution (another aspect ratio, an explicit resolution) is a heuristic, which the route reasons name:

- it does not run when a row at a resolution with no more pixels says `wont_run` (more pixels need more memory);
- otherwise its runtime is estimated from the usable row with the fewest pixels at or above its own (else the one
  with the most pixels), scaled by the pixel count; its status is that row's when the row has at least as many pixels,
  else unknown; its peak VRAM is unknown.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import Any

from cinewright.api.schemas import (
    Aspect,
    CalibrationResult,
    CalibrationStatus,
    Capability,
    DataClass,
    HostKind,
    InputRole,
    JobParams,
    JobRequest,
    LoraDescriptor,
    ModelDescriptor,
    QualityTier,
    Route,
    Settings,
    pixels,
)

EU_COUNTRIES = frozenset("AT BE BG CY CZ DE DK EE ES FI FR GR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split())
_DATA_CLASS_RANK = {DataClass.PUBLIC: 0, DataClass.PRIVATE: 1, DataClass.BIOMETRIC: 2}
_STATUS_RANK = {CalibrationStatus.RUNS: 0, CalibrationStatus.SLOW: 1, None: 2}
# Jobs that return one still image. Wan2GP's image mode renders the model's shortest clip and keeps its first frame, so
# frames, fps and duration do not apply: neither the limit checks nor provenance (`core/assets.py`) use them.
IMAGE_CAPABILITIES = frozenset({Capability.T2I, Capability.I2I})
# Jobs that enlarge their one input, an image or a clip (#147): the output keeps the input's frames, fps and sound, so
# only `params.scale` applies, checked against the model's `limits.scales`.
INPUT_SIZED_CAPABILITIES = frozenset({Capability.UPSCALE})


@dataclass(frozen=True)
class HostInfo:
    id: str
    name: str
    kind: HostKind
    allowed_data_classes: frozenset[DataClass]


@dataclass(frozen=True)
class WorkerInfo:
    id: str
    host_id: str
    engine: str
    models: frozenset[str]
    loaded: tuple[str, str] | None = None  # (engine model, quantization) its engine holds, as last reported; None = none
    scorer: str | None = None  # the scorer it rates quality-loop candidates with (#16); None = it scores none


@dataclass(frozen=True)
class Plan:
    route: Route | None
    reasons: list[str] = field(default_factory=list)
    eta_seconds: float | None = None
    cost_eur: float | None = None
    requires_approval: bool = False
    peak_vram_mb: int | None = None
    status: CalibrationStatus | None = None
    params: JobParams | None = None
    load_seconds: float | None = None  # the part of `eta_seconds` the worker spends loading the model first

    @property
    def feasible(self) -> bool:
        return self.route is not None


def strictest(classes: Sequence[DataClass]) -> DataClass:
    return max(classes, key=_DATA_CLASS_RANK.__getitem__)


def geo_excluded(exclusions: Sequence[str], country: str) -> bool:
    return country in exclusions or ("EU" in exclusions and country in EU_COUNTRIES)


def host_accepts(host: HostInfo, data_class: DataClass) -> bool:
    if data_class == DataClass.BIOMETRIC and host.kind != HostKind.LOCAL:
        return False
    return data_class in host.allowed_data_classes


ASPECT_TOLERANCE = 0.08  # a listed resolution counts as an aspect ratio within 8 % (1280x704 and 832x480 are 16:9)


def _ratio(resolution: str) -> float:
    width, _, height = resolution.lower().partition("x")
    return int(width) / int(height)


def _matches(resolution: str, aspect: Aspect) -> bool:
    return abs(_ratio(resolution) - aspect.ratio) / aspect.ratio <= ASPECT_TOLERANCE


def aspect_resolution(model: ModelDescriptor, base: str, aspect: Aspect | None) -> str | None:
    """The resolution of `aspect` for a tier resolution `base`: `base` itself when it has that shape, else the model's
    listed resolution of that shape whose pixel count is nearest (by ratio); None when the model lists none."""
    if aspect is None or _matches(base, aspect):
        return base
    size = pixels(base)
    shaped = [r for r in model.limits.resolutions if _matches(r, aspect)]
    if not shaped:
        return None
    return min(shaped, key=lambda r: (abs(math.log(pixels(r) / size)), -pixels(r), r))


def tier_resolution(request: JobRequest, model: ModelDescriptor) -> str | None:
    """The resolution the request's tier and aspect give on `model` (None when the aspect has no listed resolution)."""
    base, _ = model.tier_params(request.quality)
    return aspect_resolution(model, base, request.aspect)


def duration_frames(model: ModelDescriptor, duration_s: float, fps: Any) -> int | None:
    """The frame count on the model's grid (`min_frames + n * frames_step`, up to `max_frames`) nearest `duration_s` at
    `fps`; None when the model has no frame grid or no frame rate, so the registry default applies."""
    limits = model.limits
    first, step = limits.min_frames, limits.frames_step
    if first is None or step is None or not isinstance(fps, int | float) or fps <= 0:
        return None
    frames = first + max(0, round((duration_s * fps - first) / step)) * step
    if limits.max_frames is not None and frames > limits.max_frames:
        frames = first + max(0, (limits.max_frames - first) // step) * step
    return frames


def effective_params(request: JobRequest, model: ModelDescriptor, seed: int | None = None) -> JobParams:
    """Request parameters with the quality tier, the aspect ratio and the model's registry defaults filled in where the
    request left them open, in that order (see the module docstring). An upscale model has no tiers: its output size
    follows the input, so of the parameters only the scale (and seed) apply, the model's default filling an open scale."""
    if request.capability == Capability.LORA_TRAINING:  # a training has no generation parameters, only its resolution (#15)
        resolution = model.training.resolution if model.training is not None else None
        return JobParams(resolution=resolution, seed=seed if seed is not None else request.params.seed)
    if model.understander:  # no media out, so no resolution, frames or scale (#16)
        return JobParams(seed=seed if seed is not None else request.params.seed, extra=dict(request.params.extra))
    if model.upscaler:
        scale = request.params.scale if request.params.scale is not None else model.defaults.get("scale")
        return JobParams(scale=scale, seed=seed if seed is not None else request.params.seed, extra=dict(request.params.extra))
    params = request.params.model_dump(exclude={"extra"})
    tier_base, tier_steps = model.tier_params(request.quality)
    if params.get("resolution") is None:
        params["resolution"] = tier_resolution(request, model) or tier_base
    if params.get("steps") is None and tier_steps is not None:
        params["steps"] = tier_steps
    if params.get("frames") is None and params.get("duration_s") and request.capability not in IMAGE_CAPABILITIES:
        params["frames"] = duration_frames(model, params["duration_s"], params.get("fps") or model.defaults.get("fps"))
    known = set(JobParams.model_fields) - {"extra", "seed"}
    extra: dict[str, Any] = {}
    for key, value in model.defaults.items():
        if key in known:
            if params.get(key) is None:
                params[key] = value
        elif key != "seed":
            extra[key] = value
    extra.update(request.params.extra)
    if seed is not None:
        params["seed"] = seed
    params["audio"] = None if request.capability in IMAGE_CAPABILITIES else model.sound  # what the clip gets (#149)
    return JobParams.model_validate({**params, "extra": extra})


def _sound_problem(request: JobRequest, model: ModelDescriptor) -> str | None:
    """Why `model` cannot give the sound `params.audio` asks for (#149); None when it can or the request leaves it open."""
    wanted = request.params.audio
    if wanted is None:
        return None
    if request.capability in INPUT_SIZED_CAPABILITIES:
        return f"{request.capability} keeps the sound of its input, so it cannot run with audio set"
    if request.capability in IMAGE_CAPABILITIES:
        return f"an image has no sound, so {request.capability} cannot run with audio" if wanted else None
    if wanted and not model.sound:
        return f"{model.id} makes clips without sound"
    if not wanted and model.sound:
        return f"{model.id} always adds sound to its clips"
    return None


def _limit_problem(params: JobParams, model: ModelDescriptor, capability: Capability) -> str | None:
    limits = model.limits
    if capability in INPUT_SIZED_CAPABILITIES:
        if params.scale not in limits.scales:
            offered = ", ".join(f"x{scale:g}" for scale in limits.scales)
            return f"{model.id} does not upscale by x{params.scale:g} (offered: {offered})"
        return None
    if params.resolution and limits.resolutions and params.resolution not in limits.resolutions:
        return f"{model.id} does not support {params.resolution} (supported: {', '.join(limits.resolutions)})"
    if capability in IMAGE_CAPABILITIES:  # the engine ignores frames, fps and duration for a still image
        return None
    if params.frames and limits.max_frames and params.frames > limits.max_frames:
        return f"{model.id} renders at most {limits.max_frames} frames, {params.frames} requested"
    if params.frames:
        problem = _frame_grid_problem(params.frames, model)
        if problem:
            return problem
    if params.fps and limits.fps and params.fps not in limits.fps:
        return f"{model.id} does not support {params.fps} fps"
    if params.duration_s and limits.max_duration_s and params.duration_s > limits.max_duration_s:
        return f"{model.id} renders at most {limits.max_duration_s:g} s, {params.duration_s:g} s requested"
    return None


def _frame_grid_problem(frames: int, model: ModelDescriptor) -> str | None:
    """Why a clip of `frames` frames is off the model's grid (`min_frames + n * frames_step`); None when it is on it."""
    first, step = model.limits.min_frames, model.limits.frames_step
    if first is None or step is None:
        return None
    if frames < first:
        return f"{model.id} renders at least {first} frames, {frames} requested"
    if (frames - first) % step == 0:
        return None
    lower = frames - (frames - first) % step
    nearest = [lower, lower + step] if model.limits.max_frames is None or lower + step <= model.limits.max_frames else [lower]
    return f"{model.id} renders {first} + a multiple of {step} frames, {frames} requested (nearest: {' or '.join(str(n) for n in nearest)})"


@dataclass(frozen=True)
class Measured:
    """What the calibration says about one candidate at the request's resolution (see "Calibration lookup")."""

    source: CalibrationResult | None = None  # the row the numbers come from
    failed: CalibrationResult | None = None  # the `wont_run` row that rules the candidate out
    exact: bool = True  # the source or failed row measured the request's own resolution
    resolution: str | None = None

    @property
    def status(self) -> CalibrationStatus | None:
        if self.source is None:
            return None
        if self.exact or self.resolution is None or pixels(self.source.resolution) >= pixels(self.resolution):
            return self.source.status
        return None

    @property
    def peak_vram_mb(self) -> int | None:
        return self.source.peak_vram_mb if self.source is not None and self.exact else None

    def eta(self, steps: int | None, frame_scale: float = 1.0) -> float | None:
        if self.source is None or not self.source.seconds_per_step or not steps:
            return None
        eta = self.source.seconds_per_step * steps * frame_scale
        if not self.exact and self.resolution is not None:
            eta *= pixels(self.resolution) / pixels(self.source.resolution)
        return eta


def frame_scale(params: JobParams, model: ModelDescriptor, capability: Capability) -> float:
    """Runtime factor of a clip's frame count against the benchmark's, the registry default (1 for a still image)."""
    benchmarked = model.defaults.get("frames")
    if capability in IMAGE_CAPABILITIES | INPUT_SIZED_CAPABILITIES or not params.frames:
        return 1.0
    if not isinstance(benchmarked, int) or benchmarked <= 0:
        return 1.0
    return params.frames / benchmarked


def calibration_for(calibration: Sequence[CalibrationResult], host_id: str, model_id: str, quant: str, resolution: str | None) -> Measured:
    """The calibration of a host, model and quantization at `resolution` (any resolution when None)."""
    rows = [r for r in calibration if r.host_id == host_id and r.model_id == model_id and r.quant == quant]
    exact = rows if resolution is None else [r for r in rows if r.resolution == resolution]
    if exact:
        usable = [r for r in exact if r.status != CalibrationStatus.WONT_RUN]
        if not usable:
            return Measured(failed=exact[0], resolution=resolution)
        return Measured(source=min(usable, key=lambda r: _STATUS_RANK[r.status]), resolution=resolution)
    if resolution is None or not rows:
        return Measured(resolution=resolution)
    size = pixels(resolution)
    failed = [r for r in rows if r.status == CalibrationStatus.WONT_RUN and pixels(r.resolution) <= size]
    if failed:
        return Measured(failed=max(failed, key=lambda r: pixels(r.resolution)), exact=False, resolution=resolution)
    usable = [r for r in rows if r.status != CalibrationStatus.WONT_RUN]
    if not usable:
        return Measured(exact=False, resolution=resolution)
    above = [r for r in usable if pixels(r.resolution) >= size]
    source = min(above, key=lambda r: pixels(r.resolution)) if above else max(usable, key=lambda r: pixels(r.resolution))
    return Measured(source=source, exact=False, resolution=resolution)


_TIER_ORDER = list(QualityTier)


def _end_frame_tier(request: JobRequest, model: ModelDescriptor, end_job: bool) -> tuple[JobRequest, str | None]:
    """The request as it runs on `model` and the route reason for a job with an end frame (#241): a model whose end frames
    passed the visual QA at some tier runs the job at no lower tier (unless the request sets resolution and steps itself);
    one whose end frames did not pass is marked experimental."""
    if not end_job or not model.end_frame:
        return request, None
    tier = model.end_frame_qa
    if tier is None:
        return request, (
            f"quality: the end frames of {model.id} are experimental: they did not pass the visual QA, which saw the motion to "
            "the end image faked with a crossfade or a cut"
        )
    explicit = request.params.resolution is not None and request.params.steps is not None
    if not explicit and _TIER_ORDER.index(request.quality) < _TIER_ORDER.index(tier):
        return request.model_copy(update={"quality": tier}), (
            f"quality: the end frames of {model.id} passed the visual QA at {tier}, so the job runs at {tier}, not {request.quality}"
        )
    return request, f"quality: the end frames of {model.id} passed the visual QA at {tier}"


@dataclass(frozen=True)
class _Candidate:
    route: Route
    cost: float | None
    preference: int
    status: CalibrationStatus | None
    eta: float | None
    order: tuple[int, int, int]
    peak_vram_mb: int | None = None
    params: JobParams | None = None
    load_seconds: float | None = None
    steps_eta: float | None = None  # the runtime without a model load, which ranks candidates
    held: bool = False  # a serving worker holds the model in this quantization
    cast_prompt_only: bool = False  # the request's cast has reference images this model does not take (#14)
    cast_lora_missing: bool = False  # the request's cast has a trained LoRA (#15), but not for this model's family
    end_frame_experimental: bool = False  # a job with an end frame on a model whose end frames did not pass the QA (#241)


def _cast_reason(model: ModelDescriptor, references: int, undescribed: Sequence[str] = ()) -> str:
    if model.reference_images == 0:
        return f"feasibility: {model.id} takes no reference images, so the cast reaches it through the prompt only"
    taken = min(references, model.reference_images)
    reason = f"feasibility: {model.id} takes {taken} of the cast's {references} reference images"
    if undescribed:
        # On the reference PC VACE kept a character only when the entry's description named its look (#14).
        names = ", ".join(undescribed)
        reason += f"; warning: {names} has no description, and a reference model may lose its look without one: describe it in Cast"
    return reason


def plan(
    request: JobRequest,
    data_class: DataClass,
    models: Sequence[ModelDescriptor],
    hosts: Sequence[HostInfo],
    workers: Sequence[WorkerInfo],
    calibration: Sequence[CalibrationResult],
    settings: Settings,
    *,
    installed: Mapping[str, Set[tuple[str, str]]],
    loras: Sequence[LoraDescriptor] = (),
    installed_loras: Mapping[str, Set[str]] | None = None,
    load_times: Mapping[tuple[str, str, str], float] | None = None,
    prefer_held: bool = True,
    references: int = 0,
    cast_lora_families: Set[str] = frozenset(),
    undescribed: Sequence[str] = (),
) -> Plan:
    """Choose a route for `request`; `data_class` is the strictest class of the request and its inputs.

    `installed` maps a host id to the (model id, quantization) pairs installed on it. A host it does not name is
    not checked: the core knows only the local model store (remote hosts follow with #17 and #18). `loras` are the
    registry entries of the request's LoRAs, which the core resolved, and `installed_loras` maps a host id to the LoRA
    ids installed on it, again checked only for the hosts it names. `load_times` maps (host id, model id, quantization) to
    the seconds the latest load of that model took on the host. Without `prefer_held` the model a worker holds does not
    break ties (recipe steps, #12: the same recipe picks the same route whatever ran before). `references` counts the
    reference images of the request's cast (#14): with any, a model that takes reference images ranks before one that does
    not, right after cost; one that takes none still runs the job, with the cast described in the prompt only.
    `cast_lora_families` are the families of the trained LoRAs of the request's cast (#15), which only local hosts hold:
    with any, a local route on a model of such a family ranks next, before preference. `undescribed` names the cast's
    entries with reference images but no description; a route on a model that takes reference images warns about them.
    """
    if request.capability == Capability.LORA_TRAINING:
        return plan_training(request, data_class, models, hosts, workers, settings, installed=installed, references=references)
    installed_loras = installed_loras or {}
    load_times = load_times or {}
    if request.model is not None:
        candidates_models = [m for m in models if m.id == request.model]
        if not candidates_models:
            return Plan(None, [f"feasibility: model {request.model} is not in the registry"])
    else:
        candidates_models = [m for m in models if request.capability in m.capabilities]
        if not candidates_models:
            return Plan(None, [f"feasibility: no registry model offers {request.capability}"])

    reasons: list[str] = []
    accepted_hosts = []
    for index, host in enumerate(hosts):
        if host_accepts(host, data_class):
            accepted_hosts.append((index, host))
        elif data_class == DataClass.BIOMETRIC and host.kind != HostKind.LOCAL:
            reasons.append(f"policy: biometric data stays on local hosts, so {host.id} is excluded")
        else:
            reasons.append(f"policy: host {host.id} does not accept {data_class} data")
    if not accepted_hosts:
        reasons.append(f"policy: no host accepts {data_class} data")
        return Plan(None, _unique(reasons))

    end_job = any(item.role == InputRole.END for item in request.inputs)
    feasible: list[_Candidate] = []
    for model_index, model in enumerate(candidates_models):
        if geo_excluded(model.license.geo_exclusions, settings.country):
            reasons.append(f"policy: the licence of {model.id} ({model.license.name}) excludes {settings.country}")
            continue
        if request.capability not in model.capabilities:
            reasons.append(f"feasibility: {model.id} does not offer {request.capability}")
            continue
        if end_job and not model.end_frame:
            reasons.append(f"feasibility: {model.id} takes no end frame")
            continue
        if references < model.reference_images_min:
            reasons.append(f"feasibility: {model.id} needs at least {model.reference_images_min} reference images of the cast")
            continue
        sound = _sound_problem(request, model)
        if sound:
            reasons.append(f"feasibility: {sound}")
            continue
        model_request, end_reason = _end_frame_tier(request, model, end_job)
        unfit = [lora for lora in loras if model.lora_dir is None or lora.family != model.family]
        if unfit:
            reasons += [f"feasibility: LoRA {lora.id} is made for {lora.family} models, not for {model.id}" for lora in unfit]
            continue
        quants = [q for q in model.quantizations if request.quant is None or q.id == request.quant]
        if not quants:
            reasons.append(f"feasibility: {model.id} has no quantization {request.quant}")
            continue
        if not model.input_sized and request.params.resolution is None and tier_resolution(model_request, model) is None:
            base, _ = model.tier_params(model_request.quality)
            reasons.append(f"feasibility: {model.id} lists no {request.aspect} resolution near its {model_request.quality} tier's {base}")
            continue
        params = effective_params(model_request, model)
        problem = _limit_problem(params, model, request.capability)
        if problem:
            reasons.append(f"feasibility: {problem}")
            continue
        for quant_index, quant in enumerate(model.quantizations):
            if quant not in quants:
                continue
            quant_bindings = [b for b in model.engines if b.quant == quant.id]
            bindings = [b for b in quant_bindings if b.serves(request.capability)]
            if not bindings and quant_bindings and request.quant != quant.id:
                continue  # a quantization for other jobs only, such as the base model LoRA training uses (#15)
            if not bindings:
                reasons.append(f"feasibility: no engine binding for {model.id} {quant.id} serves {request.capability}")
                continue
            for host_index, host in accepted_hosts:
                host_installed = installed.get(host.id)
                if host_installed is not None and (model.id, quant.id) not in host_installed:
                    reasons.append(f"feasibility: {model.id} {quant.id} is not installed on {host.id}")
                    continue
                cast_lora = host.kind == HostKind.LOCAL and model.lora_dir is not None and model.family in cast_lora_families
                host_loras = installed_loras.get(host.id)
                absent = [lora.id for lora in loras if host_loras is not None and lora.id not in host_loras]
                if absent:
                    reasons += [f"feasibility: LoRA {lora_id} is not installed on {host.id}" for lora_id in absent]
                    continue
                installed_on = f" and is installed on {host.id}" if host_loras is not None else ""
                binding = next(
                    (
                        b
                        for b in bindings
                        if any(w.host_id == host.id and w.engine == b.engine and b.model_type in w.models for w in workers)
                    ),
                    None,
                )
                if binding is None:
                    served = ", ".join(f"{b.engine} {b.model_type}" for b in bindings)
                    reasons.append(f"feasibility: no online worker on {host.id} serves {served}")
                    continue
                serving = [w for w in workers if w.host_id == host.id and w.engine == binding.engine and binding.model_type in w.models]
                scorer = next((w.scorer for w in serving if w.scorer), None)
                if request.candidates > 1 and scorer is None:
                    served = f"{binding.engine} {binding.model_type}"
                    reasons.append(f"feasibility: no worker on {host.id} that serves {served} scores candidates")
                    continue
                measured = calibration_for(calibration, host.id, model.id, quant.id, params.resolution)
                if measured.failed is not None:
                    detail = f" ({measured.failed.detail})" if measured.failed.detail else ""
                    if measured.exact:
                        reasons.append(f"feasibility: {model.id} {quant.id} does not run on {host.id}{detail}")
                    else:
                        reasons.append(
                            f"feasibility: {model.id} {quant.id} does not run on {host.id} at {params.resolution}, "
                            f"as it did not run at {measured.failed.resolution}{detail}"
                        )
                    continue
                cost = 0.0 if host.kind == HostKind.LOCAL else None
                if request.budget_eur is not None and (cost is None or cost > request.budget_eur):
                    reasons.append(f"cost: {host.id} has no price within the budget of €{request.budget_eur:.2f}")
                    continue
                status = measured.status
                scale = frame_scale(params, model, request.capability)
                steps_eta = measured.eta(params.steps, scale)
                if steps_eta is not None:
                    steps_eta *= request.candidates  # one generation per candidate; scoring is not measured yet
                held = any(worker.loaded == (binding.model_type, quant.id) for worker in serving)
                load, switch_reason = _model_load(serving, binding.model_type, model.id, quant.id, host.id, load_times, steps_eta)
                eta = steps_eta + load if steps_eta is not None and load is not None else steps_eta
                route_reasons = [
                    f"policy: host {host.id} accepts {data_class} data",
                    f"policy: the licence of {model.id} allows {settings.country}",
                    *([f"feasibility: {model.id} {quant.id} is installed on {host.id}"] if host_installed is not None else []),
                    *(f"feasibility: LoRA {lora.id} fits {model.id}{installed_on}" for lora in loras),
                    f"feasibility: a worker on {host.id} serves {binding.engine} {binding.model_type}",
                    *([f"feasibility: the worker scores {request.candidates} candidates with {scorer}"] if request.candidates > 1 else []),
                    _calibration_reason(host.id, measured),
                    f"cost: €{cost:.2f} on {host.id}" if cost is not None else f"cost: unknown on {host.id}",
                    _runtime_reason(steps_eta, measured, scale, params.frames, model.defaults.get("frames"), request.candidates),
                    switch_reason,
                    *([_cast_reason(model, references, undescribed)] if references else []),
                    *([f"feasibility: the cast's trained LoRA fits {model.id}"] if cast_lora else []),
                    *([end_reason] if end_reason else []),
                ]
                route = Route(model_id=model.id, quant=quant.id, host_id=host.id, engine=binding.engine, reasons=route_reasons)
                order = (model_index, quant_index, host_index)
                load_part = load if steps_eta is not None else None
                feasible.append(
                    _Candidate(
                        route,
                        cost,
                        model.preference,
                        status,
                        eta,
                        order,
                        measured.peak_vram_mb,
                        params,
                        load_part,
                        steps_eta,
                        held,
                        references > 0 and model.reference_images == 0,
                        bool(cast_lora_families) and not cast_lora,
                        end_job and model.end_frame_qa is None,
                    )
                )

    if not feasible:
        return Plan(None, _unique(reasons))
    best = min(
        feasible,
        key=lambda c: (
            math.inf if c.cost is None else c.cost,
            c.cast_lora_missing,
            c.cast_prompt_only,
            c.end_frame_experimental,
            -c.preference,
            _STATUS_RANK[c.status],
            prefer_held and not c.held,
            math.inf if c.steps_eta is None else c.steps_eta,
            c.order,
        ),
    )
    host = next(h for h in hosts if h.id == best.route.host_id)
    requires_approval = host.kind != HostKind.LOCAL and (best.cost is None or best.cost > settings.approval_threshold_eur)
    return Plan(
        best.route,
        list(best.route.reasons),
        best.eta,
        best.cost,
        requires_approval,
        best.peak_vram_mb,
        best.status,
        best.params,
        best.load_seconds,
    )


def plan_training(
    request: JobRequest,
    data_class: DataClass,
    models: Sequence[ModelDescriptor],
    hosts: Sequence[HostInfo],
    workers: Sequence[WorkerInfo],
    settings: Settings,
    *,
    installed: Mapping[str, Set[tuple[str, str]]],
    references: int,
) -> Plan:
    """Route a `lora_training` job (#15): a model that offers it with `references` reference images of its cast entry
    at least, the steps within its `max_steps`, a local host (a training runs where its result is kept: the LoRA is a
    file of this computer's model store) with the quantization installed, and an online worker whose engine serves the
    model's training binding. Training has no calibration yet, so the ETA is unknown; candidates rank by preference,
    then registry order."""
    if request.model is not None:
        candidates_models = [m for m in models if m.id == request.model]
        if not candidates_models:
            return Plan(None, [f"feasibility: model {request.model} is not in the registry"])
    else:
        candidates_models = [m for m in models if Capability.LORA_TRAINING in m.capabilities]
        if not candidates_models:
            return Plan(None, ["feasibility: no registry model offers lora_training"])
    reasons: list[str] = []
    local_hosts = []
    for index, host in enumerate(hosts):
        if host.kind != HostKind.LOCAL:
            reasons.append(f"policy: a LoRA is trained where it is kept, on the local host, so {host.id} is excluded")
        elif not host_accepts(host, data_class):
            reasons.append(f"policy: host {host.id} does not accept {data_class} data")
        else:
            local_hosts.append((index, host))
    if not local_hosts:
        return Plan(None, _unique([*reasons, f"policy: no local host accepts {data_class} data"]))
    feasible: list[tuple[tuple[int, int, int, int], Route, JobParams]] = []
    for model_index, model in enumerate(candidates_models):
        spec = model.training
        if Capability.LORA_TRAINING not in model.capabilities or spec is None:
            reasons.append(f"feasibility: {model.id} does not offer lora_training")
            continue
        if geo_excluded(model.license.geo_exclusions, settings.country):
            reasons.append(f"policy: the licence of {model.id} ({model.license.name}) excludes {settings.country}")
            continue
        if references < spec.min_images:
            reasons.append(
                f"feasibility: training {model.id} needs at least {spec.min_images} reference photos of the entry; it has {references} "
                "(images made with it count only once they are reference photos)"
            )
            continue
        steps = request.training.steps if request.training is not None and request.training.steps is not None else spec.steps
        if steps > spec.max_steps:
            reasons.append(f"feasibility: {model.id} trains at most {spec.max_steps} steps")
            continue
        for quant_index, quant in enumerate(model.quantizations):
            if request.quant is not None and quant.id != request.quant:
                continue
            bindings = [b for b in model.engines if b.quant == quant.id and b.serves(Capability.LORA_TRAINING)]
            if not bindings:
                reasons.append(f"feasibility: no training engine binding for {model.id} {quant.id}")
                continue
            for host_index, host in local_hosts:
                host_installed = installed.get(host.id)
                if host_installed is not None and (model.id, quant.id) not in host_installed:
                    reasons.append(f"feasibility: {model.id} {quant.id} is not installed on {host.id}")
                    continue
                binding = next(
                    (
                        b
                        for b in bindings
                        if any(w.host_id == host.id and w.engine == b.engine and b.model_type in w.models for w in workers)
                    ),
                    None,
                )
                if binding is None:
                    served = ", ".join(f"{b.engine} {b.model_type}" for b in bindings)
                    reasons.append(f"feasibility: no online worker on {host.id} trains with {served}")
                    continue
                route_reasons = [
                    f"policy: a LoRA is trained on the local host {host.id}, which accepts {data_class} data",
                    f"policy: the licence of {model.id} allows {settings.country}",
                    *([f"feasibility: {model.id} {quant.id} is installed on {host.id}"] if host_installed is not None else []),
                    f"feasibility: {model.id} trains on the entry's {references} reference images, {steps} steps",
                    f"feasibility: a worker on {host.id} trains with {binding.engine} {binding.model_type}",
                    "runtime: unknown, training is not calibrated yet",
                ]
                route = Route(model_id=model.id, quant=quant.id, host_id=host.id, engine=binding.engine, reasons=route_reasons)
                feasible.append(((-model.preference, model_index, quant_index, host_index), route, effective_params(request, model)))
    if not feasible:
        return Plan(None, _unique(reasons))
    _, route, params = min(feasible, key=lambda item: item[0])
    return Plan(route, list(route.reasons), None, 0.0, False, None, None, params)


def _model_load(
    serving: Sequence[WorkerInfo],
    engine_model: str,
    model_id: str,
    quant: str,
    host_id: str,
    load_times: Mapping[tuple[str, str, str], float],
    steps_eta: float | None,
) -> tuple[float | None, str]:
    """The load time to add when no serving worker holds the model in the quantization (#170), and the reason saying so."""
    if any(worker.loaded == (engine_model, quant) for worker in serving):
        return None, f"runtime: the worker on {host_id} holds {engine_model} {quant}, so no model load"
    other = next((worker.loaded for worker in serving if worker.loaded is not None), None)
    holds = f"holds {other[0]} {other[1]}" if other is not None else "holds no model"
    load = load_times.get((host_id, model_id, quant))
    if load is None:
        return None, f"runtime: the worker on {host_id} {holds}, so it loads {model_id} {quant} first; its load time is not measured yet"
    total = f", about {steps_eta + load:.0f} s in all" if steps_eta is not None else ""
    return load, f"runtime: the worker on {host_id} {holds}, so it loads {model_id} {quant} first (about {load:.0f} s more{total})"


def _calibration_reason(host_id: str, measured: Measured) -> str:
    if measured.source is None:
        return f"feasibility: calibration on {host_id}: not measured"
    if measured.exact:
        return f"feasibility: calibration on {host_id}: {measured.source.status}"
    return (
        f"feasibility: calibration on {host_id}: {measured.status or 'unknown'}, judged from the measurement at "
        f"{measured.source.resolution} ({measured.source.status}); {measured.resolution} was not measured"
    )


def _runtime_reason(eta: float | None, measured: Measured, scale: float, frames: int | None, benchmarked: Any, candidates: int = 1) -> str:
    if eta is None:
        return "runtime: unknown until calibrated"
    notes = []
    if candidates > 1:
        notes.append(f"{candidates} candidates generated one after another, scoring not included")
    if measured.source is not None and not measured.exact:
        notes.append(f"estimated from the calibration at {measured.source.resolution} by pixel count")
    if scale != 1.0:
        notes.append(f"scaled from the benchmark's {benchmarked} frames to {frames}")
    if not notes:
        return f"runtime: {eta:.0f} s"
    return f"runtime: about {eta:.0f} s, {' and '.join(notes)}"


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))
