"""Model recommendations: which models suit a host before any calibration (#44).

Pure functions over one host's hardware profile, the free disk of the drive that holds its model store, the model store
quota (`settings.model_store_quota_gb`, only on the local host, whose store this core manages) and the registry's
pinned file sizes. The core applies `recommend` to every host that is not revoked and has a stored profile.
Calibration measures; this only estimates, so the UI calls it "Recommended (not measured)" and calibration results
replace it once they exist.

The rule, with its thresholds below:

1. Usable GPU memory is the VRAM of the host's largest GPU. Without a GPU, or with less than `MIN_VRAM_MB`, nothing is
   recommended: WanGP's offloading streams the weights from RAM, but the working memory of a job still has to fit.
2. A quantization is expected to run when either all its transformer files fit into the VRAM with `VRAM_RESERVE_MB`
   left for the job's working memory, or, with offloading, they fit into the RAM together with the model's largest
   text encoder file, with `RAM_RESERVE_MB` left for the operating system, Cinewright and the browser: WanGP keeps the
   offloaded text encoder in RAM next to the streamed weights, as step 4 counts it. The text encoder is judged in the
   host's chosen variant, int8 while none is chosen (step 4 only picks bf16 when it fits next to the weights). Of every
   model it prefers the largest such quantization (by the size of its transformer files, which is its precision),
   unless one is installed (step 3).
3. Per capability (t2i, t2v, i2v) it picks the first model that offers the capability and has a quantization expected to
   run, in the order the router ranks models of equal cost: the descriptor's `preference` (higher first), then registry
   order. A model whose licence excludes the configured country (`router.geo_excluded`) is never recommended. A model
   picked for several capabilities is installed once, with one quantization. When the host's store has installed a
   quantization of the picked model that is expected to run (step 2), that one satisfies the model, the largest such
   one first, and nothing of the model is downloaded again: steps 4 and 5 only consider its installed quantizations,
   and the reason names a larger one as an upgrade the user can install in the Models view (step 6). Only while
   none of them is installed does the model get the largest quantization expected to run.
4. Text encoder variant, judged against the quantizations finally picked (after step 5): `bf16` only when the largest
   bf16 text encoder file of the picked models fits into the VRAM with `VRAM_RESERVE_MB` left (WanGP loads the text
   encoder onto the GPU on its own, before the transformer), it fits into the RAM next to the largest picked
   transformer with `RAM_RESERVE_MB` left, the download with the bf16 files leaves `DISK_RESERVE_MB` free on the
   drive, and the recommended set with the bf16 files fits within the model store quota. Otherwise `int8`, which takes
   about half the space.
5. Disk, before step 4: the download counts the transformer files and the shared files (`requires`, in the host's text
   encoder variant, int8 while none is chosen, so the text encoder never costs a model a larger quantization) of every
   picked quantization, each file once, and leaves out files the model store already holds or has downloaded. While it
   does not leave `DISK_RESERVE_MB` free, the picked quantization whose step down to its next smaller quantization
   takes the most off the whole download steps down; a step that takes nothing off (an installed model only steps
   between its installed quantizations, step 3) is never taken. When no step is left, what is missing is the shortfall, and
   nothing should be installed. Nothing left to download always fits, so installing the recommendation, which fills
   the drive, does not change it, nor does installing part of it.
   The model store quota is a second limit, judged the same way and in the same steps: the recommended set, every file
   it needs counted once at its full size whether the store holds it or not, has to fit within the quota, or the
   install of one recommended model would make the quota step remove another (the least recently used goes first, and
   other models are older than the ones just installed). A step down is taken when it takes something off what the
   download and the set exceed the two limits by; what the set still exceeds the quota by is the quota shortfall, and
   nothing should be installed while it is above 0 either. A set left with nothing to download fits here too.
6. Upgrade, after steps 4 and 5: for a model an installed quantization satisfies (step 3), the reason suggests the
   largest quantization that is expected to run, is larger and not installed, and keeps the recommended set within the
   free disk (with `DISK_RESERVE_MB`) and the quota, in the applied text encoder variant. Installing it does not remove
   the installed one, so the set it is judged with holds both. None is suggested when none does: the Models view could
   refuse it, or its quota step remove another model.
7. Video notice: when no video capability (t2v, i2v) gets a model and at least one lacks it for VRAM or RAM, the
   recommendation names the limit of the closest one and what it lacks: the smallest quantization of each offering
   model is measured against both ways of step 2 (VRAM with its reserve, or RAM with its text encoder and its reserve),
   and the smallest gap wins. Below `MIN_VRAM_MB` the gap is VRAM: the distance to `MIN_VRAM_MB`, or, when the RAM does
   not hold the model with its text encoder either, its shortfall of VRAM with the reserve, so the amount named is
   enough on its own. When a video model is picked but not installed and
   step 5 left a disk or quota shortfall, the notice names that shortfall. No GPU and licence exclusions get no
   notice: more memory or disk would not help. The rule itself does not change: what does not run is not offered.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field

from cinewright.api.schemas import (
    Capability,
    CapabilityRecommendation,
    HardwareProfile,
    HostRecommendation,
    InstallState,
    ModelDescriptor,
    Quantization,
    RecommendationLimit,
    RecommendedInstall,
    VideoNotice,
)
from cinewright.core.modelstore import DEFAULT_TEXT_ENCODER_VARIANT, TEXT_ENCODER_VARIANTS, PlannedFile, format_size, plan_files
from cinewright.core.registry import Registry
from cinewright.core.router import geo_excluded

MIB = 1024 * 1024
CAPABILITIES = (Capability.T2I, Capability.T2V, Capability.I2V)
VIDEO_CAPABILITIES = (Capability.T2V, Capability.I2V)
# Below this much VRAM no local model is expected to run, offloading or not: the job's working memory needs it.
MIN_VRAM_MB = 6 * 1024
# VRAM a job needs besides the weights it keeps on the GPU (activations, attention, VAE decoding).
VRAM_RESERVE_MB = 4 * 1024
# RAM the operating system, Cinewright and the browser need besides the streamed weights and the offloaded text encoder.
RAM_RESERVE_MB = 8 * 1024
# Free space the recommendation leaves on the drive of the model store after its download.
DISK_RESERVE_MB = 10 * 1024

MissingBytes = Callable[[Sequence[PlannedFile]], int]


def _all_bytes(files: Sequence[PlannedFile]) -> int:
    return sum(file.size_bytes for file in files)


def _mb(size: int) -> str:
    return format_size(size * MIB)


def _weights_mb(quant: Quantization) -> int:
    """Size of the quantization's transformer files in MB (MiB, as hardware detection reports memory)."""
    return sum(file.size_bytes or 0 for file in quant.files) // MIB


@dataclass(frozen=True)
class _Option:
    quant: Quantization
    weights_mb: int
    in_vram: bool  # every transformer file fits into the VRAM with the reserve left
    encoder_mb: int  # the model's largest text encoder file, in RAM next to the weights when they are offloaded


@dataclass
class _Pick:
    model: ModelDescriptor
    options: list[_Option]  # quantizations expected to run, largest first
    skipped: list[tuple[Quantization, int]]  # larger quantizations not expected to run, with their weights in MB
    index: int = 0  # the option in use; disk space or the quota can move it to a smaller one
    limits: set[str] = field(default_factory=set)  # what moved it: "disk", "quota"
    runnable: list[_Option] = field(default_factory=list)  # every quantization expected to run, largest first
    installed: bool = False  # `options` are only the quantizations the host's store has installed (rule step 3)
    larger: Quantization | None = None  # with `installed`: a larger quantization that runs and fits (rule step 6)

    @property
    def option(self) -> _Option:
        return self.options[self.index]


def _options(model: ModelDescriptor, vram_mb: int, ram_mb: int, encoder_mb: int) -> tuple[list[_Option], list[tuple[Quantization, int]]]:
    """The model's quantizations expected to run (largest first), and the larger ones that are not.

    `encoder_mb` is the model's largest text encoder file, which sits in RAM next to offloaded weights (rule step 2).
    """
    options: list[_Option] = []
    skipped: list[tuple[Quantization, int]] = []
    # A quantization without pinned file sizes cannot be judged (nor installed), so it is left out.
    sized = [quant for quant in model.quantizations if all(file.size_bytes is not None for file in quant.files)]
    for quant in sorted(sized, key=_weights_mb, reverse=True):
        weights = _weights_mb(quant)
        in_vram = weights + VRAM_RESERVE_MB <= vram_mb
        if in_vram or weights + encoder_mb + RAM_RESERVE_MB <= ram_mb:
            options.append(_Option(quant, weights, in_vram, encoder_mb))
        elif not options:
            skipped.append((quant, weights))
    return options, skipped


def _planned(registry: Registry, picks: Collection[_Pick], variant: str) -> list[PlannedFile]:
    """Every file the picked quantizations need with `variant`, each path once."""
    files: dict[str, PlannedFile] = {}
    for pick in picks:
        for file in plan_files(registry, pick.model.id, pick.option.quant.id, variant):
            files.setdefault(file.key, file)
    return list(files.values())


def _model_encoder_mb(registry: Registry, model_id: str, variant: str) -> int:
    """The largest text encoder file of `variant` among the model's shared components, in MB."""
    sizes = [file.size_bytes for component in registry.requirements(model_id) for file in component.files if file.variant == variant]
    return max(sizes, default=0) // MIB


def _text_encoder_mb(registry: Registry, picks: Collection[_Pick], variant: str) -> int:
    """The largest text encoder file of `variant` among the shared components of the picked models, in MB."""
    return max((_model_encoder_mb(registry, pick.model.id, variant) for pick in picks), default=0)


def _fits(download: int, free_disk_bytes: int) -> bool:
    """Whether a download leaves `DISK_RESERVE_MB` free. Nothing to download always fits: what is installed stays chosen."""
    return download == 0 or download + DISK_RESERVE_MB * MIB <= free_disk_bytes


def _disk_excess(download: int, free_disk_bytes: int) -> int:
    """What the download lacks on the drive, the reserve included; 0 when it fits."""
    return 0 if _fits(download, free_disk_bytes) else download + DISK_RESERVE_MB * MIB - free_disk_bytes


def _quota_excess(download: int, store: int, quota_bytes: int | None) -> int:
    """What the recommended set (`store`, its files at full size) exceeds the quota by; 0 without a quota, when it fits,
    or when nothing is left to download."""
    if quota_bytes is None or download == 0:
        return 0
    return max(store - quota_bytes, 0)


def _offload_reason(option: _Option, vram_mb: int, ram_mb: int) -> str:
    if option.in_vram:
        return f"in VRAM: its weights ({_mb(option.weights_mb)}) fit into the {_mb(vram_mb)} of VRAM with {_mb(VRAM_RESERVE_MB)} to spare"
    return (
        f"with offloading: its weights ({_mb(option.weights_mb)}) leave less than {_mb(VRAM_RESERVE_MB)} of the {_mb(vram_mb)} of "
        f"VRAM for the job, so WanGP streams them from the {_mb(ram_mb)} of RAM, which holds them with the text encoder "
        f"({_mb(option.encoder_mb)}) and keeps {_mb(RAM_RESERVE_MB)} to spare"
    )


def _choice_reason(pick: _Pick, vram_mb: int, ram_mb: int) -> str:
    option = pick.option
    if pick.installed:
        text = f"{pick.model.name} {option.quant.id} is installed and expected to run, {_offload_reason(option, vram_mb, ram_mb)}."
        if pick.larger is not None:
            text += f" The larger {pick.larger.id} is expected to run too; install it in the Models view if you want it."
    else:
        text = f"{pick.model.name} {option.quant.id}, {_offload_reason(option, vram_mb, ram_mb)}."
    if pick.skipped:
        larger = ", ".join(f"{quant.id} ({_mb(weights)})" for quant, weights in pick.skipped)
        text += f" Larger quantizations need more memory than this host has: {larger}."
    if pick.index > 0:
        where = {
            frozenset({"disk"}): "on the drive of the model store",
            frozenset({"quota"}): "within the model store quota",
        }.get(frozenset(pick.limits), "on the drive of the model store and within its quota")
        text += f" The larger {pick.options[0].quant.id} does not fit {where} next to the other recommendations."
    return text


def _variant(
    registry: Registry,
    picks: Collection[_Pick],
    vram_mb: int,
    ram_mb: int,
    free_disk_bytes: int,
    missing_bytes: MissingBytes,
    quota_bytes: int | None,
) -> tuple[str, str]:
    """The recommended text encoder variant and why (rule step 4)."""
    if not picks:
        return DEFAULT_TEXT_ENCODER_VARIANT, "No model is recommended, so the smaller int8 text encoder applies."
    encoder = _text_encoder_mb(registry, picks, "bf16")
    if encoder + VRAM_RESERVE_MB > vram_mb:
        return "int8", (
            f"The largest bf16 text encoder of the recommended models ({_mb(encoder)}) does not fit into the {_mb(vram_mb)} of VRAM "
            f"with {_mb(VRAM_RESERVE_MB)} to spare, so int8, about half its size."
        )
    weights = max(pick.option.weights_mb for pick in picks)
    if encoder + weights + RAM_RESERVE_MB > ram_mb:
        return "int8", (
            f"The largest bf16 text encoder ({_mb(encoder)}) and the largest recommended model ({_mb(weights)}) do not fit into the "
            f"{_mb(ram_mb)} of RAM with {_mb(RAM_RESERVE_MB)} to spare, so int8, about half its size."
        )
    planned = _planned(registry, picks, "bf16")
    download = missing_bytes(planned)
    if not _fits(download, free_disk_bytes):
        return "int8", (
            f"With the bf16 text encoders the download ({format_size(download)}) would not leave {_mb(DISK_RESERVE_MB)} free on the "
            f"drive of the model store ({format_size(free_disk_bytes)} free), so int8, about half their size."
        )
    store = _all_bytes(planned)
    if quota_bytes is not None and _quota_excess(download, store, quota_bytes) > 0:
        return "int8", (
            f"With the bf16 text encoders the recommended models ({format_size(store)}) exceed the model store quota of "
            f"{format_size(quota_bytes)}, so int8, about half their size."
        )
    return "bf16", (
        f"The bf16 text encoders fit into VRAM ({_mb(encoder)} of {_mb(vram_mb)}), RAM and the free disk with room to spare, so the "
        "more precise bf16."
    )


def recommend(
    profile: HardwareProfile,
    registry: Registry,
    *,
    host_name: str,
    country: str,
    free_disk_bytes: int,
    free_disk_measured: bool,
    stored_variant: str | None = None,
    install_states: Mapping[tuple[str, str], InstallState] | None = None,
    missing_bytes: MissingBytes = _all_bytes,
    quota_bytes: int | None = None,
) -> HostRecommendation:
    """Apply the rule (module docstring) to one host.

    `free_disk_bytes` is the free space of the drive of the host's model store. `stored_variant` is the host's chosen text
    encoder variant (None while not chosen), with which its installs download. `install_states` gives the state of the
    quantizations (model id, quantization) in the host's model store, absent when left out, and `missing_bytes`
    measures what of the given files still has to be downloaded; by default everything, for a host whose store the
    core cannot see. `quota_bytes` is the quota of the host's model store, None for none (and for a host whose store
    this core does not manage).
    """
    vram_mb = max((gpu.vram_total_mb for gpu in profile.gpus), default=0)
    ram_mb = profile.ram_total_mb
    offered = [model for model in registry.all() if not geo_excluded(model.license.geo_exclusions, country)]
    ranked = sorted(offered, key=lambda model: -model.preference)  # stable: registry order among equal preferences
    stored = stored_variant if stored_variant in TEXT_ENCODER_VARIANTS else None
    states = install_states or {}
    # Step 2 judges the text encoder in RAM in the variant the host installs with, int8 while none is chosen.
    encoder_variant = stored or DEFAULT_TEXT_ENCODER_VARIANT

    picks: dict[str, _Pick] = {}
    chosen: dict[Capability, _Pick | None] = {}
    if vram_mb >= MIN_VRAM_MB:
        for capability in CAPABILITIES:
            pick = None
            for model in ranked:
                if capability not in model.capabilities:
                    continue
                if model.id not in picks:
                    encoder_mb = _model_encoder_mb(registry, model.id, encoder_variant)
                    options, skipped = _options(model, vram_mb, ram_mb, encoder_mb)
                    if not options:
                        continue
                    pick = _Pick(model, options, skipped, runnable=options)
                    # An installed quantization expected to run satisfies the model: nothing is downloaded again.
                    present = [option for option in options if states.get((model.id, option.quant.id)) == InstallState.INSTALLED]
                    if present:
                        pick.options, pick.installed = present, True
                    picks[model.id] = pick
                pick = picks[model.id]
                break
            chosen[capability] = pick
    used = {pick.model.id: pick for pick in chosen.values() if pick is not None}

    # Step 5 runs first, with the stored variant or, while none is stored, the smaller int8: the text encoder never
    # costs a model a larger quantization. Step 4 then judges bf16 against the quantizations finally picked.
    install_variant = stored or DEFAULT_TEXT_ENCODER_VARIANT

    def measure() -> tuple[int, int]:
        """What the recommended set still downloads, and its size in the store (every file once, at full size)."""
        planned = _planned(registry, used.values(), install_variant)
        return missing_bytes(planned), _all_bytes(planned)

    def excess(download: int, store: int) -> tuple[int, int]:
        """What the download lacks on the drive and what the recommended set exceeds the quota by."""
        return _disk_excess(download, free_disk_bytes), _quota_excess(download, store, quota_bytes)

    def saving(pick: _Pick, before: tuple[int, int], over: tuple[int, int]) -> int:
        """What stepping `pick` down to its next smaller quantization takes off the download and the set's size, each
        counted while it exceeds its limit."""
        pick.index += 1
        try:
            after = measure()
        finally:
            pick.index -= 1
        return sum(old - new for old, new, amount in zip(before, after, over, strict=True) if amount > 0)

    while used and sum(over := excess(*(before := measure()))) > 0:
        steps = [(saving(pick, before, over), pick) for pick in used.values() if pick.index + 1 < len(pick.options)]
        # A step that saves nothing is no step.
        steps = [step for step in steps if step[0] > 0]
        if not steps:
            break
        step = max(steps, key=lambda step: step[0])[1]
        step.index += 1
        step.limits.update(name for name, amount in zip(("disk", "quota"), over, strict=True) if amount > 0)

    variant, variant_reason = _variant(registry, used.values(), vram_mb, ram_mb, free_disk_bytes, missing_bytes, quota_bytes)
    install_variant = stored or variant
    needed, store = measure() if used else (0, 0)
    shortfall, quota_shortfall = excess(needed, store)

    def fitting_upgrade(pick: _Pick) -> Quantization | None:
        """Step 6: the largest quantization of an installed pick that runs, is larger than the chosen one, is not installed,
        and fits on the drive and within the quota next to the recommended set. Its install keeps the chosen one, so the
        set it is judged with still holds that one's files."""
        chosen_option = pick.option
        current = _planned(registry, used.values(), install_variant)
        candidates = [
            option
            for option in pick.runnable
            if option.weights_mb > chosen_option.weights_mb and states.get((pick.model.id, option.quant.id)) != InstallState.INSTALLED
        ]
        for candidate in candidates:
            files = {file.key: file for file in current}
            for file in plan_files(registry, pick.model.id, candidate.quant.id, install_variant):
                files.setdefault(file.key, file)
            planned = list(files.values())
            if sum(excess(missing_bytes(planned), _all_bytes(planned))) == 0:
                return candidate.quant
        return None

    for pick in used.values():
        if pick.installed:
            pick.larger = fitting_upgrade(pick)

    capabilities = []
    for capability in CAPABILITIES:
        pick = chosen.get(capability)
        if pick is not None:
            capabilities.append(
                CapabilityRecommendation(
                    capability=capability,
                    model_id=pick.model.id,
                    quant=pick.option.quant.id,
                    offload=not pick.option.in_vram,
                    reason=_choice_reason(pick, vram_mb, ram_mb),
                )
            )
        else:
            reason, limit, missing = _none_reason(capability, profile, registry, country, encoder_variant)
            capabilities.append(CapabilityRecommendation(capability=capability, reason=reason, limit=limit, missing_bytes=missing))

    installs = []
    for model in registry.all():
        pick = used.get(model.id)
        if pick is None:
            continue
        quant = pick.option.quant.id
        state = states.get((model.id, quant), InstallState.ABSENT)
        installs.append(
            RecommendedInstall(
                model_id=model.id,
                model_name=model.name,
                quant=quant,
                capabilities=[capability for capability in CAPABILITIES if chosen.get(capability) is pick],
                size_bytes=_all_bytes(plan_files(registry, model.id, quant, install_variant)),
                installed=state == InstallState.INSTALLED,
                install_state=state,
            )
        )
    return HostRecommendation(
        host_id=profile.host_id,
        host_name=host_name,
        capabilities=capabilities,
        installs=installs,
        text_encoder_variant=variant,
        text_encoder_reason=variant_reason,
        applied_text_encoder_variant=install_variant,
        download_bytes=needed,
        free_disk_bytes=free_disk_bytes,
        free_disk_measured=free_disk_measured,
        shortfall_bytes=shortfall,
        quota_bytes=quota_bytes,
        quota_shortfall_bytes=quota_shortfall,
        video_notice=_video_notice(capabilities, installs, shortfall, quota_shortfall),
    )


def _video_notice(
    capabilities: Sequence[CapabilityRecommendation], installs: Sequence[RecommendedInstall], shortfall: int, quota_shortfall: int
) -> VideoNotice | None:
    """Why no video model can be offered, when more VRAM, RAM, free disk or quota would change that (rule step 7)."""
    video = [choice for choice in capabilities if choice.capability in VIDEO_CAPABILITIES]
    if all(choice.model_id is None for choice in video):
        gaps = [choice for choice in video if choice.limit in ("vram", "ram") and choice.missing_bytes]
        if not gaps:
            return None
        closest = min(gaps, key=lambda choice: choice.missing_bytes or 0)
        assert closest.limit in ("vram", "ram") and closest.missing_bytes is not None
        return VideoNotice(limit=closest.limit, missing_bytes=closest.missing_bytes)
    pending = any(not install.installed and set(install.capabilities) & set(VIDEO_CAPABILITIES) for install in installs)
    if pending and shortfall > 0:
        return VideoNotice(limit="disk", missing_bytes=shortfall)
    if pending and quota_shortfall > 0:
        return VideoNotice(limit="quota", missing_bytes=quota_shortfall)
    return None


def _memory_gap(
    capability: Capability, profile: HardwareProfile, registry: Registry, country: str, encoder_variant: str
) -> tuple[RecommendationLimit, int] | None:
    """What the closest model offering `capability` lacks to run (rule step 2): its smallest quantization's shortfall of VRAM
    with `VRAM_RESERVE_MB`, or of RAM with its text encoder and `RAM_RESERVE_MB`, whichever is smaller, in bytes.

    Below `MIN_VRAM_MB` more RAM alone does not help, so the gap is VRAM: at least the distance to `MIN_VRAM_MB`, and the
    shortfall of VRAM with its reserve when the RAM does not hold the weights with the text encoder either. The amount is
    then enough on its own."""
    vram_mb = max((gpu.vram_total_mb for gpu in profile.gpus), default=0)
    gaps: list[tuple[int, RecommendationLimit]] = []
    for model in registry.all():
        if capability not in model.capabilities or geo_excluded(model.license.geo_exclusions, country):
            continue
        sized = [quant for quant in model.quantizations if all(file.size_bytes is not None for file in quant.files)]
        if not sized:
            continue
        weights = min(_weights_mb(quant) for quant in sized)
        encoder = _model_encoder_mb(registry, model.id, encoder_variant)
        vram_gap = weights + VRAM_RESERVE_MB - vram_mb
        ram_gap = weights + encoder + RAM_RESERVE_MB - profile.ram_total_mb
        if vram_mb < MIN_VRAM_MB:
            gaps.append((max(MIN_VRAM_MB - vram_mb, vram_gap if ram_gap > 0 else 0), "vram"))
        else:
            gaps.append((vram_gap, "vram"))
            gaps.append((ram_gap, "ram"))
    if not gaps:
        return None
    missing, limit = min(gaps, key=lambda gap: gap[0])
    return (limit, missing * MIB) if missing > 0 else None


def _none_reason(
    capability: Capability, profile: HardwareProfile, registry: Registry, country: str, encoder_variant: str
) -> tuple[str, RecommendationLimit, int | None]:
    """Why no model is recommended for `capability`, what keeps one away and, for VRAM or RAM, how much more it needs."""
    vram_mb = max((gpu.vram_total_mb for gpu in profile.gpus), default=0)
    if not profile.gpus:
        return "No NVIDIA GPU was found, so no local model is expected to run on this host.", "no_gpu", None
    # No model or a licence exclusion comes first: more memory would not help there, and they get no notice.
    offering = [model for model in registry.all() if capability in model.capabilities]
    if not offering:
        return f"No model in the registry offers {capability.value}.", "no_model", None
    if all(geo_excluded(model.license.geo_exclusions, country) for model in offering):
        return f"The licence of every model that offers {capability.value} excludes {country}.", "licence", None
    if vram_mb < MIN_VRAM_MB:
        # The amount is what VRAM alone lacks: the distance to MIN_VRAM_MB, or more when the RAM cannot hold the weights.
        low = _memory_gap(capability, profile, registry, country, encoder_variant)
        return (
            f"The GPU has {_mb(vram_mb)} of VRAM, less than the {_mb(MIN_VRAM_MB)} a local model needs even with offloading, so none is "
            "recommended.",
            "vram",
            low[1] if low is not None else (MIN_VRAM_MB - vram_mb) * MIB,
        )
    reason = (
        f"No model that offers {capability.value} is expected to run here: even its smallest quantization needs more than the "
        f"{_mb(vram_mb)} of VRAM, or more than the {_mb(profile.ram_total_mb)} of RAM together with its text encoder, with room "
        "to spare."
    )
    gap = _memory_gap(capability, profile, registry, country, encoder_variant)
    if gap is None:  # no offering model has pinned sizes, so there is nothing to measure
        return reason, "no_model", None
    return reason, gap[0], gap[1]
