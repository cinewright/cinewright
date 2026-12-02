"""Model recommendations: which models suit a host before any calibration (#44).

Pure functions over one host's hardware profile, the free disk of the drive that holds its model store and the
registry's pinned file sizes. The core applies `recommend` to every host that is not revoked and has a stored profile.
Calibration measures; this only estimates, so the UI calls it "Recommended (not measured)" and calibration results
replace it once they exist.

The rule, with its thresholds below:

1. Usable GPU memory is the VRAM of the host's largest GPU. Without a GPU, or with less than `MIN_VRAM_MB`, nothing is
   recommended: WanGP's offloading streams the weights from RAM, but the working memory of a job still has to fit.
2. A quantization is expected to run when either all its transformer files fit into the VRAM with `VRAM_RESERVE_MB`
   left for the job's working memory, or, with offloading, they fit into the RAM with `RAM_RESERVE_MB` left for the
   operating system, Cinewright and the text encoder. Of every model it prefers the largest such quantization (by the
   size of its transformer files, which is its precision).
3. Per capability (t2i, t2v, i2v) it picks the first model that offers the capability and has a quantization expected to
   run, in the order the router ranks models of equal cost: the descriptor's `preference` (higher first), then registry
   order. A model whose licence excludes the configured country (`router.geo_excluded`) is never recommended. A model
   picked for several capabilities is installed once, with one quantization.
4. Text encoder variant, judged against the quantizations finally picked (after step 5): `bf16` only when the largest
   bf16 text encoder file of the picked models fits into the VRAM with `VRAM_RESERVE_MB` left (WanGP loads the text
   encoder onto the GPU on its own, before the transformer), it fits into the RAM next to the largest picked
   transformer with `RAM_RESERVE_MB` left, and the download with the bf16 files leaves `DISK_RESERVE_MB` free on the
   drive. Otherwise `int8`, which takes about half the space.
5. Disk, before step 4: the download counts the transformer files and the shared files (`requires`, in the host's text
   encoder variant, int8 while none is chosen, so the text encoder never costs a model a larger quantization) of every
   picked quantization, each file once, and leaves out files the model store already holds or has downloaded. While it
   does not leave `DISK_RESERVE_MB` free, the picked quantization whose step down to its next smaller quantization
   takes the most off the whole download steps down; a step that takes nothing off, such as from an installed
   quantization to one not installed, is never taken. When no step is left, what is missing is the shortfall, and
   nothing should be installed. Nothing left to download always fits, so installing the recommendation, which fills
   the drive, does not change it, nor does installing part of it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from cinewright.api.schemas import (
    Capability,
    CapabilityRecommendation,
    HardwareProfile,
    HostRecommendation,
    InstallState,
    ModelDescriptor,
    Quantization,
    RecommendedInstall,
)
from cinewright.core.modelstore import DEFAULT_TEXT_ENCODER_VARIANT, TEXT_ENCODER_VARIANTS, PlannedFile, format_size, plan_files
from cinewright.core.registry import Registry
from cinewright.core.router import geo_excluded

MIB = 1024 * 1024
CAPABILITIES = (Capability.T2I, Capability.T2V, Capability.I2V)
# Below this much VRAM no local model is expected to run, offloading or not: the job's working memory needs it.
MIN_VRAM_MB = 6 * 1024
# VRAM a job needs besides the weights it keeps on the GPU (activations, attention, VAE decoding).
VRAM_RESERVE_MB = 4 * 1024
# RAM the operating system, Cinewright, the browser and the offloaded text encoder need besides the streamed weights.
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


@dataclass
class _Pick:
    model: ModelDescriptor
    options: list[_Option]  # quantizations expected to run, largest first
    skipped: list[tuple[Quantization, int]]  # larger quantizations not expected to run, with their weights in MB
    index: int = 0  # the option in use; disk space can move it to a smaller one

    @property
    def option(self) -> _Option:
        return self.options[self.index]


def _options(model: ModelDescriptor, vram_mb: int, ram_mb: int) -> tuple[list[_Option], list[tuple[Quantization, int]]]:
    """The model's quantizations expected to run (largest first), and the larger ones that are not."""
    options: list[_Option] = []
    skipped: list[tuple[Quantization, int]] = []
    # A quantization without pinned file sizes cannot be judged (nor installed), so it is left out.
    sized = [quant for quant in model.quantizations if all(file.size_bytes is not None for file in quant.files)]
    for quant in sorted(sized, key=_weights_mb, reverse=True):
        weights = _weights_mb(quant)
        in_vram = weights + VRAM_RESERVE_MB <= vram_mb
        if in_vram or weights + RAM_RESERVE_MB <= ram_mb:
            options.append(_Option(quant, weights, in_vram))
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


def _text_encoder_mb(registry: Registry, picks: Collection[_Pick], variant: str) -> int:
    """The largest text encoder file of `variant` among the shared components of the picked models, in MB."""
    sizes = [
        file.size_bytes
        for pick in picks
        for component in registry.requirements(pick.model.id)
        for file in component.files
        if file.variant == variant
    ]
    return max(sizes, default=0) // MIB


def _fits(download: int, free_disk_bytes: int) -> bool:
    """Whether a download leaves `DISK_RESERVE_MB` free. Nothing to download always fits: what is installed stays chosen."""
    return download == 0 or download + DISK_RESERVE_MB * MIB <= free_disk_bytes


def _offload_reason(option: _Option, vram_mb: int, ram_mb: int) -> str:
    if option.in_vram:
        return f"in VRAM: its weights ({_mb(option.weights_mb)}) fit into the {_mb(vram_mb)} of VRAM with {_mb(VRAM_RESERVE_MB)} to spare"
    return (
        f"with offloading: its weights ({_mb(option.weights_mb)}) leave less than {_mb(VRAM_RESERVE_MB)} of the {_mb(vram_mb)} of "
        f"VRAM for the job, so WanGP streams them from the {_mb(ram_mb)} of RAM, which keeps {_mb(RAM_RESERVE_MB)} to spare"
    )


def _choice_reason(pick: _Pick, vram_mb: int, ram_mb: int) -> str:
    option = pick.option
    text = f"{pick.model.name} {option.quant.id}, {_offload_reason(option, vram_mb, ram_mb)}."
    if pick.skipped:
        larger = ", ".join(f"{quant.id} ({_mb(weights)})" for quant, weights in pick.skipped)
        text += f" Larger quantizations need more memory than this host has: {larger}."
    if pick.index > 0:
        text += f" The larger {pick.options[0].quant.id} does not fit on the drive of the model store next to the other recommendations."
    return text


def _variant(
    registry: Registry,
    picks: Collection[_Pick],
    vram_mb: int,
    ram_mb: int,
    free_disk_bytes: int,
    missing_bytes: MissingBytes,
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
    download = missing_bytes(_planned(registry, picks, "bf16"))
    if not _fits(download, free_disk_bytes):
        return "int8", (
            f"With the bf16 text encoders the download ({format_size(download)}) would not leave {_mb(DISK_RESERVE_MB)} free on the "
            f"drive of the model store ({format_size(free_disk_bytes)} free), so int8, about half their size."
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
) -> HostRecommendation:
    """Apply the rule (module docstring) to one host.

    `free_disk_bytes` is the free space of the drive of the host's model store. `stored_variant` is the host's chosen text
    encoder variant (None while not chosen), with which its installs download. `install_states` gives the state of the
    quantizations (model id, quantization) in the host's model store, absent when left out, and `missing_bytes`
    measures what of the given files still has to be downloaded; by default everything, for a host whose store the
    core cannot see.
    """
    vram_mb = max((gpu.vram_total_mb for gpu in profile.gpus), default=0)
    ram_mb = profile.ram_total_mb
    offered = [model for model in registry.all() if not geo_excluded(model.license.geo_exclusions, country)]
    ranked = sorted(offered, key=lambda model: -model.preference)  # stable: registry order among equal preferences

    picks: dict[str, _Pick] = {}
    chosen: dict[Capability, _Pick | None] = {}
    if vram_mb >= MIN_VRAM_MB:
        for capability in CAPABILITIES:
            pick = None
            for model in ranked:
                if capability not in model.capabilities:
                    continue
                if model.id not in picks:
                    options, skipped = _options(model, vram_mb, ram_mb)
                    if not options:
                        continue
                    picks[model.id] = _Pick(model, options, skipped)
                pick = picks[model.id]
                break
            chosen[capability] = pick
    used = {pick.model.id: pick for pick in chosen.values() if pick is not None}

    stored = stored_variant if stored_variant in TEXT_ENCODER_VARIANTS else None
    # Step 5 runs first, with the stored variant or, while none is stored, the smaller int8: the text encoder never
    # costs a model a larger quantization. Step 4 then judges bf16 against the quantizations finally picked.
    install_variant = stored or DEFAULT_TEXT_ENCODER_VARIANT
    reserve = DISK_RESERVE_MB * MIB

    def download() -> int:
        return missing_bytes(_planned(registry, used.values(), install_variant))

    def saving(pick: _Pick, before: int) -> int:
        """What stepping `pick` down to its next smaller quantization takes off the whole download."""
        pick.index += 1
        try:
            return before - download()
        finally:
            pick.index -= 1

    while used and not _fits(before := download(), free_disk_bytes):
        steps = [(saving(pick, before), pick) for pick in used.values() if pick.index + 1 < len(pick.options)]
        # A step that saves nothing, such as from an installed quantization to one not installed, is no step.
        steps = [step for step in steps if step[0] > 0]
        if not steps:
            break
        max(steps, key=lambda step: step[0])[1].index += 1

    variant, variant_reason = _variant(registry, used.values(), vram_mb, ram_mb, free_disk_bytes, missing_bytes)
    install_variant = stored or variant
    needed = download() if used else 0
    shortfall = 0 if _fits(needed, free_disk_bytes) else needed + reserve - free_disk_bytes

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
            reason = _none_reason(capability, profile, registry, country)
            capabilities.append(CapabilityRecommendation(capability=capability, reason=reason))

    installs = []
    for model in registry.all():
        pick = used.get(model.id)
        if pick is None:
            continue
        quant = pick.option.quant.id
        state = (install_states or {}).get((model.id, quant), InstallState.ABSENT)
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
        download_bytes=needed,
        free_disk_bytes=free_disk_bytes,
        free_disk_measured=free_disk_measured,
        shortfall_bytes=shortfall,
    )


def _none_reason(capability: Capability, profile: HardwareProfile, registry: Registry, country: str) -> str:
    vram_mb = max((gpu.vram_total_mb for gpu in profile.gpus), default=0)
    if not profile.gpus:
        return "No NVIDIA GPU was found, so no local model is expected to run on this host."
    if vram_mb < MIN_VRAM_MB:
        return (
            f"The GPU has {_mb(vram_mb)} of VRAM, less than the {_mb(MIN_VRAM_MB)} a local model needs even with offloading, so none is "
            "recommended."
        )
    offering = [model for model in registry.all() if capability in model.capabilities]
    if not offering:
        return f"No model in the registry offers {capability.value}."
    if all(geo_excluded(model.license.geo_exclusions, country) for model in offering):
        return f"The licence of every model that offers {capability.value} excludes {country}."
    return (
        f"No model that offers {capability.value} is expected to run here: even its smallest quantization needs more than the "
        f"{_mb(vram_mb)} of VRAM or the {_mb(profile.ram_total_mb)} of RAM with room to spare."
    )
