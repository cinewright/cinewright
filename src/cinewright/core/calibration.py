"""Calibration (#4): benchmark jobs for the installed quantizations on the local host, and the status of each.

A calibration run queues benchmark jobs for each installed quantization (`installed_models.state = 'installed'`) of every
registry model that a worker on the local host serves: one per resolution of the model's quality tiers (`quality_tiers`,
#136), balanced first (the registry default resolution), then draft and best; tiers that share a resolution share its
benchmark. Each benchmark has a fixed route (model, quantization, local host), so an earlier `wont_run` row does not keep
the router from measuring it again. The router uses a tier's row for requests at its resolution and estimates other
resolutions from the nearest row (`router.calibration_for`). A benchmark runs `BENCHMARK_STEPS` denoising steps, or the
model's own count where its pipeline locks the schedule (`locked_steps`, the distilled LTX-2.3: 8), and the worker stops
it after `BENCHMARK_TIME_LIMIT_S`. A model that offers only image-to-video gets a fixed test image at the benchmark
resolution (`start_image`).

Status, a function of the recorded measurements (`classify_completed`, `classify_failure`):

- `wont_run`: the benchmark failed with `oom`, or reached the time limit;
- `runs`: it completed, and the largest transformer file of the quantization (registry `size_bytes`) plus the measured
  peak VRAM fits into the GPU's total VRAM (`vram_total_mb` of the hardware profile);
- `slow`: it completed, but that sum is larger than the total VRAM, so the weights cannot stay in VRAM and Wan2GP
  streams them from RAM (offloading).

Cinewright sets neither Wan2GP's memory profile nor its VRAM preload, so Wan2GP runs with profile 4 (`LowRAM_LowVRAM`)
and no preload: it moves the weights to the GPU part by part, and the measured peak is mostly working memory. A result
replaces the earlier row of the same host, model, quantization and resolution; a benchmark that was cancelled or failed
otherwise writes none.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass

from cinewright.api.schemas import (
    CalibrationResult,
    CalibrationStatus,
    Capability,
    DataClass,
    EngineBinding,
    InputRole,
    JobInput,
    JobParams,
    JobRequest,
    ModelDescriptor,
    Priority,
    QualityTier,
)
from cinewright.core.clock import to_iso
from cinewright.core.registry import Registry
from cinewright_worker.benchmark import TIME_LIMIT_CODE
from cinewright_worker.engines.mock import render_png

BENCHMARK_STEPS = 4  # denoising steps of a benchmark, unless the model locks its own count (`locked_steps`)
# Wall-clock limit of one benchmark in the worker (20 min), counted from the engine's acceptance of the job (`submit`), so
# the model loading inside the job counts; downloading inputs, waiting for a model download in `prepare` and starting
# Wan2GP's session do not, as those calls block and a deadline could not stop them.
BENCHMARK_TIME_LIMIT_S = 1200.0
BENCHMARK_SEED = 4040
BENCHMARK_PROMPT = "A sailing boat crosses a calm bay at sunset, the camera slowly pans along the shore."
# The capability a model is benchmarked with: the first of these it offers. Image-to-video needs the start image.
BENCHMARK_CAPABILITIES = (Capability.T2V, Capability.I2V, Capability.T2I)
INPUT_CAPABILITIES = frozenset({Capability.I2V})
OOM_CODE = "oom"
MIB = 1024 * 1024


@dataclass(frozen=True)
class Benchmark:
    """One planned benchmark: what the core queues for an installed quantization."""

    model: ModelDescriptor
    quant: str
    binding: EngineBinding
    capability: Capability
    resolution: str
    steps: int
    tiers: tuple[QualityTier, ...] = ()

    @property
    def needs_image(self) -> bool:
        return self.capability in INPUT_CAPABILITIES or self.references > 0

    @property
    def references(self) -> int:
        """Reference images the benchmark sends: a model that needs a cast's images (VACE, #14) gets the fixed image as
        each of the fewest it takes, since its engine refuses the job without them."""
        return self.model.reference_images_min

    @property
    def label(self) -> str:
        tiers = f" ({', '.join(t.value for t in self.tiers)})" if self.tiers else ""
        return f"{self.model.name} {self.quant}{tiers}"

    def request(self, start_image: str | None) -> JobRequest:
        """The job request: pinned to model and quantization, the benchmark's resolution and steps, batch priority."""
        inputs = []
        if start_image and self.capability in INPUT_CAPABILITIES:
            inputs.append(JobInput(sha256=start_image, role=InputRole.START))
        if start_image:
            inputs += [JobInput(sha256=start_image, role=InputRole.REFERENCE)] * self.references
        return JobRequest(
            capability=self.capability,
            prompt=BENCHMARK_PROMPT,
            inputs=inputs,
            params=JobParams(resolution=self.resolution, steps=self.steps, seed=BENCHMARK_SEED),
            model=self.model.id,
            quant=self.quant,
            priority=Priority.BATCH,
            data_class=DataClass.PUBLIC,
        )


def benchmark_steps(model: ModelDescriptor) -> int:
    """`BENCHMARK_STEPS`, the model's default when that is smaller, or its own count when its pipeline locks it."""
    default = model.defaults.get("steps")
    default = default if isinstance(default, int) and not isinstance(default, bool) and default >= 1 else None
    if model.locked_steps and default is not None:
        return default
    return min(BENCHMARK_STEPS, default) if default is not None else BENCHMARK_STEPS


TIER_ORDER = (QualityTier.BALANCED, QualityTier.DRAFT, QualityTier.BEST)  # balanced first: the default jobs' numbers


def benchmark_resolutions(model: ModelDescriptor) -> list[tuple[str, tuple[QualityTier, ...]]]:
    """The resolutions a quantization of the model is benchmarked at, each with the tiers it measures, balanced first."""
    resolutions: dict[str, list[QualityTier]] = {}
    for tier in TIER_ORDER:
        resolutions.setdefault(model.quality_tiers[tier].resolution, []).append(tier)
    return [(resolution, tuple(tiers)) for resolution, tiers in resolutions.items()]


def plan_benchmarks(registry: Registry, installed: set[tuple[str, str]], served: set[tuple[str, str]]) -> tuple[list[Benchmark], list[str]]:
    """The benchmarks of a run in registry order, and the installed quantizations skipped, each with its reason.

    `installed` holds the installed (model id, quantization) pairs, `served` the (engine, engine model) pairs a worker on
    the local host serves.
    """
    planned: list[Benchmark] = []
    skipped: list[str] = []
    for model in registry.all():
        for quant in model.quantizations:
            if (model.id, quant.id) not in installed:
                continue
            label = f"{model.name} {quant.id}"
            capability = next((c for c in BENCHMARK_CAPABILITIES if c in model.capabilities), None)
            # Only bindings that serve the benchmarked capability: a training-only quantization (#15) is not benchmarked.
            bindings = [b for b in model.engines if b.quant == quant.id and (capability is None or b.serves(capability))]
            binding = next((b for b in bindings if (b.engine, b.model_type) in served), None)
            if capability is None:
                skipped.append(f"{label} offers no capability a benchmark measures ({', '.join(BENCHMARK_CAPABILITIES)}).")
            elif not bindings:
                skipped.append(f"{label} is only for LoRA training, so it was not benchmarked.")
            elif binding is None:
                skipped.append(f"No worker on this computer serves {label} yet, so it was not benchmarked.")
            else:
                steps = benchmark_steps(model)
                planned.extend(
                    Benchmark(model, quant.id, binding, capability, resolution, steps, tiers)
                    for resolution, tiers in benchmark_resolutions(model)
                )
    return planned, skipped


def start_image(resolution: str) -> bytes:
    """The fixed test image (PNG) of image-to-video benchmarks, at the benchmark resolution."""
    width, height = (int(part) for part in resolution.lower().split("x"))
    return render_png(BENCHMARK_SEED, width, height)


def largest_file_bytes(model: ModelDescriptor | None, quant: str) -> int | None:
    """Size of the largest transformer file of the quantization (Wan 2.2 has two experts); None when the registry has no size."""
    entry = next((q for q in model.quantizations if q.id == quant), None) if model is not None else None
    sizes = [f.size_bytes for f in entry.files] if entry is not None else []
    if not sizes or any(size is None for size in sizes):
        return None
    return max(size for size in sizes if size is not None)


def _gb(mb: float) -> str:
    return f"{mb / 1024:.1f} GB"


def time_limit_text(seconds: float) -> str:
    return f"{seconds / 60:g} min" if seconds >= 60 and seconds % 60 == 0 else f"{seconds:g} s"


def classify_completed(
    *, largest_file_bytes: int | None, peak_vram_mb: int | None, vram_total_mb: int | None, seconds_per_step: float | None
) -> tuple[CalibrationStatus, str]:
    """Status and detail of a benchmark that completed (see the module docstring).

    Without a peak VRAM reading only the file size counts; without a file size or the GPU's total VRAM the fit cannot
    be checked, and a completed benchmark counts as `runs`.
    """
    measured = []
    if seconds_per_step is not None:
        measured.append(f"{seconds_per_step:.2f} s per step")
    if peak_vram_mb is not None:
        measured.append(f"peak VRAM {_gb(peak_vram_mb)}")
    weights_mb = math.ceil(largest_file_bytes / MIB) if largest_file_bytes is not None else None
    if weights_mb is not None and vram_total_mb is not None and weights_mb + (peak_vram_mb or 0) > vram_total_mb:
        working = f" and {_gb(peak_vram_mb)} working memory" if peak_vram_mb is not None else ""
        reason = f"weights of {_gb(weights_mb)}{working} exceed the GPU's {_gb(vram_total_mb)}, so WanGP streams the weights from RAM"
        return CalibrationStatus.SLOW, "; ".join(part for part in (", ".join(measured), reason) if part)
    if not measured:
        measured.append("completed; nothing measured")
    return CalibrationStatus.RUNS, ", ".join(measured)


def classify_failure(code: str, *, resolution: str, vram_total_mb: int | None, time_limit_s: float) -> tuple[CalibrationStatus, str] | None:
    """Status and detail of a benchmark that failed; None for a failure that says nothing about the model (no row)."""
    if code == OOM_CODE:
        gpu = f" of {_gb(vram_total_mb)}" if vram_total_mb is not None else ""
        return CalibrationStatus.WONT_RUN, f"ran out of the GPU's memory{gpu} at {resolution}"
    if code == TIME_LIMIT_CODE:
        return CalibrationStatus.WONT_RUN, f"stopped at the time limit of {time_limit_text(time_limit_s)} at {resolution}"
    return None


def store_result(conn: sqlite3.Connection, result: CalibrationResult) -> None:
    """Insert the result, replacing the row of the same host, model, quantization and resolution."""
    conn.execute(
        "INSERT INTO calibration_results (host_id, model_id, quant, resolution, status, peak_vram_mb, seconds_per_step, "
        "ram_offload_mb, detail, engine, engine_version, measured_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (host_id, model_id, quant, resolution) DO UPDATE SET status = excluded.status, "
        "peak_vram_mb = excluded.peak_vram_mb, seconds_per_step = excluded.seconds_per_step, "
        "ram_offload_mb = excluded.ram_offload_mb, detail = excluded.detail, engine = excluded.engine, "
        "engine_version = excluded.engine_version, measured_at = excluded.measured_at",
        (
            result.host_id,
            result.model_id,
            result.quant,
            result.resolution,
            result.status.value,
            result.peak_vram_mb,
            result.seconds_per_step,
            result.ram_offload_mb,
            result.detail,
            result.engine,
            result.engine_version,
            to_iso(result.measured_at),
        ),
    )
