"""Engine adapter contract.

Every engine (Wan2GP first, later ComfyUI, diffusers, cloud APIs) is wrapped by one adapter that
runs inside the worker process, in the engine's own Python environment. The worker talks to the
core over the worker protocol (`/api/v1/worker/...`) and to the engine only through this interface.

This package is standard library only and supports Python 3.10+, because it is imported inside
engine environments that Cinewright does not control (Wan2GP recommends Python 3.11).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

ENGINE_JOB_STATES = ("queued", "running", "succeeded", "failed", "cancelled")


@dataclass(frozen=True)
class EngineModel:
    """A model the engine can serve, by its engine-side id (e.g. Wan2GP `model_type`)."""

    engine_model: str
    name: str
    available: bool  # all files present locally
    outputs: tuple[str, ...] = ()  # "image", "video", "audio"


@dataclass(frozen=True)
class EngineJob:
    """What the worker hands to `submit`, derived from the core's `WorkerJob`."""

    job_id: str
    engine_model: str
    quant: str
    prompt: str
    negative_prompt: str | None
    seed: int
    params: dict[str, Any]
    input_paths: tuple[str, ...] = ()  # local files the worker downloaded from the core
    output_dir: str = ""
    capability: str = ""  # the WorkerJob's capability, e.g. "t2i" or "i2v"
    loras: tuple[tuple[str, float], ...] = ()  # (file name in the engine's LoRA folder, weight), as the core resolved them
    input_roles: tuple[str, ...] = ()  # the role of each input path ("start", "end", "reference"); "" from cores before #14
    # A `lora_training` job (#15): {"steps", "rank", "resolution"}. Its inputs are the cast entry's reference images, the
    # prompt is each image's caption, and the adapter's one output is the LoRA as a .safetensors file. None otherwise.
    training: dict[str, Any] | None = None


@dataclass
class EngineStatus:
    state: str  # one of ENGINE_JOB_STATES
    phase: str = ""
    step: int | None = None
    total_steps: int | None = None
    percent: float = 0.0
    preview_path: str | None = None
    error_code: str | None = None  # "oom", "engine_failed", "cancelled", ...
    error_message: str | None = None
    # Keys of the job's `params.extra` the adapter passed on to the engine as asked; None when it does not report them.
    # The worker sends them with the completion, and the core records them in provenance.
    accepted_extra: tuple[str, ...] | None = None
    # What `step` counts when it is not a denoising step (Wan2GP: loading blocks, the tiles of LTX-2's tiled second
    # pass); None for denoising steps. A benchmark times only steps without a unit.
    unit: str | None = None
    # Seconds from the engine's start of the job to the end of its model load, once the job loaded its model; None when
    # it loaded none (the engine held the model already) or the adapter does not measure it. The core adds the latest
    # value to the ETA of a job for a model the worker does not hold (#170).
    load_seconds: float | None = None


@dataclass(frozen=True)
class OutputFile:
    path: str
    media_type: str  # "image/png", "video/mp4", "audio/wav", ...
    name: str


@dataclass
class EngineHealth:
    state: str  # "starting", "ready", "busy", "failed"
    vram_used_mb: int | None = None
    vram_total_mb: int | None = None
    detail: str | None = None
    engine_version: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    # (engine model, quantization) the engine holds loaded now; None when it holds none. The worker reports it in its
    # heartbeat and lease requests, so the core estimates and orders jobs by the model switch they need (#170).
    loaded_model: tuple[str, str] | None = None


@runtime_checkable
class EngineAdapter(Protocol):
    """One adapter instance per worker process."""

    name: str

    def capabilities(self) -> list[EngineModel]:
        """Registry-relevant models this engine can serve right now."""

    def prepare(self, engine_model: str, quant: str) -> None:
        """Check that the files of the model in quantization `quant` are present; raise on failure."""

    def submit(self, job: EngineJob) -> str:
        """Start a job and return the engine's job id. Must not block until completion."""

    def status(self, engine_job_id: str) -> EngineStatus:
        """Current state, progress and, if available, a preview frame."""

    def cancel(self, engine_job_id: str) -> None:
        """Request cancellation; `status` reports `cancelled` once the engine stopped."""

    def fetch_outputs(self, engine_job_id: str) -> list[OutputFile]:
        """Result files of a succeeded job."""

    def health(self) -> EngineHealth:
        """Engine state and current VRAM use."""

    def release(self) -> None:
        """Free the model the engine holds and its GPU memory, so another engine on the host can use the GPU (#170).

        Blocks until the memory is free; does nothing when the engine holds no model or has not started. Raise
        `EngineError("engine_busy")` while a job runs: the worker never asks then.
        """

    def translate_prompt(self, intent: str, engine_model: str) -> str:
        """Translate a user intent into the model's prompt dialect."""
