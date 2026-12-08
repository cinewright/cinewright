"""Internal API contract, version 1.

Every client (web UI, MCP server, workers) talks to the core through these models. They are the
single source of the OpenAPI document (`openapi.json`). Changing a model or a route changes the
public surface and is classified as `feat` (see ARCHITECTURE.md).

Conventions
- JSON field names are snake_case. Timestamps are ISO 8601 with offset.
- Hashes are lowercase hex SHA-256 without prefix; the UI shows them as `sha256:…`.
- Unknown or unmeasured values are `null`, never estimates.
- Errors use RFC 9457 problem details (`application/problem+json`, model `Problem`).
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

API_VERSION = "1"
API_PREFIX = "/api/v1"
DEFAULT_PORT = 8737

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", description="Lowercase hex SHA-256")]
ModelId = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9.]+)*$", max_length=80)]
TextEncoderVariant = Literal["bf16", "int8"]


class Contract(BaseModel):
    """Base for every contract model: unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- enums


class Capability(StrEnum):
    T2I = "t2i"
    I2I = "i2i"
    T2V = "t2v"
    I2V = "i2v"
    V2V = "v2v"
    AUDIO = "audio"
    TTS = "tts"
    UPSCALE = "upscale"
    UNDERSTAND = "understand"
    LORA_TRAINING = "lora_training"


class DataClass(StrEnum):
    """Routing policy class of a job, asset or cast entry."""

    PUBLIC = "public"
    PRIVATE = "private"
    BIOMETRIC = "biometric"


class CastKind(StrEnum):
    """What a cast entry is (#14). A `person` is a real person: their face is biometric data and needs their consent. A
    `place` is a location, a `style` a look; both keep a scene or a look the same across clips."""

    PERSON = "person"
    FICTIONAL = "fictional"
    PRODUCT = "product"
    PET = "pet"
    PLACE = "place"
    STYLE = "style"


class Priority(StrEnum):
    INTERACTIVE = "interactive"
    BATCH = "batch"


class JobState(StrEnum):
    AWAITING_APPROVAL = "awaiting_approval"
    QUEUED = "queued"
    LEASED = "leased"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_JOB_STATES = frozenset({JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED})


class CalibrationStatus(StrEnum):
    RUNS = "runs"
    SLOW = "slow"
    WONT_RUN = "wont_run"


class QualityTier(StrEnum):
    """Quality tier of a job: the registry's `quality_tiers` of a model map it to resolution and steps."""

    DRAFT = "draft"
    BALANCED = "balanced"
    BEST = "best"


MAX_VARIATIONS = 4  # most variations one request queues (`JobRequest.count`)
MAX_CANDIDATES = 4  # most candidates one job generates for the quality loop (`JobRequest.candidates`, #16)


class InputRole(StrEnum):
    """What a job input is for: the `start` frame or image, the `end` frame of a clip (#148), a `reference` image of a cast
    entry (#14; the core adds those from the request's `cast`, a request does not send them), a `candidate` a likeness
    check (capability `understand`) compares with the references (only in the core's likeness checks, never in a request)."""

    START = "start"
    END = "end"
    REFERENCE = "reference"
    CANDIDATE = "candidate"


class Aspect(StrEnum):
    """Aspect ratio of a job's frame; the router picks the model's listed resolution of that shape nearest the tier's size."""

    LANDSCAPE = "16:9"
    PORTRAIT = "9:16"
    SQUARE = "1:1"
    WIDE = "21:9"

    @property
    def ratio(self) -> float:
        width, _, height = self.value.partition(":")
        return int(width) / int(height)


class HostKind(StrEnum):
    LOCAL = "local"
    REMOTE_OWN = "remote_own"
    REMOTE_RENTED = "remote_rented"
    CLOUD = "cloud"


class ClientKind(StrEnum):
    UI = "ui"
    MCP = "mcp"


class JobKind(StrEnum):
    """What a job does: `generation` makes outputs (or, with capability `understand`, rates images: a likeness check,
    #14); `benchmark` measures a model on the local host for calibration."""

    GENERATION = "generation"
    BENCHMARK = "benchmark"


class EventKind(StrEnum):
    """Kind of a job event, also its SSE event name; `JobEvent` describes the `data` of each kind."""

    STATE = "state"
    PROGRESS = "progress"
    PREVIEW = "preview"
    LOG = "log"


class InstallState(StrEnum):
    ABSENT = "absent"
    DOWNLOADING = "downloading"
    INSTALLED = "installed"
    FAILED = "failed"


# --------------------------------------------------------------------------- errors


class Problem(BaseModel):
    """RFC 9457 problem details. `type` is a URN such as `urn:cinewright:problem:not-implemented`."""

    model_config = ConfigDict(extra="allow")

    type: str = "about:blank"
    title: str
    status: int
    detail: str | None = None
    instance: str | None = None


PROBLEM_NOT_IMPLEMENTED = "urn:cinewright:problem:not-implemented"
PROBLEM_NOT_FOUND = "urn:cinewright:problem:not-found"
PROBLEM_INFEASIBLE = "urn:cinewright:problem:infeasible"
PROBLEM_CONFLICT = "urn:cinewright:problem:conflict"
PROBLEM_UNAUTHORIZED = "urn:cinewright:problem:unauthorized"
PROBLEM_INVALID = "urn:cinewright:problem:invalid"
PROBLEM_QUOTA_EXCEEDED = "urn:cinewright:problem:quota-exceeded"


# --------------------------------------------------------------------------- system


class SetupError(Contract):
    """Why a setup task (engine provisioning) failed or cannot run."""

    code: str = Field(description="Stable machine code, e.g. `hash_mismatch`, `download_failed`, `install_failed`")
    message: str = Field(description="Cause and consequence in one sentence")
    action: Literal["retry"] | None = Field(default=None, description="The one helpful action the UI offers; null when none helps")


class EngineInfo(Contract):
    id: str = Field(description="Engine id, e.g. `wan2gp`")
    name: str
    version: str | None = Field(description="Pinned upstream commit or version; null when not provisioned")
    state: Literal["not_installed", "provisioning", "ready", "failed"] = Field(description="From engine provisioning")
    notice: str | None = Field(default=None, description="Licence disclosure shown in the UI (WanGP requires one)")
    progress: Progress | None = Field(default=None, description="Provisioning progress while `state` is `provisioning`")
    error: SetupError | None = Field(
        default=None, description="Why provisioning failed (`failed`) or cannot run here (`not_installed`); null otherwise"
    )


class ShutdownRequest(Contract):
    """Body of `POST /system/shutdown`. Empty, but required as JSON, so a browser cannot send it without a preflight."""


class ShutdownStarted(Contract):
    requeued: int = Field(ge=0, description="Running jobs returned to the queue; they run again after the next start")


class UpdateCheckResult(StrEnum):
    """Result of the last check for a newer stable release (#9)."""

    UP_TO_DATE = "up_to_date"  # the running version is the newest stable release, or newer
    READY = "ready"  # a newer release is downloaded and verified; "Install update" starts its setup
    REFUSED = "refused"  # the release or the downloaded installer failed a check (version, SHA-256, build provenance)
    FAILED = "failed"  # the check could not complete, e.g. no connection; the next check tries again


class UpdateStatus(Contract):
    """The update check (#9): newer stable releases from GitHub, downloaded and verified into the data folder."""

    enabled: bool = Field(description="Whether this Cinewright checks for updates: only a Windows installation started by its launcher")
    last_check_at: datetime | None = Field(default=None, description="When Cinewright last checked for a newer release; null = never")
    last_check_result: UpdateCheckResult | None = Field(
        default=None,
        description="null = never checked, or the last check's `ready` before a restart, which the first check after it "
        "verifies again (`last_check_at` then still says when it ran)",
    )
    detail: str | None = Field(default=None, description="The last check's result in one or two sentences")
    latest_version: str | None = Field(default=None, description="The newest stable release the last check found")
    ready_version: str | None = Field(
        default=None,
        description="The newer version whose verified installer waits in the data folder; `POST /system/update/install` "
        "starts it. null = no update ready",
    )
    setup_running: bool = Field(
        default=False,
        description="Whether the setup wizard `POST /system/update/install` started still runs (while its process has not "
        "ended, or for 10 minutes when it cannot be watched); another install request answers 409 `setup_running` meanwhile",
    )


class UpdateInstallRequest(Contract):
    """Body of `POST /system/update/install`. Empty, but required as JSON, so a browser cannot send it without a preflight."""


class UpdateInstallStarted(Contract):
    version: str = Field(description="The version whose setup wizard was started")


class SystemInfo(Contract):
    name: Literal["Cinewright"] = "Cinewright"
    version: str
    api_version: str = API_VERSION
    data_dir: str
    bind: str = Field(description="host:port the API listens on")
    engines: list[EngineInfo]
    update: UpdateStatus = Field(description="The update check: whether it runs here, the last check and a ready update (#9)")


class Health(Contract):
    status: Literal["ok", "degraded"]
    checks: dict[str, str] = Field(default_factory=dict, description="Check name to short result")


# --------------------------------------------------------------------------- hardware


class GpuInfo(Contract):
    index: int
    name: str
    vram_total_mb: int
    driver_version: str | None = None
    compute_capability: str | None = Field(default=None, description="e.g. `12.0` for Blackwell")
    pcie_link: str | None = Field(default=None, description="e.g. `Gen5 x16`")


class HardwareProfile(Contract):
    host_id: str
    os: str
    cpu: str | None = None
    ram_total_mb: int
    disk_free_mb: int = Field(description="Free space on the drive that holds the data directory")
    gpus: list[GpuInfo]
    cuda_driver_ok: bool | None = Field(
        description="Driver new enough for the GPU: at least `required_driver` for every NVIDIA GPU (nothing GPU-bound "
        "runs below it), and for Blackwell at least 570 (CUDA 12.8+); null if no NVIDIA GPU or on macOS"
    )
    required_driver: str | None = Field(
        default=None,
        description="Oldest NVIDIA driver the pinned engine build runs on (`min_driver` of its engine pin), e.g. `580`; "
        "null on macOS and in profiles detected before Cinewright reported it",
    )
    notes: list[str] = Field(default_factory=list, description="Findings worth showing, one sentence each")
    detected_at: datetime


# --------------------------------------------------------------------------- registry and models


class Limits(Contract):
    resolutions: list[str] = Field(default_factory=list, description="`WIDTHxHEIGHT` values the model supports")
    max_frames: int | None = None
    min_frames: int | None = Field(default=None, ge=1, description="Fewest frames of a clip; null for a model without frames (images only)")
    frames_step: int | None = Field(
        default=None,
        ge=1,
        description="A clip has `min_frames + n * frames_step` frames (n >= 0); null for a model without frames",
    )
    fps: list[int] = Field(default_factory=list)
    max_duration_s: float | None = None
    scales: list[float] = Field(
        default_factory=list, description="Factors an upscale model enlarges by (`params.scale`); empty for other models"
    )

    @model_validator(mode="after")
    def _frame_grid(self) -> Self:
        if (self.min_frames is None) != (self.frames_step is None):
            raise ValueError("min_frames and frames_step are set together, or both are null")
        return self


class License(Contract):
    name: str
    url: str | None = None
    commercial_use: bool | None = Field(description="null when the licence needs a case-by-case reading")
    geo_exclusions: list[str] = Field(default_factory=list, description="ISO 3166-1 alpha-2 codes or `EU`")


REGISTRY_FILE_HOSTS = {"huggingface": "huggingface.co", "civitai": "civitai.com"}
# Weights are safetensors or GGUF; companion files are non-executable JSON, text or SentencePiece models, or Jinja chat
# templates (`chat_template.jinja`), which transformers renders in its sandboxed Jinja environment, never as Python.
SHARED_FILE_EXTENSIONS = frozenset({".safetensors", ".gguf", ".json", ".txt", ".model", ".jinja"})
# One path segment. No trailing `.`: Windows drops it, so `enc.` and `enc` would be one folder.
# `_check_path_parts` also refuses Windows device names, which the pattern cannot express.
_PATH_PART = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?"
# Windows opens a device instead of a file for these names, with any extension (`CON.json`, `nul.tar.gz`).
_WINDOWS_DEVICE_NAMES = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{n}" for n in range(1, 10)), *(f"LPT{n}" for n in range(1, 10))})


def _check_path_parts(path: str) -> str:
    for part in path.split("/"):
        device = part.split(".", 1)[0]
        if device.upper() in _WINDOWS_DEVICE_NAMES:
            raise ValueError(f"{path}: {device} is a reserved device name on Windows")
    return path


def _check_download_url(url: str, provider: str) -> None:
    host = REGISTRY_FILE_HOSTS[provider]
    parsed = urlparse(url)
    # The whole netloc, not just the hostname: no user info, no port, no `\@` trick, no other letter case.
    if parsed.scheme != "https" or parsed.netloc != host:
        raise ValueError(f"{url}: files of a {provider} source download from https://{host}")


class ModelFile(Contract):
    name: str = Field(pattern=rf"^{_PATH_PART}$", description="File name, as the engine looks it up")
    subfolder: str = Field(
        default="",
        pattern=rf"^(?:{_PATH_PART}/)*$",
        description="Folder below the checkpoint root the engine expects, with trailing `/`; empty for the root",
    )
    url: str
    sha256: Sha256
    size_bytes: int | None = None

    @property
    def path(self) -> str:
        """Path relative to the checkpoint root."""
        return self.subfolder + self.name

    @field_validator("name", "subfolder")
    @classmethod
    def _no_device_name(cls, path: str) -> str:
        return _check_path_parts(path)


class Quantization(Contract):
    id: str = Field(description="Upstream spelling, e.g. `bf16`, `int8`, `Q6_K`")
    format: Literal["safetensors", "gguf"]
    files: list[ModelFile] = Field(min_length=1)

    @model_validator(mode="after")
    def _weights_match_format(self) -> Self:
        for file in self.files:
            if PurePosixPath(file.name).suffix.lower() != f".{self.format}":
                raise ValueError(f"{file.name}: files of a {self.format} quantization end in .{self.format}")
        return self


class PromptDialect(Contract):
    style: Literal["natural", "tags"] = "natural"
    notes: str | None = None


class EngineFinetune(Contract):
    """How an engine that does not define a binding's `model_type` itself gets it defined (#244).

    Wan2GP: the model store writes `<wan2gp root>/finetunes/<model_type>.json` on a built-in architecture when a
    quantization of the model is installed; Wan2GP reads it at import, as it reads its own `defaults/`."""

    architecture: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$",
        max_length=64,
        description="Built-in engine architecture the model type is defined on (Wan2GP: a `defaults/<architecture>.json` type)",
    )
    settings: dict[str, bool | int | float | str] = Field(
        default_factory=dict,
        description="Engine default settings of the defined type (Wan2GP: top-level keys of the finetune file, such as "
        "`guidance_phases`, `switch_threshold`, `flow_shift`)",
    )


class EngineBinding(Contract):
    engine: str = Field(
        pattern=r"^[a-z][a-z0-9_]*$",
        max_length=64,
        description="Engine id, a key of the engine pins (e.g. `wan2gp`); a model may name several engines, one binding each",
    )
    model_type: str = Field(description="Engine-side model id, e.g. Wan2GP `model_type`")
    quant: str = Field(description="Quantization id this binding serves")
    finetune: EngineFinetune | None = Field(
        default=None,
        description="Defines `model_type` for an engine that does not define it itself; null for an engine's built-in type. "
        "Each quantization a defined type serves then has the same number of files, one per submodel (Wan2GP `URLs`, `URLs2`)",
    )
    capabilities: list[Capability] = Field(
        default_factory=list,
        description="The capabilities of the model this binding serves; empty: every capability of the model except "
        "`lora_training`, which a binding serves only when it names it (a trainer is another engine than the one that generates, #15)",
    )

    def serves(self, capability: Capability) -> bool:
        if self.capabilities:
            return capability in self.capabilities
        return capability != Capability.LORA_TRAINING


class TierParams(Contract):
    """Parameters of one quality tier of a model, at the model's own (default) aspect ratio."""

    resolution: str = Field(pattern=r"^\d{2,5}x\d{2,5}$", description="`WIDTHxHEIGHT`, one of the model's `limits.resolutions`")
    steps: int | None = Field(
        default=None, ge=1, le=200, description="Denoising steps; null keeps the model's default (always null when the steps are locked)"
    )


def pixels(resolution: str) -> int:
    """Pixel count of a `WIDTHxHEIGHT` resolution."""
    width, _, height = resolution.lower().partition("x")
    return int(width) * int(height)


MAX_TRAINING_STEPS = 20_000  # most steps one LoRA training runs (#15)
MAX_LIKENESS_CANDIDATES = 40  # most images one likeness check rates (#14)
LIKENESS_REFERENCES = 4  # reference images of the entry a likeness check compares with
TrainingRank = Annotated[int, Field(ge=2, le=256, description="LoRA rank (network dimension)")]


class TrainingSpec(Contract):
    """How the registry trains LoRAs for a model (#15): the defaults and limits of its `lora_training` jobs."""

    resolution: str = Field(pattern=r"^\d{2,5}x\d{2,5}$", description="`WIDTHxHEIGHT` the training images are bucketed around")
    steps: int = Field(ge=1, le=MAX_TRAINING_STEPS, description="Training steps when a job names none")
    max_steps: int = Field(ge=1, le=MAX_TRAINING_STEPS, description="Most training steps a job may ask for")
    rank: TrainingRank = 16
    min_images: int = Field(default=4, ge=1, le=20, description="Fewest reference images of the cast entry a training needs")
    weight: float = Field(default=1.0, ge=-4.0, le=4.0, description="Weight a generation applies the trained LoRA at")

    @model_validator(mode="after")
    def _steps_within(self) -> Self:
        if self.steps > self.max_steps:
            raise ValueError("training steps exceed max_steps")
        return self


class ModelSource(Contract):
    provider: Literal["huggingface", "civitai"]
    repo: str
    revision: str | None = None


class ModelDescriptor(Contract):
    """One registry entry, stored as YAML under `src/cinewright/registry/models/`."""

    id: ModelId
    name: str
    vendor: str
    family: str
    capabilities: list[Capability] = Field(min_length=1)
    limits: Limits
    license: License
    quantizations: list[Quantization] = Field(min_length=1)
    requires: list[ModelId] = Field(
        default_factory=list, description="Shared components (`registry/shared/<id>.yaml`) every quantization needs"
    )
    prompt_dialect: PromptDialect = Field(default_factory=PromptDialect)
    defaults: dict[str, Any] = Field(default_factory=dict)
    preference: int = Field(
        default=0,
        description="Routing preference among candidates of equal cost, higher first; ranks before calibration and runtime",
    )
    locked_steps: bool = Field(
        default=False,
        description="The engine's pipeline locks the denoising schedule to `defaults.steps` (a distilled model), so a calibration "
        "benchmark runs that many steps",
    )
    quality_tiers: dict[QualityTier, TierParams] = Field(
        default_factory=dict,
        description="Resolution and steps of each quality tier at the model's own aspect ratio; `balanced` equals the registry "
        "defaults, so a request that names no tier runs as before. Calibration measures each tier's resolution. Empty for an "
        "upscale model, whose output size follows its input and `params.scale`",
    )
    source: ModelSource
    engines: list[EngineBinding] = Field(min_length=1)
    end_frame: bool = Field(default=False, description="Its i2v jobs take an `end` input: the clip ends on that frame (#148)")
    end_frame_qa: QualityTier | None = Field(
        default=None,
        description="The lowest quality tier at which its clips with an end frame passed the visual QA `end-frame` rubric on "
        "the reference PC, with believable motion between the two images (#241). Auto ranks such a model first for a job with "
        "an `end` input and runs it at no lower tier. Null with `end_frame`: its end frames are experimental (the QA saw "
        "crossfades, wipes or cuts instead of motion)",
    )
    reference_images: int = Field(
        default=0,
        ge=0,
        le=8,
        description="Most reference images of the cast its jobs take (#14; Wan2GP's `image_refs`); 0 when the engine offers none "
        "for its model type, so the cast reaches it through the prompt only",
    )
    reference_images_min: int = Field(
        default=0,
        ge=0,
        le=8,
        description="Fewest reference images its jobs need (LTX-2 MSR takes 2 to 5); the router offers it no job whose cast has fewer",
    )
    sound: bool = Field(
        default=False,
        description="Its clips carry a soundtrack the engine generates with the video, always (#149); the engine has no "
        "setting to leave it out",
    )
    lora_dir: str | None = Field(
        default=None,
        pattern=r"^[a-z0-9][a-z0-9_.]*$",
        description="Wan2GP's LoRA folder of the model's types (its family handler's `get_lora_dir`); null when it takes no LoRAs",
    )
    training: TrainingSpec | None = Field(
        default=None,
        description="LoRA training for the model (#15): set exactly when it offers `lora_training`; the trained LoRA fits its family",
    )

    @property
    def upscaler(self) -> bool:
        """An upscale model: it enlarges an input image or clip and offers nothing else (#147)."""
        return self.capabilities == [Capability.UPSCALE]

    @property
    def understander(self) -> bool:
        """A vision-language model: it rates or describes images against a text and offers nothing else (#16)."""
        return self.capabilities == [Capability.UNDERSTAND]

    @property
    def input_sized(self) -> bool:
        """A model without quality tiers: an upscaler (its output follows its input) or a vision-language model (no media out)."""
        return self.upscaler or self.understander

    @model_validator(mode="after")
    def _understand_alone(self) -> Self:
        if Capability.UNDERSTAND in self.capabilities and not self.understander:
            raise ValueError("a vision-language model offers understand only")
        if self.understander and self.quality_tiers:
            raise ValueError("a vision-language model has no quality_tiers: it makes no image or clip")
        return self

    @model_validator(mode="after")
    def _upscale_alone(self) -> Self:
        if Capability.UPSCALE in self.capabilities and not self.upscaler:
            raise ValueError("an upscale model offers upscale only")
        if self.upscaler:
            if self.quality_tiers:
                raise ValueError("an upscale model has no quality_tiers: its output size follows the input and params.scale")
            if not self.limits.scales or self.defaults.get("scale") not in self.limits.scales:
                raise ValueError("an upscale model lists limits.scales and a defaults.scale among them")
        elif self.limits.scales:
            raise ValueError("limits.scales is for upscale models only")
        return self

    @model_validator(mode="after")
    def _tiers(self) -> Self:
        if self.input_sized:
            return self
        missing = [tier.value for tier in QualityTier if tier not in self.quality_tiers]
        if missing:
            raise ValueError(f"quality_tiers lacks {', '.join(missing)}")
        for tier, params in self.quality_tiers.items():
            if self.limits.resolutions and params.resolution not in self.limits.resolutions:
                raise ValueError(f"quality tier {tier}: {params.resolution} is not in limits.resolutions")
            if self.locked_steps and params.steps is not None:
                raise ValueError(f"quality tier {tier}: the model locks its steps, so steps stays null")
        balanced = self.quality_tiers[QualityTier.BALANCED]
        if balanced.resolution != self.defaults.get("resolution"):
            raise ValueError("quality tier balanced: resolution must equal defaults.resolution")
        if balanced.steps is not None and balanced.steps != self.defaults.get("steps"):
            raise ValueError("quality tier balanced: steps must equal defaults.steps or stay null")
        sizes = [pixels(self.quality_tiers[t].resolution) for t in QualityTier]
        if sizes != sorted(sizes):
            raise ValueError("quality tiers: draft has no more pixels than balanced, and balanced no more than best")
        return self

    @model_validator(mode="after")
    def _training(self) -> Self:
        trains = Capability.LORA_TRAINING in self.capabilities
        if trains != (self.training is not None):
            raise ValueError("a model offers lora_training exactly when it has a training block")
        if trains:
            if self.lora_dir is None:
                raise ValueError("a model that offers lora_training takes LoRAs (lora_dir), so its trained LoRAs can be used")
            if self.capabilities == [Capability.LORA_TRAINING]:
                raise ValueError("a model that offers lora_training also generates with the LoRAs it trains")
            if not any(binding.serves(Capability.LORA_TRAINING) for binding in self.engines):
                raise ValueError("a model that offers lora_training names a binding that serves it")
            if self.limits.resolutions and self.training is not None and self.training.resolution not in self.limits.resolutions:
                raise ValueError(f"training resolution {self.training.resolution} is not in limits.resolutions")
        for binding in self.engines:
            unknown = [c.value for c in binding.capabilities if c not in self.capabilities]
            if unknown:
                raise ValueError(
                    f"binding {binding.engine} {binding.model_type} serves {', '.join(unknown)}, which the model does not offer"
                )
        return self

    @model_validator(mode="after")
    def _reference_range(self) -> Self:
        if self.reference_images_min > self.reference_images:
            raise ValueError("reference_images_min exceeds reference_images")
        return self

    def tier_params(self, tier: QualityTier) -> tuple[str, int | None]:
        """Resolution and steps of a tier; steps fall back to the registry default. Not for an upscale model (no tiers)."""
        params = self.quality_tiers[tier]
        default = self.defaults.get("steps")
        return params.resolution, params.steps if params.steps is not None else (default if isinstance(default, int) else None)

    def tiers_at(self, resolution: str) -> list[QualityTier]:
        """The tiers whose resolution is `resolution`, in tier order."""
        return [tier for tier in QualityTier if tier in self.quality_tiers and self.quality_tiers[tier].resolution == resolution]

    @model_validator(mode="after")
    def _finetunes_agree(self) -> Self:
        for binding in self.engines:
            same = [b for b in self.engines if b.engine == binding.engine and b.model_type == binding.model_type]
            if any(b.finetune != binding.finetune for b in same):
                raise ValueError(f"the bindings of {binding.engine} {binding.model_type} define it differently")
            if binding.finetune is not None:
                bound = {b.quant for b in same}
                counts = {len(q.files) for q in self.quantizations if q.id in bound}
                if len(counts) > 1:
                    raise ValueError(f"the quantizations of {binding.model_type} have different numbers of files (submodels)")
        return self

    @model_validator(mode="after")
    def _end_frame_qa_fits(self) -> Self:
        if self.end_frame_qa is not None and (not self.end_frame or self.end_frame_qa not in self.quality_tiers):
            raise ValueError("end_frame_qa needs end_frame and names one of the model's quality tiers")
        return self

    @model_validator(mode="after")
    def _safe_downloads(self) -> Self:
        for quant in self.quantizations:
            for file in quant.files:
                _check_download_url(file.url, self.source.provider)
        return self


class SharedFile(Contract):
    """One engine file shared by several models (text encoder, VAE, upscaler, tokenizer or config file)."""

    name: str = Field(pattern=rf"^{_PATH_PART}$", description="File name, as the engine looks it up")
    subfolder: str = Field(
        default="",
        pattern=rf"^(?:{_PATH_PART}/)*$",
        description="Folder below the checkpoint root the engine expects, with trailing `/`; empty for the root",
    )
    url: str
    sha256: Sha256
    size_bytes: int = Field(gt=0)
    variant: Literal["bf16", "int8"] | None = Field(
        default=None, description="Text encoder quantization this file belongs to; null when every variant needs it"
    )

    @property
    def path(self) -> str:
        """Path relative to the checkpoint root."""
        return self.subfolder + self.name

    @field_validator("name", "subfolder")
    @classmethod
    def _no_device_name(cls, path: str) -> str:
        return _check_path_parts(path)

    @field_validator("name")
    @classmethod
    def _allowed_extension(cls, name: str) -> str:
        if PurePosixPath(name).suffix.lower() not in SHARED_FILE_EXTENSIONS:
            raise ValueError(f"{name}: only {', '.join(sorted(SHARED_FILE_EXTENSIONS))} files are allowed")
        return name


class SharedComponent(Contract):
    """Engine files several models need, from one upstream repository at one revision.

    Stored as YAML under `src/cinewright/registry/shared/`; model descriptors name it in `requires`.
    """

    id: ModelId = Field(description="Equals the file name without `.yaml`")
    source: ModelSource
    files: list[SharedFile] = Field(min_length=1)

    @model_validator(mode="after")
    def _pinned_downloads(self) -> Self:
        revision = self.source.revision
        if revision is None:
            raise ValueError("source.revision is required: hashes are read at a fixed revision")
        if self.source.provider == "huggingface" and not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"source.revision {revision!r} is not a commit")
        host = REGISTRY_FILE_HOSTS[self.source.provider]
        paths: set[str] = set()
        for file in self.files:
            # Windows file systems ignore case, so `Qwen3/x.json` and `qwen3/x.json` are one file.
            if file.path.casefold() in paths:
                raise ValueError(f"{file.path} is listed twice (paths ignore case)")
            paths.add(file.path.casefold())
            _check_download_url(file.url, self.source.provider)
            expected = f"https://{host}/{self.source.repo}/resolve/{revision}/{file.path}"
            if self.source.provider == "huggingface" and file.url != expected:
                raise ValueError(f"{file.url}: expected {expected}")
        return self

    def files_for(self, variant: str | None) -> list[SharedFile]:
        """Files the engine needs with the given text encoder variant; `None` returns every file."""
        return [file for file in self.files if variant is None or file.variant in (None, variant)]


LORA_DIR = "loras"  # below the model store: Wan2GP's `loras_root`, with one folder per Wan2GP LoRA key below it
MAX_LORA_WEIGHT = 4.0


class LoraFile(Contract):
    """The weights of a LoRA: one safetensors file, pinned like a shared file."""

    name: str = Field(pattern=rf"^{_PATH_PART}$", description="File name in Wan2GP's LoRA folder of the family")
    url: str
    sha256: Sha256
    size_bytes: int = Field(gt=0)

    @field_validator("name")
    @classmethod
    def _safetensors_only(cls, name: str) -> str:
        _check_path_parts(name)
        if PurePosixPath(name).suffix.lower() != ".safetensors":
            raise ValueError(f"{name}: LoRA weights are .safetensors files")
        return name


class LoraDescriptor(Contract):
    """One LoRA in the registry, stored as YAML under `src/cinewright/registry/loras/`.

    It fits every registry model of its `family`; jobs name it by `id`, never by a path.
    """

    id: ModelId = Field(description="Equals the file name without `.yaml`")
    name: str
    vendor: str
    family: str = Field(description="The `family` of the registry models it fits, e.g. `Wan2.2`")
    description: str | None = None
    default_weight: float = Field(default=1.0, ge=-MAX_LORA_WEIGHT, le=MAX_LORA_WEIGHT, description="Weight when a job names none")
    license: License
    source: ModelSource
    files: list[LoraFile] = Field(
        min_length=1,
        max_length=1,
        description="The weights: one file (high/low-noise pairs of two-expert models are not supported yet)",
    )

    @model_validator(mode="after")
    def _pinned_downloads(self) -> Self:
        revision = self.source.revision
        if revision is None:
            raise ValueError("source.revision is required: hashes are read at a fixed revision")
        if self.source.provider == "huggingface" and not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"source.revision {revision!r} is not a commit")
        for file in self.files:
            _check_download_url(file.url, self.source.provider)
            expected = f"https://{REGISTRY_FILE_HOSTS[self.source.provider]}/{self.source.repo}/resolve/{revision}/{file.name}"
            if self.source.provider == "huggingface" and file.url != expected:
                raise ValueError(f"{file.url}: expected {expected}")
        return self


class CalibrationResult(Contract):
    host_id: str
    model_id: ModelId
    quant: str
    resolution: str
    status: CalibrationStatus
    peak_vram_mb: int | None = None
    seconds_per_step: float | None = None
    ram_offload_mb: int | None = None
    detail: str | None = Field(default=None, description="Measurement or reason, e.g. `needs 52 GB VRAM`")
    engine: str
    engine_version: str | None = None
    measured_at: datetime
    tiers: list[QualityTier] = Field(
        default_factory=list, description="Quality tiers of the model whose resolution this row measured; empty for another resolution"
    )


class CalibrationReport(Contract):
    items: list[CalibrationResult]
    running: list[str] = Field(
        default_factory=list, description="Ids of the benchmark jobs of a calibration run that have not ended; empty when none runs"
    )


class CalibrationRun(Contract):
    """A calibration run the core queued: one benchmark job per installed quantization a local worker serves."""

    jobs: list[str] = Field(min_length=1, description="Ids of the queued benchmark jobs, in registry order")
    skipped: list[str] = Field(default_factory=list, description="Installed quantizations not benchmarked, and why, one sentence each")


class ModelQuantState(Contract):
    quant: str
    install_state: InstallState
    size_bytes: int | None = Field(
        default=None,
        description="Installed: disk space of the quantization, its shared files included. Otherwise: its transformer files",
    )
    calibration: list[CalibrationResult] = Field(default_factory=list)
    error: str | None = Field(default=None, description="Why the last install failed (`failed`), in one sentence; null otherwise")


class ModelSummary(Contract):
    id: ModelId
    name: str
    vendor: str
    family: str
    capabilities: list[Capability]
    license: License
    quantizations: list[ModelQuantState]
    installed_bytes: int = Field(
        default=0, description="Disk space of the model's installed quantizations together, each shared file once; 0 when none is"
    )


class ModelDetail(ModelSummary):
    limits: Limits
    prompt_dialect: PromptDialect
    defaults: dict[str, Any]
    quality_tiers: dict[QualityTier, TierParams]
    source: ModelSource
    engines: list[EngineBinding]


class QuotaEviction(Contract):
    """An installed quantization the storage quota removes, or removed, to make room for an install."""

    model_id: str
    quant: str
    name: str = Field(description="The registry model name; the model id when the registry no longer has the model")
    size_bytes: int = Field(description="Installed disk space of the quantization, its shared files included, as `GET /models` showed it")


class ModelStoreEviction(Contract):
    """What the storage quota removed for one install."""

    model_id: str = Field(description="Model of the install that needed the room")
    quant: str = Field(description="Quantization of that install")
    evicted: list[QuotaEviction] = Field(
        description="Removed quantizations in removal order: those removed before the download, then those removed once the install "
        "registered"
    )
    at: datetime = Field(description="When the last of them was removed")


class ModelStoreUsage(Contract):
    """The model store (`<data dir>/models`) as the Models view shows it."""

    total_bytes: int = Field(description="Disk space of every file in the model store, each shared file once")
    quota_bytes: int | None = Field(description="`settings.model_store_quota_gb` in bytes (1 GB = 1024³ bytes); null = no quota")
    free_bytes: int = Field(description="Free space of the drive that holds the model store, measured for this answer")
    last_eviction: ModelStoreEviction | None = Field(
        default=None,
        description="What the quota removed for the most recent install that removed any, also when that install failed afterwards; "
        "kept since the core started, null while there was none",
    )


class ModelList(Contract):
    items: list[ModelSummary] = Field(description="Registry models, without those whose licence excludes `settings.country`")
    store: ModelStoreUsage | None = Field(default=None, description="Size, quota and free disk space of the model store")


class LoraSummary(Contract):
    """A registry LoRA with its install state in this computer's model store."""

    id: ModelId
    name: str
    vendor: str
    family: str = Field(description="The `family` of the models it fits; a job with it routes only to those")
    models: list[ModelId] = Field(description="The registry models of that family")
    description: str | None = None
    default_weight: float
    license: License
    size_bytes: int
    install_state: InstallState
    error: str | None = Field(default=None, description="Why the last install failed (`failed`), in one sentence; null otherwise")


class LoraList(Contract):
    items: list[LoraSummary]


class InstallRefusal(Problem):
    """An install refused before any byte was downloaded or removed (409); `detail` gives cause and consequence."""

    code: str | None = Field(
        default=None,
        description="Stable reason, for example `eviction_needed`, `quota_exceeded`, `not_enough_space`, `installing`, `switching` "
        "or `licence`",
    )
    evictions: list[QuotaEviction] | None = Field(
        default=None,
        description="Only with `eviction_needed`: the installed quantizations the quota removes first, in removal order; send each "
        "as `evict` to confirm",
    )
    frees_bytes: int | None = Field(
        default=None,
        description="Only with `eviction_needed`: disk space removing all of them frees, less than the sum of their sizes when they "
        "share files with quantizations that stay",
    )


class CapabilityEntry(Contract):
    capability: Capability
    model_id: ModelId
    model_name: str
    quant: str
    limits: Limits
    status: CalibrationStatus | None = Field(description="null = not calibrated on any host")
    hosts: list[str] = Field(default_factory=list, description="Hosts whose policy and calibration allow it")
    sound: bool = Field(default=False, description="A clip of this capability carries a soundtrack (`params.audio`, #149)")
    end_frame: bool = Field(default=False, description="A job of this capability takes an `end` input (#148)")
    end_frame_experimental: bool = Field(
        default=False,
        description="Takes an `end` input, but its end frames did not pass the visual QA (#241): the motion to the end image "
        "is often faked with a crossfade or a cut",
    )
    end_frame_qa: QualityTier | None = Field(
        default=None, description="The lowest tier at which its end frames passed the visual QA (#241); null when experimental"
    )
    reference_images: int = Field(default=0, ge=0, description="Most reference images of the cast a job of it takes (#14)")


class CapabilityList(Contract):
    items: list[CapabilityEntry]


# --------------------------------------------------------------------------- jobs


class JobParams(Contract):
    resolution: str | None = Field(default=None, pattern=r"^\d{2,5}x\d{2,5}$")
    frames: int | None = Field(default=None, ge=1)
    fps: int | None = Field(default=None, ge=1, le=120)
    duration_s: float | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, ge=1, le=200)
    seed: int | None = Field(default=None, ge=0, description="null = random, resolved by the core and recorded")
    guidance: float | None = Field(default=None, ge=0)
    scale: float | None = Field(
        default=None,
        ge=1,
        le=8,
        description="Factor an upscale job enlarges its input by (#147), one of the model's `limits.scales`; null takes the "
        "model's default. Only for upscale",
    )
    audio: bool | None = Field(
        default=None,
        description="Sound with the clip (#149): true runs t2v or i2v on a model whose clips carry a soundtrack (LTX-2), false "
        "on one whose clips are silent; null lets the model decide. A model with sound always adds it, so false excludes it. "
        "The job's and the estimate's `params` say what the clip gets",
    )
    extra: dict[str, Any] = Field(default_factory=dict, description="Model-specific parameters from the registry")


class RecipeRef(Contract):
    id: str
    version: int = Field(ge=1)
    params: dict[str, bool | int | float | str] = Field(
        default_factory=dict, description="Values of the recipe's parameters (`GET /recipes`); a parameter not named takes its default"
    )


class LoraRef(Contract):
    id: ModelId = Field(description="A registry LoRA (`GET /loras`), installed on the host the job runs on")
    weight: float | None = Field(
        default=None, ge=-MAX_LORA_WEIGHT, le=MAX_LORA_WEIGHT, description="Strength; null takes the LoRA's `default_weight`"
    )


MAX_JOB_LORAS = 4


class TrainingParams(Contract):
    """What a `lora_training` job (#15) trains; a field left null takes the model's registry `training` default."""

    steps: int | None = Field(default=None, ge=1, le=MAX_TRAINING_STEPS, description="Training steps, at most the model's `max_steps`")
    rank: TrainingRank | None = None


MAX_JOB_CAST = 4  # most cast entries one request names (#14)
CastId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$", description="A cast entry's id (`GET /cast`)")]
MAX_RECIPE_STEPS = 16  # most steps one recipe has (#12)


class JobInput(Contract):
    sha256: Sha256 = Field(description="The input asset (uploaded with POST /assets)")
    role: InputRole = Field(
        description="What the input is for: at most one `start`, and for i2v at most one `end` frame with it, on a model whose "
        "registry entry has `end_frame` (#148; Auto prefers one whose `end_frame_qa` is set, #241); `reference` images come "
        "from the request's `cast`, not from `inputs`. For i2v the `start` may be a clip: the new clip continues it from its "
        "last frame (extend, #148; GET /assets/{sha256}/last-frame shows that frame)"
    )


class JobRequest(Contract):
    capability: Capability
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str | None = Field(default=None, max_length=4000)
    inputs: list[JobInput] = Field(default_factory=list, description="Input assets with their roles (images, clips, audio)")
    params: JobParams = Field(default_factory=JobParams)
    model: ModelId | None = Field(default=None, description="Pin a registry model; null lets the router choose")
    quant: str | None = None
    priority: Priority = Priority.INTERACTIVE
    data_class: DataClass = DataClass.PRIVATE
    budget_eur: float | None = Field(default=None, ge=0)
    deadline: datetime | None = None
    recipe: RecipeRef | None = Field(
        default=None,
        description="Run a recipe (`GET /recipes`, #12): one job per step under one generation, a step waiting for the steps "
        "whose outputs it uses. `capability` is the recipe's and the request sends the inputs the recipe lists and no LoRAs; "
        "step i runs with seed + i. A model pin, its quantization and `params` other than `seed` apply to the output step where "
        "it sets none (#13); `count` above 1 only for a recipe of one step (a preset). `POST /jobs` returns the job of the "
        "recipe's output step, or the first variation's",
    )
    quality: QualityTier = Field(
        default=QualityTier.BALANCED,
        description="Quality tier: the router takes resolution and steps from the model's `quality_tiers`; explicit `params` win",
    )
    aspect: Aspect | None = Field(
        default=None,
        description="Aspect ratio: the model's listed resolution of this shape nearest the tier's pixel count; null keeps the "
        "tier's own resolution; an explicit `params.resolution` wins",
    )
    loras: list[LoraRef] = Field(
        default_factory=list,
        max_length=MAX_JOB_LORAS,
        description="LoRAs to apply, each once; the router picks only models of their family on a host with every one installed",
    )
    count: int = Field(
        default=1,
        ge=1,
        le=MAX_VARIATIONS,
        description="Variations: one job each under a shared `generation_id`, with consecutive seeds from the resolved seed",
    )
    candidates: int = Field(
        default=1,
        ge=1,
        le=MAX_CANDIDATES,
        description="Quality loop (#16): the job generates this many candidates, a local vision-language model on the worker scores "
        "each against the prompt, and only the best-scored one becomes the job's output; the others are discarded and their scores "
        "stay in the job's log events. Candidate k runs with the job's seed plus 4 * k, so it never repeats another variation's "
        "seed. Above 1 the router picks only a host whose worker scores candidates; not with a recipe",
    )
    cast: list[CastId] = Field(
        default_factory=list,
        max_length=MAX_JOB_CAST,
        description="Cast entries in the job (#14), each once: their descriptions join the prompt, their reference images go to "
        "a model that takes them (`reference_images`), the strictest of their data classes applies (a real person is "
        "`biometric`, so the job stays local), and the outputs' provenance names them. With a recipe, every step takes them. "
        "A `lora_training` job names exactly one entry: the one it trains a LoRA for (#15)",
    )
    cast_loras: bool = Field(
        default=True,
        description="Apply the trained LoRA of each cast entry (#15) when the routed model is of its family; a model with one "
        "ranks before one without. false runs the cast without them",
    )
    training: TrainingParams | None = Field(
        default=None,
        description="Only for `lora_training` (#15): steps and rank; null takes the model's registry defaults. The job trains "
        "on every reference image of its one cast entry, with `prompt` as each image's caption, runs at batch priority on "
        "the local host, and its result is the entry's LoRA for the model's family (`CastSummary.loras`), not a Library asset",
    )

    @field_validator("cast")
    @classmethod
    def _cast_once(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("name each cast entry once")
        return value

    @field_validator("inputs", mode="before")
    @classmethod
    def _input_objects(cls, value: Any) -> Any:
        if isinstance(value, list) and any(isinstance(item, str) for item in value):
            raise ValueError(
                'each input is an object with the asset and its role, e.g. {"sha256": "<sha256>", "role": "start"}; '
                "a bare sha256 is the shape of earlier releases"
            )
        return value

    @field_validator("loras")
    @classmethod
    def _loras_once(cls, value: list[LoraRef]) -> list[LoraRef]:
        ids = [lora.id for lora in value]
        twice = sorted({lora_id for lora_id in ids if ids.count(lora_id) > 1})
        if twice:
            raise ValueError(f"name each LoRA once ({', '.join(twice)} appears more than once)")
        return value

    @model_validator(mode="after")
    def _candidates_without_recipe(self) -> Self:
        if self.candidates > 1 and self.recipe is not None:
            raise ValueError("`candidates` above 1 is not available for a recipe yet; send the request without a recipe")
        return self

    @property
    def input_hashes(self) -> list[str]:
        """The SHA-256 of every input, in order."""
        return [item.sha256 for item in self.inputs]


class Route(Contract):
    model_id: ModelId
    quant: str
    host_id: str
    engine: str
    reasons: list[str] = Field(default_factory=list, description="Router decisions in check order")


class Progress(Contract):
    phase: str
    step: int | None = None
    total_steps: int | None = None
    percent: float = Field(ge=0, le=100)


class Alternative(Contract):
    """A local way to run a request that did not fit: a patch to the request and the estimate of the patched request."""

    label: str = Field(description="What the patch does, as a button says it, e.g. `Retry as Balanced`")
    patch: dict[str, Any] = Field(description='JSON merge patch (RFC 7396) to apply to the request, e.g. {"quality": "balanced"}')
    route: Route
    eta_seconds: float | None = None
    peak_vram_mb: int | None = None
    status: CalibrationStatus | None = None
    params: JobParams | None = None


class JobError(Contract):
    code: str = Field(description="Stable machine code, e.g. `oom`, `engine_failed`, `cancelled`")
    message: str = Field(description="Cause and consequence in one sentence")
    retryable: bool = False
    alternatives: list[Alternative] = Field(
        default_factory=list, description="For `oom`: local ways to run the request that fit, each with its estimate"
    )


class Job(Contract):
    id: str
    kind: JobKind = Field(default=JobKind.GENERATION, description="`benchmark` for the jobs of a calibration run; they make no outputs")
    generation_id: str = Field(description="The generation the job belongs to: the variations of one request share it")
    variation: int = Field(default=0, ge=0, description="Index in its generation, from 0; its seed is the first variation's plus this")
    state: JobState
    request: JobRequest
    route: Route | None = None
    progress: Progress | None = None
    eta_seconds: float | None = None
    client: ClientKind
    agent: str | None = Field(default=None, description="Agent name for MCP jobs")
    outputs: list[Sha256] = Field(default_factory=list)
    error: JobError | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    recipe: RecipeRef | None = Field(default=None, description="The recipe run the job is a step of; its generation holds the other steps")
    step: str | None = Field(
        default=None,
        description="The recipe step the job runs; `variation` is its index in the recipe. Without `recipe`: `render` or "
        "`upscale`, the two steps of tier best where an upscaler is installed (#147); the upscale steps follow the renders "
        "in `variation`",
    )


class JobPreview(Contract):
    """The latest preview frame of a running job, as the worker sent it; the core does not check it."""

    media_type: str = Field(description="The frame's media type; the shipped worker sends `image/png`, `image/jpeg` or `image/webp`")
    data_base64: str = Field(description="The frame as base64, at most 256 KiB decoded from the shipped worker")


class JobList(Contract):
    items: list[Job]
    next_cursor: str | None = None


class JobEvent(Contract):
    """A job event of `GET /events`: the SSE event name is `kind`, the `data:` line is this object.

    Stored events (`state`, `progress`, `log`) have the SSE id `<job_id>:<seq>`. A reconnecting browser resends the
    last one as `Last-Event-ID`, and the stream replays the stored events after it. Previews are not stored in
    `job_events` and never replayed: a `preview` has no `id:` line and repeats the `seq` of the job's latest stored
    event, so `Last-Event-ID` always names a stored event. After a stream opens or reconnects (after its replay), the
    core sends the latest kept preview of each running job the stream covers once; later previews follow live.
    """

    job_id: str
    seq: int = Field(description="Per-job sequence number of the stored events, starting at 1; a `preview` repeats the latest one")
    kind: EventKind
    data: dict[str, Any] = Field(
        description="By `kind`. "
        "`state`: `state` (a JobState), plus where set: `worker_id` (`leased`), `reason` (why the job was queued again, "
        "cancelled or failed after its last attempt; `preempted` when a batch job made way for an interactive one), "
        "`retry_at` (`queued` after a retryable failure: no worker leases the job before this moment), "
        "`outputs` (`succeeded`: the output SHA-256 values in completion order) "
        "and `error` (a JobError: `failed`, or `cancelled` while running). "
        "`progress`: a Progress (`phase`, `step`, `total_steps`, `percent`). "
        "`preview`: `media_type` and `data_base64` (the frame as base64), as the worker sent them; the core does not "
        "check them, the shipped worker sends `image/png`, `image/jpeg` or `image/webp` of at most 256 KiB. "
        "`log`: `message`, a sentence for people. Log rows that cores before migration 0002 stored for an upload also "
        "carry `output` (`name`, `sha256`, `media_type`, `size_bytes`), and replay still sends them as stored; uploads "
        "are now the job's outputs, and workers may not send `output`."
    )
    created_at: datetime


class SystemEventKind(StrEnum):
    """Kind of a non-job event, also its SSE event name and the `SystemEvent` field that carries its payload."""

    ENGINE = "engine"
    MODEL = "model"
    LORA = "lora"


class ModelInstall(Contract):
    """A model quantization's new install state: download progress, the end of an install, or a removal."""

    model_id: ModelId
    quant: str
    install_state: InstallState
    progress: Progress | None = Field(
        default=None, description="While `downloading`: share of the bytes this install downloads (`phase` `download`)"
    )
    downloaded_bytes: int | None = Field(default=None, description="While `downloading`: bytes downloaded so far")
    total_bytes: int | None = Field(default=None, description="While `downloading`: bytes this install downloads")
    error: SetupError | None = Field(default=None, description="Why the install failed (`failed`); null otherwise")


class LoraInstall(Contract):
    """A LoRA's new install state: download progress, the end of an install, or a removal."""

    lora_id: ModelId
    install_state: InstallState
    progress: Progress | None = Field(
        default=None, description="While `downloading`: share of the bytes this install downloads (`phase` `download`)"
    )
    downloaded_bytes: int | None = Field(default=None, description="While `downloading`: bytes downloaded so far")
    total_bytes: int | None = Field(default=None, description="While `downloading`: bytes this install downloads")
    error: SetupError | None = Field(default=None, description="Why the install failed (`failed`); null otherwise")


class SystemEvent(Contract):
    """A non-job event of `GET /events`: the SSE event name is `kind`, the `data:` line is this object.

    Only a stream without `job_id` carries them. They have no id, are not stored and never replayed, so a stream
    gets only those published while it is open; reload `GET /system` or `GET /models` whenever the stream opens.
    `engine`: progress or a state change of engine provisioning, with the engine as `GET /system` reports it.
    `model`: progress or a state change of a model install, also a removal or an eviction (`absent`).
    `lora`: progress or a state change of a LoRA install, also a removal (`absent`).
    """

    kind: SystemEventKind
    engine: EngineInfo | None = Field(default=None, description="For `engine`: the engine's new state, progress and error")
    model: ModelInstall | None = Field(default=None, description="For `model`: the quantization's new install state and progress")
    lora: LoraInstall | None = Field(default=None, description="For `lora`: the LoRA's new install state and progress")
    created_at: datetime


class TierEstimate(Contract):
    """The estimate of a request at one quality tier."""

    quality: QualityTier
    feasible: bool
    route: Route | None = None
    eta_seconds: float | None = None
    peak_vram_mb: int | None = None
    status: CalibrationStatus | None = None
    params: JobParams | None = None
    reasons: list[str] = Field(default_factory=list)


class Estimate(Contract):
    feasible: bool
    route: Route | None = None
    eta_seconds: float | None = None
    load_seconds: float | None = Field(
        default=None,
        description="The part of `eta_seconds` the worker spends loading the route's model, which it does not hold (#170); "
        "null when it holds it or the load time was not measured yet",
    )
    peak_vram_mb: int | None = Field(
        default=None, description="Peak VRAM the calibration measured at the job's resolution; null when not measured there"
    )
    status: CalibrationStatus | None = Field(
        default=None, description="Calibration status of the route at the job's resolution; null when not calibrated"
    )
    params: JobParams | None = Field(
        default=None, description="The parameters the job would run with on the route: request, quality tier and aspect resolved"
    )
    tiers: list[TierEstimate] = Field(
        default_factory=list, description="One estimate per quality tier when asked for (`tiers=true`); empty otherwise"
    )
    alternatives: list[Alternative] = Field(
        default_factory=list, description="For an infeasible request: local ways to run it that fit, each with its estimate"
    )
    cost_eur: float | None = None
    requires_approval: bool = False
    reasons: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- assets and provenance


class ProvenanceAsset(Contract):
    sha256: Sha256
    media_type: str
    size_bytes: int
    resolution: str | None = Field(
        default=None,
        description="WIDTHxHEIGHT of the file as made, read from its header; it may differ from the requested `params.resolution` "
        "(an engine can follow an input image's aspect ratio). null for audio, unreadable files and records of earlier releases",
    )


class ProvenanceModel(Contract):
    id: ModelId
    name: str
    quant: str
    engine: str
    engine_version: str | None = None
    file_sha256: list[Sha256] = Field(default_factory=list)


class ProvenanceParams(Contract):
    """The requested generation parameters, with the model's registry defaults filled in. The engine may still adjust
    them, for example to a distilled model's fixed steps; a clip's frame count lies on the model's frame grid."""

    resolution: str | None = None
    steps: int | None = None
    frames: int | None = Field(default=None, description="null for images")
    fps: int | None = Field(default=None, description="null for images")
    guidance: float | None = None
    scale: float | None = Field(default=None, description="The factor of an upscale job (#147); null for other jobs")
    audio: bool | None = Field(
        default=None, description="The clip carries a soundtrack (#149); null for images and in records of earlier releases"
    )
    extra: dict[str, Any] | None = Field(
        default=None,
        description="The entries of `params.extra` the worker passed on to the engine as asked; null when it did not report them",
    )
    quality: QualityTier | None = Field(default=None, description="The request's quality tier; null in records of earlier releases")
    aspect: Aspect | None = Field(default=None, description="The request's aspect ratio; null when it named none")


class ProvenanceLora(Contract):
    name: str
    sha256: Sha256 | None = None
    weight: float
    cast_id: CastId | None = Field(default=None, description="The cast entry whose trained LoRA this is (#15); null for a registry LoRA")


class ProvenanceCast(Contract):
    """A cast entry a job used (#14), as it was when the job was queued."""

    id: CastId
    name: str
    kind: CastKind
    version: int = Field(ge=1, description="The entry's version: each change of its name, description or images counts one up")
    description: str | None = None
    references: list[Sha256] = Field(default_factory=list, description="The entry's reference images then, in its order")
    consent_id: str | None = Field(default=None, description="The consent record (`CastConsent`) of a real person; null otherwise")
    lora: Sha256 | None = Field(
        default=None, description="The entry's trained LoRA (#15) the job applied (also in the output's `loras`); null when none"
    )
    conditioning: Literal["reference_images", "prompt"] = Field(
        description="How the job used the entry: its reference images went to the model (and are the output's `reference` "
        "parents), or the model takes none and only the description in the prompt carried it"
    )


class ProvenanceHost(Contract):
    id: str
    name: str
    kind: HostKind
    gpu: str | None = None


class ProvenanceClient(Contract):
    kind: ClientKind
    agent: str | None = None


class ProvenanceParent(Contract):
    """An input asset the output was made from, with the role it had in the job."""

    sha256: Sha256
    role: InputRole | None = Field(default=None, description="null in records of releases before input roles")


class Provenance(Contract):
    """Sidecar record of one asset. Field order follows the spec; missing values stay null."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_id: Literal["cinewright.provenance/1"] = Field(default="cinewright.provenance/1", alias="schema")
    asset: ProvenanceAsset
    model: ProvenanceModel | None = None
    recipe: RecipeRef | None = None
    prompt: str | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    params: ProvenanceParams | None = Field(default=None, description="null for uploaded inputs and for records stored by earlier releases")
    loras: list[ProvenanceLora] = Field(default_factory=list)
    cast: list[ProvenanceCast] = Field(default_factory=list, description="The cast entries the job used (#14)")
    host: ProvenanceHost | None = None
    created_at: datetime
    parents: list[ProvenanceParent] = Field(default_factory=list, description="The inputs the asset was made from, with their roles")
    job_id: str | None = None
    client: ProvenanceClient | None = None

    @field_validator("parents", mode="before")
    @classmethod
    def _parent_objects(cls, value: Any) -> Any:
        """Records of earlier releases list bare hashes; they read as parents without a role."""
        if isinstance(value, list):
            return [{"sha256": item} if isinstance(item, str) else item for item in value]
        return value


class Asset(Contract):
    sha256: Sha256
    media_type: str
    size_bytes: int
    data_class: DataClass
    job_id: str | None = None
    created_at: datetime
    provenance: Provenance
    favourite: bool = False
    poster: bool = Field(default=False, description="A video with a poster frame: GET /assets/{sha256}/poster serves it as a JPEG")


class LibraryTotals(Contract):
    count: int = Field(ge=0, description="Assets in the Library, whatever the filters")
    size_bytes: int = Field(ge=0)


class AssetList(Contract):
    items: list[Asset]
    next_cursor: str | None = None
    totals: LibraryTotals | None = Field(default=None, description="The whole Library's size, for its header")


class AssetPatch(Contract):
    favourite: bool | None = None


class MediaKind(StrEnum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"


# --------------------------------------------------------------------------- hosts, approvals


class LoadedModel(Contract):
    """The model an engine holds loaded (in VRAM or its RAM offload), by its engine-side id and quantization."""

    engine_model: str = Field(min_length=1, max_length=200, description="Engine model id, e.g. Wan2GP `model_type`")
    quant: str = Field(min_length=1, max_length=64)


class WorkerHealth(Contract):
    state: Literal["starting", "ready", "busy", "failed"]
    vram_used_mb: int | None = None
    vram_total_mb: int | None = None
    detail: str | None = None
    loaded_model: LoadedModel | None = Field(
        default=None,
        description="The model the worker's engine holds now; a job for another model loads its own first (#170). null = none",
    )


class TextEncoderSwitch(Contract):
    """A text encoder variant switch of a host since the core started: running, or failed."""

    variant: TextEncoderVariant = Field(description="The variant the switch installs")
    error: SetupError | None = Field(
        default=None, description="Why the switch failed; the previous variant stays in use. null while the switch runs"
    )


class Host(Contract):
    id: str
    name: str
    kind: HostKind
    allowed_data_classes: list[DataClass]
    online: bool
    last_seen_at: datetime | None = None
    hardware: HardwareProfile | None = None
    worker_health: WorkerHealth | None = Field(
        default=None,
        description="State and VRAM use of the host's worker, as last reported by a worker registered since the core started. "
        "On the local host the core's process supervision overrides it while the worker starts or is down. null = no worker",
    )
    text_encoder_variant: TextEncoderVariant | None = Field(
        default=None,
        description="Text encoder variant of the host's models (WanGP `text_encoder_quantization`); null = not chosen yet: the "
        "variant of the installs in progress applies (the first one stores it when it registers), else the variant "
        "`GET /recommendations` recommends for the host; that answer's `applied_text_encoder_variant` names the one that applies",
    )
    text_encoder_switch: TextEncoderSwitch | None = Field(
        default=None,
        description="The host's last text encoder switch while it runs or after it failed; null when none ran since the core "
        "started or the last one succeeded, which `text_encoder_variant` then shows",
    )


class HostList(Contract):
    items: list[Host]


# --------------------------------------------------------------------------- model recommendations (#44)


RecommendationLimit = Literal["no_gpu", "vram", "ram", "licence", "no_model"]
VideoLimit = Literal["vram", "ram", "disk", "quota"]


class CapabilityRecommendation(Contract):
    """The model and quantization recommended for one capability on one host, or none, with the reason."""

    capability: Capability
    model_id: ModelId | None = Field(default=None, description="null = no model for this capability is expected to run on the host")
    quant: str | None = None
    offload: bool = Field(
        default=False, description="Expected to run only with offloading: the weights exceed the VRAM, so WanGP streams them from RAM"
    )
    reason: str = Field(description="Why this choice, or why none, in one or two sentences")
    limit: RecommendationLimit | None = Field(
        default=None,
        description="With no model: what keeps one away. `no_gpu`: no NVIDIA GPU; `vram`: too little VRAM; `ram`: too little RAM "
        "for the offloaded weights with the text encoder and the reserve; `licence`: every model that offers it excludes "
        "`settings.country`; `no_model`: no model in the registry offers it. null when a model is recommended",
    )
    missing_bytes: int | None = Field(
        default=None,
        description="With `limit` `vram` or `ram`: how much more of it the closest model (its smallest quantization) needs, the "
        "rule's reserve included; null otherwise",
    )


class VideoNotice(Contract):
    """Why no video model can be offered on the host (#44): the rule found none that runs, or what it picked does not fit."""

    limit: VideoLimit = Field(
        description="`vram` / `ram`: no video model runs with this much VRAM or RAM; `disk` / `quota`: the recommended video "
        "model does not fit the free disk of the model store, or its quota"
    )
    missing_bytes: int = Field(description="How much more of `limit` it needs, the rule's reserve included")
    dismissed: bool = Field(
        default=False,
        description="The user dismissed the notice for this `limit` (`settings.dismissed_video_notice`); it shows again once "
        "`limit` changes or the notice goes away and returns",
    )


class RecommendedInstall(Contract):
    """One quantization the recommendation installs."""

    model_id: ModelId
    model_name: str
    quant: str
    capabilities: list[Capability] = Field(description="The recommended capabilities it serves")
    size_bytes: int = Field(
        description="Its files with its shared files in the recommendation's `applied_text_encoder_variant`, each counted once"
    )
    installed: bool = Field(description="Installed and complete in the host's model store (only the local host has one)")
    install_state: InstallState = Field(
        default=InstallState.ABSENT,
        description="Its state in the host's model store, as `GET /models` shows it: `downloading` while an install runs or waits for "
        "another download; `absent` on hosts without a model store of this core",
    )


class HostRecommendation(Contract):
    """What suits one host before any calibration, derived from its hardware profile, free disk and the registry's file sizes.

    Not measured: calibration results replace it once they exist.
    """

    host_id: str
    host_name: str
    capabilities: list[CapabilityRecommendation] = Field(description="One entry each for t2i, t2v and i2v")
    installs: list[RecommendedInstall] = Field(description="The quantizations of the recommended models, in registry order")
    text_encoder_variant: TextEncoderVariant = Field(
        description="Recommended text encoder variant (`text_encoder_reason` says why); the host's default while it has none "
        "chosen and no install is in progress. It may differ from `applied_text_encoder_variant`"
    )
    text_encoder_reason: str
    applied_text_encoder_variant: TextEncoderVariant = Field(
        description="The variant the host's installs use, which `download_bytes` and `installs[].size_bytes` are sized with: the "
        "host's `text_encoder_variant` when chosen, else the variant of the local store's installs in progress, else the "
        "recommended `text_encoder_variant`"
    )
    download_bytes: int = Field(
        description="What installing the recommended models still downloads in `applied_text_encoder_variant`, each shared file "
        "once; files already in the model store or downloaded count as done"
    )
    free_disk_bytes: int = Field(
        description="Free space of the drive of the model store: read for this answer on the local host, the stored profile's "
        "`disk_free_mb` on other hosts"
    )
    free_disk_measured: bool = Field(description="true when `free_disk_bytes` was read for this answer")
    shortfall_bytes: int = Field(
        description="Free space missing for the download with the headroom the rule keeps free; 0 when it fits. Nothing should be "
        "installed while it is above 0"
    )
    quota_bytes: int | None = Field(
        default=None,
        description="The model store quota (`settings.model_store_quota_gb`) the recommendation keeps to; null = no quota, or a host "
        "whose model store this core does not manage",
    )
    quota_shortfall_bytes: int = Field(
        default=0,
        description="What the recommended models, every file they need counted once at full size, exceed `quota_bytes` by; 0 when "
        "they fit or nothing is left to download. Nothing should be installed while it is above 0: one install's quota step "
        "would remove another",
    )
    video_notice: VideoNotice | None = Field(
        default=None,
        description="Set when no video model (t2v, i2v) can be offered on the host for lack of VRAM, RAM, free disk or quota; "
        "null when one can, or when nothing could help (no GPU, licences)",
    )


class RecommendationList(Contract):
    items: list[HostRecommendation] = Field(description="One per host that is not revoked and has a stored hardware profile")


class HostPatch(Contract):
    text_encoder_variant: TextEncoderVariant | None = Field(
        default=None,
        description="Switch the host's text encoder variant: the core checks free disk space, installs the variant's files, "
        "restarts the worker and removes the previous variant's files. Refused while a job runs on the host",
    )


class Approval(Contract):
    id: str
    job_id: str
    reason: str
    estimated_cost_eur: float | None = None
    data_class: DataClass
    host_id: str | None = None
    state: Literal["pending", "approved", "declined"]
    created_at: datetime
    decided_at: datetime | None = None


class ApprovalList(Contract):
    items: list[Approval]


# --------------------------------------------------------------------------- recipes, cast, presets (phase 2)


class RecipeParameterInfo(Contract):
    name: str
    default: bool | int | float | str = Field(description="Used when the request gives no value")
    description: str | None = None


class RecipeStepInfo(Contract):
    id: str
    capability: Capability
    model: ModelId | None = Field(default=None, description="The step's model pin; null lets the router choose")
    uses: list[str] = Field(default_factory=list, description="The earlier steps whose outputs it takes as inputs")


class RecipeImport(Contract):
    """A recipe or preset file to import (`POST /recipes`, #13)."""

    text: str = Field(min_length=1, max_length=256 * 1024, description="The YAML file's content")


class RecipeImported(Contract):
    """The result of `POST /recipes`: the stored recipe and the file name it got in the data folder's `recipes`."""

    recipe: RecipeSummary
    file: str


class RecipeSummary(Contract):
    id: str
    name: str
    version: int
    description: str | None = None
    capability: Capability | None = Field(default=None, description="The capability of the step whose outputs are the result")
    inputs: list[InputRole] = Field(default_factory=list, description="The roles of the input assets a request must provide")
    parameters: list[RecipeParameterInfo] = Field(default_factory=list, description="Named values with defaults")
    steps: list[RecipeStepInfo] = Field(default_factory=list, description="In the order the file lists them")
    output: str | None = Field(default=None, description="The step whose outputs are the result")
    bundled: bool = Field(default=True, description="Ships with the application; false for a file in the data folder's `recipes`")


class RecipeList(Contract):
    items: list[RecipeSummary]


MAX_CAST_REFERENCES = 20  # most reference images one cast entry keeps (#14)


class CastConsentGiven(Contract):
    """The confirmation that a real person agreed to their likeness being stored and used (#14), sent with a `person` entry."""

    subject: str = Field(min_length=1, max_length=200, description="Who agreed: the person's name as the user gives it")
    text_version: int = Field(ge=1, description="The version of the consent text the user confirmed (`GET /cast/consent`)")
    confirmed: Literal[True] = Field(description="The user confirmed the consent text; always true")


class CastConsent(Contract):
    """A consent record (#14): who agreed, when it was confirmed, to which text. It stays when its entry is deleted, marked
    revoked, so the provenance that names it can still be read."""

    id: str
    subject: str
    text_version: int
    confirmed_at: datetime
    revoked_at: datetime | None = None


class CastConsentText(Contract):
    """The text a user confirms for a real person's entry; `text_version` names it in the consent record."""

    version: int
    text: str


class CastCreate(Contract):
    kind: CastKind
    name: str = Field(min_length=1, max_length=80)
    description: str | None = Field(
        default=None, max_length=1000, description="What the entry looks like; it joins the prompt of each job that uses it"
    )
    references: list[Sha256] = Field(
        min_length=1,
        max_length=MAX_CAST_REFERENCES,
        description="Reference images, uploaded with POST /assets; each takes the entry's data class if that is stricter",
    )
    data_class: DataClass | None = Field(
        default=None, description="null: `biometric` for a `person`, else `private`. A `person` is always `biometric`"
    )
    consent: CastConsentGiven | None = Field(default=None, description="Required for a `person`, refused for the other kinds")

    @field_validator("references")
    @classmethod
    def _references_once(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("name each reference image once")
        return value


class CastPatch(Contract):
    """Changes to a cast entry; each change counts its `version` up. The kind and the consent stay as created."""

    name: str | None = Field(default=None, min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=1000, description="An empty string removes it")
    references: list[Sha256] | None = Field(default=None, min_length=1, max_length=MAX_CAST_REFERENCES)
    data_class: DataClass | None = Field(default=None, description="Not for a `person`, which stays `biometric`")

    @field_validator("references")
    @classmethod
    def _references_once(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("name each reference image once")
        return value


class CastLora(Contract):
    """A LoRA trained for a cast entry (#15) on this computer, for the models of one family."""

    id: str = Field(pattern=r"^[0-9a-f]{32}$")
    family: str = Field(description="The `family` of the registry models it fits; a job with the entry applies it on those")
    model_id: ModelId = Field(description="The registry model it was trained on")
    models: list[ModelId] = Field(default_factory=list, description="The registry models of its family")
    sha256: Sha256
    size_bytes: int
    steps: int
    rank: int
    images: int = Field(description="Reference images it was trained on")
    cast_version: int = Field(ge=1, description="The entry's version it was trained on; a later change of the images does not retrain it")
    weight: float = Field(description="Weight a generation applies it at")
    job_id: str
    created_at: datetime


class LikenessRequest(Contract):
    """Images to rate against a cast entry's reference images (#14)."""

    candidates: list[Sha256] = Field(
        min_length=1, max_length=MAX_LIKENESS_CANDIDATES, description="Images of the Library, each once; clips are not rated"
    )

    @field_validator("candidates")
    @classmethod
    def _candidates_once(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("name each candidate once")
        return value


class LikenessScore(Contract):
    """How closely an image shows a cast entry, as the local vision-language model rated it: a hint, the eye decides."""

    sha256: Sha256
    score: float = Field(ge=0, le=1, description="0: another subject; 1: the same subject as the reference images")
    cast_version: int = Field(ge=1, description="The entry's version whose reference images it was compared with")
    references: list[Sha256] = Field(description="The reference images it was compared with")
    scorer: str = Field(description="The model that rated it")
    job_id: str
    created_at: datetime


class LikenessList(Contract):
    items: list[LikenessScore] = Field(description="The latest score of each rated image")


class CastSummary(Contract):
    """A cast entry (#14): a character, a real person, a product or a pet that stays the same across jobs."""

    id: CastId
    kind: CastKind
    name: str
    description: str | None = None
    data_class: DataClass
    references: list[Sha256] = Field(default_factory=list, description="Reference images, in order; the first is the cover")
    consent: CastConsent | None = Field(default=None, description="A real person's consent record; null for the other kinds")
    version: int = Field(ge=1)
    shots: int = Field(default=0, ge=0, description="Library assets whose provenance names the entry")
    loras: list[CastLora] = Field(
        default_factory=list, description="LoRAs trained for the entry (#15), newest first; a job applies the newest of the routed family"
    )
    created_at: datetime
    updated_at: datetime


class CastList(Contract):
    items: list[CastSummary]


class PresetCategory(StrEnum):
    """What a preset does (#13): a camera move, a look, or an effect."""

    CAMERA = "camera"
    STYLE = "style"
    EFFECT = "effect"


class PresetSummary(Contract):
    """A preset (#13): a one-step recipe with fixed parameters, run from Create with one click."""

    id: str
    name: str
    recipe: RecipeRef
    duration_s: float | None = None
    fps: int | None = None
    description: str | None = None
    category: PresetCategory | None = None
    icon: str | None = Field(default=None, description="A hint for the tile's icon, e.g. `dolly-in`; clients fall back to their own")
    capability: Capability | None = Field(default=None, description="The capability a request with this preset sends")
    needs_start_frame: bool = Field(default=False, description="A request sends an input with the role `start`")
    models: list[ModelId] = Field(
        default_factory=list, description="The registry models it runs with; a client hides it while another model is pinned"
    )
    loras: list[ModelId] = Field(default_factory=list, description="The registry LoRAs it applies")
    model_here: bool = Field(default=False, description="One of its models is installed on this computer and not measured as unable to run")
    runs_here: bool = Field(default=False, description="`model_here`, and its LoRAs are installed")
    usage_count: int = Field(default=0, ge=0, description="How often it ran on this core")
    bundled: bool = Field(default=True, description="Ships with the application; false for a file in the data folder's `recipes`")


class PresetList(Contract):
    items: list[PresetSummary]


class AppCategory(StrEnum):
    """What an app is for (#150), the Apps view's filter."""

    FILM = "film"
    SOCIAL = "social"
    MARKETING = "marketing"
    AUDIO = "audio"
    UTILITY = "utility"


AppMedia = Literal["image", "video"]


class AppPrompt(Contract):
    """The text an app asks for (#150). Every request sends a prompt: the user's text, else `default`."""

    label: str | None = Field(default=None, max_length=80, description="The text field's label; null: the app asks for no text")
    placeholder: str | None = Field(default=None, max_length=200)
    default: str | None = Field(
        default=None, max_length=4000, description="Sent as the prompt when the user writes none; null: the user must write one"
    )


class AppInput(Contract):
    """An asset an app takes (#150): one input of the request, by role."""

    role: InputRole = Field(description="The role the request sends it with")
    label: str = Field(description="What the user brings, e.g. `Photo`")
    media: list[AppMedia] = Field(description="Images, clips or both; a clip only where every step that takes it takes clips")
    cast: bool = Field(
        default=False,
        description="A cast entry's cover image may fill it; the client then names the entry in the request's `cast` as well",
    )


class AppParameter(Contract):
    """A typed value an app asks for (#150): a recipe parameter with its type, choices and bounds."""

    name: str = Field(description="The parameter's name in `recipe.params`")
    label: str
    kind: Literal["text", "integer", "number", "toggle", "choice"]
    default: bool | int | float | str
    choices: list[bool | int | float | str] = Field(default_factory=list, description="The values allowed; empty: any of its type")
    minimum: float | None = None
    maximum: float | None = None
    description: str | None = None


class AppOutput(Contract):
    media: list[AppMedia] = Field(description="What the result is: an image, a clip, or (for an upscale) what the input was")
    description: str = Field(description="What the user gets, e.g. `A 5-second clip`")


class AppSummary(Contract):
    """An app (#150): a recipe with a typed input schema and an output description. It runs as the recipe does: `POST /jobs`
    (MCP `submit`) with `recipe`, `capability`, the prompt, the inputs by role and the parameters in `recipe.params`."""

    id: str
    name: str
    recipe: RecipeRef
    description: str | None = None
    category: AppCategory
    icon: str | None = Field(default=None, description="A hint for the card's icon; clients fall back to their own")
    featured: bool = Field(default=False, description="Shown large at the top of the Apps view")
    capability: Capability = Field(description="The capability a request with this app sends")
    prompt: AppPrompt
    inputs: list[AppInput] = Field(default_factory=list)
    parameters: list[AppParameter] = Field(default_factory=list)
    output: AppOutput
    steps: list[RecipeStepInfo] = Field(default_factory=list)
    duration_s: float | None = Field(default=None, description="The clip length the output step sets; null: the model's default")
    runs_here: bool = Field(
        default=False, description="Every step has a model installed on this computer, not measured as unable to run, with its LoRAs"
    )
    missing: list[Capability] = Field(default_factory=list, description="Capabilities of steps that no model installed here runs")
    usage_count: int = Field(default=0, ge=0, description="How often it ran on this core")
    bundled: bool = Field(default=True, description="Ships with the application; false for a file in the data folder's `recipes`")


class AppList(Contract):
    items: list[AppSummary]


# --------------------------------------------------------------------------- settings, licences


class Settings(Contract):
    update_channel: Literal["stable"] = Field(default="stable", description="Releases from main; see ARCHITECTURE.md")
    country: str = Field(default="DE", pattern=r"^[A-Z]{2}$", description="For licence geo exclusions")
    approval_threshold_eur: float = Field(default=0.0, ge=0, description="Remote and cloud jobs above it need approval")
    budget_eur_per_month: float | None = Field(default=None, ge=0)
    model_store_quota_gb: int | None = Field(default=None, ge=1)
    kwh_price_eur: float | None = Field(default=None, ge=0)
    dismissed_video_notice: VideoLimit | None = Field(
        default=None,
        description="The `limit` of the local host's `video_notice` the user dismissed in Setup; the notice shows again when its "
        "limit differs. The core clears it once the notice goes away or names another limit. null = none dismissed",
    )


class SettingsPatch(Contract):
    country: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    approval_threshold_eur: float | None = Field(default=None, ge=0)
    budget_eur_per_month: float | None = Field(default=None, ge=0)
    model_store_quota_gb: int | None = Field(default=None, ge=1)
    kwh_price_eur: float | None = Field(default=None, ge=0)
    dismissed_video_notice: VideoLimit | None = None


# --------------------------------------------------------------------------- agent tokens (MCP)

AgentName = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$", description="Shown in the Queue and in provenance")]


class AgentCreate(Contract):
    name: AgentName
    quota_jobs_per_day: int | None = Field(default=None, ge=1, le=100_000, description="Jobs per rolling 24 hours; null: no limit")
    budget_eur_per_month: float | None = Field(default=None, ge=0, description="EUR per calendar month (UTC); null: no limit")


class Agent(Contract):
    id: str
    name: str
    quota_jobs_per_day: int | None
    budget_eur_per_month: float | None
    jobs_last_24h: int = Field(description="Jobs the agent created in the last 24 hours; each one counts against the quota")
    cost_this_month_eur: float = Field(description="Estimated cost of the agent's jobs this calendar month (UTC)")
    created_at: datetime
    revoked_at: datetime | None = None


class AgentList(Contract):
    items: list[Agent]


class AgentCreated(Contract):
    agent: Agent
    token: str = Field(description="Shown once: the core stores only its hash. MCP clients send it as `Authorization: Bearer <token>`")


class LicenseNotice(Contract):
    component: str
    license: str
    url: str | None = None
    notice: str | None = None


class LicenseNotices(Contract):
    items: list[LicenseNotice]


# --------------------------------------------------------------------------- worker protocol (core <-> worker, pull model)


class WorkerRegistration(Contract):
    host_id: str
    engine: str
    engine_version: str | None = None
    models: list[str] = Field(description="Engine model ids (e.g. Wan2GP model_type) this worker can serve")
    health: WorkerHealth
    scorer: str | None = Field(
        default=None,
        max_length=200,
        description="The scorer the worker rates candidates with (#16), e.g. its vision-language model; null when it scores none",
    )


class WorkerRegistered(Contract):
    worker_id: str
    token: str = Field(description="Bearer token for all further worker calls; the core stores only its hash")
    poll_seconds: float = Field(description="Suggested wait between lease requests")


class Heartbeat(Contract):
    health: WorkerHealth


class HeartbeatAck(Contract):
    cancel: list[str] = Field(default_factory=list, description="Job ids the worker must cancel")
    preempt: list[str] = Field(
        default_factory=list,
        description="Batch job ids the worker must stop for an interactive job and fail with code `preempted` (retryable); "
        "the core queues them again without counting the attempt",
    )
    release: bool = Field(
        default=False,
        description="Another engine on this host waits for the GPU (#170): free the model the engine holds and its GPU "
        "memory, then confirm with a heartbeat whose `loaded_model` is null. Sent only while the worker runs no job",
    )


class LeaseRequest(Contract):
    wait_seconds: float = Field(default=0, ge=0, le=30, description="Long-poll up to this many seconds")
    loaded_model: LoadedModel | None = Field(
        default=None,
        description="The model the engine holds as the worker asks (null = none); batch jobs for it go first (#170). "
        "Left out, the core assumes the model of the worker's latest lease",
    )


class WorkerInput(Contract):
    sha256: Sha256
    media_type: str
    role: InputRole | None = Field(
        default=None, description="What the input is for; the core sends start, then end, then reference images (#14)"
    )
    url: str = Field(description="Path on the core, e.g. `/api/v1/worker/inputs/<sha256>`, resolved against the worker's core URL")


class WorkerLora(Contract):
    """A LoRA the job applies, resolved by the core to a file of its model store."""

    name: str = Field(
        pattern=rf"^{_PATH_PART}\.safetensors$",
        description="File name in the engine's LoRA folder of the model's family; never a path or a URL",
    )
    sha256: Sha256
    weight: float = Field(ge=-MAX_LORA_WEIGHT, le=MAX_LORA_WEIGHT)


class WorkerTraining(Contract):
    """The resolved training of a `lora_training` job (#15)."""

    steps: int = Field(ge=1, le=MAX_TRAINING_STEPS)
    rank: TrainingRank
    resolution: str = Field(pattern=r"^\d{2,5}x\d{2,5}$")


class WorkerJob(Contract):
    job_id: str
    lease_id: str
    lease_expires_at: datetime
    capability: Capability
    model_id: ModelId
    quant: str
    engine_model: str = Field(description="Engine-side model id from the registry binding")
    prompt: str = Field(description="Already translated into the model's prompt dialect")
    negative_prompt: str | None = None
    inputs: list[WorkerInput] = Field(default_factory=list)
    params: JobParams
    loras: list[WorkerLora] = Field(default_factory=list, description="LoRAs to apply, in the request's order")
    seed: int = Field(ge=0, description="Resolved seed; recorded in provenance")
    kind: JobKind = Field(
        default=JobKind.GENERATION, description="A `benchmark` completes with `measurements` instead of outputs and uploads none"
    )
    time_limit_s: float | None = Field(
        default=None,
        gt=0,
        description="Benchmarks only: the worker stops the job this many seconds after it started it and fails it with code `time_limit`",
    )
    training: WorkerTraining | None = Field(
        default=None,
        description="`lora_training` only (#15): what to train. The inputs are the cast entry's reference images (role "
        "`reference`), `prompt` is each image's caption, and the job uploads one output: the LoRA as a safetensors file",
    )
    candidate_seeds: list[Annotated[int, Field(ge=0)]] = Field(
        default_factory=list,
        max_length=MAX_CANDIDATES,
        description="Quality loop (#16): with two or more seeds the worker generates one candidate per seed, scores them and "
        "uploads only the best one's outputs; empty for a job of one candidate",
    )


class Lease(Contract):
    job: WorkerJob


class WorkerEvent(Contract):
    kind: Literal["progress", "preview", "log"]
    data: dict[str, Any]


class WorkerEvents(Contract):
    lease_id: str
    events: list[WorkerEvent] = Field(min_length=1, max_length=100)


class WorkerEventsAck(Contract):
    cancel_requested: bool
    preempt_requested: bool = Field(
        default=False,
        description="An interactive job waits for this worker: stop this batch job and fail it with code `preempted` (retryable)",
    )


class OutputUploaded(Contract):
    sha256: Sha256
    size_bytes: int


class CompletedOutput(Contract):
    sha256: Sha256
    media_type: str
    name: str


class BenchmarkMeasurements(Contract):
    """What the worker measured in its own process during a benchmark job; null when it could not measure it."""

    seconds_per_step: float | None = Field(
        default=None, gt=0, description="Mean duration of a denoising step from the engine's progress, model loading excluded"
    )
    peak_vram_mb: int | None = Field(
        default=None, ge=0, description="torch's `max_memory_allocated` after `reset_peak_memory_stats` at the job's start, in MiB"
    )
    ram_offload_mb: int | None = Field(default=None, ge=0, description="Peak resident memory of the worker process during the job, in MiB")


class JobCompletion(Contract):
    lease_id: str
    outputs: list[CompletedOutput] = Field(
        default_factory=list, description="The uploaded outputs; at least one for a generation job, none for a benchmark"
    )
    measurements: BenchmarkMeasurements | None = Field(default=None, description="Benchmarks only; null for a generation job")
    load_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Seconds from the engine's start of the job to the end of its model load; null when the job loaded no model",
    )
    engine_version: str | None = None
    accepted_extra: list[Annotated[str, Field(max_length=64)]] | None = Field(
        default=None,
        max_length=100,
        description="Keys of the job's `params.extra` the worker passed on to the engine as asked; null when it does not report them",
    )
    candidate: int | None = Field(
        default=None,
        ge=0,
        le=MAX_CANDIDATES - 1,
        description="Quality loop (#16): index in `candidate_seeds` of the candidate whose outputs these are; "
        "null for a job of one candidate",
    )

    likeness: list[Annotated[float, Field(ge=0, le=1)]] | None = Field(
        default=None,
        max_length=MAX_LIKENESS_CANDIDATES,
        description="Likeness checks only: per `candidate` input, in order, how closely it shows the entry of its "
        "`reference` inputs, from 0 (not at all) to 1 (the same subject); null for other jobs",
    )

    @model_validator(mode="after")
    def _outputs_or_measurements(self) -> Self:
        carried = [bool(self.outputs), self.measurements is not None, self.likeness is not None]
        if sum(carried) != 1:
            raise ValueError(
                "a completion carries exactly one of outputs (a generation job), measurements (a benchmark) and likeness (a likeness check)"
            )
        return self


class JobFailure(Contract):
    lease_id: str
    error: JobError
