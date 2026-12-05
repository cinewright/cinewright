"""The seam between the API layer and the core.

Routes in `cinewright.api.routes` only translate HTTP to calls on this protocol; all decisions live
behind it. `cinewright.core.core.Core` is the implementation; tests may provide fakes.
Methods raise `cinewright.core.errors.CoreError` subclasses, never HTTP exceptions.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable, Collection
from pathlib import Path
from typing import Protocol

from cinewright.api.schemas import (
    Agent,
    AgentCreate,
    AgentCreated,
    AgentList,
    ApprovalList,
    Asset,
    AssetList,
    CalibrationReport,
    CalibrationRun,
    CapabilityList,
    CastConsentText,
    CastCreate,
    CastList,
    CastPatch,
    CastSummary,
    ClientKind,
    DataClass,
    EngineInfo,
    Estimate,
    HardwareProfile,
    Health,
    Heartbeat,
    HeartbeatAck,
    HostList,
    HostPatch,
    Job,
    JobCompletion,
    JobEvent,
    JobFailure,
    JobList,
    JobPreview,
    JobRequest,
    JobState,
    Lease,
    LeaseRequest,
    LicenseNotices,
    ModelDetail,
    ModelList,
    OutputUploaded,
    PresetList,
    RecipeImported,
    RecipeList,
    RecommendationList,
    Settings,
    SettingsPatch,
    SystemEvent,
    SystemInfo,
    UpdateInstallStarted,
    WorkerEvents,
    WorkerEventsAck,
    WorkerRegistered,
    WorkerRegistration,
)
from cinewright.core.assets import BlobWriter, StagedBlob


class CoreService(Protocol):
    # system
    def system_info(self) -> SystemInfo: ...
    def health(self) -> Health: ...
    def license_notices(self) -> LicenseNotices: ...
    def get_settings(self) -> Settings: ...
    def update_settings(self, patch: SettingsPatch) -> Settings: ...
    def provision_engine(self, engine_id: str) -> EngineInfo:
        """Start provisioning the engine unless it is ready or already provisioning; returns its state."""
        ...

    def begin_shutdown(self) -> int:
        """Grant no more leases and return running jobs to the queue; returns how many were requeued."""
        ...

    def install_update(self) -> UpdateInstallStarted:
        """Start the verified update's setup wizard after checking its SHA-256 again (#9); Conflict when none is ready."""
        ...

    # agent tokens (MCP)
    def list_agents(self) -> AgentList: ...
    def create_agent(self, spec: AgentCreate) -> AgentCreated:
        """A new agent token; the plaintext is in the answer only, the core keeps its hash. Conflict for a name in use."""
        ...

    def revoke_agent(self, agent_id: str) -> Agent: ...
    def authenticate_agent(self, token: str) -> str:
        """Return the agent name for an agent token or raise Unauthorized (unknown or revoked)."""
        ...

    # hardware
    def hardware(self) -> HardwareProfile: ...
    def detect_hardware(self) -> HardwareProfile: ...

    # registry and calibration
    def capabilities(self) -> CapabilityList: ...
    def list_models(self) -> ModelList: ...
    def get_model(self, model_id: str) -> ModelDetail: ...
    def install_model(self, model_id: str, quant: str | None, evict: Collection[tuple[str, str]] = ()) -> None:
        """`evict` names the installed quantizations the client agrees to remove first (`eviction_needed` otherwise)."""
        ...

    def remove_model(self, model_id: str, quant: str | None) -> None: ...
    def recommendations(self) -> RecommendationList: ...
    def calibration(self) -> CalibrationReport: ...
    def start_calibration(self) -> CalibrationRun:
        """Queue one benchmark job per installed quantization a local worker serves; 409 (`Conflict`) when none can run."""
        ...

    # jobs
    def estimate(self, request: JobRequest) -> Estimate: ...
    def submit_job(self, request: JobRequest, client: ClientKind, agent: str | None) -> Job:
        """`agent` names the agent (from its token) for client `mcp`; its quota and budget apply (QuotaExceeded)."""
        ...

    def list_jobs(self, state: JobState | None, cursor: str | None, limit: int) -> JobList: ...
    def get_job(self, job_id: str) -> Job: ...
    def cancel_job(self, job_id: str) -> Job: ...
    def job_preview(self, job_id: str) -> JobPreview:
        """The latest preview the core keeps for a running job; raises NotFound for an unknown job or without one."""
        ...

    def events(self, job_id: str | None, after: str | None) -> AsyncGenerator[JobEvent | SystemEvent, None]:
        """Replay job events after `after` (`<job_id>:<seq>`, from Last-Event-ID), then the kept latest previews, then live ones.

        Previews are live only: they carry the `seq` of the job's latest stored event and are never replayed.
        Without `job_id`, live system events (engine provisioning, model installs) are mixed in; they are never stored, kept or
        replayed.
        """
        ...

    # assets
    def stage_upload(self) -> BlobWriter:
        """A temporary file in the asset store for an upload's bytes; `add_asset` or `store_output` places it."""
        ...

    def add_asset(
        self, upload: StagedBlob, media_type: str, data_class: DataClass, client: ClientKind | None = None, agent: str | None = None
    ) -> Asset:
        """Place and record an uploaded input. `client` (and `agent`, for client `mcp`) go into a new asset's provenance;
        bytes that already exist keep their first provenance."""
        ...

    def list_assets(self, cursor: str | None, limit: int) -> AssetList: ...
    def get_asset(self, sha256: str) -> Asset: ...
    def asset_path(self, sha256: str) -> Path: ...
    def delete_asset(self, sha256: str) -> None:
        """Delete an asset for good: its record, its file and every finished job's output record of it.

        Jobs keep their state and events; assets made from it keep their provenance. Raises NotFound for an unknown
        asset, and Conflict while a job that has not ended uses it as an input or while its file stays open elsewhere.
        """
        ...

    # hosts and approvals
    def list_hosts(self) -> HostList: ...
    def update_host(self, host_id: str, patch: HostPatch) -> None:
        """Check a host change and run it in the background (text encoder variant switch); raises a refusal at once."""
        ...

    def add_host(self) -> None: ...
    def list_approvals(self) -> ApprovalList: ...
    def decide_approval(self, approval_id: str, approve: bool) -> None: ...

    # phase 2 libraries
    def list_recipes(self) -> RecipeList: ...
    def list_cast(self) -> CastList: ...
    def get_cast(self, cast_id: str) -> CastSummary: ...
    def cast_consent_text(self) -> CastConsentText: ...
    def create_cast(self, spec: CastCreate) -> CastSummary:
        """A new cast entry (#14); a `person` needs the consent of the current text version (Invalid otherwise)."""
        ...

    def update_cast(self, cast_id: str, patch: CastPatch) -> CastSummary: ...
    def delete_cast(self, cast_id: str) -> None:
        """Delete a cast entry; its consent record stays, revoked, and its reference images stay in the Library."""
        ...

    def list_presets(self) -> PresetList: ...
    def recipe_file(self, recipe_id: str, version: int) -> str: ...
    def import_recipe(self, text: str) -> RecipeImported: ...

    # worker protocol
    def register_worker(self, registration: WorkerRegistration, enrollment_token: str) -> WorkerRegistered: ...
    def authenticate_worker(self, token: str) -> str:
        """Return the worker id for a bearer token or raise Unauthorized."""
        ...

    def heartbeat(self, worker_id: str, heartbeat: Heartbeat) -> HeartbeatAck: ...
    async def lease(self, worker_id: str, request: LeaseRequest, gone: Callable[[], Awaitable[bool]] | None = None) -> Lease | None:
        """Long-poll for a job; `gone` tells whether the requesting worker disconnected meanwhile."""
        ...

    def worker_input_path(self, worker_id: str, sha256: str) -> Path:
        """Path of an input asset, only for inputs of jobs currently leased to this worker."""
        ...

    def worker_events(self, worker_id: str, job_id: str, events: WorkerEvents) -> WorkerEventsAck: ...
    def check_output(self, worker_id: str, job_id: str) -> None:
        """Raise unless the job is leased to this worker; called before an output upload is written to disk."""
        ...

    def store_output(self, worker_id: str, job_id: str, name: str, media_type: str, upload: StagedBlob) -> OutputUploaded: ...
    def complete_job(self, worker_id: str, job_id: str, completion: JobCompletion) -> None: ...
    def fail_job(self, worker_id: str, job_id: str, failure: JobFailure) -> None: ...
