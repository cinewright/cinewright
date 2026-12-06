"""The core: the implementation of `CoreService` (see `service.py`).

One `Core` per process start. It owns the database, the asset store, the scheduler, the event
log, the local engines (`local_engines.py`: per engine its provisioner and the supervisor of its worker), the model
store (`modelstore.py`) and its own ffmpeg (`tools.py`), and generates the enrollment token that worker processes need
to register. The app's lifespan starts provisioning when asked to. It either attaches a given supervisor of the local
worker (`supervisor.py`, to the first engine), or, in the installed app, lets the core start one per engine as soon as
that engine is ready (`run_local_worker_when_ready`).

Model installs and text encoder switches are checked in the request and run in background threads;
their progress goes out as `model` system events. After a change of the model store the core restarts
the local worker, so it registers its new model list; while a job runs on it, once that job ended.
Store calls never run inside `_tx`: the lock order is the store's lock, then the database's.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import tempfile
import threading
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from types import EllipsisType
from typing import Any, NamedTuple
from uuid import uuid4

import httpx
from pydantic import ValidationError

from cinewright import __version__
from cinewright.api.schemas import (
    API_PREFIX,
    LIKENESS_REFERENCES,
    MAX_CANDIDATES,
    MAX_CAST_REFERENCES,
    MAX_VARIATIONS,
    Agent,
    AgentCreate,
    AgentCreated,
    AgentList,
    Alternative,
    AppList,
    Approval,
    ApprovalList,
    AppSummary,
    Asset,
    AssetList,
    AssetPatch,
    CalibrationReport,
    CalibrationResult,
    CalibrationRun,
    CalibrationStatus,
    Capability,
    CapabilityEntry,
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
    EventKind,
    HardwareProfile,
    Health,
    Heartbeat,
    HeartbeatAck,
    Host,
    HostKind,
    HostList,
    HostPatch,
    HostRecommendation,
    InputRole,
    InstallState,
    Job,
    JobCompletion,
    JobError,
    JobEvent,
    JobFailure,
    JobInput,
    JobKind,
    JobList,
    JobParams,
    JobPreview,
    JobRequest,
    JobState,
    Lease,
    LeaseRequest,
    LibraryTotals,
    LicenseNotices,
    LikenessList,
    LikenessRequest,
    LikenessScore,
    LoraDescriptor,
    LoraInstall,
    LoraList,
    LoraSummary,
    MediaKind,
    ModelDescriptor,
    ModelDetail,
    ModelInstall,
    ModelList,
    ModelQuantState,
    ModelStoreEviction,
    ModelStoreUsage,
    ModelSummary,
    OutputUploaded,
    PresetList,
    PresetSummary,
    Priority,
    Progress,
    Provenance,
    ProvenanceAsset,
    ProvenanceCast,
    ProvenanceLora,
    QualityTier,
    QuotaEviction,
    RecipeImported,
    RecipeList,
    RecipeRef,
    RecommendationList,
    Route,
    Settings,
    SettingsPatch,
    SetupError,
    SystemEvent,
    SystemEventKind,
    SystemInfo,
    TextEncoderSwitch,
    TierEstimate,
    UpdateInstallStarted,
    WorkerEvents,
    WorkerEventsAck,
    WorkerHealth,
    WorkerInput,
    WorkerJob,
    WorkerLora,
    WorkerRegistered,
    WorkerRegistration,
)
from cinewright.config import Config
from cinewright.core import agents, calibration, dialect, hardware, posters, recommendation, router, training
from cinewright.core import cast as casting
from cinewright.core.assets import (
    BlobStore,
    BlobWriter,
    StagedBlob,
    asset_from_row,
    input_provenance,
    output_provenance,
    provenance_params,
    record_asset,
)
from cinewright.core.clock import Clock, from_iso, to_iso, utcnow
from cinewright.core.engines import load_engine_pins
from cinewright.core.errors import Conflict, CoreError, Infeasible, Invalid, NotFound, NotImplementedFeature, Unauthorized
from cinewright.core.events import EventLog, Published
from cinewright.core.licenses import license_notices
from cinewright.core.local_engines import LocalEngine, Provisioner, default_provisioners
from cinewright.core.mediasize import media_resolution
from cinewright.core.modelstore import (
    GB,
    Eviction,
    EvictionNeeded,
    Install,
    InstallProgress,
    LoraProgress,
    LoraStoreInstall,
    ModelStore,
    ModelStoreError,
    StoreUsage,
    VariantSwitch,
    disk_free,
    plan_files,
    store_path,
    write_json,
)
from cinewright.core.provisioning import EngineProvisioner, ProvisioningStatus
from cinewright.core.recipes import MAX_STEPS, Entry, Recipe, RecipeError, Recipes, RecipeStep
from cinewright.core.registry import Registry
from cinewright.core.release_engines import ReleaseProvisioner
from cinewright.core.scheduler import (
    ACTIVE_STATES,
    LEASE_SECONDS,
    PREEMPTED,
    Scheduler,
    Tx,
    WorkerRecord,
    end_waiting_steps,
    transition,
)
from cinewright.core.store_engines import STORE_HOOKS
from cinewright.core.supervisor import WorkerLaunch, WorkerSupervisor
from cinewright.core.tools import FfmpegTool
from cinewright.core.updates import Updater, read_status
from cinewright.db.database import Database

LLAMACPP = "llamacpp"  # the engine id of llama.cpp, which runs the scorers of the quality loop (#16)
SCORER_CONFIG = "scorer.json"  # in <data dir>/engines/; the worker reads it (`cinewright_worker.scoring.CONFIG_NAME`)

log = logging.getLogger(__name__)

LOCAL_HOST_ID = "local"
LOCAL_HOST_NAME = "Local"
WORKER_STALE_SECONDS = 120.0  # a worker without contact for this long serves no new routes
WORKER_ROW_KEEP_S = 24 * 3600.0  # a worker row without contact for this long is deleted at a maintenance tick
# How long a worker that holds the GPU has to free it for another engine on its host before the waiting job fails (#170).
GPU_RELEASE_TIMEOUT_S = 120.0
GPU_RELEASE_TIMEOUT = "gpu_release_timeout"  # error code of the job that waited for it
WORKER_POLL_SECONDS = 1.0
MAINTENANCE_INTERVAL_S = 5.0
# Cores before migration 0002 recorded uploads as log events carrying this key; uploads now live in
# `job_outputs`. Workers still may not send it, so the old records stay distinguishable from worker data.
UPLOAD_RECORD_KEY = "output"
MODEL_PROGRESS_INTERVAL_S = 0.5  # at most two `model` progress events per second per install
BACKGROUND_JOIN_S = 30.0  # how long closing waits for installs and switches to stop
# Model store refusals by HTTP answer; every other code is a conflict with the current state (409).
_STORE_NOT_FOUND = frozenset({"unknown_model", "unknown_lora", "not_installed"})
_STORE_INVALID = frozenset({"unknown_quant", "unknown_variant"})
_STORE_RETRY = frozenset({"download_failed", "io_error", "install_failed"})  # installing again may help
# Jobs that have not ended, as the model store counts the jobs that need a model: their inputs cannot be deleted.
_UNFINISHED_STATES = (JobState.AWAITING_APPROVAL.value, JobState.QUEUED.value, *ACTIVE_STATES)
_STATE_WORDS = {"awaiting_approval": "waiting for approval", "queued": "queued", "leased": "starting", "running": "running"}
# Windows refuses to delete a file that is open, for example one a response still streams to a player. The Library stops
# its own playback when it deletes, so a deletion tries again for about a second before it gives up.
ASSET_DELETE_ATTEMPTS = 10
ASSET_DELETE_RETRY_S = 0.1

Detector = Callable[[Path, str], HardwareProfile]

_JOB_SELECT = "SELECT jobs.*, agents.name AS agent_name FROM jobs LEFT JOIN agents ON agents.id = jobs.agent_id"
_INPUT_ORDER = {InputRole.START: 0, InputRole.END: 1, InputRole.REFERENCE: 2, InputRole.CANDIDATE: 3}
_STATUS_RANK = {CalibrationStatus.RUNS: 0, CalibrationStatus.SLOW: 1, CalibrationStatus.WONT_RUN: 2}


def _pixels(resolution: str | None) -> int | None:
    """Width times height of a `WIDTHxHEIGHT` value; None for none."""
    if not resolution or "x" not in resolution:
        return None
    width, _, height = resolution.partition("x")
    return int(width) * int(height) if width.isdigit() and height.isdigit() else None


# Tier best ends with an upscale step where an upscaler is installed (#147, part 2): the jobs' `step` names the two steps.
BEST_UPSCALED_CAPABILITIES = frozenset({Capability.T2I, Capability.I2I, Capability.T2V, Capability.I2V, Capability.V2V})
BEST_RENDER_STEP = "render"
BEST_UPSCALE_STEP = "upscale"


def _encode_cursor(created_at: str, key: str) -> str:
    return base64.urlsafe_b64encode(f"{created_at}|{key}".encode()).decode().rstrip("=")


def _decode_cursor(cursor: str) -> tuple[str, str]:
    try:
        created_at, key = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode().split("|", 1)
        from_iso(created_at)
    except ValueError as exc:
        raise Invalid("The cursor is not one this API issued.") from exc
    return created_at, key


class _FileInUse(Exception):
    """The OS refused to delete an asset's file; raised inside the deletion's transaction to roll its records back."""


def _interactive(row: sqlite3.Row | None) -> bool:
    return row is not None and row["priority"] == Priority.INTERACTIVE.value


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _quota_eviction(eviction: Eviction) -> QuotaEviction:
    return QuotaEviction(model_id=eviction.model_id, quant=eviction.quant, name=eviction.name, size_bytes=eviction.size_bytes)


def _store_refusal(exc: ModelStoreError) -> CoreError:
    """A model store refusal as the API answers it; the problem carries the store's `code`.

    `eviction_needed` also carries `evictions` (the planned removals, in removal order) and `frees_bytes`.
    """
    if exc.code in _STORE_NOT_FOUND:
        return NotFound(exc.message, code=exc.code)
    if exc.code in _STORE_INVALID:
        return Invalid(exc.message, code=exc.code)
    if isinstance(exc, EvictionNeeded):
        evictions = [_quota_eviction(eviction).model_dump(mode="json") for eviction in exc.evictions]
        return Conflict(exc.message, code=exc.code, evictions=evictions, frees_bytes=exc.frees_bytes)
    return Conflict(exc.message, code=exc.code)


class _Throttle:
    """Lets a progress report through at most every `interval` seconds; the first and the last always pass."""

    def __init__(self, interval: float = MODEL_PROGRESS_INTERVAL_S) -> None:
        self.interval = interval
        self.last: float | None = None

    def due(self, done: int, total: int) -> bool:
        now = time.monotonic()
        if self.last is None or done >= total or now - self.last >= self.interval:
            self.last = now
            return True
        return False


class _Upload(NamedTuple):
    """An output upload as `store_output` recorded it in `job_outputs`, including the checked media type."""

    sha256: str
    size_bytes: int
    media_type: str


class Core:
    def __init__(
        self,
        config: Config,
        *,
        registry: Registry | None = None,
        detect: Detector = hardware.detect,
        clock: Clock = utcnow,
        lease_seconds: float = LEASE_SECONDS,
        provisioner: EngineProvisioner | None = None,
        provisioners: Iterable[Provisioner] | None = None,
        ffmpeg: FfmpegTool | None = None,
        worker_supervisor: Callable[[WorkerLaunch], WorkerSupervisor] = WorkerSupervisor,
        download_transport: httpx.BaseTransport | None = None,
        free_disk: Callable[[Path], int] = disk_free,
        poster_maker: Callable[[Path], bytes | None] | None = None,
        frame_maker: Callable[[Path], bytes | None] | None = None,
        grayscale_maker: Callable[[Path, Path, bool], bool] | None = None,
    ) -> None:
        """`provisioners` are the local engines, one per engine id, in the order `GET /system` lists them; by default one
        per engine pin whose kind the core can provision (`default_provisioners`), with `provisioner`, when given, in
        place of the one for Wan2GP. `ffmpeg` is the core's own ffmpeg (`tools.py`).

        `worker_supervisor` builds the local worker's supervisor from the launch the provisioning record gives
        (`run_local_worker_when_ready`); tests swap in the mock engine and their own interpreter.
        `download_transport` and `free_disk` replace the network and the disk measurement of model installs (tests).
        `poster_maker` makes a video's poster frame (`make_posters`), `frame_maker` its last frame (`last_frame`); both
        default to the ffmpeg `FfmpegTool` finds and return None while there is none. `grayscale_maker(source, target,
        video)` writes a grayscale copy for a job with `params.grayscale` and returns False while there is no ffmpeg.
        """
        self.config = config
        self.paths = config.paths
        self.paths.ensure()
        self.clock = clock
        self._detect = detect
        self.registry = registry if registry is not None else Registry.load()
        self.recipes = Recipes(self.paths.recipes_dir)
        self.db = Database.open(self.paths.db_file)
        self.blobs = BlobStore(self.paths)
        self.event_log = EventLog(self.db)
        self.scheduler = Scheduler(self.registry, lease_seconds=lease_seconds)
        # Per start; handed to spawned worker processes in CINEWRIGHT_ENROLLMENT_TOKEN.
        self.enrollment_token = secrets.token_urlsafe(32)
        self.started_at = clock()
        self._worker_supervisor = worker_supervisor
        self._worker_lock = threading.Lock()
        self._worker_core_url: str | None = None  # set while the core starts the local worker once the engine is ready
        self._closed = False
        self._poster_maker = poster_maker or self._engine_poster
        self._poster_lock = threading.Lock()
        self._frame_maker = frame_maker or self._engine_last_frame
        self._grayscale_maker = grayscale_maker or self._engine_grayscale
        self._frame_lock = threading.Lock()
        self._leasing = True
        self._retired: set[str] = set()  # workers replaced by a restart of the local worker: they get no new job
        # Batch jobs the core asked their worker to preempt, with the lease it asked for: only those may come back as
        # `preempted` without using up an attempt. Lost on a restart; a `preempted` failure is then an ordinary retry.
        self._preempt_sent: dict[str, str] = {}
        # One GPU holder per host (#170): per worker asked to release its model, when it was asked and for which waiting
        # worker. Changed only inside write transactions, which the core serializes.
        self._release_asked: dict[str, tuple[datetime, str]] = {}
        self._holding: set[str] = set()  # workers that hold their host's GPU (`_note_holding`), besides those in a job
        self._engine_pins = load_engine_pins()
        if provisioners is None:
            provisioners = default_provisioners(self.paths, self._engine_pins, clock=clock, given=provisioner)
        self.engines: dict[str, LocalEngine] = {}
        for each in provisioners:
            if each.engine_id in self.engines:
                raise ValueError(f"Engine {each.engine_id} has two provisioners.")
            engine = LocalEngine(each)
            each.on_change = lambda status, engine=engine: self._engine_changed(engine, status)
            each.driver = self._engine_driver
            self.engines[each.engine_id] = engine
        self.ffmpeg = ffmpeg if ffmpeg is not None else FfmpegTool(self.paths, engine_ffmpegs=self._engine_ffmpegs)
        self._ensure_local_host()
        self._free_disk = free_disk
        self.models = ModelStore(
            self.db,
            self.registry,
            self.paths,
            host_id=LOCAL_HOST_ID,
            quota_bytes=self._quota_bytes,
            free_bytes=free_disk,
            transport=download_transport,
            engine_hooks=[
                STORE_HOOKS[engine_id](self.paths, self._engine_root(engine_id)) for engine_id in self.engines if engine_id in STORE_HOOKS
            ],
            clock=clock,
            default_variant=self._default_variant,
        )
        self._background: set[threading.Thread] = set()  # installs and text encoder switches
        self._background_lock = threading.Lock()
        self._restart_pending = False  # the model store changed while a job ran on the local worker
        self._restart_lock = threading.Lock()  # sets, checks and clears `_restart_pending` with the job check
        self._config_restarted = False  # restarted once since this start because an engine's config was merged
        self._switch: TextEncoderSwitch | None = None  # the local host's text encoder switch: running, or failed
        self._last_eviction: ModelStoreEviction | None = None  # what the quota removed for the latest install that removed any
        self.updater: Updater | None = None  # the update check (#9): set by the app's lifespan in an installation only

    # ------------------------------------------------------------------ local engines

    @property
    def provisioner(self) -> Provisioner:
        """The first local engine's provisioner (the engine a given supervisor attaches to)."""
        return next(iter(self.engines.values())).provisioner

    @property
    def supervisor(self) -> WorkerSupervisor | None:
        """The first local engine's worker supervisor; the app attaches a given one here."""
        return next(iter(self.engines.values())).supervisor

    @supervisor.setter
    def supervisor(self, supervisor: WorkerSupervisor | None) -> None:
        next(iter(self.engines.values())).supervisor = supervisor

    def _supervisors(self) -> list[WorkerSupervisor]:
        return [engine.supervisor for engine in self.engines.values() if engine.supervisor is not None]

    def _engine_root(self, engine_id: str) -> Callable[[], Path | None]:
        """The installation folder of a local engine's worker, None while the engine is not ready."""

        def root() -> Path | None:
            engine = self.engines.get(engine_id)
            launch = engine.provisioner.worker_launch() if engine is not None else None
            return launch.engine_root if launch is not None else None

        return root

    def _engine_ffmpegs(self) -> list[Path | None]:
        return [engine.provisioner.ffmpeg() for engine in self.engines.values()]

    def _scorer_choice(self) -> tuple[ModelDescriptor, Any, Any, Path] | None:
        """The vision-language model the local workers score with (#16): (model, quantization, projector file, llama.cpp
        root), or None.

        Needs a ready llama.cpp engine and an installed quantization of a model that offers `understand`; of several it
        takes the largest (the user decides by what they install), then the higher `preference`.
        """
        engine = self.engines.get(LLAMACPP)
        provisioner = engine.provisioner if engine is not None else None
        root = provisioner.ready_root() if isinstance(provisioner, ReleaseProvisioner) else None
        if root is None or provisioner is None:
            return None
        choices = []
        for model_id, quant_id in self.models.installed():
            model = self.registry.get(model_id)
            quant = next((q for q in model.quantizations if q.id == quant_id), None) if model is not None else None
            if model is None or quant is None or not model.understander:
                continue
            if not any(binding.engine == LLAMACPP and binding.quant == quant_id for binding in model.engines):
                continue
            projectors = [file for component in self.registry.requirements(model_id) for file in component.files]
            if len(quant.files) != 1 or len(projectors) != 1:
                continue
            size = sum(file.size_bytes or 0 for file in quant.files)
            choices.append((size, model.preference, model, quant, projectors[0]))
        if not choices:
            return None
        _, _, model, quant, projector = max(choices, key=lambda choice: (choice[0], choice[1]))
        return model, quant, projector, root

    def _scorer_config(self) -> dict[str, str | None] | None:
        """The scorer configuration for the local workers (`scorer.json`), or None without a scorer (`_scorer_choice`)."""
        choice = self._scorer_choice()
        if choice is None:
            return None
        model, quant, projector, root = choice
        provisioner = self.engines[LLAMACPP].provisioner
        assert isinstance(provisioner, ReleaseProvisioner)
        ffmpeg = self.ffmpeg.path()
        return {
            "name": f"{model.name} {quant.id}",
            "server": str(root / provisioner.pin.entry),
            "model": str(store_path(self.models.root, quant.files[0].path)),
            "mmproj": str(store_path(self.models.root, projector.path)),
            "ffmpeg": str(ffmpeg) if ffmpeg is not None else None,
        }

    def _write_scorer_config(self) -> None:
        """Write `<data dir>/engines/scorer.json` for the local workers, which read it when they start; remove it without one."""
        path = self.paths.engines_dir / SCORER_CONFIG
        try:
            config = self._scorer_config()
            if config is None:
                path.unlink(missing_ok=True)
            else:
                write_json(path, config)
        except Exception:  # noqa: BLE001 - without a scorer the quality loop is offered nowhere; generation goes on
            log.exception("Writing the scorer configuration for the local workers failed")

    def stop_leasing(self) -> None:
        """Grant no more leases, the first step of a shutdown; waiting long-polls return without a job."""
        self._leasing = False
        self.scheduler.wakeup.notify()

    def begin_shutdown(self) -> int:
        """Steps 1 and 2 of a shutdown the user asked for: grant no more leases, return running jobs to the queue.

        Works on the database directly, so it does not depend on the worker, which may still be running the job: its
        later reports are refused, since the job is no longer leased to it. The app's lifespan stops the worker and
        closes the database once the server ends. Returns how many jobs went back to the queue.
        """
        self.stop_leasing()
        with self._tx() as tx:
            requeued = self.scheduler.requeue_for_shutdown(tx)
        if requeued:
            log.info("Shutdown: returned %d job(s) to the queue.", requeued)
        return requeued

    def run_local_worker_when_ready(self, core_url: str) -> None:
        """Start a supervised local worker on each provisioned engine now if it is ready, else once a run reaches ready.

        For the installed app: the app's lifespan calls this with `provision`, after `start_provisioning`, so a
        start that tries the optional wheels again comes first. The launch comes from the provisioning record
        (`EngineProvisioner.worker_launch`). No worker starts while provisioning runs, nor after a failure, until a
        retry reaches ready. `stop_local_worker` ends this.
        """
        with self._worker_lock:
            self._worker_core_url = core_url
        self._start_local_worker()

    def stop_local_worker(self) -> None:
        """Stop the local workers the core started, if any, and start none from now on (shutdown)."""
        with self._worker_lock:
            self._worker_core_url = None
            stopping = []
            for engine in self.engines.values():
                if engine.own_supervisor is not None:
                    stopping.append((engine, engine.own_supervisor))
                    engine.own_supervisor = None
        for engine, supervisor in stopping:
            supervisor.stop()
            if engine.supervisor is supervisor:
                engine.supervisor = None

    def _start_local_worker(self) -> None:
        """Start a local worker on each engine that is ready and runs none yet, if the core is to run them."""
        for engine in self.engines.values():
            self._start_engine_worker(engine)

    def _start_engine_worker(self, engine: LocalEngine) -> None:
        with self._worker_lock:
            core_url = self._worker_core_url
            if core_url is None or engine.supervisor is not None or self._closed or not self._leasing:
                return
            launch = engine.provisioner.worker_launch()
            if launch is None:
                return
            self._write_scorer_config()
            try:
                supervisor = self._worker_supervisor(launch)
                supervisor.start(core_url=core_url, enrollment_token=self.enrollment_token, paths=self.paths, clock=self.clock)
            except Exception:  # noqa: BLE001 - the core keeps serving; the Hosts view shows no worker
                log.exception("Starting the local worker of %s on %s failed", engine.id, launch.engine_root)
                return
            engine.own_supervisor = engine.supervisor = supervisor
        log.info("Engine %s is ready; starting its local worker with %s.", engine.id, launch.python)

    def restart_local_worker(self) -> None:
        """Restart every supervised local worker, so each registers again with its current model list.

        For model installs and removals (#3): a worker sends its model list only when it registers.
        First the running worker process is retired: its pending lease long-poll returns at once and it gets
        no new job. An idle worker waits in a long-poll longer than the stop's grace period, so it would
        otherwise be killed instead of stopping on request, and a job it took in that window would wait for
        its lease to expire while the new worker idles. Does nothing while the core supervises no worker.
        """
        supervisors = self._supervisors()
        if supervisors:
            self._write_scorer_config()  # read by each worker as it starts: an install may have added or removed the scorer
        for supervisor in supervisors:
            status = supervisor.status()
            if status.state == "running" and status.since is not None:
                rows = self.db.query(
                    "SELECT id FROM workers WHERE host_id = ? AND registered_at >= ?", (LOCAL_HOST_ID, to_iso(status.since))
                )
                self._retired.update(row["id"] for row in rows)
        if supervisors:
            self.scheduler.wakeup.notify()
        for supervisor in supervisors:
            supervisor.restart()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True  # also cancels installs and switches, whose downloads continue at the next try
        deadline = time.monotonic() + BACKGROUND_JOIN_S
        with self._background_lock:
            running = list(self._background)
        for thread in running:
            thread.join(max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                log.error("%s did not stop in time.", thread.name)
        self.stop_local_worker()
        self.stop_provisioning()
        self.event_log.close()
        self.scheduler.wakeup.notify()
        self.db.close()

    # ------------------------------------------------------------------ internals

    @contextmanager
    def _tx(self) -> Iterator[Tx]:
        """Write transaction; its events are published and waiting workers woken after commit.

        The event log's lock spans the commit and the publish, so subscribers see events in commit order. Jobs that failed
        or were cancelled in it drop their unrecorded uploads before commit.
        """
        published: list[Published] = []
        now = self.clock()
        with self.event_log.lock:
            with self.db.transaction() as conn:
                tx = Tx(
                    conn,
                    now,
                    emit=lambda job_id, kind, data: published.append(EventLog.append(conn, job_id, kind, data, now)),
                    broadcast=lambda job_id, kind, data: published.append(EventLog.live(conn, job_id, kind, data, now)),
                )
                yield tx
                end_waiting_steps(tx)  # recipe steps that wait for a step that ended unsuccessfully end too
                for job_id in tx.unsuccessful:
                    self._drop_unrecorded_outputs(conn, job_id)
            for change in tx.after_commit:  # committed; the event log's lock still serializes them with other transactions
                change()
            self.event_log.publish(published)
        if tx.wake_workers:
            self.scheduler.wakeup.notify()

    def _ensure_local_host(self) -> None:
        now = to_iso(self.clock())
        self.db.execute(
            "INSERT OR IGNORE INTO hosts (id, name, kind, allowed_data_classes, enrolled_at, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (LOCAL_HOST_ID, LOCAL_HOST_NAME, HostKind.LOCAL.value, json.dumps([c.value for c in DataClass]), now, now),
        )

    def _hosts(self) -> list[router.HostInfo]:
        rows = self.db.query("SELECT * FROM hosts WHERE revoked_at IS NULL ORDER BY created_at, id")
        return [
            router.HostInfo(
                id=row["id"],
                name=row["name"],
                kind=HostKind(row["kind"]),
                allowed_data_classes=frozenset(DataClass(c) for c in json.loads(row["allowed_data_classes"])),
            )
            for row in rows
        ]

    def _online_workers(self) -> list[router.WorkerInfo]:
        cutoff = to_iso(self.clock() - timedelta(seconds=WORKER_STALE_SECONDS))
        # A worker of an earlier start counts only once it reports to this one: until then it is the process that start
        # stopped, whose last heartbeat would otherwise route (and name its model) for up to `WORKER_STALE_SECONDS`.
        started = to_iso(self.started_at)
        rows = self.db.query(
            "SELECT * FROM workers WHERE last_seen_at >= ? AND (registered_at >= ? OR last_seen_at >= ?) ORDER BY registered_at",
            (cutoff, started, started),
        )
        rows = [row for row in rows if WorkerHealth.model_validate_json(row["health"]).state != "failed"]
        # A worker retired by a restart (after a model change) still routes until its replacement registered, so jobs
        # submitted meanwhile wait for the replacement; from then on its model list from before the change routes nothing.
        replaced = {row["host_id"]: row["registered_at"] for row in rows if row["id"] not in self._retired}
        workers = []
        for row in rows:
            if row["id"] in self._retired and replaced.get(row["host_id"], "") >= row["registered_at"]:
                continue
            loaded = WorkerHealth.model_validate_json(row["health"]).loaded_model
            held = (loaded.engine_model, loaded.quant) if loaded is not None else None
            workers.append(
                router.WorkerInfo(
                    id=row["id"],
                    host_id=row["host_id"],
                    engine=row["engine"],
                    models=frozenset(json.loads(row["models"])),
                    loaded=self._busy_model(row["id"], row["engine"]) or held,
                    scorer=row["scorer"],
                )
            )
        return workers

    def _busy_model(self, worker_id: str, engine: str) -> tuple[str, str] | None:
        """The (engine model, quantization) of the generation the worker runs now, which it holds once that job has loaded
        it and still holds when it takes the next one; None while it runs none, or only an upscale, which keeps no model
        of its own. A heartbeat in the middle of a load reports no model, or the one before (#170), so the estimate's
        reason and the held-model tie go by the running job instead."""
        row = self.db.query_one(
            "SELECT route FROM jobs WHERE worker_id = ? AND state IN ('leased', 'running') ORDER BY started_at DESC LIMIT 1",
            (worker_id,),
        )
        if row is None or not row["route"]:
            return None
        route = Route.model_validate_json(row["route"])
        model = self.registry.get(route.model_id)
        binding = self.registry.binding(route.model_id, route.quant, engine)
        if model is None or model.upscaler or binding is None:
            return None
        return binding.model_type, route.quant

    def _load_times(self) -> dict[tuple[str, str, str], float]:
        """The latest measured model load time per (host, model, quantization) (#170)."""
        rows = self.db.query("SELECT host_id, model_id, quant, load_seconds FROM model_loads")
        return {(row["host_id"], row["model_id"], row["quant"]): row["load_seconds"] for row in rows}

    @staticmethod
    def _record_load(tx: Tx, route: Route, load_seconds: float | None, engine: str, engine_version: str | None) -> None:
        """Store a job's measured model load time for its host, model and quantization; a job that loaded none stores nothing."""
        if load_seconds is None:
            return
        tx.conn.execute(
            "INSERT INTO model_loads (host_id, model_id, quant, load_seconds, engine, engine_version, measured_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (host_id, model_id, quant) DO UPDATE SET "
            "load_seconds = excluded.load_seconds, engine = excluded.engine, engine_version = excluded.engine_version, "
            "measured_at = excluded.measured_at",
            (route.host_id, route.model_id, route.quant, load_seconds, engine, engine_version, to_iso(tx.now)),
        )

    def _worker_record(self, conn: sqlite3.Connection, worker_id: str) -> WorkerRecord:
        row = conn.execute("SELECT * FROM workers WHERE id = ?", (worker_id,)).fetchone()
        if row is None:
            raise Unauthorized("Unknown worker.")
        return WorkerRecord(
            id=row["id"],
            host_id=row["host_id"],
            engine=row["engine"],
            engine_version=row["engine_version"],
            models=frozenset(json.loads(row["models"])),
            scorer=row["scorer"],
        )

    def _calibration_rows(self) -> list[CalibrationResult]:
        """Every stored calibration row, each with the quality tiers of its model that its resolution measures."""
        rows = self.db.query("SELECT * FROM calibration_results ORDER BY host_id, model_id, quant, resolution")
        models = {model.id: model for model in self.registry.all()}

        def tiers(model_id: str, resolution: str) -> list[QualityTier]:
            model = models.get(model_id)
            return model.tiers_at(resolution) if model is not None else []

        return [
            CalibrationResult(
                host_id=row["host_id"],
                model_id=row["model_id"],
                quant=row["quant"],
                resolution=row["resolution"],
                status=CalibrationStatus(row["status"]),
                peak_vram_mb=row["peak_vram_mb"],
                seconds_per_step=row["seconds_per_step"],
                ram_offload_mb=row["ram_offload_mb"],
                detail=row["detail"],
                engine=row["engine"],
                engine_version=row["engine_version"],
                measured_at=from_iso(row["measured_at"]),
                tiers=tiers(row["model_id"], row["resolution"]),
            )
            for row in rows
        ]

    def _stored_hardware(self, host_id: str) -> HardwareProfile | None:
        row = self.db.query_one("SELECT profile FROM hardware_profiles WHERE host_id = ?", (host_id,))
        return HardwareProfile.model_validate_json(row["profile"]) if row else None

    def _gpu_name(self, host_id: str) -> str | None:
        profile = self._stored_hardware(host_id)
        return profile.gpus[0].name if profile and profile.gpus else None

    def _require_model(self, model_id: str) -> ModelDescriptor:
        model = self.registry.get(model_id)
        if model is None:
            raise NotFound(f"Model {model_id} is not in the registry.")
        return model

    # ------------------------------------------------------------------ system

    def system_info(self) -> SystemInfo:
        updater = self.updater
        update = updater.status() if updater is not None else read_status(self.paths, enabled=False)
        return SystemInfo(
            version=__version__,
            data_dir=str(self.paths.root),
            bind=self.config.bind,
            engines=[self._engine_info(engine) for engine in self.engines.values()],
            update=update,
        )

    def install_update(self) -> UpdateInstallStarted:
        """Start the ready update's setup wizard (#9) after checking the installer's SHA-256 again, and nothing else."""
        updater = self.updater
        if updater is None:
            raise Conflict("This Cinewright does not check for updates; only the installed app on Windows does.", code="updates_off")
        return UpdateInstallStarted(version=updater.install())

    def _engine_info(self, engine: LocalEngine, status: ProvisioningStatus | None = None) -> EngineInfo:
        """The engine as provisioning reports it; once `ready`, `version` is the engine's pinned version."""
        status = status if status is not None else engine.provisioner.status()
        return EngineInfo(
            id=engine.id,
            name=engine.provisioner.name,
            version=status.version,
            state=status.state,
            notice=engine.provisioner.notice,
            progress=status.progress,
            error=status.error,
        )

    def _engine_changed(self, engine: LocalEngine, status: ProvisioningStatus) -> None:
        """Provisioning moved on (from its thread): publish the engine's new state; once ready, start its local worker.

        The state goes out as a live system event to unfiltered streams only; it is not stored, kept or replayed.
        """
        if not self._closed:
            self.event_log.publish_system(
                SystemEvent(kind=SystemEventKind.ENGINE, engine=self._engine_info(engine, status), created_at=self.clock())
            )
        if status.state == "ready":
            self._start_engine_worker(engine)
            self.ffmpeg.start()  # copies the engine's ffmpeg when it is the pinned build
            if engine.id == LLAMACPP and self._scorer_config() is not None:
                self.restart_local_worker()  # the generation workers pick up the scorer as they start

    def start_provisioning(self) -> None:
        """Provision each engine in the background unless it is ready, and the core's own ffmpeg; the app's lifespan
        calls this at start.

        A ready engine whose optional parts could not be installed earlier tries them again first (Wan2GP: the optional
        wheels, or the SageAttention probe after a driver change), unless a local worker already runs on its environment.
        """
        for engine in self.engines.values():
            if not engine.provisioner.start() and engine.supervisor is None:
                engine.provisioner.retry_optional()
        self.ffmpeg.start()

    def stop_provisioning(self) -> None:
        """Stop every running provisioning and the ffmpeg install and wait for them (shutdown); a later start resumes them."""
        for engine in self.engines.values():
            engine.provisioner.stop()
        self.ffmpeg.stop()

    def provision_engine(self, engine_id: str) -> EngineInfo:
        engine = self.engines.get(engine_id)
        if engine is None:
            raise NotFound(f"Engine {engine_id} is not known; the engines are {', '.join(self.engines)}.")
        engine.provisioner.start()
        return self._engine_info(engine)

    def health(self) -> Health:
        checks: dict[str, str] = {}
        try:
            self.db.query_one("SELECT 1")
            checks["database"] = "ok"
        except sqlite3.Error as exc:
            checks["database"] = f"failed: {exc}"
        checks["data_dir"] = "ok" if os.access(self.paths.root, os.W_OK) else "not writable"
        checks["workers"] = f"{len(self._online_workers())} online"
        ok = checks["database"] == "ok" and checks["data_dir"] == "ok"
        return Health(status="ok" if ok else "degraded", checks=checks)

    def license_notices(self) -> LicenseNotices:
        return license_notices(self._engine_pins)

    def get_settings(self) -> Settings:
        stored = {row["key"]: json.loads(row["value"]) for row in self.db.query("SELECT key, value FROM settings")}
        return Settings.model_validate({k: v for k, v in stored.items() if k in Settings.model_fields})

    def update_settings(self, patch: SettingsPatch) -> Settings:
        changes = patch.model_dump(exclude_unset=True)
        try:
            updated = Settings.model_validate({**self.get_settings().model_dump(), **changes})
        except ValidationError as exc:
            raise Invalid(f"Settings rejected: {exc.errors()[0]['msg']}.") from exc
        with self.db.transaction() as conn:
            for key in changes:
                conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                    (key, json.dumps(getattr(updated, key))),
                )
        return updated

    # ------------------------------------------------------------------ agent tokens

    def list_agents(self) -> AgentList:
        with self.db.transaction() as conn:
            return agents.list_all(conn, self.clock())

    def create_agent(self, spec: AgentCreate) -> AgentCreated:
        with self.db.transaction() as conn:
            return agents.create(conn, spec, self.clock())

    def revoke_agent(self, agent_id: str) -> Agent:
        with self.db.transaction() as conn:
            return agents.revoke(conn, agent_id, self.clock())

    def authenticate_agent(self, token: str) -> str:
        with self.db.transaction() as conn:
            return agents.authenticate(conn, token)

    # ------------------------------------------------------------------ hardware

    def hardware(self) -> HardwareProfile:
        return self._stored_hardware(LOCAL_HOST_ID) or self.detect_hardware()

    def detect_hardware(self) -> HardwareProfile:
        profile = self._detect(self.paths.root, LOCAL_HOST_ID)
        self.db.execute(
            "INSERT INTO hardware_profiles (host_id, profile, detected_at) VALUES (?, ?, ?) "
            "ON CONFLICT (host_id) DO UPDATE SET profile = excluded.profile, detected_at = excluded.detected_at",
            (LOCAL_HOST_ID, profile.model_dump_json(), to_iso(profile.detected_at)),
        )
        return profile

    def ensure_hardware(self) -> None:
        """Detect the local hardware on first start, again if the stored profile is outdated, and on every start
        while it found the driver too old.

        Outdated means judged against another minimum driver than the current engine pin's: a profile from a version
        before the driver check (`required_driver` null), or from before an engine-pin update. Without this, users
        who upgrade would keep a stale "Driver supports the GPU" until they happened to click "Detect again". A
        profile with `cuda_driver_ok` false is detected again because the guidance asks for a driver update and a
        restart: the new driver then shows without "Detect again", and the engine's SageAttention probe, which runs
        after this at start-up, sees it (`_engine_driver`).
        """
        profile = self._stored_hardware(LOCAL_HOST_ID)
        if profile is None or profile.cuda_driver_ok is False or hardware.is_outdated(profile):
            self.detect_hardware()

    def _engine_driver(self) -> str | None:
        """The local NVIDIA driver version when the stored profile says the engine can run on it, else None.

        Provisioning records it with the SageAttention probe's verdict and probes again on another usable driver.
        """
        profile = self._stored_hardware(LOCAL_HOST_ID)
        if profile is None or profile.cuda_driver_ok is not True:
            return None
        return next((gpu.driver_version for gpu in profile.gpus if gpu.driver_version), None)

    # ------------------------------------------------------------------ registry and calibration

    def capabilities(self) -> CapabilityList:
        country = self.get_settings().country
        calibration = self._calibration_rows()
        hosts = self._hosts()
        items = []
        for model in self.registry.all():
            excluded = router.geo_excluded(model.license.geo_exclusions, country)
            for capability in model.capabilities:
                for quant in model.quantizations:
                    rows = [c for c in calibration if c.model_id == model.id and c.quant == quant.id]
                    status = _light(rows)
                    allowed = [] if excluded else [h.id for h in hosts if not _wont_run_everywhere(rows, h.id)]
                    items.append(
                        CapabilityEntry(
                            capability=capability,
                            model_id=model.id,
                            model_name=model.name,
                            quant=quant.id,
                            limits=model.limits,
                            status=status,
                            hosts=allowed,
                            sound=model.sound and capability not in router.IMAGE_CAPABILITIES,
                            end_frame=model.end_frame and capability == Capability.I2V,
                            reference_images=model.reference_images,
                        )
                    )
        return CapabilityList(items=items)

    def _quant_states(self, model: ModelDescriptor) -> list[ModelQuantState]:
        installed = {row["quant"]: row for row in self.db.query("SELECT * FROM installed_models WHERE model_id = ?", (model.id,))}
        failed = InstallState.FAILED.value
        calibration = [c for c in self._calibration_rows() if c.model_id == model.id]
        states = []
        for quant in model.quantizations:
            row = installed.get(quant.id)
            sizes = [f.size_bytes for f in quant.files]
            size = row["size_bytes"] if row is not None and row["size_bytes"] is not None else None
            if size is None and all(s is not None for s in sizes):
                size = sum(sizes)
            states.append(
                ModelQuantState(
                    quant=quant.id,
                    install_state=InstallState(row["state"]) if row is not None else InstallState.ABSENT,
                    size_bytes=size,
                    calibration=[c for c in calibration if c.quant == quant.id],
                    error=row["error"] if row is not None and row["state"] == failed else None,
                )
            )
        return states

    def _summary(self, model: ModelDescriptor, usage: StoreUsage) -> ModelSummary:
        return ModelSummary(
            id=model.id,
            name=model.name,
            vendor=model.vendor,
            family=model.family,
            capabilities=model.capabilities,
            license=model.license,
            quantizations=self._quant_states(model),
            installed_bytes=usage.by_model.get(model.id, 0),
        )

    def list_models(self) -> ModelList:
        """The registry's models without those whose licence excludes the configured country, and the model store's usage."""
        country = self.get_settings().country
        usage = self.models.usage()
        offered = [model for model in self.registry.all() if not router.geo_excluded(model.license.geo_exclusions, country)]
        return ModelList(
            items=[self._summary(model, usage) for model in offered],
            store=ModelStoreUsage(
                total_bytes=usage.total_bytes,
                quota_bytes=usage.quota_bytes,
                free_bytes=usage.free_bytes,
                last_eviction=self._last_eviction,
            ),
        )

    def get_model(self, model_id: str) -> ModelDetail:
        model = self._require_model(model_id)
        return ModelDetail(
            **self._summary(model, self.models.usage()).model_dump(),
            limits=model.limits,
            prompt_dialect=model.prompt_dialect,
            defaults=model.defaults,
            quality_tiers=model.quality_tiers,
            source=model.source,
            engines=model.engines,
        )

    def install_model(self, model_id: str, quant: str | None, evict: Collection[tuple[str, str]] = ()) -> None:
        """Check and prepare the install (refusals raise here), then download and register it in the background.

        `evict` names the installed quantizations (model id, quantization) the client agrees to remove before the
        download. Only an install that fits on the store's drive only after the quota's removals reads it; when it
        does not name each of them, the install is refused with `eviction_needed`, which lists them.
        """
        model = self._require_model(model_id)
        choices = ", ".join(q.id for q in model.quantizations)
        if quant is None:
            raise Invalid(f"Name the quantization of {model.name} to install with ?quant= (one of {choices}).")
        if all(q.id != quant for q in model.quantizations):
            raise Invalid(f"{model.name} has no quantization {quant}; choose one of {choices}.", code="unknown_quant")
        country = self.get_settings().country
        if router.geo_excluded(model.license.geo_exclusions, country):
            raise Conflict(
                f"The licence of {model.name} ({model.license.name}) excludes {country}, so it was not installed.", code="licence"
            )
        try:
            install = self.models.prepare_install(model_id, quant, evict=evict)
        except ModelStoreError as exc:
            raise _store_refusal(exc) from None
        if install.evictions:  # confirmed removals before the download; they stay removed if it fails
            self._record_eviction(install, ())
        for victim in install.evicted:
            self._publish_model(*victim, InstallState.ABSENT)
        if install.evicted:
            self._restart_for_models()
        self._in_background(f"install {model_id} {quant}", lambda: self._run_install(install))

    def remove_model(self, model_id: str, quant: str | None) -> None:
        self._require_model(model_id)
        rows = self.db.query("SELECT quant FROM installed_models WHERE model_id = ? AND state = 'installed'", (model_id,))
        installed = {row["quant"] for row in rows}
        try:
            removed = self.models.remove(model_id, quant)
        except ModelStoreError as exc:
            raise _store_refusal(exc) from None
        for key in removed:
            self._publish_model(*key, InstallState.ABSENT)
        if any(key[1] in installed for key in removed):
            self._restart_for_models()

    # ------------------------------------------------------------------ LoRAs

    def _require_lora(self, lora_id: str) -> LoraDescriptor:
        lora = self.registry.lora(lora_id)
        if lora is None:
            raise NotFound(f"LoRA {lora_id} is not in the registry.", code="unknown_lora")
        return lora

    def list_loras(self) -> LoraList:
        """The registry's LoRAs with their install state, without those whose licence excludes the configured country."""
        country = self.get_settings().country
        rows = self.models.lora_rows()
        items = []
        for lora in self.registry.loras():
            if router.geo_excluded(lora.license.geo_exclusions, country):
                continue
            row = rows.get(lora.id)
            state = InstallState(row["state"]) if row is not None else InstallState.ABSENT
            items.append(
                LoraSummary(
                    id=lora.id,
                    name=lora.name,
                    vendor=lora.vendor,
                    family=lora.family,
                    models=[model.id for model in self.registry.lora_models(lora)],
                    description=lora.description,
                    default_weight=lora.default_weight,
                    license=lora.license,
                    size_bytes=lora.files[0].size_bytes,
                    install_state=state,
                    error=row["error"] if row is not None and state == InstallState.FAILED else None,
                )
            )
        return LoraList(items=items)

    def install_lora(self, lora_id: str) -> None:
        """Check and prepare the LoRA install (refusals raise here), then download and register it in the background."""
        lora = self._require_lora(lora_id)
        country = self.get_settings().country
        if router.geo_excluded(lora.license.geo_exclusions, country):
            raise Conflict(f"The licence of {lora.name} ({lora.license.name}) excludes {country}, so it was not installed.", code="licence")
        try:
            install = self.models.prepare_lora_install(lora_id)
        except ModelStoreError as exc:
            raise _store_refusal(exc) from None
        self._in_background(f"install LoRA {lora_id}", lambda: self._run_lora_install(install))

    def remove_lora(self, lora_id: str) -> None:
        self._require_lora(lora_id)
        try:
            self.models.remove_lora(lora_id)
        except ModelStoreError as exc:
            raise _store_refusal(exc) from None
        self._publish_lora(lora_id, InstallState.ABSENT)

    def _publish_lora(
        self,
        lora_id: str,
        state: InstallState,
        *,
        downloaded: int | None = None,
        total: int | None = None,
        error: SetupError | None = None,
    ) -> None:
        """Send a LoRA's new install state as a live `lora` system event (unfiltered streams only)."""
        if self._closed:
            return
        progress = None
        if state == InstallState.DOWNLOADING and total is not None and downloaded is not None:
            progress = Progress(phase="download", percent=round(100.0 * downloaded / total, 1) if total else 100.0)
        install = LoraInstall(
            lora_id=lora_id, install_state=state, progress=progress, downloaded_bytes=downloaded, total_bytes=total, error=error
        )
        self.event_log.publish_system(SystemEvent(kind=SystemEventKind.LORA, lora=install, created_at=self.clock()))

    def _run_lora_install(self, install: LoraStoreInstall) -> None:
        throttle = _Throttle()

        def progress(update: LoraProgress) -> None:
            if throttle.due(update.done_bytes, update.total_bytes):
                self._publish_lora(update.lora_id, InstallState.DOWNLOADING, downloaded=update.done_bytes, total=update.total_bytes)

        try:
            merged = self.models.run_lora_install(install, progress=progress, cancelled=lambda: self._closed)
        except ModelStoreError as exc:
            if exc.code != "config_invalid":
                log.warning("%s", exc.message)
                error = SetupError(code=exc.code, message=exc.message, action="retry" if exc.code in _STORE_RETRY else None)
                self._publish_lora(install.lora_id, InstallState.FAILED, error=error)
                return
            log.error("%s", exc.message)  # registered, but WanGP does not see the LoRA folder until its config is fixed
            merged = "unchanged"
        except Exception as exc:  # noqa: BLE001 - only the config merge raises anything else, after the file was registered
            log.error("Installed %s, but writing WanGP's configuration failed (%s), so WanGP does not see it yet.", install.label, exc)
            merged = "unchanged"
        else:
            log.info("Installed the LoRA %s.", install.label)
        self._publish_lora(install.lora_id, InstallState.INSTALLED)
        if merged == "updated":  # WanGP reads `loras_root` only at import
            self._restart_for_models()

    def _request_loras(self, request: JobRequest) -> list[LoraDescriptor]:
        """The registry entries of the request's LoRAs; an unknown one is refused (422)."""
        loras = []
        for ref in request.loras:
            lora = self.registry.lora(ref.id)
            if lora is None:
                raise Invalid(f"LoRA {ref.id} is not in the registry; GET /loras lists the LoRAs.", code="unknown_lora")
            loras.append(lora)
        return loras

    def _job_loras(
        self, conn: sqlite3.Connection, request: JobRequest, entries: Sequence[ProvenanceCast] = ()
    ) -> list[tuple[ProvenanceLora, WorkerLora]]:
        """Each LoRA a job applies with its file and effective weight (the request's, else the LoRA's default): the
        request's registry LoRAs, then the trained LoRA of each cast entry the job's snapshot names (#15).

        The one place the lease (`WorkerJob.loras`) and provenance (`loras`) take them from. A LoRA a later release removed
        from the registry, or a trained LoRA deleted since the job was queued, is left out with a warning: no file of it can
        be resolved any more.
        """
        resolved = []
        for ref in request.loras:
            lora = self.registry.lora(ref.id)
            if lora is None:
                log.warning("LoRA %s is no longer in the registry, so the job runs without it.", ref.id)
                continue
            file = lora.files[0]
            weight = ref.weight if ref.weight is not None else lora.default_weight
            resolved.append(
                (
                    ProvenanceLora(name=lora.name, sha256=file.sha256, weight=weight),
                    WorkerLora(name=file.name, sha256=file.sha256, weight=weight),
                )
            )
        for entry in entries:
            if entry.lora is None:
                continue
            row = casting.lora_row(conn, entry.id, entry.lora)
            if row is None:
                log.warning("The trained LoRA of cast entry %s was deleted, so the job runs without it.", entry.name)
                continue
            name = row["path"].rsplit("/", 1)[-1]
            provenance = ProvenanceLora(name=f"{entry.name} (trained)", sha256=entry.lora, weight=row["weight"], cast_id=entry.id)
            resolved.append((provenance, WorkerLora(name=name, sha256=entry.lora, weight=row["weight"])))
        return resolved

    def recommendations(self) -> RecommendationList:
        """The model recommendation (#44) of every host that is not revoked and has a stored hardware profile.

        The local host's free disk is read now, on the drive of its model store, and files its store holds or has
        downloaded count as done; any other host's comes from its stored profile, as the core cannot measure its drive.
        """
        settings = self.get_settings()
        country = settings.country
        variants = {row["id"]: row["text_encoder_variant"] for row in self.db.query("SELECT id, text_encoder_variant FROM hosts")}
        items = []
        for host in self._hosts():
            profile = self._stored_hardware(host.id)
            if profile is not None:
                # The local store's installs in progress keep the variant they started with while none is stored, so
                # the download is sized with theirs, not with a recommended variant that changed since.
                variant = self.models.pinned_variant() if host.id == LOCAL_HOST_ID else variants.get(host.id)
                item = self._recommend(host.id, host.name, profile, country, variant)
                notice = item.video_notice
                # Setup shows the local host's notice; dismissing it stores its limit, so it shows again once that changes.
                # A dismissal ends once its notice goes away or names another limit: a reason that returns shows again.
                dismissed = settings.dismissed_video_notice
                if host.id == LOCAL_HOST_ID and dismissed is not None:
                    if notice is not None and notice.limit == dismissed:
                        item = item.model_copy(update={"video_notice": notice.model_copy(update={"dismissed": True})})
                    else:
                        self.update_settings(SettingsPatch(dismissed_video_notice=None))
                items.append(item)
        return RecommendationList(items=items)

    def _recommend(self, host_id: str, name: str, profile: HardwareProfile, country: str, variant: str | None) -> HostRecommendation:
        profile = profile.model_copy(update={"host_id": host_id})
        if host_id != LOCAL_HOST_ID:
            free = profile.disk_free_mb * 1024 * 1024
            return recommendation.recommend(
                profile,
                self.registry,
                host_name=name,
                country=country,
                free_disk_bytes=free,
                free_disk_measured=False,
                stored_variant=variant,
            )
        return recommendation.recommend(
            profile,
            self.registry,
            host_name=name,
            country=country,
            free_disk_bytes=self._free_disk(self.paths.models_dir),
            free_disk_measured=True,
            stored_variant=variant,
            install_states={
                (row["model_id"], row["quant"]): InstallState(row["state"])
                for row in self.db.query("SELECT model_id, quant, state FROM installed_models")
            },
            missing_bytes=self.models.missing_bytes,
            quota_bytes=self._quota_bytes(),
        )

    def _default_variant(self) -> str:
        """The local host's text encoder variant while none is stored: the one its recommendation gives (#44)."""
        profile = self._stored_hardware(LOCAL_HOST_ID)
        if profile is None:
            return "int8"
        return self._recommend(LOCAL_HOST_ID, LOCAL_HOST_NAME, profile, self.get_settings().country, None).text_encoder_variant

    def calibration(self) -> CalibrationReport:
        return CalibrationReport(items=self._calibration_rows(), running=self._running_benchmarks())

    def start_calibration(self) -> CalibrationRun:
        """Queue a calibration run: one benchmark job per installed quantization a local worker serves (`calibration.py`).

        Each benchmark gets a fixed route instead of asking the router. Refused with a conflict while the jobs of a run
        have not ended (`calibration_running`), when no quantization is installed (`nothing_installed`), and when no worker
        on this computer serves an installed one (`no_worker`).
        """
        running = Conflict(
            "A calibration run is still going, so no second one was started; wait for it to end or cancel its jobs in the queue.",
            code="calibration_running",
        )
        if self._running_benchmarks():
            raise running
        # Store lock before the transaction, as for generation jobs: no removal takes a benchmarked quantization away first.
        with self.models.routing():
            installed = self.models.installed()
            if not installed:
                raise Conflict(
                    "No model is installed, so there is nothing to calibrate; install one in the Models view first.",
                    code="nothing_installed",
                )
            served = {
                (worker.engine, model) for worker in self._online_workers() if worker.host_id == LOCAL_HOST_ID for model in worker.models
            }
            benchmarks, skipped = calibration.plan_benchmarks(self.registry, set(installed), served)
            if not benchmarks:
                raise Conflict(
                    "No worker on this computer serves an installed model yet, so nothing was calibrated; "
                    "try again once the engine is ready and its worker has started.",
                    code="no_worker",
                )
            images = {b.resolution: self._benchmark_image(b.resolution) for b in benchmarks if b.needs_image}
            requests = [(b, b.request(images.get(b.resolution))) for b in benchmarks]
            classes = [self._data_class(request) for _, request in requests]
            with self._tx() as tx:
                if self._running_benchmarks(tx.conn):
                    raise running
                jobs = [
                    self._queue_benchmark(tx, b, request, data_class) for (b, request), data_class in zip(requests, classes, strict=True)
                ]
        log.info("Calibration run: queued %d benchmark job(s); skipped %d.", len(jobs), len(skipped))
        return CalibrationRun(jobs=jobs, skipped=skipped)

    def _running_benchmarks(self, conn: sqlite3.Connection | None = None) -> list[str]:
        """Ids of the benchmark jobs that have not ended, oldest first."""
        sql = "SELECT id FROM jobs WHERE kind = ? AND state IN (?, ?, ?, ?) ORDER BY created_at, rowid"
        params = (JobKind.BENCHMARK.value, *_UNFINISHED_STATES)
        rows = conn.execute(sql, params).fetchall() if conn is not None else self.db.query(sql, params)
        return [row["id"] for row in rows]

    def _benchmark_image(self, resolution: str) -> str:
        """Record the fixed start image of image-to-video benchmarks at `resolution` as a public input asset; its SHA-256."""
        writer = self.blobs.writer()
        writer.write(calibration.start_image(resolution))
        return self.add_asset(writer.finish(), "image/png", DataClass.PUBLIC).sha256

    def _queue_benchmark(self, tx: Tx, benchmark: calibration.Benchmark, request: JobRequest, data_class: DataClass) -> str:
        reason = f"calibration: benchmark of {benchmark.label} at {benchmark.resolution} with {benchmark.steps} steps on {LOCAL_HOST_ID}"
        route = Route(
            model_id=benchmark.model.id, quant=benchmark.quant, host_id=LOCAL_HOST_ID, engine=benchmark.binding.engine, reasons=[reason]
        )
        seed = calibration.BENCHMARK_SEED
        router.effective_params(request, benchmark.model, seed)  # registry defaults must form valid parameters before queueing
        job_id = uuid4().hex
        tx.conn.execute(
            "INSERT INTO jobs (id, kind, state, priority, capability, data_class, request, route, seed, client, created_at, generation_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                job_id,
                JobKind.BENCHMARK.value,
                JobState.QUEUED.value,
                request.priority.value,
                request.capability.value,
                data_class.value,
                request.model_dump_json(),
                route.model_dump_json(),
                seed,
                ClientKind.UI.value,
                to_iso(tx.now),
                job_id,
            ),
        )
        tx.emit(job_id, EventKind.STATE, {"state": JobState.QUEUED.value})
        tx.wake_workers = True
        return job_id

    def _vram_total_mb(self) -> int | None:
        """Total VRAM of the local host's first GPU (the one Wan2GP uses), from the stored hardware profile."""
        profile = self._stored_hardware(LOCAL_HOST_ID)
        return profile.gpus[0].vram_total_mb if profile and profile.gpus else None

    def _job_kind(self, job_id: str) -> JobKind | None:
        row = self.db.query_one("SELECT kind FROM jobs WHERE id = ?", (job_id,))
        return JobKind(row["kind"]) if row is not None else None

    def _calibration_result(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        worker: WorkerRecord,
        status: CalibrationStatus,
        detail: str,
        engine_version: str | None,
        measured: tuple[float | None, int | None, int | None],
        now: datetime,
    ) -> CalibrationResult:
        """Store the result of a benchmark job, replacing the earlier row of its quantization and resolution."""
        route = Route.model_validate_json(row["route"])
        request = JobRequest.model_validate_json(row["request"])
        seconds_per_step, peak_vram_mb, ram_offload_mb = measured
        result = CalibrationResult(
            host_id=route.host_id,
            model_id=route.model_id,
            quant=route.quant,
            resolution=request.params.resolution or "",
            status=status,
            peak_vram_mb=peak_vram_mb,
            seconds_per_step=seconds_per_step,
            ram_offload_mb=ram_offload_mb,
            detail=detail,
            engine=route.engine,
            engine_version=engine_version or worker.engine_version,
            measured_at=now,
        )
        calibration.store_result(conn, result)
        return result

    def _complete_benchmark(self, worker_id: str, job_id: str, completion: JobCompletion) -> None:
        """Classify a completed benchmark and store its result; it creates no assets."""
        measurements = completion.measurements
        if measurements is None or completion.outputs:
            raise Invalid("A benchmark job completes with its measurements and no outputs.")
        vram_total_mb = self._vram_total_mb()
        with self._tx() as tx:
            row = self._active_job(tx.conn, worker_id, job_id, completion.lease_id)
            route = Route.model_validate_json(row["route"])
            status, detail = calibration.classify_completed(
                largest_file_bytes=calibration.largest_file_bytes(self.registry.get(route.model_id), route.quant),
                peak_vram_mb=measurements.peak_vram_mb,
                vram_total_mb=vram_total_mb,
                seconds_per_step=measurements.seconds_per_step,
            )
            measured = (measurements.seconds_per_step, measurements.peak_vram_mb, measurements.ram_offload_mb)
            worker = self._worker_record(tx.conn, worker_id)
            result = self._calibration_result(tx.conn, row, worker, status, detail, completion.engine_version, measured, tx.now)
            self._record_load(tx, route, completion.load_seconds, worker.engine, completion.engine_version or worker.engine_version)
            transition(
                tx,
                job_id,
                JobState.SUCCEEDED,
                {"calibration": result.model_dump(mode="json")},
                finished_at=to_iso(tx.now),
                lease_id=None,
                lease_expires_at=None,
            )
        self._restart_if_pending()

    def _fail_benchmark(self, worker_id: str, job_id: str, failure: JobFailure) -> None:
        """End a failed benchmark: `oom` and the time limit store `wont_run`; a cancelled one stores nothing.

        A benchmark the worker stopped at its time limit ends `cancelled`, unless the user asked to cancel it. One it stopped
        for an interactive job (`preempted`) goes back to the queue and stores nothing; its next lease measures from scratch.
        """
        vram_total_mb = self._vram_total_mb()
        with self._tx() as tx:
            row = self._active_job(tx.conn, worker_id, job_id, failure.lease_id)
            error = failure.error
            finished = {"finished_at": to_iso(tx.now), "lease_id": None, "lease_expires_at": None, "error": error.model_dump_json()}
            if row["cancel_requested"] or error.code == "cancelled":
                transition(tx, job_id, JobState.CANCELLED, {"error": error.model_dump()}, **finished)
            elif self._preempted(row, error):  # no result, no `wont_run`: it measures again from scratch at its next lease
                self.scheduler.requeue_preempted(tx, row)
            elif error.retryable:
                self.scheduler.release(tx, row, error.code, error, backoff=True)
            else:
                resolution = JobRequest.model_validate_json(row["request"]).params.resolution or ""
                outcome = calibration.classify_failure(
                    error.code, resolution=resolution, vram_total_mb=vram_total_mb, time_limit_s=calibration.BENCHMARK_TIME_LIMIT_S
                )
                data: dict[str, object] = {"error": error.model_dump()}
                if outcome is not None:
                    peak = tx.conn.execute(
                        "SELECT json_extract(data, '$.peak_vram_mb') AS peak FROM job_events WHERE job_id = ? AND kind = 'log' "
                        "AND json_type(data, '$.peak_vram_mb') IN ('integer', 'real') ORDER BY seq DESC LIMIT 1",
                        (job_id,),
                    ).fetchone()
                    measured = (None, round(peak["peak"]) if peak is not None else None, None)
                    worker = self._worker_record(tx.conn, worker_id)
                    result = self._calibration_result(tx.conn, row, worker, *outcome, None, measured, tx.now)
                    data["calibration"] = result.model_dump(mode="json")
                state = JobState.CANCELLED if error.code == calibration.TIME_LIMIT_CODE else JobState.FAILED
                transition(tx, job_id, state, data, **finished)
        self._restart_if_pending()

    # ------------------------------------------------------------------ model store

    def _quota_bytes(self) -> int | None:
        quota = self.get_settings().model_store_quota_gb
        return quota * GB if quota is not None else None

    def _in_background(self, name: str, target: Callable[[], None]) -> None:
        """Run `target` in a thread that `close` waits for; it ends early once `_closed` is set."""

        def run() -> None:
            try:
                target()
            except Exception:  # noqa: BLE001 - the core keeps serving; the log has the details
                log.exception("%s failed", name)
            finally:
                with self._background_lock:
                    self._background.discard(thread)

        thread = threading.Thread(target=run, name=name, daemon=True)
        with self._background_lock:
            self._background.add(thread)
        thread.start()

    def _record_eviction(self, install: Install, removed: Sequence[Eviction]) -> None:
        """Keep what the quota removed for `install` for `GET /models` (`store.last_eviction`), replacing an earlier record.

        Holds the removals before its download and `removed`, those of its quota step. Set before the `absent` and
        `installed` events go out, so the reload they trigger sees it.
        """
        evicted = [_quota_eviction(eviction) for eviction in (*install.evictions, *removed)]
        self._last_eviction = ModelStoreEviction(model_id=install.model_id, quant=install.quant, evicted=evicted, at=self.clock())

    def _publish_model(
        self,
        model_id: str,
        quant: str,
        state: InstallState,
        *,
        downloaded: int | None = None,
        total: int | None = None,
        error: SetupError | None = None,
    ) -> None:
        """Send a quantization's new install state as a live `model` system event (unfiltered streams only)."""
        if self._closed:
            return
        progress = None
        if state == InstallState.DOWNLOADING and total is not None and downloaded is not None:
            progress = Progress(phase="download", percent=round(100.0 * downloaded / total, 1) if total else 100.0)
        install = ModelInstall(
            model_id=model_id,
            quant=quant,
            install_state=state,
            progress=progress,
            downloaded_bytes=downloaded,
            total_bytes=total,
            error=error,
        )
        self.event_log.publish_system(SystemEvent(kind=SystemEventKind.MODEL, model=install, created_at=self.clock()))

    def _run_install(self, install: Install) -> None:
        throttle = _Throttle()

        def progress(update: InstallProgress) -> None:
            if throttle.due(update.done_bytes, update.total_bytes):
                state = InstallState.DOWNLOADING
                self._publish_model(update.model_id, update.quant, state, downloaded=update.done_bytes, total=update.total_bytes)

        try:
            merged = self.models.run_install(install, progress=progress, cancelled=lambda: self._closed)
        except ModelStoreError as exc:
            if exc.code != "config_invalid":  # a cancellation (Cinewright closes) too: `failed`, so Remove deletes its downloads
                log.warning("%s", exc.message)
                error = SetupError(code=exc.code, message=exc.message, action="retry" if exc.code in _STORE_RETRY else None)
                self._publish_model(*install.key, InstallState.FAILED, error=error)
                return  # a failed or cancelled download removes nothing for the quota
            log.error("%s", exc.message)  # registered, but WanGP does not see the store until its config is fixed
            merged = "unchanged"
        except Exception as exc:  # noqa: BLE001 - only the config merge raises anything else, after the files were registered
            log.error("Installed %s, but writing WanGP's configuration failed (%s), so WanGP does not see it yet.", install.label, exc)
            merged = "unchanged"
        else:
            log.info("Installed %s.", install.label)
        removed = self.models.evict_for_quota(install)  # registered: now the quota may remove the least recently used
        if removed:
            self._record_eviction(install, removed)
        self._publish_model(*install.key, InstallState.INSTALLED)
        for victim in removed:
            self._publish_model(*victim.key, InstallState.ABSENT)
        if install.missing or merged == "updated" or removed:
            self._restart_for_models()

    def _run_switch(self, switch: VariantSwitch) -> None:
        """Run a prepared switch; `GET /hosts` shows it as the local host's `text_encoder_switch` until it succeeded or failed."""
        try:
            merged = self.models.run_switch(switch, cancelled=lambda: self._closed)
        except ModelStoreError as exc:
            if exc.code == "cancelled":
                self._switch = None
                return
            if exc.code == "config_invalid":  # both variants stay until WanGP's config names the new one
                log.error("%s", exc.message)
            else:
                log.warning("Switching the text encoder to %s failed: %s", switch.variant, exc.message)
            action = "retry" if exc.code in _STORE_RETRY else None
            self._switch = TextEncoderSwitch(variant=switch.variant, error=SetupError(code=exc.code, message=exc.message, action=action))
            return
        except Exception:  # noqa: BLE001 - whatever stopped it, the view must learn that the switch ended
            log.exception("Switching the text encoder to %s failed", switch.variant)
            message = (
                f"The switch to the {switch.variant} text encoder stopped with an unexpected error (details in logs/cinewright.log), "
                "so the previous variant stays in use."
            )
            self._switch = TextEncoderSwitch(variant=switch.variant, error=SetupError(code="install_failed", message=message))
            return
        self._switch = None
        log.info("Switched the text encoder to %s.", switch.variant)
        restarts = bool(switch.missing or merged == "updated") and bool(self._supervisors()) and not self._closed
        if restarts:
            self._restart_for_models()
        # The previous variant's files go once the worker's replacement registered (`_local_worker_registered`): until it
        # stopped, the old worker may hold them open, and a job leased during the download still runs with them.
        if not restarts and not self._local_job_active():
            self.models.collect_garbage()

    def _local_job_active(self) -> bool:
        row = self.db.query_one(
            "SELECT 1 FROM jobs WHERE state IN (?, ?) AND json_extract(route, '$.host_id') = ? LIMIT 1", (*ACTIVE_STATES, LOCAL_HOST_ID)
        )
        return row is not None

    def _restart_for_models(self) -> None:
        """Restart the local worker so it registers its current model list; while it runs a job, once that job ended.

        A restart stops a running job (it returns to the queue), so a model change waits for the job.
        """
        if self._closed or not self._supervisors():
            return
        with self._restart_lock:
            if not self._restart_pending and self._local_job_active():
                log.info("The model store changed; the local worker restarts once its job ended.")
            self._restart_pending = True
        self._restart_if_pending()

    def _restart_if_pending(self) -> None:
        """Restart the local worker if a model change waits for it and no job runs on it any more.

        Job ends call this after their transaction, and so does maintenance on every tick. The flag is set before the job
        check, and checking and clearing it share one lock, so a job that ends while another thread decides still leads
        to exactly one restart.
        """
        if not self._restart_pending:  # read without the lock; a set flag is checked again under it
            return
        with self._restart_lock:
            if not self._restart_pending or self._closed or not self._supervisors() or self._local_job_active():
                return
            self._restart_pending = False
        self.restart_local_worker()

    def _local_worker_registered(self) -> None:
        """A local worker registered: register the store with the engines (`EngineStoreHook`) and collect files left for
        deletion.

        An engine may write its config only at its first start (Wan2GP does), so an install before that could not merge
        into it; a merge that changes a config restarts the local workers once per core start, since an engine may read
        its config only at import (Wan2GP does).
        After a text encoder switch this collection removes the previous variant's files. A file the previous worker
        held open, or one the last core start left, could not be deleted before this worker built its model list; once
        this collection deletes such a file, the worker restarts again to register without it.
        """
        try:
            merged = self.models.register_with_engines() if self.models.has_installs() else "unchanged"
            retried = self.models.collect_garbage()
        except (ModelStoreError, OSError) as exc:
            log.warning("Updating the model store after the local worker registered failed: %s", exc)
            return
        if merged == "updated" and not self._config_restarted and self._supervisors():
            self._config_restarted = True
            log.info("Registered the model store in an engine's configuration; restarting the local workers so they read it.")
            self._restart_for_models()
        elif retried:
            log.info("Deleted model files the previous local worker held open; restarting the local worker so it registers without them.")
            self._restart_for_models()

    # ------------------------------------------------------------------ jobs

    def _data_class(self, request: JobRequest) -> DataClass:
        """The strictest data class of the request, its input assets and its cast entries (#14)."""
        with self.db.transaction() as conn:
            classes = [request.data_class, *casting.data_classes(conn, request.cast)]
        for sha256 in dict.fromkeys(request.input_hashes):
            row = self.db.query_one("SELECT data_class FROM assets WHERE sha256 = ?", (sha256,))
            if row is None:
                raise Invalid(f"Input asset {sha256} does not exist; upload it first.")
            classes.append(DataClass(row["data_class"]))
        return router.strictest(classes)

    def _plan(self, request: JobRequest, prefer_held: bool = True, step: bool = False) -> tuple[router.Plan, DataClass]:
        """Route one request; a request that runs a recipe goes through `_recipe_steps` first. A recipe `step` may lack
        its start input while planned: an earlier step makes it."""
        training.check_request(request)
        if request.capability == Capability.LORA_TRAINING:
            return self._plan_training(request)
        if any(item.role == InputRole.REFERENCE for item in request.inputs):
            raise Invalid("Reference images come from cast entries: name the entries in cast instead of sending reference inputs.")
        if request.capability == Capability.UNDERSTAND or any(item.role == InputRole.CANDIDATE for item in request.inputs):
            raise Invalid("Images are rated only by a likeness check: POST /cast/{cast_id}/likeness names the candidates.")
        if sum(item.role == InputRole.START for item in request.inputs) > 1:
            raise Invalid("A job takes at most one start input; name one asset with the role start.")
        ends = sum(item.role == InputRole.END for item in request.inputs)
        if ends:
            if request.capability != Capability.I2V:
                raise Invalid(f"Only image-to-video takes an end frame; {request.capability} takes none.")
            if ends > 1:
                raise Invalid("A job takes at most one end input; name one asset with the role end.")
            if not step and not any(item.role == InputRole.START for item in request.inputs):
                raise Invalid("An end frame needs a start image: the clip runs from the start image to the end frame.")
        if request.capability in router.INPUT_SIZED_CAPABILITIES:
            if not step and not any(item.role == InputRole.START for item in request.inputs):
                raise Invalid(f"An {request.capability} job needs the image or clip to enlarge, as one input with the role start.")
            if request.loras:
                raise Invalid(f"An {request.capability} job takes no LoRAs.")
        self._check_clip_inputs(request)
        loras = self._request_loras(request)
        data_class = self._data_class(request)
        with self.db.transaction() as conn:
            entries = casting.resolve(conn, request.cast)
            references = len(casting.reference_hashes(entries))
            undescribed = [entry.name for entry in entries if entry.references and not entry.description]
            families = casting.lora_families(conn, request.cast) if request.cast_loras else frozenset()
        plan = router.plan(
            request,
            data_class,
            self.registry.all(),
            self._hosts(),
            self._online_workers(),
            self._calibration_rows(),
            self.get_settings(),
            installed={LOCAL_HOST_ID: self.models.installed()},
            loras=loras,
            installed_loras={LOCAL_HOST_ID: self.models.installed_loras()},
            load_times=self._load_times(),
            prefer_held=prefer_held,
            references=references,
            cast_lora_families=families,
            undescribed=undescribed,
        )
        return plan, data_class

    def _plan_training(self, request: JobRequest) -> tuple[router.Plan, DataClass]:
        """Route a `lora_training` request (#15); `training.check_request` checked its shape."""
        data_class = self._data_class(request)
        with self.db.transaction() as conn:
            references = len(casting.reference_hashes(casting.resolve(conn, request.cast)))
        plan = router.plan_training(
            request,
            data_class,
            self.registry.all(),
            self._hosts(),
            self._online_workers(),
            self.get_settings(),
            installed={LOCAL_HOST_ID: self.models.installed()},
            references=references,
        )
        return plan, data_class

    def _check_clip_inputs(self, request: JobRequest) -> None:
        """A clip (video asset) is an input only as the start of image-to-video, which continues it from its last frame
        (#148, extend), or as the start of a job that works on the input itself (upscale, #147). An input that does not exist
        is left to `_data_class`, which names it."""
        for item in request.inputs:
            row = self.db.query_one("SELECT media_type FROM assets WHERE sha256 = ?", (item.sha256,))
            if row is None or not row["media_type"].startswith("video/"):
                continue
            takes_clip = request.capability == Capability.I2V or request.capability in router.INPUT_SIZED_CAPABILITIES
            if not takes_clip or item.role != InputRole.START:
                raise Invalid(
                    f"Asset {item.sha256} is a clip; a clip is an input only as the start of image-to-video, which continues it "
                    "from its last frame, or of an upscale. Name an image here."
                )

    def _recipe_steps(self, request: JobRequest) -> tuple[Recipe, list[tuple[RecipeStep, JobRequest]], DataClass]:
        """The recipe a request runs and one plain request per step, in the recipe's order (#12).

        Each step request takes the step's prompt template, model pin, parameters and LoRAs, the request's priority, the
        strictest data class of the request and its inputs (so every output carries it), and the request's quality tier
        and aspect ratio where the step names none. The request's model pin and its `params` other than `seed` apply to
        the output step where it names none of its own (so a preset, a one-step recipe, takes the Create form's settings,
        #13). Inputs from other steps join a step's request once those steps succeeded (`_fill_waiting_steps`).
        """
        assert request.recipe is not None
        ref = request.recipe
        recipe = self.recipes.get(ref.id, ref.version)
        if recipe is None:
            raise NotFound(f"Recipe {ref.id} version {ref.version} does not exist; GET /recipes lists the recipes.")
        output = recipe.output_step
        if request.capability != output.capability:
            raise Invalid(f"Recipe {recipe.id} makes {output.capability} (its step {output.id}); send capability {output.capability}.")
        if request.count != 1 and len(recipe.steps) > 1:
            raise Invalid("A recipe of several steps runs once per request; send count 1 (a one-step recipe takes variations).")
        if request.loras:
            raise Invalid("A recipe's steps choose their LoRAs; send no loras with a recipe.")
        if request.model is not None and output.model is not None and request.model != output.model:
            raise Invalid(f"Step {output.id} of recipe {recipe.id} runs on {output.model}; pin no other model.")
        overrides = request.params.model_dump(exclude_defaults=True)
        overrides.pop("seed", None)
        sent = sorted(item.role.value for item in request.inputs)
        wanted = sorted(role.value for role in recipe.request_inputs)
        if sent != wanted:
            raise Invalid(
                f"Recipe {recipe.id} takes inputs with the roles {', '.join(wanted) or 'none'}; "
                f"this request sends {', '.join(sent) or 'none'}."
            )
        if any(item.role == InputRole.REFERENCE for step in recipe.steps for item in step.inputs):
            raise NotImplementedFeature("Inputs with the role reference", "phase 2")
        try:
            values = recipe.values(ref.params)
        except RecipeError as exc:
            raise Invalid(str(exc)) from None
        data_class = self._data_class(request)
        given = {item.role: item.sha256 for item in request.inputs}
        steps = []
        for step in recipe.steps:
            last = step is output
            try:
                params = recipe.step_params(step, values)
                if last and overrides:  # the step's own values win
                    params = JobParams.model_validate({**overrides, **params.model_dump(exclude_defaults=True)})
                step_request = JobRequest(
                    capability=step.capability,
                    prompt=recipe.step_prompt(step, request.prompt, values),
                    negative_prompt=recipe.step_negative_prompt(step, request.prompt, values) or request.negative_prompt,
                    inputs=[JobInput(sha256=given[item.input], role=item.role) for item in step.inputs if item.input is not None],
                    params=params,
                    model=step.model or (request.model if last else None),
                    quant=step.quant if step.model is not None else (request.quant if last else None),
                    priority=request.priority,
                    data_class=data_class,
                    quality=step.quality or request.quality,
                    aspect=step.aspect if step.aspect is not None else request.aspect,
                    loras=list(step.loras),
                    cast=list(request.cast),
                )
            except ValidationError as exc:
                raise Invalid(f"Step {step.id} of recipe {recipe.id}: {exc.errors()[0]['msg']}.") from None
            steps.append((step, step_request))
        return recipe, steps, data_class

    def _estimate_recipe(self, request: JobRequest) -> Estimate:
        """A recipe's estimate: its steps run one after another, so their times and costs add up. The route, parameters
        and quality are the output step's; each reason names its step. The load of each step counts against the model
        workers hold now, not against the step before it."""
        recipe, steps, _ = self._recipe_steps(request)
        plans = [(step, self._plan(step_request, prefer_held=False, step=True)[0]) for step, step_request in steps]
        output = next(plan for step, plan in plans if step.id == recipe.output_step.id)
        etas = [plan.eta_seconds for _, plan in plans]
        costs = [plan.cost_eur for _, plan in plans]
        loads = [plan.load_seconds for _, plan in plans if plan.load_seconds is not None]
        peaks = [plan.peak_vram_mb for _, plan in plans if plan.peak_vram_mb is not None]
        statuses = [plan.status for _, plan in plans]
        feasible = all(plan.feasible for _, plan in plans)
        return Estimate(
            feasible=feasible,
            route=output.route if feasible else None,
            eta_seconds=sum(eta for eta in etas if eta is not None) if feasible and None not in etas else None,
            load_seconds=sum(loads) if loads else None,
            peak_vram_mb=max(peaks) if peaks else None,
            status=max(statuses, key=_STATUS_RANK.__getitem__) if None not in statuses else None,  # type: ignore[arg-type]
            params=output.params,
            cost_eur=sum(cost for cost in costs if cost is not None) if None not in costs else None,
            requires_approval=any(plan.requires_approval for _, plan in plans),
            reasons=[f"step {step.id}: {reason}" for step, plan in plans for reason in plan.reasons],
        )

    def _queue_recipe(self, request: JobRequest, client: ClientKind, agent: str | None) -> str:
        """Route every step of the recipe and store one job per step under one generation id; returns the output step's job.

        Step i runs with the resolved seed plus i, and its variation is i. A step that uses another step's output waits in
        `queued` until that step succeeded (`job_needs`). All steps are routed now, so the model store keeps each one's
        quantization installed while the run waits.
        """
        recipe, steps, data_class = self._recipe_steps(request)
        variations = request.count > 1  # a one-step recipe: one job per variation, as for a plain request
        steps = steps * request.count
        plans = []
        for step, step_request in steps[: len(steps) // request.count]:
            plan, _ = self._plan(step_request, prefer_held=False, step=True)
            if plan.route is None:
                raise Infeasible(
                    f"No model and host can run step {step.id} of recipe {recipe.id}; the reasons list each candidate.", plan.reasons
                )
            plans.append(plan)
        plans = plans * request.count
        costs = [plan.cost_eur for plan in plans]
        if request.budget_eur is not None and (None in costs or sum(c for c in costs if c is not None) > request.budget_eur):
            raise Infeasible(
                f"The steps of recipe {recipe.id} cost more than the budget of €{request.budget_eur:.2f}, or their cost is unknown."
            )
        base_seed = request.params.seed if request.params.seed is not None else secrets.randbelow(2**31 - MAX_STEPS - MAX_VARIATIONS)
        for index, ((_, step_request), plan) in enumerate(zip(steps, plans, strict=True)):
            assert plan.route is not None
            router.effective_params(step_request, self._require_model(plan.route.model_id), base_seed + index)
        job_ids = [uuid4().hex for _ in steps]
        index_of = {step.id: index for index, (step, _) in enumerate(steps)}
        with self._tx() as tx:
            for sha256 in dict.fromkeys(request.input_hashes):  # an input deleted since the plan checked it (`delete_asset`)
                if tx.conn.execute("SELECT 1 FROM assets WHERE sha256 = ?", (sha256,)).fetchone() is None:
                    raise Invalid(f"Input asset {sha256} does not exist; upload it first.")
            agent_id = self._agent_id(tx, agent) if agent else None
            for index, ((step, step_request), plan) in enumerate(zip(steps, plans, strict=True)):
                job_id = job_ids[index]
                self._insert_variation(tx, job_id, job_ids[0], index, step_request, plan, data_class, base_seed + index, client, agent_id)
                tx.conn.execute("UPDATE jobs SET step = ?, recipe = ? WHERE id = ?", (step.id, request.recipe.model_dump_json(), job_id))
                for item in step.inputs:
                    if item.step is not None:
                        tx.conn.execute(
                            "INSERT INTO job_needs (job_id, role, needs_job_id) VALUES (?, ?, ?)",
                            (job_id, item.role.value, job_ids[index_of[item.step]]),
                        )
        return job_ids[0] if variations else job_ids[index_of[recipe.output_step.id]]

    @staticmethod
    def _fill_waiting_steps(tx: Tx, job_id: str, sha256: str) -> None:
        """Give the recipe steps that use this job's output its first output (`sha256`) as the input of their role."""
        rows = tx.conn.execute("SELECT job_id, role FROM job_needs WHERE needs_job_id = ?", (job_id,)).fetchall()
        for row in rows:
            stored = JobRequest.model_validate_json(
                tx.conn.execute("SELECT request FROM jobs WHERE id = ?", (row["job_id"],)).fetchone()[0]
            )
            inputs = [*stored.inputs, JobInput(sha256=sha256, role=InputRole(row["role"]))]
            tx.conn.execute(
                "UPDATE jobs SET request = ? WHERE id = ?", (stored.model_copy(update={"inputs": inputs}).model_dump_json(), row["job_id"])
            )
        if rows:
            tx.wake_workers = True

    def estimate(self, request: JobRequest, tiers: bool = False) -> Estimate:
        """The request's estimate; with `tiers`, also one per quality tier (the request at that tier, all else equal).

        A request that runs a recipe gets the estimate of all its steps and no tiers (`_estimate_recipe`)."""
        if request.recipe is not None:
            estimate = self._estimate_recipe(request)
            if not tiers:
                return estimate
            per_tier = []
            for tier in QualityTier:
                tier_estimate = estimate if tier == request.quality else self._estimate_recipe(request.model_copy(update={"quality": tier}))
                per_tier.append(
                    TierEstimate(
                        quality=tier,
                        feasible=tier_estimate.feasible,
                        route=tier_estimate.route,
                        eta_seconds=tier_estimate.eta_seconds,
                        peak_vram_mb=tier_estimate.peak_vram_mb,
                        status=tier_estimate.status,
                        params=tier_estimate.params,
                        reasons=tier_estimate.reasons,
                    )
                )
            return estimate.model_copy(update={"tiers": per_tier})
        plan = self._with_best_upscale(request, *self._plan(request))
        per_tier = []
        trains = request.capability == Capability.LORA_TRAINING
        if tiers and not trains:
            for tier in QualityTier:
                tier_request = request.model_copy(update={"quality": tier})
                tier_plan = plan if tier == request.quality else self._with_best_upscale(tier_request, *self._plan(tier_request))
                per_tier.append(
                    TierEstimate(
                        quality=tier,
                        feasible=tier_plan.feasible,
                        route=tier_plan.route,
                        eta_seconds=tier_plan.eta_seconds,
                        peak_vram_mb=tier_plan.peak_vram_mb,
                        status=tier_plan.status,
                        params=tier_plan.params,
                        reasons=tier_plan.reasons,
                    )
                )
        return Estimate(
            feasible=plan.feasible,
            route=plan.route,
            eta_seconds=plan.eta_seconds,
            load_seconds=plan.load_seconds,
            peak_vram_mb=plan.peak_vram_mb,
            status=plan.status,
            params=plan.params,
            tiers=per_tier,
            alternatives=[] if plan.feasible or trains else self._alternatives(request),
            cost_eur=plan.cost_eur,
            requires_approval=plan.requires_approval,
            reasons=plan.reasons,
        )

    def _best_upscale(self, request: JobRequest, plan: router.Plan, data_class: DataClass) -> tuple[JobRequest, router.Plan] | None:
        """The upscale step tier `best` ends with (#147, part 2), planned like a recipe step: its start input is the
        output of the job it follows. None when the request gets no such step: another tier, a recipe (its steps say
        what they do), a capability that makes no image or clip, an explicit resolution (it wins over the tier) or no
        route for the request itself. The step's plan may have no route: no upscaler is installed or can run here. Its
        time is the latest upscale's on this PC, scaled (`_upscale_seconds`), so the queued step carries it too."""
        if (
            request.quality != QualityTier.BEST
            or request.recipe is not None
            or request.capability not in BEST_UPSCALED_CAPABILITIES
            or request.params.resolution is not None
            or plan.route is None
        ):
            return None
        step_request = JobRequest(
            capability=Capability.UPSCALE,
            prompt=request.prompt,
            priority=request.priority,
            data_class=data_class,
            quality=QualityTier.BEST,
        )
        step = self._plan(step_request, prefer_held=False, step=True)[0]
        scale = step.params.scale if step.params is not None else None
        if step.route is not None and step.eta_seconds is None and scale and plan.params is not None:
            measured = self._upscale_seconds(step.route, plan.params, scale, request.capability not in router.IMAGE_CAPABILITIES)
            if measured is not None:  # the latest upscale replaces the reasons that say it was never calibrated
                seconds, why = measured
                uncalibrated = (f"feasibility: calibration on {step.route.host_id}: not measured", "runtime: unknown until calibrated")
                reasons = [*(r for r in step.reasons if r not in uncalibrated), f"runtime: about {seconds:.0f} s, {why}"]
                route = step.route.model_copy(update={"reasons": reasons})
                step = replace(step, route=route, reasons=reasons, eta_seconds=seconds)
        return step_request, step

    def _with_best_upscale(self, request: JobRequest, plan: router.Plan, data_class: DataClass) -> router.Plan:
        """The request's plan with the upscale step of tier `best` added (`_best_upscale`): its cost, load and any known
        time add up, its reasons follow, prefixed. Upscalers are not calibrated, so the ETA usually leaves the step out,
        which a reason says. Without an upscaler here, a reason says that best renders without the step."""
        upscale = self._best_upscale(request, plan, data_class)
        if upscale is None:
            return plan
        _, step = upscale
        if step.route is None:
            reasons = ["upscale step: no upscaler can run here, so best renders without one", *(f"upscale step: {r}" for r in step.reasons)]
            return replace(plan, reasons=[*plan.reasons, *reasons])
        scale = step.params.scale if step.params is not None else None
        reasons = [f"upscale step: best ends with {step.route.model_id} {step.route.quant}" + (f" at x{scale:g}" if scale else "")]
        if step.eta_seconds is None:
            reasons.append("upscale step: its time is not measured, so the ETA covers the render only")
        reasons += [f"upscale step: {reason}" for reason in step.reasons]
        loads = [load for load in (plan.load_seconds, step.load_seconds) if load is not None]
        eta = plan.eta_seconds + step.eta_seconds if plan.eta_seconds is not None and step.eta_seconds is not None else plan.eta_seconds
        return replace(
            plan,
            reasons=[*plan.reasons, *reasons],
            eta_seconds=eta,
            load_seconds=sum(loads) if loads else None,
            cost_eur=plan.cost_eur + step.cost_eur if plan.cost_eur is not None and step.cost_eur is not None else None,
            requires_approval=plan.requires_approval or step.requires_approval,
            peak_vram_mb=max((p for p in (plan.peak_vram_mb, step.peak_vram_mb) if p is not None), default=None),
        )

    def _upscale_seconds(self, route: Route, params: JobParams, scale: float, clip: bool) -> tuple[float, str] | None:
        """The time an upscale of a render with `params` by `scale` takes on the route, scaled by output pixels times
        frames from the latest succeeded upscale of the same kind (image or clip) on the same host, model and quantization,
        and the reason saying so; None without such a job, or when its output size or a clip's frame count is unknown.
        Upscalers are not calibrated (#147), so jobs that ran are the only measurement; the time includes the load."""
        size = _pixels(params.resolution)
        frames = (params.frames or 0) if clip else 1
        if size is None or not frames:
            return None
        rows = self.db.query(
            "SELECT jobs.request, jobs.started_at, jobs.finished_at, job_outputs.media_type, job_outputs.provenance FROM jobs "
            "JOIN job_outputs ON job_outputs.job_id = jobs.id AND job_outputs.position = 0 WHERE jobs.state = 'succeeded' "
            "AND jobs.capability = 'upscale' AND json_extract(jobs.route, '$.host_id') = ? AND json_extract(jobs.route, '$.model_id') = ? "
            "AND json_extract(jobs.route, '$.quant') = ? ORDER BY jobs.finished_at DESC LIMIT 20",
            (route.host_id, route.model_id, route.quant),
        )
        for row in rows:
            if row["media_type"].startswith("video/") != clip or not row["started_at"] or not row["finished_at"]:
                continue
            made = _pixels(Provenance.model_validate_json(row["provenance"]).asset.resolution) if row["provenance"] else None
            made_frames = self._input_frames(JobRequest.model_validate_json(row["request"])) if clip else 1
            seconds = (from_iso(row["finished_at"]) - from_iso(row["started_at"])).total_seconds()
            if made is None or not made_frames or seconds <= 0:
                continue
            estimate = seconds * (size * scale * scale * frames) / (made * made_frames)
            kind = "clip" if clip else "image"
            return estimate, f"scaled by output size from the latest {kind} upscale on {route.host_id} ({seconds:.0f} s)"
        return None

    def _input_frames(self, request: JobRequest) -> int | None:
        """The frame count of a job's start input as its provenance records it; None for an upload, whose frames no record names."""
        start = next((item.sha256 for item in request.inputs if item.role == InputRole.START), None)
        row = self.db.query_one("SELECT provenance FROM assets WHERE sha256 = ?", (start,)) if start else None
        if row is None:
            return None
        params = Provenance.model_validate_json(row["provenance"]).params
        return params.frames if params is not None else None

    def _alternatives(self, request: JobRequest, failed: Route | None = None) -> list[Alternative]:
        """Local ways to run a request that did not fit (#142), in this order and at most `MAX_ALTERNATIVES`: each lower
        quality tier, a clip of about half the frames, then each other model that offers the capability. Only patches
        the router finds a route for count; remote hosts follow with phase 4. `failed` is the route that ran out of memory:
        its model is not offered as "another model"."""
        model_id = failed.model_id if failed is not None else request.model
        candidates: list[tuple[str, dict[str, Any]]] = []
        tiers = list(QualityTier)
        # An explicit resolution wins over the tier, so a lower tier changes nothing; an upscale job has no tiers.
        if request.params.resolution is None and request.capability not in router.INPUT_SIZED_CAPABILITIES:
            for tier in reversed(tiers[: tiers.index(request.quality)]):
                candidates.append((f"Retry as {tier.value.capitalize()}", {"quality": tier.value}))
        shorter = self._shorter_frames(request, model_id)
        if shorter is not None:
            candidates.append((f"Shorter clip: {shorter} frames", {"params": {"frames": shorter}}))
        for model in self.registry.all():
            if request.capability in model.capabilities and model.id != model_id:
                candidates.append((f"Use {model.name}", {"model": model.id, "quant": None}))
        found: list[Alternative] = []
        for label, patch in candidates:
            try:
                patched = JobRequest.model_validate(_merge_patch(request.model_dump(mode="json"), patch))
                plan, _ = self._plan(patched)
            except (CoreError, ValidationError):
                continue
            if plan.route is None:
                continue
            found.append(
                Alternative(
                    label=label,
                    patch=patch,
                    route=plan.route,
                    eta_seconds=plan.eta_seconds,
                    peak_vram_mb=plan.peak_vram_mb,
                    status=plan.status,
                    params=plan.params,
                )
            )
            if len(found) == MAX_ALTERNATIVES:
                break
        return found

    def _shorter_frames(self, request: JobRequest, model_id: str | None) -> int | None:
        """About half the clip's frames on the model's frame grid; None for a still image or a clip already at its minimum."""
        if request.capability in router.IMAGE_CAPABILITIES:
            return None
        model = next((m for m in self.registry.all() if m.id == model_id), None) if model_id else None
        model = model or next((m for m in self.registry.all() if request.capability in m.capabilities), None)
        if model is None:
            return None
        frames = router.effective_params(request, model).frames
        first, step = model.limits.min_frames, model.limits.frames_step
        if not frames or first is None or step is None:
            return None
        half = max(first, first + ((frames // 2 - first) // step) * step)
        return half if half < frames else None

    def submit_job(self, request: JobRequest, client: ClientKind, agent: str | None) -> Job:
        """Queue the request's jobs, one per variation (`count`), and return the first; the others share its generation.

        A request that runs a recipe queues one job per step instead and returns the output step's job (`_queue_recipe`).
        A clip as a start input gets its last frame made first, outside every lock (`_clip_frames`)."""
        self._clip_frames(request)
        # Store lock before the transaction: no removal or eviction takes the routed quantization away until it is queued.
        with self.models.routing():
            if request.recipe is not None:
                return self.get_job(self._queue_recipe(request, client, agent))
            job_ids = self._queue_job(request, client, agent)
        return self.get_job(job_ids[0])

    def _clip_frames(self, request: JobRequest) -> None:
        """Make the last frame of each clip the request names as a start input, so a worker can lease the job at once.
        The request is checked first, so a refused one runs no ffmpeg."""
        clips = [
            item.sha256
            for item in request.inputs
            if item.role == InputRole.START
            and (row := self.db.query_one("SELECT media_type FROM assets WHERE sha256 = ?", (item.sha256,))) is not None
            and row["media_type"].startswith("video/")
        ]
        if not clips:
            return
        if request.recipe is None:
            self._check_clip_inputs(request)
            if request.capability in router.INPUT_SIZED_CAPABILITIES:
                return  # an upscale works on the clip itself, not on its last frame
        for sha256 in clips:
            self.last_frame(sha256)

    def last_frame(self, sha256: str) -> str:
        """The SHA-256 of the clip's last frame, a PNG blob of the asset store, made with the core's ffmpeg on the
        first call (#148, extend). It is no asset of its own: it goes with the clip, like the poster frame."""
        with self._frame_lock:
            row = self.db.query_one("SELECT media_type, last_frame_sha256 FROM assets WHERE sha256 = ?", (sha256,))
            if row is None:
                raise NotFound(f"Asset {sha256} does not exist.")
            if not row["media_type"].startswith("video/"):
                raise Invalid(f"Asset {sha256} is no clip ({row['media_type']}), so it has no last frame.")
            if row["last_frame_sha256"] is not None and self.blobs.exists(row["last_frame_sha256"]):
                return row["last_frame_sha256"]
            if not self.blobs.exists(sha256):
                raise NotFound(f"The file of asset {sha256} is missing.")
            try:
                data = self._frame_maker(self.blobs.path(sha256))
            except posters.PosterError as exc:
                raise Invalid(f"The last frame of clip {sha256} could not be read: {exc}") from exc
            if data is None:
                raise Conflict(
                    "Continuing a clip needs ffmpeg to read its last frame, which Cinewright has not set up yet; "
                    "try again once the engine is ready."
                )
            writer = self.blobs.writer()
            try:
                writer.write(data)
                staged = writer.finish()
                with self.db.transaction() as conn:
                    if conn.execute("SELECT 1 FROM assets WHERE sha256 = ?", (sha256,)).fetchone() is None:
                        raise NotFound(f"Asset {sha256} does not exist.")  # deleted meanwhile; the writer's file goes below
                    frame = self.blobs.place(staged)
                    conn.execute("UPDATE assets SET last_frame_sha256 = ? WHERE sha256 = ?", (frame, sha256))
            finally:
                writer.discard()  # no-op once placed
            return frame

    def last_frame_path(self, sha256: str) -> Path:
        return self.blobs.path(self.last_frame(sha256))

    def _queue_job(self, request: JobRequest, client: ClientKind, agent: str | None) -> list[str]:
        """Route the request and store one job per variation under one generation id; returns the ids of the jobs that
        make the result, in order: the variations, or with tier `best` and an upscaler here their upscale steps (#147).

        Variation `i` runs with the resolved seed plus `i`, its candidates (#16) with that seed plus `4 * k`
        (`candidate_seeds`); a random seed leaves room for the increments below 2**31.
        """
        plan, data_class = self._plan(request)
        if plan.route is None:
            raise Infeasible("No model and host can run this request; the reasons list each candidate.", plan.reasons)
        if request.capability == Capability.LORA_TRAINING:  # a training makes way for interactive jobs (#15)
            request = request.model_copy(update={"priority": Priority.BATCH})
        model = self._require_model(plan.route.model_id)
        upscale = self._best_upscale(request, plan, data_class)
        if upscale is not None and upscale[1].route is None:
            upscale = None  # no upscaler here: best renders without the step, as the estimate said
        if upscale is not None and request.budget_eur is not None:
            costs = (plan.cost_eur, upscale[1].cost_eur)
            if None in costs or sum(c for c in costs if c is not None) * request.count > request.budget_eur:
                raise Infeasible(
                    f"The render and its upscale step cost more than the budget of €{request.budget_eur:.2f}, or their cost is unknown."
                )
        room = MAX_VARIATIONS * MAX_CANDIDATES
        base_seed = request.params.seed if request.params.seed is not None else secrets.randbelow(2**31 - room)
        router.effective_params(request, model, base_seed)  # registry defaults must form valid parameters before queueing
        generation_id = uuid4().hex
        job_ids = [generation_id if variation == 0 else uuid4().hex for variation in range(request.count)]
        upscale_ids = [uuid4().hex for _ in job_ids] if upscale is not None else []
        with self._tx() as tx:
            for sha256 in dict.fromkeys(request.input_hashes):  # an input deleted since the plan checked it (`delete_asset`)
                if tx.conn.execute("SELECT 1 FROM assets WHERE sha256 = ?", (sha256,)).fetchone() is None:
                    raise Invalid(f"Input asset {sha256} does not exist; upload it first.")
            agent_id = self._agent_id(tx, agent) if agent else None
            for variation, job_id in enumerate(job_ids):
                seed = base_seed + variation
                self._insert_variation(tx, job_id, generation_id, variation, request, plan, data_class, seed, client, agent_id)
            if upscale is not None:  # each variation's upscale step waits for it, after the variations in the generation
                step_request, step_plan = upscale
                for variation, (job_id, step_id) in enumerate(zip(job_ids, upscale_ids, strict=True)):
                    index = request.count + variation
                    self._insert_variation(
                        tx, step_id, generation_id, index, step_request, step_plan, data_class, base_seed + index, client, agent_id
                    )
                    tx.conn.execute("UPDATE jobs SET step = ? WHERE id = ?", (BEST_RENDER_STEP, job_id))
                    tx.conn.execute("UPDATE jobs SET step = ? WHERE id = ?", (BEST_UPSCALE_STEP, step_id))
                    tx.conn.execute(
                        "INSERT INTO job_needs (job_id, role, needs_job_id) VALUES (?, ?, ?)", (step_id, InputRole.START.value, job_id)
                    )
        return upscale_ids or job_ids

    def _insert_variation(
        self,
        tx: Tx,
        job_id: str,
        generation_id: str,
        variation: int,
        request: JobRequest,
        plan: router.Plan,
        data_class: DataClass,
        seed: int,
        client: ClientKind,
        agent_id: str | None,
    ) -> None:
        """Store one variation's job; an agent's quota and budget count each one, so a refusal stores none of the request."""
        assert plan.route is not None
        state = JobState.AWAITING_APPROVAL if plan.requires_approval else JobState.QUEUED
        if agent_id is not None:  # the token's quota and budget; refused before anything is stored
            agents.check_limits(tx.conn, agent_id, plan.cost_eur, tx.now)
        # The cast as it is now, in the transaction that stores the job: later changes of an entry leave the job alone (#14).
        model = self._require_model(plan.route.model_id)
        trains = request.capability == Capability.LORA_TRAINING
        reference_images = MAX_CAST_REFERENCES if trains else model.reference_images  # a training takes every image (#15)
        cast_snapshot = casting.snapshot(casting.resolve(tx.conn, request.cast), reference_images)
        if not trains and request.cast_loras and model.lora_dir is not None and plan.route.host_id == LOCAL_HOST_ID:
            cast_snapshot = casting.attach_loras(tx.conn, cast_snapshot, model.family)
        tx.conn.execute(
            "INSERT INTO jobs (id, state, priority, capability, data_class, request, route, seed, client, agent_id, eta_seconds, "
            "cost_eur, created_at, generation_id, variation, cast_snapshot) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                job_id,
                state.value,
                request.priority.value,
                request.capability.value,
                data_class.value,
                request.model_dump_json(),
                plan.route.model_dump_json(),
                seed,
                client.value,
                agent_id,
                plan.eta_seconds,
                plan.cost_eur,
                to_iso(tx.now),
                generation_id,
                variation,
                casting.dump(cast_snapshot),
            ),
        )
        if plan.requires_approval:
            tx.conn.execute(
                "INSERT INTO approvals (id, job_id, reason, estimated_cost_eur, host_id, state, created_at) "
                "VALUES (?, ?, ?, ?, ?, 'pending', ?)",
                (
                    uuid4().hex,
                    job_id,
                    f"Runs on {plan.route.host_id}, which is not local; cost above the approval threshold or unknown.",
                    plan.cost_eur,
                    plan.route.host_id,
                    to_iso(tx.now),
                ),
            )
        tx.emit(job_id, EventKind.STATE, {"state": state.value})
        tx.wake_workers = state == JobState.QUEUED

    @staticmethod
    def _agent_id(tx: Tx, name: str) -> str:
        row = tx.conn.execute("SELECT id FROM agents WHERE name = ?", (name,)).fetchone()
        if row is not None:
            return row["id"]
        agent_id = uuid4().hex
        # Only direct calls get here: the API passes the name of a token agent (`authenticate_agent`), whose row exists.
        tx.conn.execute("INSERT INTO agents (id, name, token_hash, created_at) VALUES (?, ?, '', ?)", (agent_id, name, to_iso(tx.now)))
        return agent_id

    def _job_outputs(self, job_ids: list[str]) -> dict[str, list[str]]:
        """Output hashes of the given jobs in completion order; only a completed output has a position."""
        rows = self.db.query(
            "SELECT job_id, position, sha256 FROM job_outputs WHERE position IS NOT NULL AND job_id IN (SELECT value FROM json_each(?))",
            (json.dumps(job_ids),),
        )
        outputs: dict[str, list[str]] = {}
        for row in sorted(rows, key=lambda r: (r["job_id"], r["position"])):
            outputs.setdefault(row["job_id"], []).append(row["sha256"])
        return outputs

    @staticmethod
    def _job(row: sqlite3.Row, outputs: list[str]) -> Job:
        return Job(
            id=row["id"],
            kind=JobKind(row["kind"]),
            generation_id=row["generation_id"],
            variation=row["variation"],
            state=JobState(row["state"]),
            request=JobRequest.model_validate_json(row["request"]),
            route=Route.model_validate_json(row["route"]) if row["route"] else None,
            progress=Progress.model_validate_json(row["progress"]) if row["progress"] else None,
            eta_seconds=row["eta_seconds"],
            client=ClientKind(row["client"]),
            agent=row["agent_name"],
            outputs=outputs if row["state"] == JobState.SUCCEEDED.value else [],
            error=JobError.model_validate_json(row["error"]) if row["error"] else None,
            created_at=from_iso(row["created_at"]),
            started_at=from_iso(row["started_at"]),
            finished_at=from_iso(row["finished_at"]),
            recipe=RecipeRef.model_validate_json(row["recipe"]) if row["recipe"] else None,
            step=row["step"],
        )

    def list_jobs(self, state: JobState | None, cursor: str | None, limit: int, generation_id: str | None = None) -> JobList:
        where: list[str] = []
        params: list[object] = []
        if state is not None:
            where.append("jobs.state = ?")
            params.append(state.value)
        if generation_id is not None:
            where.append("jobs.generation_id = ?")
            params.append(generation_id)
        if cursor:
            created_at, job_id = _decode_cursor(cursor)
            where.append("(jobs.created_at < ? OR (jobs.created_at = ? AND jobs.id < ?))")
            params += [created_at, created_at, job_id]
        sql = _JOB_SELECT + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY jobs.created_at DESC, jobs.id DESC LIMIT ?"
        rows = self.db.query(sql, [*params, limit + 1])
        next_cursor = _encode_cursor(rows[limit - 1]["created_at"], rows[limit - 1]["id"]) if len(rows) > limit else None
        outputs = self._job_outputs([row["id"] for row in rows[:limit]])
        return JobList(items=[self._job(row, outputs.get(row["id"], [])) for row in rows[:limit]], next_cursor=next_cursor)

    def get_job(self, job_id: str) -> Job:
        row = self.db.query_one(_JOB_SELECT + " WHERE jobs.id = ?", (job_id,))
        if row is None:
            raise NotFound(f"Job {job_id} does not exist.")
        return self._job(row, self._job_outputs([job_id]).get(job_id, []))

    def cancel_job(self, job_id: str) -> Job:
        with self._tx() as tx:
            row = tx.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFound(f"Job {job_id} does not exist.")
            state = JobState(row["state"])
            if state in (JobState.QUEUED, JobState.AWAITING_APPROVAL):
                transition(tx, job_id, JobState.CANCELLED, {"reason": "cancelled"}, finished_at=to_iso(tx.now))
            elif state in (JobState.LEASED, JobState.RUNNING):
                if not row["cancel_requested"]:
                    tx.conn.execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (job_id,))
                    tx.emit(job_id, EventKind.LOG, {"message": "Cancel requested; the worker stops the job at its next check."})
            elif state != JobState.CANCELLED:
                raise Conflict(f"Job {job_id} already {state.value}, so it cannot be cancelled.")
        return self.get_job(job_id)

    def cancel_generation(self, generation_id: str) -> JobList:
        """Cancel every job of the generation that has not ended; the ended ones stay as they are. Its jobs in order."""
        rows = self.db.query("SELECT id, state FROM jobs WHERE generation_id = ? ORDER BY variation", (generation_id,))
        if not rows:
            raise NotFound(f"Generation {generation_id} does not exist.")
        for row in rows:
            if row["state"] in _UNFINISHED_STATES:
                try:
                    self.cancel_job(row["id"])
                except Conflict:  # it ended meanwhile
                    pass
        outputs = self._job_outputs([row["id"] for row in rows])
        jobs = self.db.query(_JOB_SELECT + " WHERE jobs.generation_id = ? ORDER BY jobs.variation", (generation_id,))
        return JobList(items=[self._job(row, outputs.get(row["id"], [])) for row in jobs])

    def job_preview(self, job_id: str) -> JobPreview:
        kept = self.event_log.kept_previews(job_id)
        data = kept[-1].data if kept else {}
        if not isinstance(data.get("media_type"), str) or not isinstance(data.get("data_base64"), str):
            if self.db.query_one("SELECT 1 FROM jobs WHERE id = ?", (job_id,)) is None:
                raise NotFound(f"Job {job_id} does not exist.")
            raise NotFound(f"Job {job_id} has no preview: it is not running or has not sent one yet.")
        return JobPreview(media_type=data["media_type"], data_base64=data["data_base64"])

    def events(self, job_id: str | None, after: str | None) -> AsyncGenerator[JobEvent | SystemEvent, None]:
        return self.event_log.stream(job_id, after)

    # ------------------------------------------------------------------ assets

    def stage_upload(self) -> BlobWriter:
        return self.blobs.writer()

    def add_asset(
        self, upload: StagedBlob, media_type: str, data_class: DataClass, client: ClientKind | None = None, agent: str | None = None
    ) -> Asset:
        now = self.clock()
        with self.db.transaction() as conn:
            # Placed under the database's lock, so a deletion of the same bytes cannot remove the file before it is recorded.
            sha256 = self.blobs.place(upload)
            resolution = media_resolution(self.blobs.path(sha256), media_type)
            provenance = input_provenance(sha256, media_type, upload.size_bytes, now, client, agent, resolution)
            row = record_asset(conn, provenance, data_class, None, now)
        return asset_from_row(row)

    def list_assets(self, cursor: str | None, limit: int, query: LibraryQuery | None = None) -> AssetList:
        """A page of the Library, newest first, narrowed by `query` (#141), with the whole Library's totals."""
        query = query or LibraryQuery()
        totals = self.db.query_one("SELECT COUNT(*) AS count, COALESCE(SUM(size_bytes), 0) AS size FROM assets")
        library = LibraryTotals(count=totals["count"], size_bytes=totals["size"])
        where: list[str] = []
        params: list[object] = []
        if query.cast:  # the entry's reference images and the assets whose provenance names the entry (#14)
            where.append(
                "(EXISTS (SELECT 1 FROM cast_references WHERE cast_references.cast_id = ? AND cast_references.sha256 = assets.sha256) "
                "OR EXISTS (SELECT 1 FROM json_each(assets.provenance, '$.cast') WHERE json_extract(json_each.value, '$.id') = ?))"
            )
            params.extend([query.cast, query.cast])
        if query.preset:  # a preset is a recipe (#13): the assets whose provenance names it
            where.append("json_extract(provenance, '$.recipe.id') = ?")
            params.append(query.preset)
        if query.text:
            match = _fts_match(query.text)
            if match is None:
                return AssetList(items=[], totals=library)
            where.append("sha256 IN (SELECT sha256 FROM assets_fts WHERE assets_fts MATCH ?)")
            params.append(match)
        if query.media is not None:
            where.append("media_type LIKE ?")
            params.append(f"{query.media.value}/%")
        if query.made_by == HUMAN:
            where.append("COALESCE(json_extract(provenance, '$.client.kind'), 'ui') = 'ui'")
        elif query.made_by:
            where.append("json_extract(provenance, '$.client.agent') = ?")
            params.append(query.made_by)
        if query.data_class is not None:
            where.append("data_class = ?")
            params.append(query.data_class.value)
        if query.favourite:
            where.append("favourite = 1")
        if cursor:
            created_at, sha256 = _decode_cursor(cursor)
            where.append("(created_at < ? OR (created_at = ? AND sha256 < ?))")
            params += [created_at, created_at, sha256]
        # Fixed clauses only; every value is a bound parameter.
        filters = " WHERE " + " AND ".join(where) if where else ""
        sql = f"SELECT * FROM assets{filters} ORDER BY created_at DESC, sha256 DESC LIMIT ?"  # noqa: S608
        rows = self.db.query(sql, [*params, limit + 1])
        next_cursor = _encode_cursor(rows[limit - 1]["created_at"], rows[limit - 1]["sha256"]) if len(rows) > limit else None
        return AssetList(items=[asset_from_row(row) for row in rows[:limit]], next_cursor=next_cursor, totals=library)

    def update_asset(self, sha256: str, patch: AssetPatch) -> Asset:
        """Mark or unmark the asset as a favourite."""
        with self.db.transaction() as conn:
            if conn.execute("SELECT 1 FROM assets WHERE sha256 = ?", (sha256,)).fetchone() is None:
                raise NotFound(f"Asset {sha256} does not exist.")
            if patch.favourite is not None:
                conn.execute("UPDATE assets SET favourite = ? WHERE sha256 = ?", (int(patch.favourite), sha256))
        return self.get_asset(sha256)

    def poster_path(self, sha256: str) -> Path:
        row = self.db.query_one("SELECT poster_sha256 FROM assets WHERE sha256 = ?", (sha256,))
        if row is None:
            raise NotFound(f"Asset {sha256} does not exist.")
        if row["poster_sha256"] is None or not self.blobs.exists(row["poster_sha256"]):
            raise NotFound(f"Asset {sha256} has no poster frame (yet).")
        return self.blobs.path(row["poster_sha256"])

    def make_posters(self, batch: int = posters.BATCH) -> int:
        """Make the poster frames of videos that have none, newest first; returns how many were made. Without the engine's
        ffmpeg (engine not ready) nothing happens and the videos stay pending; a file ffmpeg cannot read keeps the reason."""
        with self._poster_lock:
            rows = self.db.query(
                "SELECT sha256 FROM assets WHERE media_type LIKE 'video/%' AND poster_sha256 IS NULL AND poster_error IS NULL "
                "ORDER BY created_at DESC, sha256 DESC LIMIT ?",
                (batch,),
            )
            made = 0
            for row in rows:
                sha256 = row["sha256"]
                if not self.blobs.exists(sha256):
                    continue
                try:
                    data = self._poster_maker(self.blobs.path(sha256))
                except posters.PosterError as exc:
                    self.db.execute("UPDATE assets SET poster_error = ? WHERE sha256 = ?", (str(exc), sha256))
                    log.warning("No poster frame for asset %s: %s", sha256, exc)
                    continue
                if data is None:
                    break
                writer = self.blobs.writer()
                try:
                    writer.write(data)
                    staged = writer.finish()
                    with self.db.transaction() as conn:
                        if conn.execute("SELECT 1 FROM assets WHERE sha256 = ?", (sha256,)).fetchone() is None:
                            continue  # deleted meanwhile; the writer's file goes below
                        poster = self.blobs.place(staged)
                        conn.execute("UPDATE assets SET poster_sha256 = ? WHERE sha256 = ? AND poster_sha256 IS NULL", (poster, sha256))
                    made += 1
                finally:
                    writer.discard()  # no-op once placed
            return made

    def _engine_poster(self, video: Path) -> bytes | None:
        """The default poster maker: the ffmpeg `FfmpegTool` finds, or None while there is none."""
        ffmpeg = self.ffmpeg.path()
        return None if ffmpeg is None else posters.ffmpeg_poster(ffmpeg, video)

    def _engine_last_frame(self, video: Path) -> bytes | None:
        """The default last frame maker, like `_engine_poster`."""
        ffmpeg = self.ffmpeg.path()
        return None if ffmpeg is None else posters.ffmpeg_last_frame(ffmpeg, video)

    def _posters_soon(self) -> None:
        """Make posters in the background, so a worker's completion does not wait for ffmpeg."""
        if self._closed:
            return
        threading.Thread(target=self._make_posters_logged, name="posters", daemon=True).start()

    def _make_posters_logged(self) -> None:
        try:
            self.make_posters()
        except (sqlite3.Error, OSError):
            log.exception("Making poster frames failed")

    def get_asset(self, sha256: str) -> Asset:
        row = self.db.query_one("SELECT * FROM assets WHERE sha256 = ?", (sha256,))
        if row is None:
            raise NotFound(f"Asset {sha256} does not exist.")
        return asset_from_row(row)

    def remix_request(self, sha256: str) -> JobRequest:
        """The request that made the asset, ready to submit again: same prompt, inputs with their roles, tier, aspect and
        parameters, one variation and a new seed (the seed left open). Refused for an asset no job of this core made.

        It names the model and quantization that made the asset while both are still in the registry and installed on
        the local host, so a remix does not move to another model or quantization because another one is loaded now
        (#170); otherwise it keeps the request's own choice and the router picks again."""
        asset = self.get_asset(sha256)
        row = self.db.query_one("SELECT request FROM jobs WHERE id = ?", (asset.provenance.job_id,)) if asset.provenance.job_id else None
        if row is None:
            raise Conflict(
                "This asset was not made by a job here (an upload, or its job record is gone), so there is no request to remix; "
                "use it as a start image instead.",
                code="not_generated",
            )
        request = JobRequest.model_validate_json(row["request"])
        params = request.params.model_copy(update={"seed": None})
        update: dict[str, Any] = {"params": params, "count": 1}
        made = asset.provenance.model
        model = self.registry.get(made.id) if made is not None else None
        if (
            made is not None
            and model is not None
            and any(q.id == made.quant for q in model.quantizations)
            and (made.id, made.quant) in self.models.installed()
        ):
            update |= {"model": made.id, "quant": made.quant}
        return request.model_copy(update=update)

    def asset_path(self, sha256: str) -> Path:
        if not self.blobs.exists(sha256):
            raise NotFound(f"The file of asset {sha256} is missing from the asset store.")
        return self.blobs.path(sha256)

    def delete_asset(self, sha256: str) -> None:
        """Delete an asset's record, its file and the job output records of it; see `CoreService.delete_asset`.

        A file the OS refuses to delete rolls the records back, so record and file go together. The deletion then tries
        again, outside the transaction, for about a second before it gives up with a conflict.
        """
        for attempt in range(1, ASSET_DELETE_ATTEMPTS + 1):
            try:
                self._delete_asset(sha256)
                return
            except _FileInUse as exc:
                if attempt == ASSET_DELETE_ATTEMPTS:
                    log.warning("Did not delete asset %s: its file stayed open (%s)", sha256, exc.__cause__)
                    raise Conflict(
                        "The file of this asset is still open, for example in a player in another tab, so it was not deleted. "
                        "Close it and try again."
                    ) from exc
            time.sleep(ASSET_DELETE_RETRY_S)

    def _delete_asset(self, sha256: str) -> None:
        with self.db.transaction() as conn:
            if conn.execute("SELECT 1 FROM assets WHERE sha256 = ?", (sha256,)).fetchone() is None:
                raise NotFound(f"Asset {sha256} does not exist.")
            job = conn.execute(
                "SELECT id, state FROM jobs WHERE state IN (?, ?, ?, ?) "
                "AND EXISTS (SELECT 1 FROM json_each(jobs.request, '$.inputs') WHERE json_extract(json_each.value, '$.sha256') = ?) "
                "ORDER BY created_at LIMIT 1",
                (*_UNFINISHED_STATES, sha256),
            ).fetchone()
            if job is not None:
                raise Conflict(
                    f"This asset is an input of job {job['id']}, which is still {_STATE_WORDS[job['state']]}, so it was not deleted. "
                    "Delete it once that job has ended."
                )
            entry = conn.execute(
                "SELECT name FROM cast_entries WHERE id IN (SELECT cast_id FROM cast_references WHERE sha256 = ?) ORDER BY name LIMIT 1",
                (sha256,),
            ).fetchone()
            if entry is not None:
                raise Conflict(
                    f"This image is a reference image of the cast entry {entry['name']}, so it was not deleted. "
                    "Remove it from that entry first.",
                    code="cast_reference",
                )
            job = conn.execute(
                "SELECT id, state FROM jobs WHERE state IN (?, ?, ?, ?) AND EXISTS (SELECT 1 FROM json_each(jobs.cast_snapshot) AS entry, "
                "json_each(entry.value, '$.references') AS ref WHERE ref.value = ?) ORDER BY created_at LIMIT 1",
                (*_UNFINISHED_STATES, sha256),
            ).fetchone()
            if job is not None:
                raise Conflict(
                    f"This image is a cast reference of job {job['id']}, which is still {_STATE_WORDS[job['state']]}, so it was not "
                    "deleted. Delete it once that job has ended."
                )
            # Jobs keep their state and events. An upload of a job that still runs stays: that job records it at completion.
            conn.execute(
                "DELETE FROM job_outputs WHERE sha256 = ? AND job_id NOT IN (SELECT id FROM jobs WHERE state IN (?, ?))",
                (sha256, *ACTIVE_STATES),
            )
            # Assets made from it keep their provenance; only the link rows naming it as a parent go (its own ones cascade).
            conn.execute("DELETE FROM asset_parents WHERE parent_sha256 = ?", (sha256,))
            frames = conn.execute("SELECT poster_sha256, last_frame_sha256 FROM assets WHERE sha256 = ?", (sha256,)).fetchone()
            conn.execute("DELETE FROM assets WHERE sha256 = ?", (sha256,))
            for kind, frame in (("poster", frames["poster_sha256"]), ("last", frames["last_frame_sha256"])):
                if frame is None or _blob_named(conn, frame):
                    continue
                try:
                    self.blobs.remove(frame)
                except OSError:
                    log.warning("The %s frame of asset %s could not be deleted; it stays as an unused file.", kind, sha256)
            # The same bytes may also be another clip's poster or last frame; they stay for it.
            if conn.execute("SELECT 1 FROM job_outputs WHERE sha256 = ?", (sha256,)).fetchone() is None and not _blob_named(conn, sha256):
                try:
                    self.blobs.remove(sha256)  # last, under the database's lock: no upload of these bytes interleaves
                except PermissionError as exc:
                    raise _FileInUse from exc

    def _drop_unrecorded_outputs(self, conn: sqlite3.Connection, job_id: str) -> None:
        """Drop the uploads of a job that failed or was cancelled that no asset records, and each file no other job's upload
        names, so a file a deletion left to that job does not stay without a record (#109).

        Uploads of bytes an asset records stay, and so does that file. A file the OS refuses to delete is logged and stays,
        as the job's end must not be rolled back for it.
        """
        rows = conn.execute(
            "SELECT DISTINCT sha256 FROM job_outputs WHERE job_id = ? AND sha256 NOT IN (SELECT sha256 FROM assets)", (job_id,)
        ).fetchall()
        for row in rows:
            sha256 = row["sha256"]
            conn.execute("DELETE FROM job_outputs WHERE job_id = ? AND sha256 = ?", (job_id, sha256))
            if conn.execute("SELECT 1 FROM job_outputs WHERE sha256 = ?", (sha256,)).fetchone() is not None:
                continue  # another job's upload of the same bytes; that job records or drops it
            try:
                self.blobs.remove(sha256)  # under the database's lock, like `_delete_asset`
            except OSError as exc:
                log.warning("Did not delete the file %s that job %s uploaded and did not record: %s", sha256, job_id, exc)

    # ------------------------------------------------------------------ hosts, approvals, libraries

    def _worker_health(self) -> dict[str, WorkerHealth]:
        """Per host, the health its most recently seen worker reported, among workers registered since this start.

        Rows of earlier starts stay in the database. On the local host the supervisor's view of the process
        wins while the process is starting or down, or runs but has not registered yet.
        """
        cutoff = to_iso(self.clock() - timedelta(seconds=WORKER_STALE_SECONDS))
        rows = self.db.query(
            "SELECT host_id, health, registered_at FROM workers WHERE last_seen_at >= ? AND registered_at >= ? "
            "ORDER BY last_seen_at, registered_at",
            (cutoff, to_iso(self.started_at)),
        )
        latest = {row["host_id"]: row for row in rows}  # ascending order: the last row of a host wins
        health = {host_id: WorkerHealth.model_validate_json(row["health"]) for host_id, row in latest.items()}
        for supervisor in self._supervisors():  # the first local worker that is not up and registered speaks for the host
            status = supervisor.status()
            local = latest.get(LOCAL_HOST_ID)
            if status.state != "running":
                health[LOCAL_HOST_ID] = WorkerHealth(state="starting" if status.state == "starting" else "failed", detail=status.detail)
                break
            if local is None or (status.since is not None and from_iso(local["registered_at"]) < status.since):
                health[LOCAL_HOST_ID] = WorkerHealth(state="starting", detail="The worker process runs and has not registered yet.")
                break
        return health

    def list_hosts(self) -> HostList:
        online = {w.host_id for w in self._online_workers()}
        worker_health = self._worker_health()
        last_seen = {
            row["host_id"]: row["seen"] for row in self.db.query("SELECT host_id, MAX(last_seen_at) AS seen FROM workers GROUP BY host_id")
        }
        variants = {row["id"]: row["text_encoder_variant"] for row in self.db.query("SELECT id, text_encoder_variant FROM hosts")}
        items = []
        for host in self._hosts():
            items.append(
                Host(
                    id=host.id,
                    name=host.name,
                    kind=host.kind,
                    allowed_data_classes=sorted(host.allowed_data_classes, key=list(DataClass).index),
                    online=host.kind == HostKind.LOCAL or host.id in online,
                    last_seen_at=from_iso(last_seen.get(host.id)),
                    hardware=self._stored_hardware(host.id),
                    worker_health=worker_health.get(host.id),
                    text_encoder_variant=variants.get(host.id),
                    text_encoder_switch=self._switch if host.id == LOCAL_HOST_ID else None,
                )
            )
        return HostList(items=items)

    def update_host(self, host_id: str, patch: HostPatch) -> None:
        """Check a text encoder variant switch (refusals raise here), then run it in the background.

        The switch installs the variant's files, stores the variant, rewrites WanGP's `text_encoder_quantization`,
        restarts the local worker and then removes the previous variant's files. Only the local host has a model store.
        """
        if self.db.query_one("SELECT 1 FROM hosts WHERE id = ? AND revoked_at IS NULL", (host_id,)) is None:
            raise NotFound(f"Host {host_id} is not enrolled.")
        variant = patch.text_encoder_variant
        if variant is None:
            return
        if host_id != LOCAL_HOST_ID:
            raise Conflict(f"Host {host_id} has no model store of this core yet, so its text encoder cannot be switched.")
        try:
            switch = self.models.prepare_switch(variant)
        except ModelStoreError as exc:
            raise _store_refusal(exc) from None
        self._switch = TextEncoderSwitch(variant=switch.variant)
        self._in_background(f"switch the text encoder to {variant}", lambda: self._run_switch(switch))

    def add_host(self) -> None:
        raise NotImplementedFeature("Adding hosts", "phase 4")

    def list_approvals(self) -> ApprovalList:
        rows = self.db.query(
            "SELECT approvals.*, jobs.data_class FROM approvals JOIN jobs ON jobs.id = approvals.job_id ORDER BY approvals.created_at DESC"
        )
        return ApprovalList(
            items=[
                Approval(
                    id=row["id"],
                    job_id=row["job_id"],
                    reason=row["reason"],
                    estimated_cost_eur=row["estimated_cost_eur"],
                    data_class=DataClass(row["data_class"]),
                    host_id=row["host_id"],
                    state=row["state"],
                    created_at=from_iso(row["created_at"]),
                    decided_at=from_iso(row["decided_at"]),
                )
                for row in rows
            ]
        )

    def decide_approval(self, approval_id: str, approve: bool) -> None:
        raise NotImplementedFeature("Approval decisions", "phase 4")

    def list_recipes(self) -> RecipeList:
        """The bundled recipes and the valid shared ones in the data folder's `recipes`, by id and version (#12)."""
        return RecipeList(items=[entry.recipe.summary(entry.bundled) for entry in self.recipes.all()])

    def list_cast(self) -> CastList:
        with self.db.transaction() as conn:
            return CastList(items=[self._with_lora_models(entry) for entry in casting.list_entries(conn)])

    def get_cast(self, cast_id: str) -> CastSummary:
        with self.db.transaction() as conn:
            return self._with_lora_models(casting.get(conn, cast_id))

    def cast_consent_text(self) -> CastConsentText:
        return casting.consent_text()

    def create_cast(self, spec: CastCreate) -> CastSummary:
        with self.db.transaction() as conn:
            return casting.create(conn, spec, self.clock())

    def update_cast(self, cast_id: str, patch: CastPatch) -> CastSummary:
        with self.db.transaction() as conn:
            return casting.update(conn, cast_id, patch, self.clock())

    def _with_lora_models(self, summary: CastSummary) -> CastSummary:
        loras = [
            lora.model_copy(update={"models": [m.id for m in self.registry.all() if m.family == lora.family and m.lora_dir is not None]})
            for lora in summary.loras
        ]
        return summary.model_copy(update={"loras": loras})

    def delete_cast(self, cast_id: str) -> None:
        """Delete the entry; its trained LoRAs go with it, files included (#15)."""
        with self.db.transaction() as conn:
            paths = casting.lora_paths(conn, cast_id)
            casting.delete(conn, cast_id, self.clock())
        self._remove_store_files(paths)

    def delete_cast_lora(self, cast_id: str, lora_id: str) -> None:
        """Delete one trained LoRA of an entry with its file (#15); a queued job that applies it runs without it."""
        with self.db.transaction() as conn:
            path = casting.delete_lora(conn, cast_id, lora_id)
            still_named = conn.execute("SELECT 1 FROM cast_loras WHERE path = ?", (path,)).fetchone() is not None
        if not still_named:
            self._remove_store_files([path])

    def check_likeness(self, cast_id: str, spec: LikenessRequest) -> Job:
        """Queue a likeness check (#14): the local vision-language model rates how closely each candidate image shows the
        entry, compared with its first reference images. Only local, as it carries the entry's photos; a hint for the
        person curating the entry, who decides."""
        choice = self._scorer_choice()
        if choice is None:
            raise Conflict(
                "A likeness check needs the local vision-language model: install Qwen3.5 under Models, "
                "so that the llama.cpp engine can rate the images."
            )
        model, quant, _, _ = choice
        with self.db.transaction() as conn:
            entry = casting.get(conn, cast_id)
        if not entry.references:
            raise Invalid(f"{entry.name} has no reference photo to compare with.")
        for sha256 in spec.candidates:
            row = self.db.query_one("SELECT media_type FROM assets WHERE sha256 = ?", (sha256,))
            if row is None:
                raise NotFound(f"Asset {sha256} does not exist.")
            if not row["media_type"].startswith("image/"):
                raise Invalid(f"Asset {sha256} is no image ({row['media_type']}); a likeness check rates images only.")
        request = JobRequest(
            capability=Capability.UNDERSTAND,
            prompt=f"Likeness of {entry.name}",
            inputs=[JobInput(sha256=sha256, role=InputRole.CANDIDATE) for sha256 in spec.candidates],
            cast=[cast_id],
            priority=Priority.INTERACTIVE,
            data_class=entry.data_class,
        )
        data_class = self._data_class(request)
        route = Route(
            model_id=model.id,
            quant=quant.id,
            host_id=LOCAL_HOST_ID,
            engine=LLAMACPP,
            reasons=[f"likeness: {model.name} {quant.id} rates {len(spec.candidates)} image(s) on {LOCAL_HOST_ID}"],
        )
        job_id = uuid4().hex
        with self._tx() as tx:
            snapshot = casting.snapshot(casting.resolve(tx.conn, [cast_id]), LIKENESS_REFERENCES)
            tx.conn.execute(
                "INSERT INTO jobs (id, kind, state, priority, capability, data_class, request, route, seed, client, created_at, "
                "generation_id, cast_snapshot) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    JobKind.GENERATION.value,
                    JobState.QUEUED.value,
                    request.priority.value,
                    request.capability.value,
                    data_class.value,
                    request.model_dump_json(),
                    route.model_dump_json(),
                    0,
                    ClientKind.UI.value,
                    to_iso(tx.now),
                    job_id,
                    casting.dump(snapshot),
                ),
            )
            tx.emit(job_id, EventKind.STATE, {"state": JobState.QUEUED.value})
            tx.wake_workers = True
        return self.get_job(job_id)

    def _complete_likeness(self, worker_id: str, job_id: str, completion: JobCompletion) -> None:
        if completion.likeness is None or completion.outputs or completion.measurements is not None:
            raise Invalid("A likeness check completes with likeness scores only.")
        with self._tx() as tx:
            row = self._active_job(tx.conn, worker_id, job_id, completion.lease_id)
            request = JobRequest.model_validate_json(row["request"])
            candidates = [item.sha256 for item in request.inputs if item.role == InputRole.CANDIDATE]
            if len(completion.likeness) != len(candidates):
                raise Invalid(f"The job rates {len(candidates)} image(s); the completion has {len(completion.likeness)} score(s).")
            worker = self._worker_record(tx.conn, worker_id)
            entries = casting.load(row["cast_snapshot"])
            references = casting.reference_hashes(entries, LIKENESS_REFERENCES)
            entry = entries[0] if entries else None
            scorer = worker.scorer or "unknown"
            alive = entry is not None and tx.conn.execute("SELECT 1 FROM cast_entries WHERE id = ?", (entry.id,)).fetchone() is not None
            if alive and entry is not None:
                for sha256, score in zip(candidates, completion.likeness, strict=True):
                    tx.conn.execute(
                        "INSERT INTO cast_likeness (cast_id, sha256, score, cast_version, refs, scorer, job_id, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (entry.id, sha256, score, entry.version, json.dumps(references), scorer, job_id, to_iso(tx.now)),
                    )
            transition(
                tx,
                job_id,
                JobState.SUCCEEDED,
                {"likeness": list(completion.likeness)},
                finished_at=to_iso(tx.now),
                lease_id=None,
                lease_expires_at=None,
            )

    def cast_likeness(self, cast_id: str) -> LikenessList:
        """The latest likeness score of each image rated against the entry (#14)."""
        with self.db.transaction() as conn:
            casting.get(conn, cast_id)  # NotFound for an unknown entry
            rows = conn.execute(
                "SELECT * FROM cast_likeness WHERE id IN (SELECT MAX(id) FROM cast_likeness WHERE cast_id = ? GROUP BY sha256) "
                "ORDER BY score DESC, id",
                (cast_id,),
            ).fetchall()
        return LikenessList(
            items=[
                LikenessScore(
                    sha256=row["sha256"],
                    score=row["score"],
                    cast_version=row["cast_version"],
                    references=json.loads(row["refs"]),
                    scorer=row["scorer"],
                    job_id=row["job_id"],
                    created_at=from_iso(row["created_at"]),
                )
                for row in rows
            ]
        )

    def _remove_store_files(self, paths: Iterable[str]) -> None:
        for path in paths:
            try:
                store_path(self.models.root, path).unlink(missing_ok=True)
            except (OSError, ModelStoreError) as exc:
                log.warning("Could not delete the trained LoRA %s (%s).", path, getattr(exc, "message", exc))

    def _recipe_usage(self) -> dict[tuple[str, int], int]:
        """How many runs (generations) used each recipe version on this core."""
        return {
            (row["recipe_id"], row["version"]): row["runs"]
            for row in self.db.query(
                "SELECT json_extract(recipe, '$.id') AS recipe_id, json_extract(recipe, '$.version') AS version, "
                "COUNT(DISTINCT generation_id) AS runs FROM jobs WHERE recipe IS NOT NULL GROUP BY recipe_id, version"
            )
        }

    def _newest_recipes(self) -> list[Entry]:
        """The newest version of each recipe; an earlier one stays for remixes of its outputs, not as a tile or card."""
        entries = self.recipes.all()
        newest = {entry.recipe.id: entry.recipe.version for entry in entries}  # all() sorts by id, version
        return [entry for entry in entries if entry.recipe.version == newest[entry.recipe.id]]

    def _local_models(self) -> set[tuple[str, str]]:
        """The quantizations installed here and not measured as unable to run."""
        wont_run = {
            (row.model_id, row.quant)
            for row in self._calibration_rows()
            if row.host_id == LOCAL_HOST_ID and row.status == CalibrationStatus.WONT_RUN
        }
        return {key for key in self.models.installed() if key not in wont_run}

    def _step_models(self, step: RecipeStep) -> list[str]:
        """The registry models a recipe step runs with: its capability, its pin, the family of every LoRA it names, and an
        end frame where it takes one."""
        loras = [self.registry.lora(lora.id) for lora in step.loras]
        needs_end = any(item.role == InputRole.END for item in step.inputs)
        return [
            model.id
            for model in self.registry.all()
            if step.capability in model.capabilities
            and (step.model is None or model.id == step.model)
            and all(lora is not None and lora.family == model.family for lora in loras)
            and (not needs_end or model.end_frame)
        ]

    def list_presets(self) -> PresetList:
        """The newest version of each recipe marked as a preset (#13), with the models it runs with and whether it runs here."""
        local_models = self._local_models()
        installed_loras = self.models.installed_loras()
        usage = self._recipe_usage()
        items = []
        for entry in self._newest_recipes():
            recipe = entry.recipe
            if recipe.preset is None:
                continue
            step = recipe.steps[0]
            models = self._step_models(step)
            local = any(model_id in models for model_id, _ in local_models)
            params = recipe.step_params(step, recipe.values({}))
            items.append(
                PresetSummary(
                    id=recipe.id,
                    name=recipe.name,
                    recipe=RecipeRef(id=recipe.id, version=recipe.version),
                    duration_s=params.duration_s,
                    fps=params.fps,
                    description=recipe.description,
                    category=recipe.preset.category,
                    icon=recipe.preset.icon,
                    capability=step.capability,
                    needs_start_frame=InputRole.START in recipe.request_inputs,
                    models=models,
                    loras=[lora.id for lora in step.loras],
                    model_here=local,
                    runs_here=local and all(lora.id in installed_loras for lora in step.loras),
                    usage_count=usage.get((recipe.id, recipe.version), 0),
                    bundled=entry.bundled,
                )
            )
        return PresetList(items=items)

    def list_apps(self) -> AppList:
        """The newest version of each recipe marked as an app (#150): its typed inputs and output, and whether every step
        has a model here. An app runs as its recipe does (`POST /jobs` with `recipe`)."""
        local_models = self._local_models()
        installed_loras = self.models.installed_loras()
        usage = self._recipe_usage()
        items = []
        for entry in self._newest_recipes():
            recipe = entry.recipe
            if recipe.app is None:
                continue
            missing: list[Capability] = []
            loras_here = True
            for step in recipe.steps:
                models = self._step_models(step)
                if not any(model_id in models for model_id, _ in local_models) and step.capability not in missing:
                    missing.append(step.capability)
                loras_here = loras_here and all(lora.id in installed_loras for lora in step.loras)
            prompt, inputs, parameters, output = recipe.app_parts()
            summary = recipe.summary(entry.bundled)
            output_step = recipe.output_step
            items.append(
                AppSummary(
                    id=recipe.id,
                    name=recipe.name,
                    recipe=RecipeRef(id=recipe.id, version=recipe.version),
                    description=recipe.description,
                    category=recipe.app.category,
                    icon=recipe.app.icon,
                    featured=recipe.app.featured,
                    capability=output_step.capability,
                    prompt=prompt,
                    inputs=inputs,
                    parameters=parameters,
                    output=output,
                    steps=summary.steps,
                    duration_s=recipe.step_params(output_step, recipe.values({})).duration_s,
                    runs_here=not missing and loras_here,
                    missing=missing,
                    usage_count=usage.get((recipe.id, recipe.version), 0),
                    bundled=entry.bundled,
                )
            )
        items.sort(key=lambda item: (not item.featured, item.name.lower()))
        return AppList(items=items)

    def recipe_file(self, recipe_id: str, version: int) -> str:
        """A recipe's file as stored (an export, #13): a data file that names LoRAs and models by registry id only."""
        entry = self.recipes.entry(recipe_id, version)
        if entry is None:
            raise NotFound(f"Recipe {recipe_id} version {version} does not exist; GET /recipes lists the recipes.")
        return entry.text

    def import_recipe(self, text: str) -> RecipeImported:
        """Store a recipe or preset file in the data folder's `recipes` (#13); refused when invalid or when it exists."""
        try:
            entry, name = self.recipes.add(text)
        except RecipeError as exc:
            raise Invalid(f"This is not a valid recipe file: {exc}.") from None
        except FileExistsError as exc:
            raise Conflict(str(exc), code="recipe_exists") from None
        return RecipeImported(recipe=entry.recipe.summary(False), file=name)

    # ------------------------------------------------------------------ worker protocol

    def register_worker(self, registration: WorkerRegistration, enrollment_token: str) -> WorkerRegistered:
        if not hmac.compare_digest(enrollment_token.encode(), self.enrollment_token.encode()):
            raise Unauthorized("The enrollment token is not valid for this core start.")
        host = self.db.query_one("SELECT id FROM hosts WHERE id = ? AND revoked_at IS NULL", (registration.host_id,))
        if host is None:
            raise Invalid(f"Host {registration.host_id} is not enrolled.")
        token = secrets.token_urlsafe(32)
        worker_id = uuid4().hex
        now = to_iso(self.clock())
        self.db.execute(
            "INSERT INTO workers (id, host_id, engine, engine_version, models, health, token_hash, registered_at, last_seen_at, scorer) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                worker_id,
                registration.host_id,
                registration.engine,
                registration.engine_version,
                json.dumps(registration.models),
                registration.health.model_dump_json(),
                _token_hash(token),
                now,
                now,
                registration.scorer,
            ),
        )
        log.info("Worker %s registered for %s on %s", worker_id, registration.engine, registration.host_id)
        if registration.host_id == LOCAL_HOST_ID:
            self._local_worker_registered()
        return WorkerRegistered(worker_id=worker_id, token=token, poll_seconds=WORKER_POLL_SECONDS)

    def authenticate_worker(self, token: str) -> str:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT id FROM workers WHERE token_hash = ?", (_token_hash(token),)).fetchone()
            if row is None:
                raise Unauthorized("Unknown worker token.")
            conn.execute("UPDATE workers SET last_seen_at = ? WHERE id = ?", (to_iso(self.clock()), row["id"]))
        return row["id"]

    def heartbeat(self, worker_id: str, heartbeat: Heartbeat) -> HeartbeatAck:
        with self._tx() as tx:
            tx.conn.execute(
                "UPDATE workers SET health = ?, last_seen_at = ? WHERE id = ?",
                (heartbeat.health.model_dump_json(), to_iso(tx.now), worker_id),
            )
            self.scheduler.extend(tx, worker_id)
            rows = tx.conn.execute(
                "SELECT id FROM jobs WHERE worker_id = ? AND state IN (?, ?) AND cancel_requested = 1", (worker_id, *ACTIVE_STATES)
            ).fetchall()
            preempt = self.scheduler.preemptions(tx, self._worker_record(tx.conn, worker_id))
            self._note_preemptions(tx, preempt)
            busy = self._has_active_job(tx.conn, worker_id)
            self._note_holding(tx, worker_id, heartbeat.health.loaded_model is not None, busy)
            # Asked while it still reports a model and runs no job; a heartbeat without a model is the confirmation.
            release = heartbeat.health.loaded_model is not None and worker_id in self._release_asked and not busy
        return HeartbeatAck(cancel=[row["id"] for row in rows], preempt=preempt, release=release)

    @staticmethod
    def _has_active_job(conn: sqlite3.Connection, worker_id: str) -> bool:
        row = conn.execute("SELECT 1 FROM jobs WHERE worker_id = ? AND state IN (?, ?)", (worker_id, *ACTIVE_STATES)).fetchone()
        return row is not None

    def _note_holding(self, tx: Tx, worker_id: str, reports_model: bool, busy: bool) -> None:
        """Update, once committed, whether a worker holds its host's GPU from what it reported (heartbeat, lease request).

        A report of a model marks it; only a report of no model while it runs no job clears it. A worker also holds from
        the moment it leases a job (`_try_lease`), so a short job that ends before any heartbeat reported its model still
        counts. A cleared mark that answers a release request wakes the waiting long-polls, so the hand-over is quick.
        """
        if reports_model:
            tx.after_commit.append(lambda: self._holding.add(worker_id))
        elif not busy:
            if worker_id in self._release_asked:
                tx.wake_workers = True
            tx.after_commit.append(lambda: self._holding.discard(worker_id))

    def _gpu_workers(self, tx: Tx, host_id: str) -> dict[str, tuple[str, bool]]:
        """The workers of a host that may hold its GPU, each with its engine and whether it holds the GPU now.

        Only workers seen within `WORKER_STALE_SECONDS` and not retired by a restart count (a retired worker's process ends,
        which frees its memory), and of each engine only the newest registration: an older one of the same engine is a
        process that crashed or was restarted, so its last report must not block its replacement. A worker holds the GPU
        while it runs a job or since it leased or reported a model, until it reported none while idle (`_note_holding`).
        """
        cutoff = to_iso(tx.now - timedelta(seconds=WORKER_STALE_SECONDS))
        rows = tx.conn.execute(
            "SELECT id, engine FROM workers WHERE host_id = ? AND last_seen_at >= ? ORDER BY registered_at, rowid", (host_id, cutoff)
        ).fetchall()
        newest = {row["engine"]: row["id"] for row in rows if row["id"] not in self._retired}
        return {
            worker_id: (engine, worker_id in self._holding or self._has_active_job(tx.conn, worker_id))
            for engine, worker_id in newest.items()
        }

    def _gpu_turn(self, tx: Tx, worker: WorkerRecord) -> bool:
        """Whether the worker may lease now with respect to its host's GPU (#170): one engine process holds it at a time.

        Another engine's worker on the host that holds the GPU (`_gpu_workers`) blocks the lease. When this worker has a job
        to lease, the core asks each idle holder to release its model (`HeartbeatAck.release`); it confirms with a heartbeat
        that reports no model, and this worker's next lease request gets the job. A holder that runs a job is never asked:
        it is asked once the job ended. Nor is it asked for a batch job while it has an interactive job of its own to run.
        A worker asked to release leases nothing until the waiting worker leased, went away or has nothing left to run, so it
        cannot take the GPU back first, unless it has an interactive job and the waiting one is a batch job. A holder that has
        not confirmed after `GPU_RELEASE_TIMEOUT_S` fails the waiting job with `gpu_release_timeout`, and the next job asks
        again. Workers of one engine (a restarted worker and its predecessor) never block each other, so with one engine per
        host nothing changes. The changes of the request state apply once the transaction committed.
        """
        workers = self._gpu_workers(tx, worker.host_id)
        own = self.scheduler.next_candidate(tx, worker)
        asked = self._release_asked.get(worker.id)
        if asked is not None:
            waiter = asked[1]
            waiting = self.scheduler.next_candidate(tx, self._worker_record(tx.conn, waiter)) if waiter in workers else None
            if waiting is not None and not (_interactive(own) and not _interactive(waiting)):
                return False
            tx.after_commit.append(lambda: self._release_asked.pop(worker.id, None))  # the waiting worker no longer blocks it
        holders = [holder for holder, (engine, holds) in workers.items() if holds and holder != worker.id and engine != worker.engine]
        if not holders:
            return True
        if own is None:
            return False
        for holder in holders:
            if self._has_active_job(tx.conn, holder):
                continue
            if not _interactive(own) and _interactive(self.scheduler.next_candidate(tx, self._worker_record(tx.conn, holder))):
                continue  # its own interactive job goes first
            request = self._release_asked.get(holder)
            if request is None or request[1] != worker.id:
                entry = (tx.now, worker.id)
                tx.after_commit.append(lambda holder=holder, entry=entry: self._release_asked.__setitem__(holder, entry))
            elif (tx.now - request[0]).total_seconds() >= GPU_RELEASE_TIMEOUT_S:
                self._fail_release_timeout(tx, own)
                tx.after_commit.append(lambda holder=holder: self._release_asked.pop(holder, None))
        return False

    def _fail_release_timeout(self, tx: Tx, row: sqlite3.Row) -> None:
        timeout = f"{GPU_RELEASE_TIMEOUT_S:g}"
        error = JobError(
            code=GPU_RELEASE_TIMEOUT,
            message=f"Another engine on this computer did not free the GPU within {timeout} s, so this job could not start; "
            "the next job asks it again.",
        )
        log.error("A worker did not free the GPU within %s s; failed job %s.", timeout, row["id"])
        transition(tx, row["id"], JobState.FAILED, {"error": error.model_dump()}, error=error.model_dump_json(), finished_at=to_iso(tx.now))

    def _note_preemptions(self, tx: Tx, job_ids: list[str]) -> None:
        """Remember, once committed, that the core asked for these jobs' current leases to be preempted."""
        if not job_ids:
            return
        rows = [tx.conn.execute("SELECT id, lease_id FROM jobs WHERE id = ?", (job_id,)).fetchone() for job_id in job_ids]
        leases = {row["id"]: row["lease_id"] for row in rows if row is not None and row["lease_id"]}
        tx.after_commit.append(lambda: self._preempt_sent.update(leases))

    def _preempted(self, row: sqlite3.Row, error: JobError) -> bool:
        """Whether a failure is a batch job its worker stopped because the core asked it to (`Scheduler.preemptions`).

        A `preempted` failure the core never asked for this lease, or one marked not retryable, is an ordinary failure:
        it uses up an attempt, so a worker that keeps reporting `preempted` cannot keep a job in the queue for ever.
        """
        asked = self._preempt_sent.pop(row["id"], None) == row["lease_id"]
        return asked and error.code == PREEMPTED and error.retryable and row["priority"] == Priority.BATCH.value

    async def lease(self, worker_id: str, request: LeaseRequest, gone: Callable[[], Awaitable[bool]] | None = None) -> Lease | None:
        """Long-poll for a job. `gone` reports whether the requesting worker disconnected; a later check then takes no job.

        A worker retired by `restart_local_worker` gets no job, and its waiting long-poll returns at once.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + request.wait_seconds
        reported = request.loaded_model
        loaded: tuple[str, str] | None | EllipsisType = ...  # left out of the request: the model of the latest lease
        if "loaded_model" in request.model_fields_set:
            loaded = (reported.engine_model, reported.quant) if reported is not None else None
        first = True
        while not self._closed and self._leasing:
            wakeup = self.scheduler.wakeup.snapshot()  # before checking, so no enqueue slips between check and wait
            # Only a request's first check releases the worker's abandoned jobs. A later check may belong to a
            # stale long-poll whose connection dropped while the worker's retry already got a job; it must not
            # take that job back. Nor may the long-poll of a worker process that was killed take a new job:
            # the job would wait for its lease to expire while the restarted worker idles.
            if not first and gone is not None and await gone():
                return None
            granted = self._try_lease(worker_id, abandon=first, loaded=loaded)
            first = False
            remaining = deadline - loop.time()
            if granted is not None or remaining <= 0 or worker_id in self._retired:
                return granted
            # A job waiting for its retry backoff wakes nobody when the backoff ends, so the wait ends then at the latest.
            with self.db.transaction() as conn:
                retry_in = self.scheduler.next_ready_in(conn, self.clock())
            timeout = remaining if retry_in is None else min(remaining, retry_in + 0.01)
            try:
                await asyncio.wait_for(wakeup.wait(), timeout)
            except TimeoutError:
                if timeout >= remaining:
                    return None
        return None

    def _try_lease(self, worker_id: str, *, abandon: bool = True, loaded: tuple[str, str] | None | EllipsisType = ...) -> Lease | None:
        """Lease the worker's next job; `loaded` is the model its engine holds as it asks (`...`: not reported)."""
        if not self._leasing or worker_id in self._retired:
            return None
        with self._tx() as tx:
            worker = self._worker_record(tx.conn, worker_id)
            if abandon:  # before the GPU check: a job this worker dropped holds no GPU
                self.scheduler.abandon(tx, worker.id)
            if loaded is not ...:  # the freshest report of the model it holds
                self._note_holding(tx, worker.id, loaded is not None, False)
            if not self._gpu_turn(tx, worker):
                return None
            row = self.scheduler.lease_next(tx, worker, abandon=False, loaded=loaded)
            if row is None:
                return None

            def took_gpu() -> None:  # it holds the GPU from now on; the workers that released for it may lease again
                self._holding.add(worker.id)
                for holder, (_, waiter) in list(self._release_asked.items()):
                    if waiter == worker.id:
                        del self._release_asked[holder]

            tx.after_commit.append(took_gpu)
            job = self._worker_job(tx.conn, row)
        if worker.host_id == LOCAL_HOST_ID and job.kind == JobKind.GENERATION:
            self.models.mark_used(job.model_id, job.quant)  # after the transaction: lock order; a benchmark is no use
        return Lease(job=job)

    def _worker_job(self, conn: sqlite3.Connection, row: sqlite3.Row) -> WorkerJob:
        request = JobRequest.model_validate_json(row["request"])
        route = Route.model_validate_json(row["route"])
        model = self._require_model(route.model_id)
        binding = self.registry.binding(route.model_id, route.quant, route.engine)
        inputs = []
        entries = casting.load(row["cast_snapshot"])
        # Start, then end, then the cast's reference images: adapters of earlier workers read no roles and take the
        # frames in this order.
        ordered = sorted(request.inputs, key=lambda item: _INPUT_ORDER[item.role])
        ordered += [
            JobInput(sha256=sha256, role=InputRole.REFERENCE) for sha256 in self._job_references(entries, model, request.capability)
        ]
        for item in ordered:
            sha256 = item.sha256
            asset = conn.execute("SELECT media_type, last_frame_sha256 FROM assets WHERE sha256 = ?", (sha256,)).fetchone()
            media_type = asset["media_type"]
            continues = request.capability == Capability.I2V  # an upscale (#147) takes the clip itself
            if continues and media_type.startswith("video/") and asset["last_frame_sha256"] is not None:
                sha256, media_type = asset["last_frame_sha256"], "image/png"  # a clip continues from its last frame (#148)
            # Path only: the worker resolves it against its own core URL, which may name the loopback
            # address differently (localhost vs 127.0.0.1) than the core's configuration.
            url = f"{API_PREFIX}/worker/inputs/{sha256}"
            inputs.append(WorkerInput(sha256=sha256, media_type=media_type, url=url, role=item.role))
        return WorkerJob(
            job_id=row["id"],
            lease_id=row["lease_id"],
            lease_expires_at=from_iso(row["lease_expires_at"]),
            capability=request.capability,
            model_id=route.model_id,
            quant=route.quant,
            engine_model=binding.model_type,
            prompt=dialect.translate_prompt(casting.compose_prompt(request.prompt, entries), model.prompt_dialect),
            negative_prompt=request.negative_prompt,
            inputs=inputs,
            params=router.effective_params(request, model, row["seed"]),
            loras=[worker_lora for _, worker_lora in self._job_loras(conn, request, entries)],
            seed=row["seed"],
            kind=JobKind(row["kind"]),
            training=training.resolve(request, model) if request.capability == Capability.LORA_TRAINING else None,
            time_limit_s=calibration.BENCHMARK_TIME_LIMIT_S if row["kind"] == JobKind.BENCHMARK.value else None,
            candidate_seeds=candidate_seeds(row["seed"], request.candidates),
        )

    @staticmethod
    def _job_references(
        entries: Sequence[ProvenanceCast], model: ModelDescriptor | None, capability: Capability | None = None
    ) -> list[str]:
        """The cast's reference images a job on `model` sends to the engine: none unless its entries were snapshot with
        `reference_images` conditioning, at most the model's `reference_images`; a training takes every one (#15)."""
        if model is None or not any(entry.conditioning == "reference_images" for entry in entries):
            return []
        if capability == Capability.UNDERSTAND:  # a likeness check compares with the entry's first images
            return casting.reference_hashes(entries, LIKENESS_REFERENCES)
        limit = MAX_CAST_REFERENCES if capability == Capability.LORA_TRAINING else model.reference_images
        return casting.reference_hashes(entries, limit)

    def worker_input_path(self, worker_id: str, sha256: str) -> Path:
        rows = self.db.query(
            "SELECT request, route, cast_snapshot FROM jobs WHERE worker_id = ? AND state IN (?, ?)", (worker_id, *ACTIVE_STATES)
        )
        requested = {sha256 for row in rows for sha256 in JobRequest.model_validate_json(row["request"]).input_hashes}
        hashes = set(requested)
        if requested:  # a clip's input is its last frame (`_worker_job`)
            marks = ", ".join("?" * len(requested))
            frames = self.db.query(f"SELECT last_frame_sha256 FROM assets WHERE sha256 IN ({marks})", sorted(requested))  # noqa: S608
            hashes |= {row["last_frame_sha256"] for row in frames if row["last_frame_sha256"] is not None}

        def referenced(row: sqlite3.Row) -> bool:
            model = self.registry.get(Route.model_validate_json(row["route"]).model_id)
            capability = JobRequest.model_validate_json(row["request"]).capability
            return sha256 in self._job_references(casting.load(row["cast_snapshot"]), model, capability)

        if (sha256 in hashes or any(referenced(row) for row in rows)) and self.blobs.exists(sha256):
            return self.blobs.path(sha256)
        raise NotFound(f"Input {sha256} belongs to no job leased to this worker.")

    @staticmethod
    def _active_job(conn: sqlite3.Connection, worker_id: str, job_id: str, lease_id: str | None = None) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise NotFound(f"Job {job_id} does not exist.")
        if row["worker_id"] != worker_id or row["state"] not in ACTIVE_STATES or (lease_id is not None and row["lease_id"] != lease_id):
            raise Conflict(f"Job {job_id} is not leased to this worker under this lease; stop working on it.")
        return row

    @staticmethod
    def _mark_running(tx: Tx, row: sqlite3.Row) -> None:
        if row["state"] == JobState.LEASED.value:
            transition(tx, row["id"], JobState.RUNNING, started_at=row["started_at"] or to_iso(tx.now))

    def worker_events(self, worker_id: str, job_id: str, events: WorkerEvents) -> WorkerEventsAck:
        with self._tx() as tx:
            row = self._active_job(tx.conn, worker_id, job_id, events.lease_id)
            self._mark_running(tx, row)
            for event in events.events:
                data = event.data
                if UPLOAD_RECORD_KEY in data:
                    raise Invalid(f"The event data key {UPLOAD_RECORD_KEY!r} is reserved for the core's upload records.")
                if event.kind == "progress":
                    try:
                        progress = Progress.model_validate(event.data)
                    except ValidationError as exc:
                        raise Invalid(f"A progress event does not match the contract: {exc.errors()[0]['msg']}.") from exc
                    tx.conn.execute("UPDATE jobs SET progress = ? WHERE id = ?", (progress.model_dump_json(), job_id))
                    data = progress.model_dump()
                if event.kind == "preview":
                    tx.broadcast(job_id, EventKind.PREVIEW, data)  # live only; the event log keeps the latest one
                else:
                    tx.emit(job_id, EventKind(event.kind), data)
            self.scheduler.extend(tx, worker_id, job_id)
            preempt = job_id in self.scheduler.preemptions(tx, self._worker_record(tx.conn, worker_id))
            if preempt:
                self._note_preemptions(tx, [job_id])
        return WorkerEventsAck(cancel_requested=bool(row["cancel_requested"]), preempt_requested=preempt)

    def check_output(self, worker_id: str, job_id: str) -> None:
        with self.db.transaction() as conn:
            _refuse_benchmark_output(self._active_job(conn, worker_id, job_id))

    def store_output(self, worker_id: str, job_id: str, name: str, media_type: str, upload: StagedBlob) -> OutputUploaded:
        self.check_output(worker_id, job_id)  # the job may have ended while the upload ran; then the blob is not placed
        writer = self._grayscale_output(job_id, name, media_type, upload)
        try:
            return self._store_output(worker_id, job_id, name, media_type, writer.finish() if writer else upload)
        finally:
            if writer is not None:
                writer.discard()  # no-op once placed

    def _grayscale_output(self, job_id: str, name: str, media_type: str, upload: StagedBlob) -> BlobWriter | None:
        """For a job with `params.grayscale` (#13, Film noir), a grayscale copy of an uploaded image or clip, made with the
        core's ffmpeg outside every lock; None for any other job or file. A copy that cannot be made refuses the upload, so
        the job never records a coloured output it promised in black and white."""
        if not (media_type.startswith("image/") or media_type.startswith("video/")):
            return None
        row = self.db.query_one("SELECT request FROM jobs WHERE id = ?", (job_id,))
        if row is None or not JobRequest.model_validate_json(row["request"]).params.grayscale:
            return None
        suffix = Path(name).suffix.lower() or (".mp4" if media_type.startswith("video/") else ".png")
        with tempfile.TemporaryDirectory(dir=self.paths.assets_dir, prefix=".grayscale-") as folder:
            target = Path(folder) / f"output{suffix}"
            try:
                made = self._grayscale_maker(upload.path, target, media_type.startswith("video/"))
            except posters.PosterError as exc:
                raise Invalid(f"Output {name} could not be turned into grayscale: {exc}") from exc
            if not made:
                raise Conflict("The core has no ffmpeg yet to turn this job's output into grayscale; try again shortly.")
            writer = self.blobs.writer()
            try:
                with target.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1 << 20), b""):
                        writer.write(chunk)
            except OSError:
                writer.discard()
                raise
            return writer

    def _engine_grayscale(self, source: Path, target: Path, video: bool) -> bool:
        """The default grayscale maker: the ffmpeg `FfmpegTool` finds, or False while there is none."""
        ffmpeg = self.ffmpeg.path()
        if ffmpeg is None:
            return False
        posters.ffmpeg_grayscale(ffmpeg, source, target, video=video)
        return True

    def _store_output(self, worker_id: str, job_id: str, name: str, media_type: str, upload: StagedBlob) -> OutputUploaded:
        with self._tx() as tx:
            row = self._active_job(tx.conn, worker_id, job_id)
            _refuse_benchmark_output(row)
            sha256 = self.blobs.place(upload)  # under the database's lock, like `add_asset`: a deletion cannot interleave
            self._mark_running(tx, row)
            tx.conn.execute(
                "INSERT INTO job_outputs (job_id, name, sha256, media_type, size_bytes, created_at) VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (job_id, name) DO UPDATE SET sha256 = excluded.sha256, media_type = excluded.media_type, "
                "size_bytes = excluded.size_bytes, position = NULL, provenance = NULL, created_at = excluded.created_at",
                (job_id, name, sha256, media_type, upload.size_bytes, to_iso(tx.now)),
            )
            tx.emit(job_id, EventKind.LOG, {"message": f"Uploaded output {name}"})
            self.scheduler.extend(tx, worker_id, job_id)
        return OutputUploaded(sha256=sha256, size_bytes=upload.size_bytes)

    @staticmethod
    def _uploaded_outputs(conn: sqlite3.Connection, job_id: str) -> dict[str, _Upload]:
        """Outputs uploaded for a job, by name (the last upload of a name wins)."""
        rows = conn.execute("SELECT name, sha256, size_bytes, media_type FROM job_outputs WHERE job_id = ?", (job_id,))
        return {row["name"]: _Upload(row["sha256"], row["size_bytes"], row["media_type"]) for row in rows}

    def _model_files(self, model: ModelDescriptor | None, route: Route, variant: str) -> list[str]:
        """SHA-256 of the files a job's model ran with, as the model store plans them (`plan_files`).

        On the local host: the transformer files of the routed quantization, then the shared files the descriptor
        `requires`, those of the text encoder `variant` included. Other hosts have no model store of this core yet,
        so only the transformer files are known; so too when the registry entry cannot be planned.
        """
        if model is None:
            return []
        if route.host_id == LOCAL_HOST_ID:
            try:
                return [file.sha256 for file in plan_files(self.registry, route.model_id, route.quant, variant)]
            except ModelStoreError as exc:
                log.warning("Provenance of a %s %s job lists only its transformer files: %s", route.model_id, route.quant, exc.message)
        quant = next((q for q in model.quantizations if q.id == route.quant), None)
        return [file.sha256 for file in quant.files] if quant else []

    def complete_job(self, worker_id: str, job_id: str, completion: JobCompletion) -> None:
        if self._job_kind(job_id) == JobKind.BENCHMARK:  # a job's kind never changes
            self._complete_benchmark(worker_id, job_id, completion)
            return
        if self._job_capability(job_id) == Capability.UNDERSTAND:  # a likeness check (#14): scores, no outputs
            self._complete_likeness(worker_id, job_id, completion)
            return
        if not completion.outputs:
            raise Invalid("A generation job completes with at least one output and no measurements.")
        if self._job_capability(job_id) == Capability.LORA_TRAINING:
            self._complete_training(worker_id, job_id, completion)
            return
        variant = self.models.worker_variant()  # before the transaction: store calls never run inside it
        with self._tx() as tx:
            row = self._active_job(tx.conn, worker_id, job_id, completion.lease_id)
            request = JobRequest.model_validate_json(row["request"])
            route = Route.model_validate_json(row["route"])
            seed = kept_seed(row["seed"], request.candidates, completion.candidate)
            model = self.registry.get(route.model_id)
            files = self._model_files(model, route, variant)
            entries = casting.load(row["cast_snapshot"])
            loras = [provenance for provenance, _ in self._job_loras(tx.conn, request, entries)]
            references = self._job_references(entries, model)
            params = None
            if model is not None:
                effective = router.effective_params(request, model, seed)
                params = provenance_params(effective, request.capability, completion.accepted_extra, request.quality, request.aspect)
            worker = self._worker_record(tx.conn, worker_id)
            host = tx.conn.execute("SELECT * FROM hosts WHERE id = ?", (route.host_id,)).fetchone()
            agent = tx.conn.execute("SELECT name FROM agents WHERE id = ?", (row["agent_id"],)).fetchone() if row["agent_id"] else None
            names = [output.name for output in completion.outputs]
            if len(set(names)) < len(names):
                twice = sorted({name for name in names if names.count(name) > 1})
                raise Invalid(f"The completion lists output {', '.join(twice)} more than once; list each output name once.")
            uploaded = self._uploaded_outputs(tx.conn, job_id)
            for position, output in enumerate(completion.outputs):
                record = uploaded.get(output.name)
                if record is None or record.sha256 != output.sha256 or not self.blobs.exists(output.sha256):
                    raise Conflict(f"Output {output.name} with this hash was not uploaded for job {job_id}.")
                # The upload's checked Content-Type is the asset's media type; the completion may only repeat it.
                if output.media_type.split(";")[0].strip().lower() != record.media_type:
                    raise Conflict(
                        f"Output {output.name} was uploaded as {record.media_type}, so it cannot be completed as {output.media_type}."
                    )
                provenance = output_provenance(
                    asset=ProvenanceAsset(
                        sha256=output.sha256,
                        media_type=record.media_type,
                        size_bytes=record.size_bytes,
                        resolution=media_resolution(self.blobs.path(output.sha256), record.media_type),
                    ),
                    job_id=job_id,
                    request=request,
                    recipe=RecipeRef.model_validate_json(row["recipe"]) if row["recipe"] else None,
                    route=route,
                    model=model,
                    file_sha256=files,
                    params=params,
                    loras=loras,
                    cast=entries,
                    references=references,
                    engine_version=completion.engine_version or worker.engine_version,
                    seed=seed,
                    host=host,
                    gpu=self._gpu_name(route.host_id),
                    client=ClientKind(row["client"]),
                    agent=agent["name"] if agent else None,
                    created_at=tx.now,
                )
                record_asset(tx.conn, provenance, DataClass(row["data_class"]), job_id, tx.now)
                # The asset keeps the provenance of the first job that produced these bytes; this job's own is here.
                tx.conn.execute(
                    "UPDATE job_outputs SET position = ?, provenance = ? WHERE job_id = ? AND name = ?",
                    (position, provenance.model_dump_json(by_alias=True), job_id, output.name),
                )
            videos = any(self._uploaded_outputs(tx.conn, job_id)[o.name].media_type.startswith("video/") for o in completion.outputs)
            self._record_load(tx, route, completion.load_seconds, worker.engine, completion.engine_version or worker.engine_version)
            transition(
                tx,
                job_id,
                JobState.SUCCEEDED,
                {"outputs": [o.sha256 for o in completion.outputs]},
                finished_at=to_iso(tx.now),
                lease_id=None,
                lease_expires_at=None,
            )
            self._fill_waiting_steps(tx, job_id, completion.outputs[0].sha256)
        # After the transaction (lock order): the store's least recently used order, and a restart a model change left pending.
        if route.host_id == LOCAL_HOST_ID:
            self.models.mark_used(route.model_id, route.quant)
        self._restart_if_pending()
        if videos:
            self._posters_soon()

    def _job_capability(self, job_id: str) -> Capability | None:
        row = self.db.query_one("SELECT capability FROM jobs WHERE id = ?", (job_id,))
        return Capability(row["capability"]) if row is not None else None

    def _complete_training(self, worker_id: str, job_id: str, completion: JobCompletion) -> None:
        """Keep the LoRA a `lora_training` job uploaded as its one output (#15): check that it is a safetensors file, place
        it in the model store's LoRA folder of the model's family and record it for the job's cast entry. The upload
        leaves the asset store again: a trained LoRA is no Library asset."""
        if len(completion.outputs) != 1:
            raise Invalid("A LoRA training completes with exactly one output: the trained LoRA.")
        output = completion.outputs[0]
        with self._tx() as tx:
            row = self._active_job(tx.conn, worker_id, job_id, completion.lease_id)
            record = self._uploaded_outputs(tx.conn, job_id).get(output.name)
            if record is None or record.sha256 != output.sha256 or not self.blobs.exists(output.sha256):
                raise Conflict(f"Output {output.name} with this hash was not uploaded for job {job_id}.")
            request = JobRequest.model_validate_json(row["request"])
            route = Route.model_validate_json(row["route"])
            model = self.registry.get(route.model_id)
            entries = casting.load(row["cast_snapshot"])
            finished = {"finished_at": to_iso(tx.now), "lease_id": None, "lease_expires_at": None}
            problem = None
            try:
                training.check_safetensors(self.blobs.path(output.sha256))
            except training.TrainedFileError as exc:
                problem = JobError(code="engine_failed", message=f"The trainer's output is no LoRA: {exc}, so nothing was kept.")
            entry = entries[0] if entries else None
            if problem is None and (model is None or model.training is None or entry is None):
                problem = JobError(
                    code="engine_failed", message="The trained model is no longer in the registry, so the LoRA was not kept."
                )
            if problem is None and tx.conn.execute("SELECT 1 FROM cast_entries WHERE id = ?", (entry.id,)).fetchone() is None:
                problem = JobError(
                    code="cast_deleted", message=f"Cast entry {entry.name} was deleted while it trained, so the LoRA was not kept."
                )
            if problem is not None:
                transition(tx, job_id, JobState.FAILED, {"error": problem.model_dump()}, error=problem.model_dump_json(), **finished)
            else:
                assert model is not None and entry is not None
                relative = training.store_relative_path(model, entry.id, output.sha256)
                target = store_path(self.models.root, relative)
                training.place(self.blobs.path(output.sha256), target)
                resolved = training.resolve(request, model)
                tx.conn.execute(
                    "INSERT INTO cast_loras (id, cast_id, family, model_id, path, sha256, size_bytes, steps, rank, images, cast_version, "
                    "weight, job_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT (path) DO UPDATE SET job_id = excluded.job_id, created_at = excluded.created_at",
                    (
                        uuid4().hex,
                        entry.id,
                        model.family,
                        model.id,
                        relative,
                        output.sha256,
                        record.size_bytes,
                        resolved.steps,
                        resolved.rank,
                        len(entry.references),
                        entry.version,
                        model.training.weight,
                        job_id,
                        to_iso(tx.now),
                    ),
                )
                tx.emit(job_id, EventKind.LOG, {"message": f"Kept the trained LoRA for {entry.name} ({model.family})."})
                transition(tx, job_id, JobState.SUCCEEDED, {"outputs": []}, **finished)
            self._drop_training_upload(tx.conn, job_id)
        self._restart_if_pending()

    def _drop_training_upload(self, conn: sqlite3.Connection, job_id: str) -> None:
        """Remove a training job's uploads from the asset store, unless an asset or another job names the same bytes."""
        rows = conn.execute("SELECT sha256 FROM job_outputs WHERE job_id = ?", (job_id,)).fetchall()
        conn.execute("DELETE FROM job_outputs WHERE job_id = ?", (job_id,))
        for row in rows:
            sha256 = row["sha256"]
            if _blob_named(conn, sha256) or conn.execute("SELECT 1 FROM job_outputs WHERE sha256 = ?", (sha256,)).fetchone():
                continue
            try:
                self.blobs.remove(sha256)
            except OSError as exc:
                log.warning("Could not delete the uploaded LoRA %s from the asset store (%s).", sha256, exc)

    def fail_job(self, worker_id: str, job_id: str, failure: JobFailure) -> None:
        if self._job_kind(job_id) == JobKind.BENCHMARK:
            self._fail_benchmark(worker_id, job_id, failure)
            return
        error = failure.error
        if error.code == calibration.OOM_CODE and not error.retryable:  # computed before the transaction: planning reads the database
            error = error.model_copy(update={"alternatives": self._failure_alternatives(job_id)})
        with self._tx() as tx:
            row = self._active_job(tx.conn, worker_id, job_id, failure.lease_id)
            finished = {"finished_at": to_iso(tx.now), "lease_id": None, "lease_expires_at": None, "error": error.model_dump_json()}
            if row["cancel_requested"] or error.code == "cancelled":
                transition(tx, job_id, JobState.CANCELLED, {"error": error.model_dump()}, **finished)
            elif self._preempted(row, error):
                self.scheduler.requeue_preempted(tx, row)
            elif error.retryable:
                self.scheduler.release(tx, row, error.code, error, backoff=True)
            else:
                transition(tx, job_id, JobState.FAILED, {"error": error.model_dump()}, **finished)
        self._restart_if_pending()

    def _failure_alternatives(self, job_id: str) -> list[Alternative]:
        """The alternatives of a job that ran out of memory; none when its record cannot be read (no reason to fail the report)."""
        row = self.db.query_one("SELECT request, route, step, recipe FROM jobs WHERE id = ?", (job_id,))
        if row is not None and row["step"] == BEST_UPSCALE_STEP and row["recipe"] is None:
            # The upscale step of tier best: the ways out are those of the render it follows ("Retry as Balanced" drops the step).
            row = self.db.query_one(
                "SELECT jobs.request, jobs.route FROM job_needs JOIN jobs ON jobs.id = job_needs.needs_job_id WHERE job_needs.job_id = ?",
                (job_id,),
            )
        if row is None or not row["route"]:
            return []
        try:
            return self._alternatives(JobRequest.model_validate_json(row["request"]), Route.model_validate_json(row["route"]))
        except (CoreError, ValidationError, sqlite3.Error):
            log.exception("Alternatives of job %s could not be planned", job_id)
            return []

    # ------------------------------------------------------------------ maintenance

    def expire_leases(self) -> int:
        with self._tx() as tx:
            expired = self.scheduler.expire(tx)
            self._forget_ended(tx)
        if expired:
            self._restart_if_pending()
        return expired

    def _forget_ended(self, tx: Tx) -> None:
        """Prune in-memory scheduling state at a maintenance tick, so a long-running core does not keep it for ever.

        Preemption requests are kept only for leases still active: a job asked to make way may instead succeed, be
        cancelled, or lose its lease. Bundling state is kept only for workers seen within `WORKER_STALE_SECONDS` that
        were not retired, and for any worker still holding a job; every registration (restart, crash) is a new worker id.
        """
        active = tx.conn.execute("SELECT id, lease_id, worker_id FROM jobs WHERE state IN (?, ?)", ACTIVE_STATES).fetchall()
        leases = {(row["id"], row["lease_id"]) for row in active}
        cutoff = to_iso(tx.now - timedelta(seconds=WORKER_STALE_SECONDS))
        seen = tx.conn.execute("SELECT id FROM workers WHERE last_seen_at >= ?", (cutoff,)).fetchall()
        keep = {row["id"] for row in seen if row["id"] not in self._retired} | {row["worker_id"] for row in active}
        # Every registration is a new row; rows unseen for `WORKER_ROW_KEEP_S` go (their jobs keep a null worker_id).
        forgotten = to_iso(tx.now - timedelta(seconds=WORKER_ROW_KEEP_S))
        tx.conn.execute(
            "DELETE FROM workers WHERE last_seen_at < ? "
            "AND id NOT IN (SELECT worker_id FROM jobs WHERE state IN (?, ?) AND worker_id IS NOT NULL)",
            (forgotten, *ACTIVE_STATES),
        )

        def forget() -> None:  # after commit, under the lock that serializes `_note_preemptions` and `Scheduler._pick`
            for job_id, lease_id in list(self._preempt_sent.items()):
                if (job_id, lease_id) not in leases:
                    del self._preempt_sent[job_id]
            self.scheduler.forget_workers(keep)
            for holder, (_, waiter) in list(self._release_asked.items()):
                if holder not in keep or waiter not in keep:
                    del self._release_asked[holder]
            self._holding.intersection_update(keep)

        tx.after_commit.append(forget)

    async def run_maintenance(self, interval: float = MAINTENANCE_INTERVAL_S) -> None:
        """Background task of the app: re-queue jobs whose lease expired, and restart the worker for a model change that waited."""
        while not self._closed:
            try:
                expired = self.expire_leases()
            except sqlite3.Error:
                log.exception("Lease expiry failed")
            else:
                if expired:
                    log.info("Released %d job(s) with expired leases", expired)
            try:
                self._restart_if_pending()  # a model change that waited for a job, should no job end report it
            except sqlite3.Error:
                log.exception("Restarting the local worker after a model change failed")
            await asyncio.to_thread(self._make_posters_logged)  # videos from before #141, or made while the engine was not ready
            await asyncio.sleep(interval)


MAX_ALTERNATIVES = 3


def _merge_patch(target: Any, patch: Any) -> Any:
    """RFC 7396 JSON merge patch: objects merge key by key, null removes a key, anything else replaces."""
    if not isinstance(patch, dict):
        return patch
    result = dict(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = _merge_patch(result.get(key), value)
    return result


HUMAN = "human"  # `made_by` of the Library: jobs and uploads of the web UI


@dataclass(frozen=True)
class LibraryQuery:
    """Filters of the Library (#141); every one narrows the list."""

    text: str | None = None  # words of the prompt, each a prefix
    media: MediaKind | None = None
    made_by: str | None = None  # `human`, or an agent's name
    data_class: DataClass | None = None
    favourite: bool = False
    preset: str | None = None
    cast: str | None = None


def _blob_named(conn: sqlite3.Connection, sha256: str) -> bool:
    """Whether a remaining asset is these bytes, or names them as its poster or last frame."""
    row = conn.execute(
        "SELECT 1 FROM assets WHERE sha256 = ? OR poster_sha256 = ? OR last_frame_sha256 = ? LIMIT 1", (sha256, sha256, sha256)
    ).fetchone()
    return row is not None


def _fts_match(text: str) -> str | None:
    """An FTS5 query that finds prompts holding every word of `text` (each as a prefix); None for text without words."""
    words = re.findall(r"\w+", text)
    return " AND ".join(f'"{word}"*' for word in words[:20]) if words else None


def candidate_seeds(seed: int, candidates: int) -> list[int]:
    """The seeds of a job's quality-loop candidates (#16): the job's seed plus `MAX_VARIATIONS * k`; empty for one candidate.

    The stride keeps candidates of one variation clear of the other variations' seeds (variation `i` runs with seed + `i`).
    """
    return [seed + MAX_VARIATIONS * k for k in range(candidates)] if candidates > 1 else []


def kept_seed(seed: int, candidates: int, candidate: int | None) -> int:
    """The seed of the candidate a completion kept; refuses a completion that names none, or one the job did not run."""
    if candidates <= 1:
        if candidate not in (None, 0):
            raise Invalid("This job generated one candidate, so its completion names no other candidate.")
        return seed
    if candidate is None or candidate >= candidates:
        last = candidates - 1
        raise Invalid(f"This job generated {candidates} candidates; its completion names the kept one by its index (0 to {last}).")
    return candidate_seeds(seed, candidates)[candidate]


def _refuse_benchmark_output(row: sqlite3.Row) -> None:
    if row["kind"] == JobKind.BENCHMARK.value:
        raise Conflict(f"Job {row['id']} is a benchmark, which uploads no outputs; complete it with its measurements.")
    if row["capability"] == Capability.UNDERSTAND.value:
        raise Conflict(f"Job {row['id']} is a likeness check, which uploads no outputs; complete it with its scores.")


def _light(rows: list[CalibrationResult]) -> CalibrationStatus | None:
    """The status a model's traffic light shows: its balanced tier's measurement, else the best of its rows (another resolution)."""
    balanced = [r for r in rows if QualityTier.BALANCED in r.tiers]
    return min((r.status for r in balanced or rows), key=_STATUS_RANK.__getitem__, default=None)


def _wont_run_everywhere(rows: list[CalibrationResult], host_id: str) -> bool:
    host_rows = [r for r in rows if r.host_id == host_id]
    return bool(host_rows) and all(r.status == CalibrationStatus.WONT_RUN for r in host_rows)
