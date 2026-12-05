"""The worker loop: register, heartbeat, long-poll leases and drive one engine adapter per job.

Per job: download the inputs, `prepare`, `submit`, poll `status` every `poll_interval` seconds and
post progress and preview events in batches, honour cancel requests (events acknowledgement or
heartbeat), upload the outputs and complete with the `params.extra` keys the adapter reports as passed on, or
report a failure. A cancelled job is reported as a
failure with code `cancelled`; a job interrupted by the worker's own shutdown as `worker_stopped`
(retryable). A batch job the core asks to preempt (heartbeat `preempt`, events acknowledgement
`preempt_requested`) is stopped the same way and reported as `preempted` (retryable), so an
interactive job can run; the core queues it again, and it restarts from scratch, a benchmark's time
limit included, at its next lease. A cancel request wins over a preemption. So that a request reaches
the worker while the engine is still inside a step, and not only with the events it posts when a step
ends, the worker also sends a heartbeat from the job whenever it has not heard from the core for
`event_interval`: the job then runs on for up to about `event_interval` plus `poll_interval` after
the request, plus the rest of the step the engine is in by then (with long video steps usually only the
running step; with steps shorter than that bound, several more). A request that arrives while
`prepare` blocks (through the heartbeat thread, or a heartbeat the worker sends after a `prepare`
longer than `event_interval`) fails the job before `submit`, so the engine never loads its model. When
the engine fails on its own (`oom`) before a requested stop takes effect, that error is reported, not
the stop. The interactive job still waits until `prepare` returns. A benchmark job
(calibration, `kind` `benchmark`) runs the same way, but uploads nothing: it completes with the
measurements of `benchmark.BenchmarkProbe` and its peak VRAM, is polled at least every
`benchmark.POLL_INTERVAL_S` so the probe times fast steps, and is stopped and failed with code
`time_limit` once it ran longer than its `time_limit_s`, counted from `submit` (the blocking `prepare` and `submit`
calls are not timed, as a deadline could not stop them). Completing or failing a job is retried with backoff
on connection errors and 5xx answers until the core accepts it, answers 404/409 (it already closed the job), or `close_timeout` (about the
lease time) has passed; only then does the worker ask for the next lease. Before each lease it also waits while
the engine reports itself busy: an engine that did not stop a cancelled or preempted job within `cancel_timeout`
(a long step), or one a lost lease left running, would refuse the next job with `engine_busy` and cost it an
attempt and a retry backoff. That wait ends after `engine_idle_timeout`: an engine that hangs must not keep the
worker from taking jobs without a trace, so it then leases anyway and the job fails visibly with `engine_busy`, and it
does not wait again until the engine was seen idle. A job with two or more `candidate_seeds` (quality loop, #16)
runs the engine once per seed, has the worker's scorer rate all candidates, posts each score as a `log` event and
uploads only the best candidate's outputs, completing with its index. Tokens never appear in log lines.
"""

from __future__ import annotations

import base64
import dataclasses
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Any

from cinewright_worker import benchmark, scoring
from cinewright_worker.adapter import EngineAdapter, EngineHealth, EngineJob, EngineStatus, OutputFile
from cinewright_worker.client import TRANSIENT_ERRORS, ProtocolError, WorkerClient
from cinewright_worker.engines import EXTENSIONS, GENERIC_MEDIA_TYPE

log = logging.getLogger("cinewright_worker")

ENROLLMENT_TOKEN_ENV = "CINEWRIGHT_ENROLLMENT_TOKEN"  # noqa: S105 - variable name, not a secret
CORE_URL_ENV = "CINEWRIGHT_CORE_URL"
DEFAULT_CORE_URL = "http://127.0.0.1:8737"
DEFAULT_HOST_ID = "local"

UPLOAD_MEDIA_TYPES = frozenset(EXTENSIONS) | {GENERIC_MEDIA_TYPE}
HEALTH_STATES = ("starting", "ready", "busy", "failed")
TERMINAL_STATES = ("succeeded", "failed", "cancelled")
MAX_EVENTS_PER_POST = 100
MAX_PREVIEW_BYTES = 256 * 1024
MAX_MESSAGE_CHARS = 1000
CLOSE_TIMEOUT = 120.0  # matches the core's LEASE_SECONDS
MAX_CLOSE_BACKOFF = 15.0
ENGINE_IDLE_FACTOR = 5  # `engine_idle_timeout` defaults to this many `cancel_timeout`s
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")
_MIB = 1024 * 1024

CANCELLED = ("cancelled", "The job was cancelled on request.", False)
WORKER_STOPPED = ("worker_stopped", "The worker stopped before the job finished; the job can run again.", True)
PREEMPTED = ("preempted", "The batch job made way for an interactive job; it runs again from the start.", True)
# Engine error codes that do not name a cause of their own; they never replace a requested stop in the report.
UNSPECIFIC_ENGINE_CODES = (None, "", "cancelled", "engine_failed")


LIKENESS_CAPABILITY = "understand"  # a likeness check of a cast entry (#14): the scorer rates images, no engine runs


class LeaseLost(Exception):
    """The core no longer knows this lease (404/409): the job was cancelled or handed to another worker."""


class WorkerLoop:
    def __init__(
        self,
        adapter: EngineAdapter,
        client: WorkerClient,
        enrollment_token: str,
        *,
        host_id: str = DEFAULT_HOST_ID,
        stop_event: threading.Event | None = None,
        once: bool = False,
        lease_wait: float = 10.0,
        poll_interval: float = 0.5,
        event_interval: float = 1.0,
        preview_interval: float = 2.0,
        heartbeat_interval: float = 10.0,
        cancel_timeout: float = 60.0,
        register_timeout: float = 60.0,
        retry_interval: float = 2.0,
        close_timeout: float = CLOSE_TIMEOUT,
        engine_idle_timeout: float | None = None,
        work_dir: str | None = None,
        scorer: scoring.Scorer | None = None,
    ) -> None:
        self.adapter = adapter
        self.scorer = scorer
        self.client = client
        self.stop = stop_event or threading.Event()
        self.once = once
        self.host_id = host_id
        self.lease_wait = lease_wait
        self.poll_interval = poll_interval
        self.event_interval = event_interval
        self.preview_interval = preview_interval
        self.heartbeat_interval = heartbeat_interval
        self.cancel_timeout = cancel_timeout
        self.register_timeout = register_timeout
        self.retry_interval = retry_interval
        self.close_timeout = close_timeout
        # Long enough for an engine to finish a step it was asked to stop in (`cancel_timeout` already passed by then).
        self.engine_idle_timeout = ENGINE_IDLE_FACTOR * cancel_timeout if engine_idle_timeout is None else engine_idle_timeout
        self.work_dir = work_dir
        self.poll_seconds = 1.0
        self.worker_id: str | None = None
        self._enrollment_token = enrollment_token
        self._engine_version: str | None = None
        self._cancel_ids: set[str] = set()
        self._preempt_ids: set[str] = set()
        self._lock = threading.Lock()
        self._engine = threading.Lock()  # held for a whole job and for a release, so a release never runs during a job
        self._busy = False
        self._finished = threading.Event()
        self._peak_vram_valid = False  # whether a peak VRAM reading now measures the current job alone
        self._peak_vram: int | None = None  # the current job's one peak VRAM reading, once taken
        self._engine_hung = False  # the engine stayed busy past `engine_idle_timeout`; no more waiting until it is idle

    # ------------------------------------------------------------------ main loop

    def run(self) -> int:
        """Run until stopped (or after one job with `once`). Returns a process exit code."""
        if not self._register():
            return 1
        heartbeat = threading.Thread(target=self._heartbeat_loop, daemon=True, name="cinewright-heartbeat")
        heartbeat.start()
        try:
            while not self.stop.is_set():
                if not self._wait_engine_idle():
                    break
                try:
                    job = self.client.lease(self.lease_wait, self._loaded_model())
                except ProtocolError as exc:
                    if exc.status == 401:
                        log.error("The core no longer accepts this worker (%s); exiting.", exc)
                        return 2
                    log.warning("Lease request failed: %s", exc)
                    self.stop.wait(self.retry_interval)
                    continue
                except TRANSIENT_ERRORS as exc:
                    log.warning("Core not reachable: %s", exc)
                    self.stop.wait(self.retry_interval)
                    continue
                if job is None:
                    self.stop.wait(self.poll_seconds)
                    continue
                self._run_job(job)
                if self.once:
                    break
        finally:
            self._finished.set()
            heartbeat.join(timeout=5)
        return 0

    def _register(self) -> bool:
        try:
            models = sorted({model.engine_model for model in self.adapter.capabilities() if model.available})
            health = self.adapter.health()
        except Exception:  # noqa: BLE001 - an engine that cannot start ends the worker with a log line
            log.exception("Engine %s failed to start.", self.adapter.name)
            return False
        self._engine_version = health.engine_version
        registration = {
            "host_id": self.host_id,
            "engine": self.adapter.name,
            "engine_version": health.engine_version,
            "models": models,
            "health": _health_body(health),
        }
        if self.scorer is not None:  # only then: a core older than #16 refuses unknown fields
            registration["scorer"] = self.scorer.name
        deadline = time.monotonic() + self.register_timeout
        while not self.stop.is_set():
            try:
                registered = self.client.register(registration, self._enrollment_token)
            except ProtocolError as exc:
                log.error("Registration refused: %s", exc)
                return False
            except TRANSIENT_ERRORS as exc:
                if time.monotonic() >= deadline:
                    log.error("Core at %s not reachable: %s", self.client.core_url, exc)
                    return False
                self.stop.wait(1.0)
                continue
            self.worker_id = registered["worker_id"]
            self.poll_seconds = float(registered.get("poll_seconds") or self.poll_seconds)
            log.info("Registered as worker %s (%s, %d models).", self.worker_id, self.adapter.name, len(models))
            return True
        return False

    def _heartbeat_loop(self) -> None:
        while not self._finished.wait(self.heartbeat_interval):
            try:
                ack = self.client.heartbeat(self._health())
            except (ProtocolError, *TRANSIENT_ERRORS) as exc:
                log.warning("Heartbeat failed: %s", exc)
                continue
            self._apply_heartbeat(ack)
            if ack.get("release") and self._release():
                try:  # confirm at once: the heartbeat now reports no model, which hands the GPU on
                    self._apply_heartbeat(self.client.heartbeat(self._health()))
                except (ProtocolError, *TRANSIENT_ERRORS) as exc:
                    log.warning("Heartbeat after the release failed: %s", exc)

    def _release(self) -> bool:
        """Free the engine's model for another engine on this host (#170); returns whether it was released.

        Skipped while a job runs: the core asks only an idle worker, and asks again in its next acknowledgement. A failed
        release is logged and not confirmed, so the core's timeout fails the waiting job visibly.
        """
        if not self._engine.acquire(blocking=False):
            return False
        try:
            self.adapter.release()
        except Exception as exc:  # noqa: BLE001 - reported to the core by not confirming the release
            log.error("The engine could not release its model for another engine on this computer: %s", exc)
            return False
        finally:
            self._engine.release()
        log.info("Released the engine's model for another engine on this computer.")
        return True

    def _apply_heartbeat(self, ack: dict[str, Any]) -> None:
        with self._lock:
            self._cancel_ids.update(ack["cancel"])
            # Replaced, not added to: each heartbeat lists what the core wants preempted now. An id of a job that was
            # queued again meanwhile then cannot linger until the worker leases that job once more.
            self._preempt_ids = set(ack["preempt"])

    def _ask_core(self) -> None:
        """Send a heartbeat from the job thread, so a cancel or preemption request arrives while the engine is mid-step."""
        try:
            ack = self.client.heartbeat(self._health())
        except (ProtocolError, *TRANSIENT_ERRORS) as exc:
            log.debug("Heartbeat during the job failed: %s", exc)  # the heartbeat thread reports a core that stays away
            return
        self._apply_heartbeat(ack)

    def _wait_engine_idle(self) -> bool:
        """Wait while the engine still runs a job this worker no longer follows; False once the worker stops.

        The worker runs one job at a time, so a busy engine here is still finishing a job it was asked to stop but did
        not stop within `cancel_timeout` (a step longer than that), or one a lost lease left behind. Leasing now would only
        fail the next job with `engine_busy`; waiting lets an interactive job that preempted a batch job run as soon as the
        engine is free. A health check that fails counts as idle: the next `submit` then reports what is wrong.

        After `engine_idle_timeout` the engine counts as hung: the worker logs an error and leases anyway, so the job fails
        with `engine_busy` where the user sees it, and it does not wait again before a lease until the engine is idle.
        """
        started = time.monotonic()
        next_log = started
        while not self.stop.is_set():
            try:
                busy = self.adapter.health().state == "busy"
            except Exception:  # noqa: BLE001 - a broken engine shows at submit
                return True
            if not busy:
                if next_log > started or self._engine_hung:
                    log.info("The engine is free again.")
                self._engine_hung = False
                return True
            if self._engine_hung:
                return True
            waited = time.monotonic() - started
            if waited >= self.engine_idle_timeout:
                log.error("The engine stayed busy for %.0f s after a job stopped; leasing anyway.", waited)
                self._engine_hung = True
                return True
            if time.monotonic() >= next_log:
                log.warning("The engine is still busy with a stopped job (%.0f s); waiting before the next lease.", waited)
                next_log = time.monotonic() + max(self.cancel_timeout, self.poll_interval)
            self.stop.wait(self.poll_interval)
        return False

    def _loaded_model(self) -> dict[str, str] | None:
        """The model the engine holds now, as the lease request reports it; None when it holds none or cannot say."""
        try:
            return _loaded_body(self.adapter.health().loaded_model)
        except Exception:  # noqa: BLE001 - a broken engine holds nothing the core could count on
            return None

    def _health(self) -> dict[str, Any]:
        try:
            health = self.adapter.health()
        except Exception as exc:  # noqa: BLE001 - a broken engine is reported, not raised
            return {"state": "failed", "detail": _short(f"Engine health check failed: {exc}")}
        body = _health_body(health)
        if self._busy and body["state"] == "ready":
            body["state"] = "busy"
        return body

    # ------------------------------------------------------------------ one job

    def _run_job(self, job: dict[str, Any]) -> None:
        job_id = job["job_id"]
        log.info("Leased job %s (%s).", job_id, job["engine_model"])
        self._busy = True
        with self._lock:
            # A preempt id from a heartbeat answered for an earlier lease of this job must not stop this one; the core
            # names it again in its next acknowledgement if it still wants it preempted.
            self._preempt_ids.discard(job_id)
        self._peak_vram_valid = reset_peak_vram()
        self._peak_vram = None
        work = tempfile.mkdtemp(prefix="cinewright-job-", dir=self.work_dir)
        self._engine.acquire()  # waits for a release that runs now; the core gives no lease while it asked for one
        try:
            self._execute(job, work)
        except LeaseLost:
            log.warning("Lease of job %s is gone; dropped the job.", job_id)
        except Exception as exc:  # noqa: BLE001 - one broken job must not stop the worker
            log.exception("Job %s crashed in the worker.", job_id)
            self._fail(job, "engine_failed", f"The worker failed while running the job: {exc}")
        finally:
            self._engine.release()
            self._busy = False
            with self._lock:
                self._cancel_ids.discard(job_id)
                self._preempt_ids.discard(job_id)
            shutil.rmtree(work, ignore_errors=True)

    def _execute(self, job: dict[str, Any], work: str) -> None:
        inputs_dir = os.path.join(work, "inputs")
        outputs_dir = os.path.join(work, "outputs")
        os.makedirs(inputs_dir)
        os.makedirs(outputs_dir)
        try:
            paths = [self._download(item, inputs_dir) for item in job.get("inputs", [])]
        except ProtocolError as exc:
            if exc.status in (404, 409):
                raise LeaseLost from exc
            return self._fail(job, "input_unavailable", f"An input could not be downloaded from the core: {exc}", retryable=True)
        except TRANSIENT_ERRORS as exc:
            return self._fail(job, "input_unavailable", f"An input could not be downloaded from the core: {exc}", retryable=True)
        except ValueError as exc:  # foreign URL or hash mismatch: retrying would not help
            return self._fail(job, "input_unavailable", f"An input was refused: {exc}")
        if job.get("capability") == LIKENESS_CAPABILITY:
            return self._run_likeness(job, paths)
        engine_job = EngineJob(
            job_id=job["job_id"],
            engine_model=job["engine_model"],
            quant=job["quant"],
            prompt=job["prompt"],
            negative_prompt=job.get("negative_prompt"),
            seed=int(job["seed"]),
            params=dict(job.get("params") or {}),
            input_paths=tuple(paths),
            input_roles=tuple(str(item.get("role") or "") for item in job.get("inputs", [])),
            output_dir=outputs_dir,
            capability=str(job.get("capability") or ""),
            loras=tuple((str(lora["name"]), float(lora["weight"])) for lora in job.get("loras") or []),
            training=dict(job["training"]) if job.get("training") else None,
        )
        prepare_started = time.monotonic()
        try:
            self.adapter.prepare(engine_job.engine_model, engine_job.quant)
        except Exception as exc:  # noqa: BLE001 - adapter errors become job failures
            return self._fail(job, getattr(exc, "code", "model_unavailable"), str(exc))
        # A cancel or preemption asked for while `prepare` blocked (a model download) stops the job before the engine
        # accepts it and loads its model. After a long `prepare` the worker asks the core, as it does during a step.
        if time.monotonic() - prepare_started >= self.event_interval:
            self._ask_core()
        stopped = self._cancel_reason(job["job_id"])
        if stopped is not None:
            code, message, retryable = stopped
            return self._fail(job, code, message, retryable=retryable)
        seeds = [int(seed) for seed in job.get("candidate_seeds") or []]
        if len(seeds) > 1 and job.get("kind") != benchmark.KIND:
            return self._run_candidates(job, engine_job, seeds)
        engine_job_id = self._submit(job, engine_job)
        if engine_job_id is None:
            return None
        probe = benchmark.BenchmarkProbe() if job.get("kind") == benchmark.KIND else None
        status, reason = self._follow(job, engine_job_id, probe)
        if status.state == "succeeded":
            if probe is not None:
                return self._finish_benchmark(job, probe, status.load_seconds)
            return self._finish(job, engine_job_id, status.accepted_extra, status.load_seconds)
        return self._unsuccessful(job, status, reason)

    def _submit(self, job: dict[str, Any], engine_job: EngineJob) -> str | None:
        """Hand the job to the engine; returns the engine's job id, or None after failing the job."""
        try:
            return self.adapter.submit(engine_job)
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", "engine_failed")
            # A busy engine (e.g. still aborting a dropped job) is worth another attempt.
            self._fail(job, code, str(exc), retryable=code == "engine_busy")
            return None

    def _unsuccessful(self, job: dict[str, Any], status: EngineStatus, reason: tuple[str, str, bool] | None) -> None:
        """Report an engine job that ended without success: the engine's own error, or the requested stop."""
        engine_error = status.state == "failed" and status.error_code not in UNSPECIFIC_ENGINE_CODES
        if not engine_error and (status.state == "cancelled" or reason is not None):
            # A failure of the engine's own (`oom`) that ended the job before a requested stop took effect is reported as
            # it is, not as the stop: a preempted benchmark would otherwise lose its `wont_run` and run again for nothing.
            # The catch-all `engine_failed` may be the stop itself going wrong (an aborted Wan2GP call), so it does not.
            code, message, retryable = reason or CANCELLED
            return self._fail(job, code, message, retryable=retryable)
        self._fail(job, status.error_code or "engine_failed", status.error_message or "The engine failed without a message.")

    def _download(self, item: dict[str, Any], inputs_dir: str) -> str:
        extension = EXTENSIONS.get(item.get("media_type", ""), ".bin")
        dest = os.path.join(inputs_dir, item["sha256"] + extension)
        return self.client.download_input(item["url"], item["sha256"], dest)

    def _follow(
        self,
        job: dict[str, Any],
        engine_job_id: str,
        probe: benchmark.BenchmarkProbe | None = None,
        span: tuple[int, int] | None = None,
    ) -> tuple[EngineStatus, tuple[str, str, bool] | None]:
        """Poll the engine until it reaches a terminal state; returns the status and the cancel reason, if any.

        A benchmark's `probe` sees every polled status; a job with `time_limit_s` is cancelled once it ran that long.
        `span` (index, count) marks one of a job's candidates (#16): its progress is reported as that share of the job.
        """
        limit = job.get("time_limit_s")
        deadline = time.monotonic() + float(limit) if limit else None
        interval = min(self.poll_interval, benchmark.POLL_INTERVAL_S) if probe is not None else self.poll_interval
        pending: list[dict[str, Any]] = []
        last_progress: dict[str, Any] | None = None
        last_preview: str | None = None
        last_preview_at = 0.0
        last_flush = time.monotonic()
        reason: tuple[str, str, bool] | None = None
        cancel_deadline: float | None = None
        while True:
            status = self.adapter.status(engine_job_id)
            if probe is not None:
                probe.observe(status)
            percent = min(100.0, max(0.0, float(status.percent)))
            phase = status.phase or status.state
            if span is not None:
                phase = f"candidate {span[0] + 1}/{span[1]}: {phase}"
                percent = (span[0] * 100.0 + percent) / span[1]
            progress = {"phase": phase, "step": status.step, "total_steps": status.total_steps, "percent": percent}
            if progress != last_progress:
                pending.append({"kind": "progress", "data": progress})
                last_progress = progress
            if status.preview_path and status.preview_path != last_preview and time.monotonic() - last_preview_at >= self.preview_interval:
                last_preview, last_preview_at = status.preview_path, time.monotonic()  # at most one preview per interval
                preview = _preview_event(status.preview_path)
                if preview is not None:
                    pending.append(preview)
            terminal = status.state in TERMINAL_STATES
            if pending and (terminal or time.monotonic() - last_flush >= self.event_interval):
                cancel, preempt = self._flush(job, pending, engine_job_id, terminal)
                preempt = preempt and not terminal  # an engine failure that already happened stays what it was
                if reason is None and (cancel or preempt):
                    reason = CANCELLED if cancel else PREEMPTED
                last_flush = time.monotonic()
            elif not terminal and reason is None and time.monotonic() - last_flush >= self.event_interval:
                self._ask_core()  # nothing to post while the engine is inside a step: ask for a cancel or preemption anyway
                last_flush = time.monotonic()
            if terminal:
                return status, reason
            if reason is None and deadline is not None and time.monotonic() > deadline:
                reason = (benchmark.TIME_LIMIT_CODE, benchmark.time_limit_message(float(limit)), False)
            if reason is None:
                reason = self._cancel_reason(job["job_id"])
            if reason is not None:
                if cancel_deadline is None:
                    log.info("Cancelling job %s (%s).", job["job_id"], reason[0])
                    self.adapter.cancel(engine_job_id)
                    cancel_deadline = time.monotonic() + self.cancel_timeout
                elif time.monotonic() > cancel_deadline:
                    log.error("Engine did not stop job %s within %.0f s.", job["job_id"], self.cancel_timeout)
                    return EngineStatus(state="cancelled", phase="cancelled"), reason
            time.sleep(interval)

    def _cancel_reason(self, job_id: str) -> tuple[str, str, bool] | None:
        with self._lock:
            if job_id in self._cancel_ids:
                return CANCELLED
            if job_id in self._preempt_ids:
                return PREEMPTED
        return WORKER_STOPPED if self.stop.is_set() else None

    def _flush(self, job: dict[str, Any], pending: list[dict[str, Any]], engine_job_id: str, terminal: bool) -> tuple[bool, bool]:
        """Post pending events in batches of at most 100; returns whether the core asked to cancel and to preempt."""
        cancel = preempt = False
        try:
            while pending:
                ack = self.client.post_events(job["job_id"], job["lease_id"], pending[:MAX_EVENTS_PER_POST])
                cancel = cancel or ack["cancel_requested"]
                preempt = preempt or ack["preempt_requested"]
                del pending[:MAX_EVENTS_PER_POST]
        except ProtocolError as exc:
            if exc.status in (404, 409):
                if not terminal:
                    self.adapter.cancel(engine_job_id)
                raise LeaseLost from exc
            log.warning("Posting events for job %s failed: %s", job["job_id"], exc)
            pending.clear()
        except TRANSIENT_ERRORS as exc:
            log.warning("Posting events for job %s failed: %s", job["job_id"], exc)
            del pending[:-MAX_EVENTS_PER_POST]  # keep the newest for the next attempt
        return cancel, preempt

    def _run_candidates(self, job: dict[str, Any], engine_job: EngineJob, seeds: list[int]) -> None:
        """Quality loop (#16): generate one candidate per seed, score them all, upload only the best one's outputs.

        The engine generates the candidates one after another, each in its own output folder; a failure or a requested
        stop ends the whole job as it would a job of one candidate. The scorer then rates every candidate at once, so a
        vision-language model loads once per job. Each candidate's score goes out as a `log` event, then the choice; the
        other candidates' files go with the job's work folder and never reach the core.
        """
        if self.scorer is None:
            return self._fail(job, "scorer_unavailable", "This worker has no scorer, so it cannot choose among candidates.")
        candidates: list[scoring.Candidate] = []
        statuses: list[EngineStatus] = []
        for index, seed in enumerate(seeds):
            output_dir = os.path.join(engine_job.output_dir, f"candidate-{index + 1}")
            os.makedirs(output_dir)
            engine_job_id = self._submit(job, dataclasses.replace(engine_job, seed=seed, output_dir=output_dir))
            if engine_job_id is None:
                return None
            status, reason = self._follow(job, engine_job_id, span=(index, len(seeds)))
            if status.state != "succeeded":
                return self._unsuccessful(job, status, reason)
            files = self._outputs(job, engine_job_id)
            if files is None:
                return None
            candidates.append(scoring.Candidate(index, seed, tuple((f.path, f.media_type) for f in files)))
            statuses.append(status)
        stopped = self._cancel_reason(job["job_id"])
        if stopped is not None:
            code, message, retryable = stopped
            return self._fail(job, code, message, retryable=retryable)
        self._events(job, [{"kind": "progress", "data": {"phase": "scoring", "step": None, "total_steps": None, "percent": 100.0}}])
        if getattr(self.scorer, "needs_gpu", False):
            try:  # the scorer's model needs the memory the engine's model holds; the next job loads it again
                self.adapter.release()
            except Exception as exc:  # noqa: BLE001 - scoring may still fit; a failure to load shows as its own error
                log.warning("The engine could not free its model before scoring: %s", exc)
        try:
            scores = [float(score) for score in self.scorer.score(engine_job.prompt, candidates)]
            if len(scores) != len(candidates) or not all(math.isfinite(score) for score in scores):
                raise scoring.ScorerError(f"The scorer returned {len(scores)} scores for {len(candidates)} candidates.")
        except Exception as exc:  # noqa: BLE001 - a scorer failure fails the job, never the worker
            return self._fail(job, getattr(exc, "code", "scoring_failed"), f"The candidates could not be scored: {exc}")
        kept = scoring.best(scores)
        events = [
            {
                "kind": "log",
                "data": {
                    "message": f"Candidate {c.index + 1} of {len(candidates)} (seed {c.seed}) scored {score:.3f}.",
                    "candidate": c.index,
                    "seed": c.seed,
                    "score": score,
                },
            }
            for c, score in zip(candidates, scores, strict=True)
        ]
        events.append(
            {
                "kind": "log",
                "data": {
                    "message": f"Kept candidate {kept + 1} of {len(candidates)} (score {scores[kept]:.3f}, scorer {self.scorer.name}); "
                    "the others were discarded.",
                    "candidate_scores": scores,
                    "kept_candidate": kept,
                    "scorer": self.scorer.name,
                },
            }
        )
        self._events(job, events)
        files = [OutputFile(path=path, media_type=media_type, name=os.path.basename(path)) for path, media_type in candidates[kept].files]
        load_seconds = next((status.load_seconds for status in statuses if status.load_seconds), None)
        self._upload_and_complete(job, files, statuses[kept].accepted_extra, load_seconds, candidate=kept)
        return None

    def _run_likeness(self, job: dict[str, Any], paths: list[str]) -> None:
        """A likeness check (#14): the scorer rates each `candidate` input against the `reference` inputs; no engine runs
        and nothing is uploaded, the job completes with the scores."""
        if self.scorer is None:
            return self._fail(job, "scorer_unavailable", "This worker has no scorer, so it cannot check likeness.")
        items = list(zip(job.get("inputs", []), paths, strict=True))
        references = [(path, str(item.get("media_type") or "")) for item, path in items if item.get("role") == "reference"]
        candidates = [(path, str(item.get("media_type") or "")) for item, path in items if item.get("role") == "candidate"]
        self._events(job, [{"kind": "progress", "data": {"phase": "scoring", "step": None, "total_steps": None, "percent": 0.0}}])
        if getattr(self.scorer, "needs_gpu", False):
            try:  # the scorer's model needs the memory the engine's model holds; the next job loads it again
                self.adapter.release()
            except Exception as exc:  # noqa: BLE001 - scoring may still fit; a failure to load shows as its own error
                log.warning("The engine could not free its model before the likeness check: %s", exc)
        try:
            scores = [min(1.0, max(0.0, float(score))) for score in self.scorer.likeness(references, candidates)]
            if len(scores) != len(candidates) or not all(math.isfinite(score) for score in scores):
                raise scoring.ScorerError(f"The scorer returned {len(scores)} scores for {len(candidates)} images.")
        except Exception as exc:  # noqa: BLE001 - a scorer failure fails the job, never the worker
            return self._fail(job, getattr(exc, "code", "scoring_failed"), f"The likeness could not be rated: {exc}")
        version = self._engine_version
        self._close(job, "completed", lambda: self.client.complete(job["job_id"], job["lease_id"], [], version, likeness=scores))
        return None

    def _events(self, job: dict[str, Any], events: list[dict[str, Any]]) -> None:
        """Post events outside the engine's polling; a lost lease ends the job, other errors only lose the events."""
        try:
            self.client.post_events(job["job_id"], job["lease_id"], events)
        except ProtocolError as exc:
            if exc.status in (404, 409):
                raise LeaseLost from exc
            log.warning("Posting events for job %s failed: %s", job["job_id"], exc)
        except TRANSIENT_ERRORS as exc:
            log.warning("Posting events for job %s failed: %s", job["job_id"], exc)

    def _outputs(self, job: dict[str, Any], engine_job_id: str) -> list[OutputFile] | None:
        """The engine's output files of a succeeded job; None after failing the job when it has none or they cannot be read."""
        try:
            files = self.adapter.fetch_outputs(engine_job_id)
        except Exception as exc:  # noqa: BLE001
            self._fail(job, getattr(exc, "code", "engine_failed"), f"The engine's outputs could not be read: {exc}")
            return None
        if not files:
            self._fail(job, "no_outputs", "The engine finished without producing a file.")
            return None
        return files

    def _finish(
        self, job: dict[str, Any], engine_job_id: str, accepted_extra: tuple[str, ...] | None = None, load_seconds: float | None = None
    ) -> None:
        files = self._outputs(job, engine_job_id)
        if files is not None:
            self._upload_and_complete(job, files, accepted_extra, load_seconds)

    def _upload_and_complete(
        self,
        job: dict[str, Any],
        files: list[OutputFile],
        accepted_extra: tuple[str, ...] | None,
        load_seconds: float | None,
        candidate: int | None = None,
    ) -> None:
        completed: list[dict[str, Any]] = []
        used: set[str] = set()
        for output in files:
            name = output_name(output.name or os.path.basename(output.path), used)
            media_type = output.media_type if output.media_type in UPLOAD_MEDIA_TYPES else GENERIC_MEDIA_TYPE
            try:
                uploaded = self.client.upload_output(job["job_id"], name, output.path, media_type)
            except ProtocolError as exc:
                if exc.status in (404, 409):
                    raise LeaseLost from exc
                return self._fail(job, "upload_failed", f"The core refused output {name}: {exc}")
            except TRANSIENT_ERRORS as exc:
                return self._fail(job, "upload_failed", f"Output {name} could not be uploaded: {exc}", retryable=True)
            completed.append({"sha256": uploaded["sha256"], "media_type": media_type, "name": name})
        # The contract allows 100 keys of at most 64 characters; a longer list would get the whole completion refused.
        accepted = None if accepted_extra is None else [key for key in accepted_extra if 0 < len(key) <= 64][:100]
        self._close(
            job,
            "completed",
            lambda: self.client.complete(
                job["job_id"], job["lease_id"], completed, self._engine_version, accepted, load_seconds=load_seconds, candidate=candidate
            ),
        )

    def _finish_benchmark(self, job: dict[str, Any], probe: benchmark.BenchmarkProbe, load_seconds: float | None = None) -> None:
        """Complete a benchmark with its measurements; the engine's outputs are dropped with the job's work folder."""
        measurements = probe.measurements(self._take_peak_vram(job))
        self._close(
            job,
            "completed",
            lambda: self.client.complete(
                job["job_id"], job["lease_id"], [], self._engine_version, None, measurements=measurements, load_seconds=load_seconds
            ),
        )

    def _fail(self, job: dict[str, Any], code: str, message: str, *, retryable: bool = False) -> None:
        log.warning("Job %s failed: %s", job["job_id"], code)
        message = _short(message) or "The job failed."
        self._close(job, "failed", lambda: self.client.fail(job["job_id"], job["lease_id"], code, message, retryable))

    def _close(self, job: dict[str, Any], outcome: str, call: Callable[[], None]) -> None:
        """Report the outcome, retrying connection errors and 5xx answers with backoff until `close_timeout`."""
        self._take_peak_vram(job)  # while the job is still active: the core refuses events for a closed job
        deadline = time.monotonic() + self.close_timeout
        delay = self.retry_interval
        while True:
            try:
                call()
            except ProtocolError as exc:
                if exc.status in (404, 409):
                    log.warning("Core had already closed job %s (%s).", job["job_id"], exc)
                    return
                if exc.status < 500:
                    log.error("Reporting job %s as %s was refused: %s", job["job_id"], outcome, exc)
                    return
                error: Exception = exc
            except TRANSIENT_ERRORS as exc:
                error = exc
            else:
                log.info("Job %s %s.", job["job_id"], outcome)
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                log.error("Reporting job %s as %s failed; giving up after %.0f s: %s", job["job_id"], outcome, self.close_timeout, error)
                return
            log.warning("Reporting job %s as %s failed, retrying: %s", job["job_id"], outcome, error)
            # Not stop.wait(): a shutdown reaches here with the stop event already set.
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, MAX_CLOSE_BACKOFF)

    def _take_peak_vram(self, job: dict[str, Any]) -> int | None:
        """Read the job's peak VRAM once and post it as a `log` event with `peak_vram_mb`; never raises.

        Later calls for the same job return that reading without measuring or posting again; None when not measured.
        """
        if not self._peak_vram_valid:
            return self._peak_vram
        self._peak_vram_valid = False  # one reading and one event per job
        peak = self._peak_vram = peak_vram_mb()
        if peak is None:
            return None
        event = {"kind": "log", "data": {"message": f"Peak VRAM of the job in the worker process: {peak} MB.", "peak_vram_mb": peak}}
        try:
            self.client.post_events(job["job_id"], job["lease_id"], [event])
        except Exception as exc:  # noqa: BLE001 - a measurement must never keep the job from being closed
            log.warning("Posting the peak VRAM of job %s failed: %s", job["job_id"], exc)
        return peak


def output_name(raw: str, used: set[str]) -> str:
    """A unique output name matching the core's pattern `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`."""
    base = _UNSAFE_NAME_CHARS.sub("_", os.path.basename(raw)).lstrip("._-")[:128] or "output"
    stem, extension = os.path.splitext(base)
    name, counter = base, 1
    while name in used:
        suffix = f"-{counter}{extension}"
        name = (stem[: 128 - len(suffix)] or "output") + suffix
        counter += 1
    used.add(name)
    return name


def _health_body(health: EngineHealth) -> dict[str, Any]:
    return {
        "state": health.state if health.state in HEALTH_STATES else "failed",
        "vram_used_mb": health.vram_used_mb,
        "vram_total_mb": health.vram_total_mb,
        "detail": health.detail,
        "loaded_model": _loaded_body(health.loaded_model),
    }


def _loaded_body(loaded: tuple[str, str] | None) -> dict[str, str] | None:
    """The `LoadedModel` of an engine's `(engine model, quantization)`; None when it holds none or reports nonsense."""
    if not loaded or len(loaded) != 2 or not all(isinstance(part, str) and part for part in loaded):
        return None
    return {"engine_model": loaded[0][:200], "quant": loaded[1][:64]}


def _preview_event(path: str) -> dict[str, Any] | None:
    try:
        if os.path.getsize(path) > MAX_PREVIEW_BYTES:
            return None
        with open(path, "rb") as preview:
            data = preview.read()
    except OSError:
        return None
    media_type = {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}.get(os.path.splitext(path)[1].lower(), "image/png")
    return {"kind": "preview", "data": {"media_type": media_type, "data_base64": base64.b64encode(data).decode("ascii")}}


def _short(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_MESSAGE_CHARS else text[: MAX_MESSAGE_CHARS - 1] + "…"


def reset_peak_vram() -> bool:
    """Start measuring a job's peak VRAM; False when a reading after the job would not be that job's alone.

    The measurement uses the torch the engine imported, taken from `sys.modules` (the worker never imports it), and
    only once CUDA is initialised, so CUDA is never touched before the engine has set it up. While CUDA is not
    initialised there is nothing to reset: its peak statistics start when the engine initialises it during the job.
    """
    cuda = _initialised_cuda()
    if cuda is None:
        return True
    try:
        cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001 - VRAM figures are optional
        return False
    return True


def peak_vram_mb() -> int | None:
    """The most memory torch allocated on the GPU in this process since `reset_peak_vram`, in MB (MiB); None without CUDA."""
    cuda = _initialised_cuda()
    if cuda is None:
        return None
    try:
        return int(cuda.max_memory_allocated()) // _MIB
    except Exception:  # noqa: BLE001 - VRAM figures are optional
        return None


def _initialised_cuda() -> Any:
    """`torch.cuda` of the torch module the engine imported, once CUDA is initialised; otherwise None."""
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    try:
        return cuda if cuda is not None and cuda.is_initialized() else None
    except Exception:  # noqa: BLE001
        return None
