"""Persistent job queue in SQLite with pull leases.

A worker leases the next `queued` job whose route it can serve (same host and engine, engine model
in the worker's list): interactive before batch, then oldest first. Among batch jobs, those of the
engine model and quantization the worker's engine holds go first, so it need not load another model
(#170); at most `max_bundled` leases in a row pass an older batch job this way. The worker reports
the model it holds with each lease request (`LeaseRequest.loaded_model`; none after a failed load or
a release); a request that leaves it out counts the model of the worker's latest lease. Interactive
jobs are never reordered. A lease lasts `lease_seconds` and is extended by every authenticated worker call for the
job and by the worker's heartbeat; an expired lease puts the job back into the queue, or fails it
after `max_attempts` leases.

Preemption (#6): while a worker runs a batch job and a queued interactive job that it serves may be
leased, the core asks it to preempt (`preemptions`, sent in the heartbeat and events
acknowledgements). The worker stops the engine job and fails it with code `preempted`, and
`requeue_preempted` puts it back into the queue without counting the attempt. The engine cannot
pause a job, so it restarts from its first step at its next lease.

Retryable failures the worker reports wait `retry_backoff` before the next lease (`jobs.not_before`);
expired or abandoned leases, shutdowns (the core's, and a worker's own: `worker_stopped`) and
preemptions requeue at once.

A worker runs one job at a time and asks for a lease only when it is idle, so a job still leased
to a worker that asks for a new one was dropped without a report: it is released as abandoned
(requeued, cancelled if a cancel was requested, or failed after `max_attempts`) before the new
lease is granted. Otherwise the heartbeat would keep that job's lease alive for as long as the
worker process lives.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from types import EllipsisType
from typing import Any
from uuid import uuid4

from cinewright.api.schemas import EventKind, JobError, JobState, Priority, Route
from cinewright.core.clock import to_iso
from cinewright.core.notify import Notifier
from cinewright.core.registry import Registry

LEASE_SECONDS = 120.0
MAX_ATTEMPTS = 3
RETRY_BACKOFF_S = 10.0  # wait before the first retry of a retryable failure; doubles with every further attempt
MAX_RETRY_BACKOFF_S = 120.0
MAX_BUNDLED_LEASES = 4  # leases in a row that may pass an older batch job for the model the worker ran last
PREEMPTED = "preempted"  # error code of a batch job the worker stopped for an interactive job
WORKER_STOPPED = "worker_stopped"  # error code of a job the worker stopped because it was stopped itself
ACTIVE_STATES = (JobState.LEASED.value, JobState.RUNNING.value)

Emit = Callable[[str, EventKind, dict[str, Any]], None]


@dataclass(frozen=True)
class WorkerRecord:
    id: str
    host_id: str
    engine: str
    engine_version: str | None
    models: frozenset[str]
    scorer: str | None = None  # the vision-language model it scores with (#16); it then also takes likeness checks (#14)


RECIPE_STEP_FAILED = "recipe_step_failed"  # error code of a recipe step whose need failed (#12)

# Columns of the jobs table that transition() may set (db/migrations/0001_initial.sql).

JOB_COLUMNS = frozenset(
    {
        "state",
        "priority",
        "capability",
        "data_class",
        "request",
        "route",
        "seed",
        "client",
        "agent_id",
        "progress",
        "eta_seconds",
        "error",
        "attempts",
        "cancel_requested",
        "worker_id",
        "lease_id",
        "lease_expires_at",
        "started_at",
        "finished_at",
        "not_before",
    }
)


@dataclass
class Tx:
    """A write transaction: the connection, its timestamp and the events to publish after commit.

    `emit` stores an event in `job_events`; `broadcast` publishes one to live subscribers only. `unsuccessful` lists the
    jobs that failed or were cancelled in it, whose uploads the core drops before commit. `after_commit` holds changes
    of in-memory state that must only happen once the transaction committed; the core runs them right after the
    commit, still serialized with every other write transaction, and drops them on a rollback.
    """

    conn: sqlite3.Connection
    now: datetime
    emit: Emit
    broadcast: Emit
    wake_workers: bool = False
    unsuccessful: list[str] = field(default_factory=list)
    after_commit: list[Callable[[], None]] = field(default_factory=list)


def transition(tx: Tx, job_id: str, state: JobState, data: dict[str, Any] | None = None, **columns: Any) -> None:
    """Set a job's state (plus other columns) and record the state event."""
    values = {"state": state.value, **columns}
    unknown = set(values) - JOB_COLUMNS
    if unknown:
        raise ValueError(f"not a jobs column: {', '.join(sorted(unknown))}")
    assignments = ", ".join(f"{name} = ?" for name in values)
    # Column names are checked against JOB_COLUMNS above; every value is a bound parameter.
    query = f"UPDATE jobs SET {assignments} WHERE id = ?"  # noqa: S608
    # Semgrep's raw-query rule cannot see the allowlist check, hence the inline suppression.
    tx.conn.execute(query, (*values.values(), job_id))  # nosemgrep
    tx.emit(job_id, EventKind.STATE, {"state": state.value, **(data or {})})
    if state == JobState.QUEUED:
        tx.wake_workers = True
    if state in (JobState.FAILED, JobState.CANCELLED):
        tx.unsuccessful.append(job_id)


def end_waiting_steps(tx: Tx) -> None:
    """End the recipe steps that wait for a step that failed or was cancelled in this transaction (#12), and so on down.

    A step whose need was cancelled is cancelled; one whose need failed fails with `recipe_step_failed`. Each ended step
    joins `tx.unsuccessful`, so the steps that wait for it end too.
    """
    index = 0
    while index < len(tx.unsuccessful):
        ended = tx.conn.execute("SELECT state, step, error FROM jobs WHERE id = ?", (tx.unsuccessful[index],)).fetchone()
        waiting = tx.conn.execute(
            "SELECT jobs.id, jobs.step, jobs.recipe FROM job_needs JOIN jobs ON jobs.id = job_needs.job_id "
            "WHERE job_needs.needs_job_id = ? AND jobs.state IN ('queued', 'awaiting_approval')",
            (tx.unsuccessful[index],),
        ).fetchall()
        index += 1
        for row in waiting:
            if ended["state"] == JobState.CANCELLED.value:
                transition(tx, row["id"], JobState.CANCELLED, {"reason": "step_cancelled"}, finished_at=to_iso(tx.now))
                continue
            cause = JobError.model_validate_json(ended["error"]) if ended["error"] else None
            of = " of the recipe" if row["recipe"] is not None else ""  # else the upscale step of tier best (#147)
            if cause is not None and cause.code == RECIPE_STEP_FAILED:
                message = cause.message  # it names the step that failed first and why
            else:
                why = f" ({cause.code}: {cause.message})" if cause is not None else ""
                message = f"Step {ended['step']}{of} failed{why}, so step {row['step']}, which uses its output, did not run."
            # The upscale step of tier best passes on the render's ways out (#142): they patch the request as sent.
            alternatives = cause.alternatives if cause is not None and row["recipe"] is None else []
            error = JobError(code=RECIPE_STEP_FAILED, message=message, alternatives=alternatives)
            transition(
                tx, row["id"], JobState.FAILED, {"error": error.model_dump()}, error=error.model_dump_json(), finished_at=to_iso(tx.now)
            )


def retry_backoff(attempts: int, base: float = RETRY_BACKOFF_S) -> float:
    """Seconds a job waits after its `attempts`-th lease failed retryably: `base`, doubled per further attempt, capped."""
    return min(base * 2 ** max(0, attempts - 1), MAX_RETRY_BACKOFF_S)


class Scheduler:
    def __init__(
        self,
        registry: Registry,
        *,
        lease_seconds: float = LEASE_SECONDS,
        max_attempts: int = MAX_ATTEMPTS,
        retry_backoff_s: float = RETRY_BACKOFF_S,
        max_bundled: int = MAX_BUNDLED_LEASES,
    ) -> None:
        self.registry = registry
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.retry_backoff_s = retry_backoff_s
        self.max_bundled = max_bundled
        self.wakeup = Notifier()
        # Per worker: the (engine model, quantization) its engine holds, as it reported or as its latest lease implies, and
        # how many leases in a row passed an older batch job for it. Kept in memory and changed only after a lease
        # committed (`Tx.after_commit`), which the core runs while it still holds the lock that serializes its write
        # transactions.
        self._loaded: dict[str, tuple[str, str] | None] = {}
        self._bundled: dict[str, int] = {}

    def serves(self, worker: WorkerRecord, route: Route) -> bool:
        model = self.registry.get(route.model_id)
        if model is not None and model.understander:
            # A vision-language model runs in no worker of its own: a worker of its host that scores with it takes the job
            # (a likeness check, #14).
            return route.host_id == worker.host_id and worker.scorer is not None
        binding = self.registry.binding(route.model_id, route.quant, route.engine)
        return (
            binding is not None
            and route.host_id == worker.host_id
            and route.engine == worker.engine
            and binding.model_type in worker.models
        )

    def lease_next(
        self, tx: Tx, worker: WorkerRecord, *, abandon: bool = True, loaded: tuple[str, str] | None | EllipsisType = ...
    ) -> sqlite3.Row | None:
        """Lease the next job the worker serves; first release its abandoned jobs unless `abandon` is False.

        `loaded` is the (engine model, quantization) the worker's engine holds as it asks, None for none; `...` (not
        reported) keeps the model of its latest lease.
        """
        if abandon:
            self.abandon(tx, worker.id)
        candidates = [(row, route) for row, route in self._ready(tx) if self.serves(worker, route)]
        if not candidates:
            if loaded is not ...:
                tx.after_commit.append(lambda: self._loaded.__setitem__(worker.id, loaded))
            return None
        held = self._loaded.get(worker.id) if loaded is ... else loaded
        job_id, remember = self._pick(worker.id, candidates, held)
        tx.after_commit.append(remember)  # a rolled-back lease leaves the bundling state as it was
        transition(
            tx,
            job_id,
            JobState.LEASED,
            {"worker_id": worker.id},
            worker_id=worker.id,
            lease_id=uuid4().hex,
            lease_expires_at=self.expiry(tx.now),
            attempts=tx.conn.execute("SELECT attempts + 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()[0],
            not_before=None,
        )
        return tx.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()

    def next_candidate(self, tx: Tx, worker: WorkerRecord) -> sqlite3.Row | None:
        """The first queued job the worker serves and may lease now, in lease order (without bundling); None if none."""
        return next((row for row, route in self._ready(tx) if self.serves(worker, route)), None)

    @staticmethod
    def _ready(tx: Tx, priority: Priority | None = None) -> list[tuple[sqlite3.Row, Route]]:
        """Queued jobs a worker may lease now (no retry backoff left, and for a recipe step every step it uses succeeded),
        in lease order: interactive first, then oldest."""
        wanted = priority.value if priority is not None else None
        rows = tx.conn.execute(
            "SELECT id, priority, route FROM jobs WHERE state = 'queued' AND (not_before IS NULL OR not_before <= ?) "
            "AND (? IS NULL OR priority = ?) AND NOT EXISTS (SELECT 1 FROM job_needs JOIN jobs AS needed ON needed.id = "
            "job_needs.needs_job_id WHERE job_needs.job_id = jobs.id AND needed.state != 'succeeded') "
            "ORDER BY CASE priority WHEN 'interactive' THEN 0 ELSE 1 END, created_at, rowid",
            (to_iso(tx.now), wanted, wanted),
        ).fetchall()
        return [(row, Route.model_validate_json(row["route"])) for row in rows]

    def _engine_model(self, route: Route) -> tuple[str, str] | None:
        binding = self.registry.binding(route.model_id, route.quant, route.engine)
        return (binding.model_type, route.quant) if binding is not None else None

    def _pick(
        self, worker_id: str, candidates: list[tuple[sqlite3.Row, Route]], held: tuple[str, str] | None
    ) -> tuple[str, Callable[[], None]]:
        """The job to lease from the worker's candidates (in lease order); bundles batch jobs by the model it holds.

        An interactive candidate always comes first and is taken as it is. Among batch jobs, the oldest one of the engine
        model and quantization the worker holds (`held`) goes before older jobs of other models, at most `max_bundled`
        times in a row. Returns the job id and the change of the bundling state, to apply once the lease committed.
        """
        first, route = candidates[0]
        chosen = first
        bundled = self._bundled.get(worker_id, 0)
        if first["priority"] == Priority.BATCH.value:
            same = next((c for c in candidates if held is not None and self._engine_model(c[1]) == held), None)
            if same is not None and same[0] is not first and bundled < self.max_bundled:
                chosen, route = same
                bundled += 1
            else:
                bundled = 0
        model = self._engine_model(route)

        def remember() -> None:
            self._loaded[worker_id] = model
            self._bundled[worker_id] = bundled

        return chosen["id"], remember

    def forget_workers(self, keep: set[str]) -> None:
        """Drop the bundling state of every worker not in `keep`; run it only where `remember` may run (after commit)."""
        for worker_id in set(self._loaded) - keep:
            del self._loaded[worker_id]
        for worker_id in set(self._bundled) - keep:
            del self._bundled[worker_id]

    def preemptions(self, tx: Tx, worker: WorkerRecord) -> list[str]:
        """The worker's active batch jobs to stop for an interactive job: one it serves is queued and may be leased now.

        A job whose cancellation was requested is not preempted; the cancel goes first.
        """
        active = tx.conn.execute(
            "SELECT id FROM jobs WHERE worker_id = ? AND state IN (?, ?) AND priority = ? AND cancel_requested = 0",
            (worker.id, *ACTIVE_STATES, Priority.BATCH.value),
        ).fetchall()
        if not active or not any(self.serves(worker, route) for _, route in self._ready(tx, Priority.INTERACTIVE)):
            return []
        return [row["id"] for row in active]

    def requeue_preempted(self, tx: Tx, row: sqlite3.Row) -> None:
        """Return a batch job its worker stopped for an interactive job to the queue at once; the attempt does not count."""
        cleared = {"worker_id": None, "lease_id": None, "lease_expires_at": None}
        attempts = max(0, row["attempts"] - 1)
        transition(tx, row["id"], JobState.QUEUED, {"reason": PREEMPTED}, progress=None, attempts=attempts, not_before=None, **cleared)

    @staticmethod
    def next_ready_in(conn: sqlite3.Connection, now: datetime) -> float | None:
        """Seconds until the earliest retry backoff of a queued job ends; None when no queued job waits for one."""
        row = conn.execute("SELECT MIN(not_before) AS at FROM jobs WHERE state = 'queued' AND not_before > ?", (to_iso(now),)).fetchone()
        if row is None or row["at"] is None:
            return None
        return max(0.0, (datetime.fromisoformat(row["at"]) - now).total_seconds())

    def expiry(self, now: datetime) -> str:
        return to_iso(now + timedelta(seconds=self.lease_seconds))

    def extend(self, tx: Tx, worker_id: str, job_id: str | None = None) -> None:
        if job_id is None:
            tx.conn.execute(
                "UPDATE jobs SET lease_expires_at = ? WHERE worker_id = ? AND state IN (?, ?)",
                (self.expiry(tx.now), worker_id, *ACTIVE_STATES),
            )
        else:
            tx.conn.execute("UPDATE jobs SET lease_expires_at = ? WHERE id = ? AND worker_id = ?", (self.expiry(tx.now), job_id, worker_id))

    def release(self, tx: Tx, row: sqlite3.Row, reason: str, error: JobError, *, backoff: bool = False) -> JobState:
        """Take a job away from its worker: cancel it if requested, requeue it, or fail it after too many attempts.

        With `backoff` (a retryable failure the worker reported) a requeued job waits `retry_backoff` before its next
        lease; its state event then carries `retry_at`. A `worker_stopped` failure never waits.
        """
        backoff = backoff and error.code != WORKER_STOPPED
        cleared = {"worker_id": None, "lease_id": None, "lease_expires_at": None}
        if row["cancel_requested"]:
            transition(tx, row["id"], JobState.CANCELLED, {"reason": reason}, finished_at=to_iso(tx.now), **cleared)
            return JobState.CANCELLED
        if row["attempts"] >= self.max_attempts:
            failure = error.model_copy(update={"retryable": False})
            transition(
                tx,
                row["id"],
                JobState.FAILED,
                {"reason": reason, "error": failure.model_dump()},
                error=failure.model_dump_json(),
                finished_at=to_iso(tx.now),
                **cleared,
            )
            return JobState.FAILED
        if backoff:
            retry_at = to_iso(tx.now + timedelta(seconds=retry_backoff(row["attempts"], self.retry_backoff_s)))
            data = {"reason": reason, "retry_at": retry_at}
            transition(tx, row["id"], JobState.QUEUED, data, progress=None, not_before=retry_at, **cleared)
        else:
            transition(tx, row["id"], JobState.QUEUED, {"reason": reason}, progress=None, **cleared)
        return JobState.QUEUED

    def abandon(self, tx: Tx, worker_id: str) -> int:
        """Release every job still leased to a worker that asks for a new lease; returns how many."""
        rows = tx.conn.execute("SELECT * FROM jobs WHERE worker_id = ? AND state IN (?, ?)", (worker_id, *ACTIVE_STATES)).fetchall()
        error = JobError(
            code="lease_abandoned",
            message="The worker asked for a new job without reporting on this one, so the core took it back.",
            retryable=True,
        )
        for row in rows:
            self.release(tx, row, "lease_abandoned", error)
        return len(rows)

    def requeue_for_shutdown(self, tx: Tx) -> int:
        """Return every leased or running job to the queue because the core stops; returns how many.

        The attempt does not count, since the job did not fail: it runs again after the next start. A job whose
        cancellation was requested is cancelled instead.
        """
        rows = tx.conn.execute("SELECT * FROM jobs WHERE state IN (?, ?)", ACTIVE_STATES).fetchall()
        cleared = {"worker_id": None, "lease_id": None, "lease_expires_at": None}
        for row in rows:
            if row["cancel_requested"]:
                transition(tx, row["id"], JobState.CANCELLED, {"reason": "shutdown"}, finished_at=to_iso(tx.now), **cleared)
                continue
            transition(
                tx, row["id"], JobState.QUEUED, {"reason": "shutdown"}, progress=None, attempts=max(0, row["attempts"] - 1), **cleared
            )
        return len(rows)

    def expire(self, tx: Tx) -> int:
        rows = tx.conn.execute(
            "SELECT * FROM jobs WHERE state IN (?, ?) AND lease_expires_at < ?", (*ACTIVE_STATES, to_iso(tx.now))
        ).fetchall()
        error = JobError(code="lease_expired", message=f"The worker stopped reporting for {self.lease_seconds:g} s, so the lease expired.")
        for row in rows:
            self.release(tx, row, "lease_expired", error)
        return len(rows)
