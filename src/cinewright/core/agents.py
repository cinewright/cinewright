"""Agent tokens: who an MCP client is, how many jobs it may start and what they may cost (#7).

An agent is a row in `agents`. A token agent has a token, of which the core keeps only the SHA-256 (`token_hash`);
the plaintext `cwa_<agent id>_<secret>` is returned once, when it is created. Checking a token looks the agent up by
the id in the token and compares the hashes in constant time. Rows with an empty `token_hash` are agents an MCP
client named itself before tokens existed: they keep their jobs' attribution but never authenticate and are not
listed in Settings. Creating a token under such a name, or under the name of a revoked token, gives that agent the
new token, so its earlier jobs stay under the same name.

Limits apply when a job is queued, inside the same transaction that inserts it: the quota counts every job the agent
created in the last 24 hours (whatever became of it), the budget adds up the estimated cost of the agent's jobs since
the start of the calendar month in UTC (cancelled jobs excluded) plus the new job's. Local jobs cost EUR 0 until the
cost model of #19, so a budget alone does not stop local jobs yet.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from datetime import datetime, timedelta
from uuid import uuid4

from cinewright.api.schemas import Agent, AgentCreate, AgentCreated, AgentList
from cinewright.core.clock import from_iso, to_iso
from cinewright.core.errors import Conflict, NotFound, QuotaExceeded, Unauthorized

TOKEN_PREFIX = "cwa_"  # noqa: S105 - the public prefix of every agent token, no secret
_TOKEN = re.compile(r"^cwa_([0-9a-f]{32})_([A-Za-z0-9_-]{32,128})$")
QUOTA_WINDOW = timedelta(hours=24)
SETTINGS_HINT = "Create an agent token in Cinewright under Settings > Agent tokens"
MISSING_TOKEN = (
    f"The Cinewright MCP server needs an agent token. {SETTINGS_HINT} and add it to your MCP client "
    "as the HTTP header `Authorization: Bearer <token>`."
)
INVALID_TOKEN = f"This agent token is not valid. {SETTINGS_HINT} and use the token shown there."
REVOKED_TOKEN = f"This agent token was revoked in Settings. {SETTINGS_HINT} to connect this client again."


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def authenticate(conn: sqlite3.Connection, token: str) -> str:
    """The name of the agent a token belongs to; raises Unauthorized for an unknown, malformed or revoked token."""
    match = _TOKEN.fullmatch(token)
    row = conn.execute("SELECT name, token_hash, revoked_at FROM agents WHERE id = ?", (match[1],)).fetchone() if match else None
    stored = row["token_hash"] if row is not None and row["token_hash"] else "-" * 64  # an empty hash never matches
    if not hmac.compare_digest(token_hash(token).encode(), stored.encode()) or row is None:
        raise Unauthorized(INVALID_TOKEN)
    if row["revoked_at"] is not None:
        raise Unauthorized(REVOKED_TOKEN)
    return row["name"]


def create(conn: sqlite3.Connection, spec: AgentCreate, now: datetime) -> AgentCreated:
    """A new token for the agent `spec.name`; refuses a name whose token is in use."""
    row = conn.execute("SELECT id, token_hash, revoked_at FROM agents WHERE name = ?", (spec.name,)).fetchone()
    if row is not None and row["token_hash"] and row["revoked_at"] is None:
        raise Conflict(f"An agent named {spec.name} already has a token. Revoke it first or choose another name.")
    agent_id = row["id"] if row is not None else uuid4().hex
    token = f"{TOKEN_PREFIX}{agent_id}_{secrets.token_urlsafe(32)}"
    values = (token_hash(token), spec.quota_jobs_per_day, spec.budget_eur_per_month, to_iso(now))
    if row is None:
        conn.execute(
            "INSERT INTO agents (token_hash, quota_jobs_per_day, budget_eur_per_month, created_at, id, name) VALUES (?, ?, ?, ?, ?, ?)",
            (*values, agent_id, spec.name),
        )
    else:  # a self-declared or revoked agent of this name: its earlier jobs stay under the same name
        conn.execute(
            "UPDATE agents SET token_hash = ?, quota_jobs_per_day = ?, budget_eur_per_month = ?, created_at = ?, revoked_at = NULL "
            "WHERE id = ?",
            (*values, agent_id),
        )
    return AgentCreated(agent=get(conn, agent_id, now), token=token)


def revoke(conn: sqlite3.Connection, agent_id: str, now: datetime) -> Agent:
    """Revoke an agent's token at once; revoking twice keeps the first moment."""
    row = conn.execute("SELECT token_hash FROM agents WHERE id = ?", (agent_id,)).fetchone()
    if row is None or not row["token_hash"]:
        raise NotFound(f"Agent token {agent_id} does not exist.")
    conn.execute("UPDATE agents SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL", (to_iso(now), agent_id))
    return get(conn, agent_id, now)


def list_all(conn: sqlite3.Connection, now: datetime) -> AgentList:
    """Token agents, active ones first, newest first."""
    rows = conn.execute("SELECT * FROM agents WHERE token_hash != '' ORDER BY revoked_at IS NOT NULL, created_at DESC, name").fetchall()
    return AgentList(items=[_agent(conn, row, now) for row in rows])


def get(conn: sqlite3.Connection, agent_id: str, now: datetime) -> Agent:
    row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
    if row is None:
        raise NotFound(f"Agent token {agent_id} does not exist.")
    return _agent(conn, row, now)


def check_limits(conn: sqlite3.Connection, agent_id: str, cost_eur: float | None, now: datetime) -> None:
    """Refuse a new job of this agent when its token was revoked, or its quota or budget would be exceeded."""
    row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
    if row is None or not row["token_hash"]:
        return  # a self-declared agent from before tokens: no limits
    if row["revoked_at"] is not None:
        raise Unauthorized(REVOKED_TOKEN)
    quota = row["quota_jobs_per_day"]
    if quota is not None:
        since = to_iso(now - QUOTA_WINDOW)
        recent = conn.execute(
            "SELECT created_at FROM jobs WHERE agent_id = ? AND created_at >= ? ORDER BY created_at", (agent_id, since)
        ).fetchall()
        if len(recent) >= quota:
            free_at = from_iso(recent[len(recent) - quota]["created_at"]) + QUOTA_WINDOW
            raise QuotaExceeded(
                f"Agent {row['name']} has used its quota of {quota} jobs per 24 hours, so no job was created. "
                f"The next job can start at {to_iso(free_at)}; the quota can be changed by creating a new token in Settings.",
                quota_jobs_per_day=quota,
                retry_at=to_iso(free_at),
            )
    budget = row["budget_eur_per_month"]
    if budget is not None:
        if cost_eur is None:
            raise QuotaExceeded(
                f"Agent {row['name']} has a monthly budget, and the cost of this job is unknown, so no job was created.",
                budget_eur_per_month=budget,
            )
        spent = _cost_this_month(conn, agent_id, now)
        if spent + cost_eur > budget + 1e-9:
            raise QuotaExceeded(
                f"Agent {row['name']} would exceed its monthly budget of EUR {budget:.2f} (spent EUR {spent:.2f}, this job "
                f"EUR {cost_eur:.2f}), so no job was created.",
                budget_eur_per_month=budget,
                spent_eur=round(spent, 6),
            )


def _month_start(now: datetime) -> str:
    utc = datetime.fromisoformat(to_iso(now))
    return to_iso(utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0))


def _cost_this_month(conn: sqlite3.Connection, agent_id: str, now: datetime) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(cost_eur), 0) AS spent FROM jobs WHERE agent_id = ? AND created_at >= ? AND state != 'cancelled'",
        (agent_id, _month_start(now)),
    ).fetchone()
    return float(row["spent"])


def _agent(conn: sqlite3.Connection, row: sqlite3.Row, now: datetime) -> Agent:
    recent = conn.execute(
        "SELECT COUNT(*) AS n FROM jobs WHERE agent_id = ? AND created_at >= ?", (row["id"], to_iso(now - QUOTA_WINDOW))
    ).fetchone()
    return Agent(
        id=row["id"],
        name=row["name"],
        quota_jobs_per_day=row["quota_jobs_per_day"],
        budget_eur_per_month=row["budget_eur_per_month"],
        jobs_last_24h=recent["n"],
        cost_this_month_eur=_cost_this_month(conn, row["id"], now),
        created_at=from_iso(row["created_at"]),
        revoked_at=from_iso(row["revoked_at"]),
    )
