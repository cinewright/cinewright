"""Agent tokens (#7): `/mcp` needs one, the token decides the agent, revocation and the quota apply at once.

The MCP tests talk JSON-RPC over streamable HTTP to the full app with a real core, so they prove that the core, not the
MCP client, decides who the agent is.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json

import pytest
from conftest import API, assert_problem, register_worker

from cinewright.api.schemas import (
    PROBLEM_QUOTA_EXCEEDED,
    PROBLEM_UNAUTHORIZED,
    AgentCreate,
    Asset,
    ClientKind,
    Job,
    JobRequest,
    WorkerRegistration,
)
from cinewright.core import agents
from cinewright.core.errors import Conflict, NotFound, QuotaExceeded, Unauthorized

PROTOCOL = "2025-11-25"
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json", "MCP-Protocol-Version": PROTOCOL}
REQUEST = {"capability": "t2i", "prompt": "a lighthouse at dusk"}
OUTPUT = b"\x89PNG\r\n\x1a\n" + b"agent-output"
OLD = "0123456789abcdef0123456789abcdef"  # id of an agent from before tokens


def rpc(method: str, params: dict | None = None, id: int | None = None) -> dict:  # noqa: A002 - JSON-RPC field name
    message: dict = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        message["params"] = params
    if id is not None:
        message["id"] = id
    return message


def messages(response) -> list[dict]:
    if response.headers["content-type"].startswith("application/json"):
        return [response.json()]
    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:") and line[5:].strip()]


def create_token(client, name: str, **limits) -> dict:
    response = client.post(f"{API}/agents", json={"name": name, **limits})
    assert response.status_code == 201, response.text
    return response.json()


def open_session(client, token: str | None, client_name: str = "Claude Desktop") -> dict[str, str]:
    """Initialize an MCP session; returns the headers of its further requests."""
    auth = {"Authorization": f"Bearer {token}"} if token else {}
    init = {"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": client_name, "version": "1"}}
    response = client.post("/mcp", json=rpc("initialize", init, id=1), headers={**HEADERS, **auth})
    assert response.status_code == 200, response.text
    session = {**HEADERS, **auth, "Mcp-Session-Id": response.headers["mcp-session-id"]}
    assert client.post("/mcp", json=rpc("notifications/initialized"), headers=session).status_code == 202
    return session


def call_tool(client, session: dict[str, str], name: str, arguments: dict, id: int = 2):  # noqa: A002
    return client.post("/mcp", json=rpc("tools/call", {"name": name, "arguments": arguments}, id=id), headers=session)


def tool_result(response) -> dict:
    assert response.status_code == 200, response.text
    return messages(response)[0]["result"]


def run_job(client, worker: dict[str, str]) -> str:
    """Lease the next job as the worker, upload one output and complete it; returns the output's hash."""
    granted = client.post(f"{API}/worker/lease", json={"wait_seconds": 0}, headers=worker).json()["job"]
    job_id, lease_id = granted["job_id"], granted["lease_id"]
    put = client.put(f"{API}/worker/jobs/{job_id}/outputs/image.png", content=OUTPUT, headers={**worker, "Content-Type": "image/png"})
    assert put.status_code == 201, put.text
    sha = put.json()["sha256"]
    outputs = [{"sha256": sha, "media_type": "image/png", "name": "image.png"}]
    done = client.post(f"{API}/worker/jobs/{job_id}/complete", json={"lease_id": lease_id, "outputs": outputs}, headers=worker)
    assert done.status_code == 204, done.text
    return sha


def job_count(client) -> int:
    return len(client.get(f"{API}/jobs").json()["items"])


# ---------------------------------------------------------------------- the /mcp gate


@pytest.mark.parametrize("authorization", [None, "Bearer ", "Basic dXNlcjpwYXNz", "cwa_no_scheme"])
def test_mcp_request_without_a_token_is_refused_with_how_to_create_one(client, authorization):
    headers = {**HEADERS, **({"Authorization": authorization} if authorization else {})}
    init = {"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
    response = client.post("/mcp", json=rpc("initialize", init, id=1), headers=headers)
    problem = assert_problem(response, 401, PROBLEM_UNAUTHORIZED)
    assert "Settings > Agent tokens" in problem.detail and "Authorization: Bearer" in problem.detail
    assert response.headers["www-authenticate"].startswith("Bearer")
    assert client.get("/mcp", headers={"Accept": "text/event-stream"}).status_code == 401  # every method, not only POST


def test_mcp_request_with_an_unknown_token_is_refused(client):
    real = create_token(client, "Real Agent")["token"]
    agent_id = real.split("_")[1]
    for token in ("cwa_" + "0" * 32 + "_" + "x" * 43, f"cwa_{agent_id}_" + "x" * 43, real + "x"):
        response = client.post("/mcp", json=rpc("ping", id=1), headers={**HEADERS, "Authorization": f"Bearer {token}"})
        problem = assert_problem(response, 401, PROBLEM_UNAUTHORIZED)
        assert "Settings > Agent tokens" in problem.detail


# ---------------------------------------------------------------------- attribution from the token


def test_jobs_uploads_and_provenance_name_the_tokens_agent_not_the_declared_client(client):
    worker = register_worker(client)
    token = create_token(client, "Studio Bot")["token"]
    session = open_session(client, token, client_name="Claude Desktop")  # declares a different name

    image = b"\x89PNG\r\n\x1a\n" + b"agent start image"
    uploaded = tool_result(
        call_tool(client, session, "upload_asset", {"content_base64": base64.b64encode(image).decode(), "media_type": "image/png"})
    )
    assert uploaded["isError"] is False, uploaded
    sha_in = uploaded["structuredContent"]["sha256"]
    assert sha_in == hashlib.sha256(image).hexdigest()
    input_asset = Asset.model_validate(client.get(f"{API}/assets/{sha_in}").json())
    assert (input_asset.provenance.client.kind, input_asset.provenance.client.agent) == ("mcp", "Studio Bot")

    submitted = tool_result(call_tool(client, session, "submit", {"request": REQUEST}, id=3))
    assert submitted["isError"] is False, submitted
    job = Job.model_validate(client.get(f"{API}/jobs/{submitted['structuredContent']['job_id']}").json())
    assert (job.client, job.agent) == ("mcp", "Studio Bot")

    sha_out = run_job(client, worker)
    provenance = Asset.model_validate(client.get(f"{API}/assets/{sha_out}").json()).provenance
    assert provenance.job_id == job.id
    assert (provenance.client.kind, provenance.client.agent) == ("mcp", "Studio Bot")


def test_a_tool_call_without_the_token_header_is_refused_by_the_core(client):
    token = create_token(client, "Studio Bot")["token"]
    session = open_session(client, token)
    without = {key: value for key, value in session.items() if key != "Authorization"}
    assert call_tool(client, without, "submit", {"request": REQUEST}).status_code == 401
    assert job_count(client) == 0


# ---------------------------------------------------------------------- revocation


def test_a_revoked_token_is_refused_immediately(client):
    created = create_token(client, "Short Lived")
    session = open_session(client, created["token"])
    assert tool_result(call_tool(client, session, "list_capabilities", {}))["isError"] is False

    revoked = client.post(f"{API}/agents/{created['agent']['id']}/revoke")
    assert revoked.status_code == 200 and revoked.json()["revoked_at"] is not None

    refused = call_tool(client, session, "submit", {"request": REQUEST}, id=3)  # the same, already open session
    problem = assert_problem(refused, 401, PROBLEM_UNAUTHORIZED)
    assert "revoked" in problem.detail
    direct = {"X-Cinewright-Client": "mcp", "Authorization": f"Bearer {created['token']}"}
    assert_problem(client.post(f"{API}/jobs", json=REQUEST, headers=direct), 401, PROBLEM_UNAUTHORIZED)
    assert job_count(client) == 0


def test_a_token_revoked_between_check_and_queueing_creates_no_job(core):
    registration = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_image"], health={"state": "ready"})
    core.register_worker(registration, core.enrollment_token)
    created = core.create_agent(AgentCreate(name="Racer"))
    name = core.authenticate_agent(created.token)
    core.revoke_agent(created.agent.id)
    with pytest.raises(Unauthorized, match="revoked"):
        core.submit_job(JobRequest.model_validate(REQUEST), ClientKind.MCP, name)
    assert core.list_jobs(None, None, 10).items == []


# ---------------------------------------------------------------------- quota and budget


def test_exceeding_the_quota_answers_with_a_problem_and_creates_no_job(client):
    register_worker(client)
    created = create_token(client, "Busy Bot", quota_jobs_per_day=2)
    headers = {"X-Cinewright-Client": "mcp", "Authorization": f"Bearer {created['token']}"}
    for _ in range(2):
        assert client.post(f"{API}/jobs", json=REQUEST, headers=headers).status_code == 202

    problem = assert_problem(client.post(f"{API}/jobs", json=REQUEST, headers=headers), 429, PROBLEM_QUOTA_EXCEEDED)
    assert "quota of 2 jobs per 24 hours" in problem.detail and "no job was created" in problem.detail
    assert job_count(client) == 2

    session = open_session(client, created["token"])  # over MCP the problem becomes a tool error
    result = tool_result(call_tool(client, session, "submit", {"request": REQUEST}))
    assert result["isError"] is True and "quota" in result["content"][0]["text"]
    assert job_count(client) == 2

    listed = client.get(f"{API}/agents").json()["items"][0]
    assert (listed["name"], listed["jobs_last_24h"], listed["quota_jobs_per_day"]) == ("Busy Bot", 2, 2)
    client.app.state.core.clock.advance(24 * 3600)  # the oldest job leaves the window
    register_worker(client)  # the first worker missed its heartbeats meanwhile
    assert client.post(f"{API}/jobs", json=REQUEST, headers=headers).status_code == 202
    assert client.post(f"{API}/jobs", json=REQUEST, headers=headers).status_code == 202
    assert client.post(f"{API}/jobs", json=REQUEST, headers=headers).status_code == 429


def test_ui_jobs_have_no_quota(client):
    register_worker(client)
    create_token(client, "Busy Bot", quota_jobs_per_day=1)
    for _ in range(3):
        assert client.post(f"{API}/jobs", json=REQUEST).status_code == 202


def test_local_jobs_cost_nothing_against_a_budget(client):
    register_worker(client)
    created = create_token(client, "Thrifty", budget_eur_per_month=0)
    headers = {"X-Cinewright-Client": "mcp", "Authorization": f"Bearer {created['token']}"}
    assert client.post(f"{API}/jobs", json=REQUEST, headers=headers).status_code == 202
    assert client.get(f"{API}/agents").json()["items"][0]["cost_this_month_eur"] == 0


def test_the_budget_adds_up_this_months_job_costs(core):
    created = core.create_agent(AgentCreate(name="Spender", budget_eur_per_month=1.0))
    agent_id = created.agent.id
    now = core.clock()
    with core.db.transaction() as conn:
        agents.check_limits(conn, agent_id, 1.0, now)  # exactly the budget
        with pytest.raises(QuotaExceeded, match="monthly budget"):
            agents.check_limits(conn, agent_id, 1.01, now)
        with pytest.raises(QuotaExceeded, match="unknown"):
            agents.check_limits(conn, agent_id, None, now)
        insert = (
            "INSERT INTO jobs (id, state, priority, capability, data_class, request, seed, client, agent_id, cost_eur, created_at) "
            "VALUES (?, ?, 'interactive', 't2i', 'private', '{}', 1, 'mcp', ?, ?, ?)"
        )
        conn.execute(insert, ("spent", "succeeded", agent_id, 0.75, "2026-11-02T00:00:00.000000+00:00"))
        conn.execute(insert, ("cancelled", "cancelled", agent_id, 5.0, "2026-11-03T00:00:00.000000+00:00"))
        conn.execute(insert, ("last-month", "succeeded", agent_id, 5.0, "2026-10-31T23:59:59.000000+00:00"))
        agents.check_limits(conn, agent_id, 0.25, now)
        with pytest.raises(QuotaExceeded) as refused:
            agents.check_limits(conn, agent_id, 0.26, now)
    assert refused.value.extensions["spent_eur"] == 0.75
    assert core.list_agents().items[0].cost_this_month_eur == 0.75


# ---------------------------------------------------------------------- storage and Settings routes


def test_only_the_hash_is_stored_and_the_token_is_shown_once(client):
    created = create_token(client, "Claude Code", quota_jobs_per_day=50, budget_eur_per_month=5)
    token = created["token"]
    assert token.startswith("cwa_") and len(token) > 60
    assert created["agent"] | {"id": None, "created_at": None} == {
        "id": None,
        "name": "Claude Code",
        "quota_jobs_per_day": 50,
        "budget_eur_per_month": 5.0,
        "jobs_last_24h": 0,
        "cost_this_month_eur": 0.0,
        "created_at": None,
        "revoked_at": None,
    }
    [row] = client.app.state.core.db.query("SELECT * FROM agents")
    assert row["token_hash"] == hashlib.sha256(token.encode()).hexdigest()
    assert token not in json.dumps(dict(row))
    listed = client.get(f"{API}/agents")
    assert listed.status_code == 200 and token not in listed.text and row["token_hash"] not in listed.text


def test_tokens_are_compared_in_constant_time(core, monkeypatch):
    token = core.create_agent(AgentCreate(name="Timing")).token
    calls: list[tuple[bytes, bytes]] = []
    real = hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(agents.hmac, "compare_digest", spy)
    assert core.authenticate_agent(token) == "Timing"
    with pytest.raises(Unauthorized):
        core.authenticate_agent("cwa_" + "f" * 32 + "_" + "y" * 43)  # unknown agent: still one comparison
    assert len(calls) == 2


def test_names_self_declared_and_revoked_agents(core):
    with core.db.transaction() as conn:  # an agent an MCP client named itself before tokens existed
        conn.execute(
            "INSERT INTO agents (id, name, token_hash, created_at) VALUES (?, 'claude-code', '', '2026-11-01T00:00:00+00:00')", (OLD,)
        )
    assert core.list_agents().items == []  # not a token agent
    with pytest.raises(Unauthorized):
        core.authenticate_agent(f"cwa_{OLD}_" + "x" * 43)  # an empty hash never matches

    adopted = core.create_agent(AgentCreate(name="claude-code"))
    assert adopted.agent.id == OLD  # earlier jobs stay under the same name

    with pytest.raises(Conflict, match="already has a token"):
        core.create_agent(AgentCreate(name="claude-code"))
    first = core.revoke_agent(OLD).revoked_at
    assert core.revoke_agent(OLD).revoked_at == first  # revoking twice keeps the first moment
    with pytest.raises(Unauthorized, match="revoked"):
        core.authenticate_agent(adopted.token)

    renewed = core.create_agent(AgentCreate(name="claude-code"))
    assert renewed.agent.id == OLD and renewed.agent.revoked_at is None
    assert core.authenticate_agent(renewed.token) == "claude-code"
    with pytest.raises(Unauthorized):
        core.authenticate_agent(adopted.token)  # the old token stays dead
    with pytest.raises(NotFound):
        core.revoke_agent("missing")


def test_agent_routes_validate_and_answer_problems(client):
    for body in (
        {"name": ""},
        {"name": "bad/name"},
        {"name": "x" * 65},
        {"name": "ok", "quota_jobs_per_day": 0},
        {"name": "ok", "extra": 1},
    ):
        assert_problem(client.post(f"{API}/agents", json=body), 422)
    create_token(client, "Dup")
    assert_problem(client.post(f"{API}/agents", json={"name": "Dup"}), 409)
    assert_problem(client.post(f"{API}/agents/unknown/revoke"), 404)
    active = create_token(client, "Active")
    revoked = create_token(client, "Revoked")
    client.post(f"{API}/agents/{revoked['agent']['id']}/revoke")
    names = [item["name"] for item in client.get(f"{API}/agents").json()["items"]]
    assert names == ["Active", "Dup", "Revoked"] and active["agent"]["revoked_at"] is None
