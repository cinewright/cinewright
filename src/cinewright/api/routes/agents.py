"""Agent tokens for MCP clients: list, create (the plaintext token is shown once) and revoke (#7)."""

from __future__ import annotations

from fastapi import APIRouter

from cinewright.api.deps import Core
from cinewright.api.problems import PROBLEM_RESPONSE
from cinewright.api.schemas import Agent, AgentCreate, AgentCreated, AgentList

router = APIRouter(tags=["agents"], responses={422: PROBLEM_RESPONSE})


@router.get("/agents", response_model=AgentList, operation_id="listAgents")
def list_agents(core: Core) -> AgentList:
    """Agents with a token, active ones first, with their limits and what they used: jobs in the last 24 hours, cost this month."""
    return core.list_agents()


@router.post("/agents", response_model=AgentCreated, status_code=201, operation_id="createAgent", responses={409: PROBLEM_RESPONSE})
def create_agent(spec: AgentCreate, core: Core) -> AgentCreated:
    """Create an agent token. The answer holds the token once; the core keeps only its hash.

    409 when an agent of this name has an active token. A revoked agent of the name gets the new token, so its earlier
    jobs stay under the same name.
    """
    return core.create_agent(spec)


@router.post("/agents/{agent_id}/revoke", response_model=Agent, operation_id="revokeAgent", responses={404: PROBLEM_RESPONSE})
def revoke_agent(agent_id: str, core: Core) -> Agent:
    """Revoke an agent token: the MCP client's next request is refused. Its jobs keep their attribution."""
    return core.revoke_agent(agent_id)
