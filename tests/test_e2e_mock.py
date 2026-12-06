"""Walking skeleton end to end over real HTTP.

The real app runs on uvicorn with its own lifespan (real registry, real hardware detection) and the
mock worker runs as a separate process (`python -m cinewright_worker --engine mock`), registering with
the core's enrollment token. A t2i job goes from submission to a stored PNG asset with provenance,
its events arrive over SSE, and the MCP server answers over streamable HTTP at `/mcp`. An MCP client
also runs an I2V job with its own start image against an in-process mock worker with slower steps, so a
preview is kept while the client polls.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import anyio
import httpx
import httpx2
import pytest
import uvicorn
from conftest import mark_installed
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp_types import Implementation
from PIL import Image

from cinewright.app import create_app
from cinewright.config import Config
from cinewright.core.modelstore import plan_files
from cinewright.core.registry import Registry
from cinewright_worker.client import WorkerClient
from cinewright_worker.engines import MOCK_STAND_IN_MODELS
from cinewright_worker.engines.mock import MockAdapter, render_png
from cinewright_worker.loop import WorkerLoop

API = "/api/v1"
# z-image-turbo is bound to Wan2GP's z_image, which the mock worker serves as a stand-in for Wan2GP. Only its int8 is
# installed, so the job routes to int8 although bf16 comes first in the registry.
MODEL, QUANT = "z-image-turbo", "int8"
SEED = 1234
PROMPT = "A lighthouse on a cliff at dusk"
TOOLS = [
    "estimate",
    "fetch_asset",
    "job_status",
    "list_apps",
    "list_capabilities",
    "list_cast",
    "list_loras",
    "list_recipes",
    "remix_request",
    "search_library",
    "submit",
    "upload_asset",
]
I2V_MODEL, I2V_QUANT = "wan-2.2-i2v-14b", "int8"
AGENT = "e2e-agent"
STARTUP_TIMEOUT_S = 60  # the lifespan runs hardware detection (nvidia-smi has a 10 s timeout)
JOB_TIMEOUT_S = 60


class LiveCore:
    def __init__(self, url: str, server: uvicorn.Server) -> None:
        self.url = url
        self.server = server
        self.http = httpx.Client(base_url=url, timeout=30, trust_env=False)

    @property
    def enrollment_token(self) -> str:
        return self.server.config.app.state.enrollment_token

    @property
    def core(self):
        return self.server.config.app.state.core


@pytest.fixture
def live_core(home: Path) -> Iterator[LiveCore]:
    # Bind the socket first, so the port is known before the app is built and nothing can take it in between.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    app = create_app(config=Config(home=home, port=port))
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, lifespan="on", timeout_graceful_shutdown=2))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True, name="uvicorn")
    thread.start()
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while not server.started:
        assert thread.is_alive(), "uvicorn stopped during startup"
        assert time.monotonic() < deadline, "uvicorn did not start in time"
        time.sleep(0.05)
    core = LiveCore(f"http://127.0.0.1:{port}", server)
    try:
        yield core
    finally:
        core.http.close()
        server.should_exit = True
        thread.join(timeout=15)
        sock.close()
        assert not thread.is_alive(), "uvicorn did not stop"


@pytest.fixture
def mock_worker(live_core: LiveCore, home: Path, tmp_path: Path) -> Iterator[Path]:
    log_path = tmp_path / "worker.log"
    env = {
        **os.environ,
        "CINEWRIGHT_HOME": str(home),
        "CINEWRIGHT_CORE_URL": live_core.url,
        "CINEWRIGHT_ENROLLMENT_TOKEN": live_core.enrollment_token,
        "PYTHONUNBUFFERED": "1",
    }
    with log_path.open("wb") as log:
        process = subprocess.Popen([sys.executable, "-m", "cinewright_worker", "--engine", "mock"], env=env, stdout=log, stderr=log)
        try:
            yield log_path
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def worker_log(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def read_sse(response: httpx.Response) -> list[dict]:
    """Parse a server-sent event stream into `{"id", "event", "data"}` records, skipping comments."""
    events, record = [], {}
    for line in response.iter_lines():
        if not line:
            if "data" in record:
                events.append({**record, "data": json.loads(record["data"])})
            record = {}
        elif not line.startswith(":"):
            field, _, value = line.partition(":")
            record[field] = value.removeprefix(" ")
    return events


def agent_token(http: httpx.Client, name: str = AGENT) -> str:
    """Create an agent token as the Settings view does; MCP clients send it with every request."""
    created = http.post(f"{API}/agents", json={"name": name})
    assert created.status_code == 201, created.text
    return created.json()["token"]


def mcp_http(token: str) -> httpx2.AsyncClient:
    """The HTTP client an MCP client configured with the token uses, with the SDK's default timeouts."""
    return httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=httpx2.Timeout(30, read=300))


async def mcp_session(url: str, token: str) -> tuple[list[str], dict]:
    async with (
        mcp_http(token) as http,
        streamable_http_client(f"{url}/mcp", http_client=http) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        tools = await session.list_tools()
        result = await session.call_tool("list_capabilities", {})
    assert not result.is_error, result.content
    return sorted(tool.name for tool in tools.tools), json.loads(result.content[0].text)


def test_t2i_job_runs_end_to_end_with_the_mock_worker(live_core: LiveCore, mock_worker: Path):
    http = live_core.http
    mark_installed(live_core.core, (MODEL, QUANT))  # the router routes only installed quantizations
    request = {"capability": "t2i", "prompt": PROMPT, "model": MODEL, "params": {"seed": SEED}}

    # Registration: the router finds a route as soon as the worker serves the model.
    deadline = time.monotonic() + JOB_TIMEOUT_S
    while True:
        estimate = http.post(f"{API}/estimate", json=request)
        assert estimate.status_code == 200, estimate.text
        if estimate.json()["feasible"]:
            break
        assert time.monotonic() < deadline, f"the mock worker did not register:\n{worker_log(mock_worker)}"
        time.sleep(0.2)
    assert estimate.json()["cost_eur"] == 0

    submitted = http.post(f"{API}/jobs", json=request)
    assert submitted.status_code == 202, submitted.text
    job_id = submitted.json()["id"]
    route = submitted.json()["route"]
    assert (route["model_id"], route["quant"], route["host_id"], route["engine"]) == (MODEL, QUANT, "local", "wan2gp")

    # A job-filtered stream replays the job's history and ends after its terminal state.
    with http.stream("GET", f"{API}/events", params={"job_id": job_id}, timeout=JOB_TIMEOUT_S) as stream:
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("text/event-stream")
        events = read_sse(stream)
    assert events, f"no events arrived:\n{worker_log(mock_worker)}"
    assert all(event["data"]["job_id"] == job_id for event in events)
    # Previews are live only: no SSE id, and the seq of the job's latest stored event.
    assert all("id" not in event for event in events if event["event"] == "preview")
    stored = [event for event in events if event["event"] != "preview"]
    assert [event["data"]["seq"] for event in stored] == list(range(1, len(stored) + 1))
    assert [event["id"] for event in stored] == [f"{job_id}:{event['data']['seq']}" for event in stored]
    states = [event["data"]["data"]["state"] for event in events if event["event"] == "state"]
    assert states[0] == "queued"
    assert "running" in states
    assert states[-1] == "succeeded", f"{states}\n{worker_log(mock_worker)}"
    progress = [event["data"]["data"] for event in events if event["event"] == "progress"]
    assert progress and progress[-1]["percent"] == 100

    job = http.get(f"{API}/jobs/{job_id}").json()
    assert job["state"] == "succeeded"
    assert job["client"] == "ui"
    assert len(job["outputs"]) == 1
    sha256 = job["outputs"][0]

    content = http.get(f"{API}/assets/{sha256}/content")
    assert content.status_code == 200
    assert content.headers["content-type"] == "image/png"
    assert hashlib.sha256(content.content).hexdigest() == sha256
    with Image.open(io.BytesIO(content.content)) as image:
        assert image.format == "PNG"
        image.verify()

    provenance = http.get(f"{API}/assets/{sha256}/provenance")
    assert provenance.status_code == 200
    record = provenance.json()
    assert record["schema"] == "cinewright.provenance/1"
    with Image.open(io.BytesIO(content.content)) as image:
        made = f"{image.width}x{image.height}"
    assert record["asset"] == {"sha256": sha256, "media_type": "image/png", "size_bytes": len(content.content), "resolution": made}
    assert record["seed"] == SEED
    assert record["prompt"] == PROMPT
    assert record["job_id"] == job_id
    assert (record["model"]["id"], record["model"]["engine"], record["model"]["engine_version"]) == (MODEL, "wan2gp", "mock-1")
    assert record["model"]["quant"] == QUANT
    # The int8 transformer, then the shared files with the host's text encoder variant (int8 until one is chosen).
    planned = plan_files(Registry.load(), MODEL, QUANT, "int8")
    assert record["model"]["file_sha256"] == [file.sha256 for file in planned]
    assert [file.shared for file in planned].count(False) == 1 and len(planned) > 1
    # Registry defaults fill what the request left open; an image records no frames or fps. The mock reports no extras.
    assert record["params"] == {
        "resolution": "1024x1024",
        "steps": 8,
        "frames": None,
        "fps": None,
        "guidance": 0,
        "scale": None,
        "audio": None,
        "grayscale": None,
        "extra": None,
        "quality": "balanced",
        "aspect": None,
    }
    assert (record["host"]["id"], record["host"]["kind"]) == ("local", "local")
    assert record["client"]["kind"] == "ui"

    tools, capabilities = anyio.run(mcp_session, live_core.url, agent_token(http))
    assert tools == TOOLS
    assert MODEL in {item["model_id"] for item in capabilities["items"]}


@pytest.fixture
def slow_mock_worker(live_core: LiveCore) -> Iterator[WorkerLoop]:
    """The mock worker as `python -m cinewright_worker --engine mock` builds it, in-process and with slower steps."""
    adapter = MockAdapter(models=MOCK_STAND_IN_MODELS, engine="wan2gp", step_seconds=0.25)
    client = WorkerClient(live_core.url, timeout=10)
    loop = WorkerLoop(
        adapter, client, live_core.enrollment_token, lease_wait=1.0, poll_interval=0.05, event_interval=0.1, preview_interval=0.1
    )
    thread = threading.Thread(target=loop.run, daemon=True, name="slow-mock-worker")
    thread.start()
    try:
        yield loop
    finally:
        loop.stop.set()
        thread.join(timeout=20)
        assert not thread.is_alive(), "the worker loop did not stop"


async def mcp_i2v(url: str, image: bytes, token: str) -> dict:
    """Upload a start image, submit I2V with it, poll job_status until it ends, fetch the output; returns what it saw.

    The client declares another name than its token's agent; the core records the token's.
    """
    seen: dict = {"previews": []}
    async with (
        mcp_http(token) as http,
        streamable_http_client(f"{url}/mcp", http_client=http) as (read, write),
        ClientSession(read, write, client_info=Implementation(name="declared-client", version="1")) as session,
    ):
        await session.initialize()
        content = base64.b64encode(image).decode("ascii")
        uploaded = await session.call_tool("upload_asset", {"content_base64": content, "media_type": "image/png"})
        assert not uploaded.is_error, uploaded.content
        seen["upload"] = uploaded.structured_content
        request = {
            "capability": "i2v",
            "prompt": "The lighthouse beam sweeps across the sea",
            "model": I2V_MODEL,
            "inputs": [{"sha256": seen["upload"]["sha256"], "role": "start"}],
            "params": {"seed": SEED, "steps": 10},
        }
        submitted = await session.call_tool("submit", {"request": request})
        assert not submitted.is_error, submitted.content
        job_id = submitted.structured_content["job_id"]
        deadline = time.monotonic() + JOB_TIMEOUT_S
        while True:
            status = await session.call_tool("job_status", {"job_id": job_id})
            assert not status.is_error, status.content
            seen["previews"] += [block for block in status.content if block.type == "image"]
            if status.structured_content["state"] in ("succeeded", "failed", "cancelled"):
                break
            assert time.monotonic() < deadline, f"the job did not end: {status.structured_content}"
            await anyio.sleep(0.05)
        seen["status"] = status.structured_content
        seen["job_id"] = job_id
        if seen["status"]["outputs"]:
            seen["output"] = await session.call_tool("fetch_asset", {"sha256": seen["status"]["outputs"][0]})
            seen["input"] = await session.call_tool("fetch_asset", {"sha256": seen["upload"]["sha256"]})
    return seen


def test_an_mcp_agent_runs_i2v_with_its_own_start_image(live_core: LiveCore, slow_mock_worker: WorkerLoop):
    mark_installed(live_core.core, (I2V_MODEL, I2V_QUANT))
    start_image = render_png(99, 64, 48)
    seen = anyio.run(mcp_i2v, live_core.url, start_image, agent_token(live_core.http))

    assert seen["upload"] == {
        "sha256": hashlib.sha256(start_image).hexdigest(),
        "media_type": "image/png",
        "size_bytes": len(start_image),
        "data_class": "private",
    }
    assert seen["status"]["state"] == "succeeded", seen["status"]
    assert seen["previews"], "job_status showed no preview while the job ran"
    with Image.open(io.BytesIO(base64.b64decode(seen["previews"][0].data))) as preview:
        assert preview.format == "PNG"

    output = seen["output"]
    assert not output.is_error, output.content
    record = output.structured_content
    assert record["provenance"]["parents"] == [{"sha256": seen["upload"]["sha256"], "role": "start"}]
    assert record["provenance"]["job_id"] == seen["job_id"]
    assert record["provenance"]["client"] == {"kind": "mcp", "agent": AGENT}
    assert record["provenance"]["model"]["id"] == I2V_MODEL
    [image] = [block for block in output.content if block.type == "image"]
    assert hashlib.sha256(base64.b64decode(image.data)).hexdigest() == record["sha256"]

    uploaded = seen["input"].structured_content
    assert uploaded["provenance"]["client"] == {"kind": "mcp", "agent": AGENT}
    assert uploaded["job_id"] is None
