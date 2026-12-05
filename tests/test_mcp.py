"""MCP server: tool list, the API call behind each tool, the tool surface, and the HTTP transport."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from mcp.server.mcpserver.exceptions import ToolError

from cinewright.api import schemas
from cinewright.api.deps import UPLOAD_MEDIA_TYPES
from cinewright.mcp.server import CLIENT_HEADER, MAX_UPLOAD_BYTES, authorization, build_mcp_app, tool_surface
from cinewright_worker.engines.mock import encode_png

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
PNG = encode_png(2, 2, bytes(range(12)))
SHA = hashlib.sha256(PNG).hexdigest()
PREVIEW = {"media_type": "image/png", "data_base64": base64.b64encode(PNG).decode("ascii")}
NOW = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
REQUEST = {"capability": "t2i", "prompt": "A lighthouse at dusk", "params": {"resolution": "1024x1024", "seed": 7}}
PROTOCOL = "2025-11-25"
HOST = "http://127.0.0.1:8737"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def job(state: str = "queued") -> dict:
    return schemas.Job(
        id="job-1",
        generation_id="job-1",
        state=state,
        request=schemas.JobRequest.model_validate(REQUEST),
        progress=schemas.Progress(phase="inference", step=4, total_steps=8, percent=50),
        eta_seconds=12.5,
        client=schemas.ClientKind.MCP,
        outputs=[SHA],
        created_at=NOW,
    ).model_dump(mode="json")


def asset(sha256: str = SHA, media_type: str = "image/png", size_bytes: int = len(PNG), data_class: str = "private") -> dict:
    provenance = schemas.Provenance(
        asset=schemas.ProvenanceAsset(sha256=sha256, media_type=media_type, size_bytes=size_bytes), created_at=NOW, seed=7
    )
    return schemas.Asset(
        sha256=sha256,
        media_type=media_type,
        size_bytes=size_bytes,
        data_class=data_class,
        job_id="job-1",
        created_at=NOW,
        provenance=provenance,
    ).model_dump(mode="json", by_alias=True)


class FakeAPI:
    """httpx.MockTransport handler answering the internal API routes the tools use."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.job_state = "running"
        self.preview: dict | None = PREVIEW  # None: the core keeps no preview (404)
        self.asset = asset()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        route = (request.method, request.url.path)
        if route == ("GET", "/api/v1/capabilities"):
            return httpx.Response(200, json=schemas.CapabilityList(items=[]).model_dump(mode="json"))
        if route == ("POST", "/api/v1/estimate"):
            return httpx.Response(200, json=schemas.Estimate(feasible=True, eta_seconds=30, cost_eur=0).model_dump(mode="json"))
        if route == ("POST", "/api/v1/jobs"):
            schemas.JobRequest.model_validate_json(request.content)
            return httpx.Response(202, json=job())
        if route == ("GET", "/api/v1/jobs/job-1"):
            return httpx.Response(200, json=job(self.job_state))
        if route == ("GET", "/api/v1/jobs/job-1/preview") and self.preview is not None:
            return httpx.Response(200, json=self.preview)
        if route == ("GET", f"/api/v1/assets/{SHA}/remix-request"):
            return httpx.Response(200, json={**REQUEST, "params": {**REQUEST["params"], "seed": None}})
        if route == ("GET", f"/api/v1/assets/{SHA}"):
            return httpx.Response(200, json=self.asset)
        if route == ("GET", f"/api/v1/assets/{SHA}/content"):
            return httpx.Response(200, content=PNG, headers={"Content-Type": "image/png"})
        if route == ("POST", "/api/v1/assets"):
            media_type = request.headers["content-type"]
            sha256 = hashlib.sha256(request.content).hexdigest()
            return httpx.Response(201, json=asset(sha256, media_type, len(request.content), request.url.params["data_class"]))
        if route == ("GET", "/api/v1/recipes"):
            body = {
                "type": schemas.PROBLEM_NOT_IMPLEMENTED,
                "title": "Not implemented yet",
                "status": 501,
                "detail": "Recipes arrive in phase 2.",
            }
            return httpx.Response(501, json=body, headers={"Content-Type": "application/problem+json"})
        if route == ("GET", "/api/v1/jobs") and request.url.params.get("generation_id") == "job-1":
            items = [{**job(), "id": f"job-{n}", "variation": n - 1} for n in (2, 1)]  # newest first, as the core lists them
            return httpx.Response(200, json={"items": items, "next_cursor": None})
        if route == ("GET", "/api/v1/assets") and "q" in request.url.params:
            item = asset()
            item["provenance"]["prompt"] = "A lighthouse at dusk"
            return httpx.Response(200, json={"items": [item], "next_cursor": None, "totals": {"count": 7, "size_bytes": 99}})
        if route == ("GET", "/api/v1/cast"):
            return httpx.Response(200, json=schemas.CastList(items=[]).model_dump(mode="json"))
        if route == ("GET", "/api/v1/loras"):
            return httpx.Response(200, json=schemas.LoraList(items=[]).model_dump(mode="json"))
        if route == ("GET", "/api/v1/apps"):
            return httpx.Response(200, json=schemas.AppList(items=[]).model_dump(mode="json"))
        return httpx.Response(404, json={"title": "Not found", "status": 404})


@pytest.fixture
def api() -> FakeAPI:
    return FakeAPI()


def make_app(api: FakeAPI):
    return build_mcp_app(httpx.AsyncClient(transport=httpx.MockTransport(api), base_url=HOST))


async def call(app, name: str, arguments: dict | None = None) -> dict:
    return (await call_result(app, name, arguments)).structured_content


async def call_result(app, name: str, arguments: dict | None = None):
    result = await app.server.call_tool(name, arguments or {})
    assert not result.is_error, result.content
    assert json.loads(result.content[0].text) == result.structured_content  # the JSON also comes as the first text block
    return result


def images(result) -> list:
    return [block for block in result.content if block.type == "image"]


@pytest.mark.anyio
async def test_tools_are_exactly_the_specified_set(api):
    tools = await make_app(api).server.list_tools()
    assert sorted(tool.name for tool in tools) == TOOLS
    assert all(tool.description and len(tool.description) < 160 for tool in tools)


@pytest.mark.anyio
async def test_each_tool_calls_its_api_route(api):
    app = make_app(api)
    assert await call(app, "list_capabilities") == {"items": []}
    assert (await call(app, "estimate", {"request": REQUEST}))["feasible"] is True
    assert await call(app, "submit", {"request": REQUEST}) == {
        "job_id": "job-1",
        "state": "queued",
        "generation_id": "job-1",
        "job_ids": ["job-1"],
    }
    status = await call(app, "job_status", {"job_id": "job-1"})
    assert status == {
        "id": "job-1",
        "state": "running",
        "progress": job()["progress"],
        "eta_seconds": 12.5,
        "outputs": [SHA],
        "error": None,
    }
    fetched = await call(app, "fetch_asset", {"sha256": SHA})
    assert fetched["content_url"] == f"http://127.0.0.1:8737/api/v1/assets/{SHA}/content"
    assert fetched["provenance"]["schema"] == "cinewright.provenance/1"
    assert await call(app, "list_cast") == {"items": []}
    assert await call(app, "list_loras") == {"items": []}
    assert await call(app, "list_apps") == {"items": []}
    assert [(r.method, r.url.path) for r in api.requests] == [
        ("GET", "/api/v1/capabilities"),
        ("POST", "/api/v1/estimate"),
        ("POST", "/api/v1/jobs"),
        ("GET", "/api/v1/jobs/job-1"),
        ("GET", "/api/v1/jobs/job-1/preview"),
        ("GET", f"/api/v1/assets/{SHA}"),
        ("GET", f"/api/v1/assets/{SHA}/content"),
        ("GET", "/api/v1/cast"),
        ("GET", "/api/v1/loras"),
        ("GET", "/api/v1/apps"),
    ]
    submitted = api.requests[2]
    assert submitted.headers[CLIENT_HEADER] == "mcp"
    assert "authorization" not in submitted.headers and "x-cinewright-agent" not in submitted.headers  # no HTTP request here
    assert json.loads(submitted.content) == {
        **REQUEST,
        "inputs": [],
        "priority": "interactive",
        "data_class": "private",
        "quality": "balanced",
        "loras": [],
        "count": 1,
        "candidates": 1,
        "cast": [],
        "cast_loras": True,
    } | {"params": {**REQUEST["params"], "extra": {}}}
    assert CLIENT_HEADER not in api.requests[1].headers  # only submit creates jobs


@pytest.mark.anyio
async def test_submit_passes_the_quality_loop_option_on(api):
    # #16: the number of candidates reaches `POST /jobs` unchanged; the MCP server adds no logic of its own.
    app = make_app(api)
    await call(app, "submit", {"request": {**REQUEST, "candidates": 4}})
    sent = api.requests[0]
    assert (sent.method, sent.url.path) == ("POST", "/api/v1/jobs")
    assert json.loads(sent.content)["candidates"] == 4


@pytest.mark.anyio
async def test_submit_passes_a_batch_priority_on(api):
    # An MCP job is interactive unless the agent picks `batch` (#6), which then queues behind the user's jobs.
    app = make_app(api)
    await call(app, "submit", {"request": {**REQUEST, "priority": "batch"}})
    assert json.loads(api.requests[0].content)["priority"] == "batch"


@pytest.mark.anyio
async def test_estimate_asks_for_one_estimate_per_quality_tier_when_told_to(api):
    app = make_app(api)
    request = {**REQUEST, "quality": "draft", "aspect": "9:16"}
    await call(app, "estimate", {"request": request, "tiers": True})
    sent = api.requests[-1]
    assert (sent.url.path, sent.url.params.get("tiers")) == ("/api/v1/estimate", "true")
    body = json.loads(sent.content)
    assert (body["quality"], body["aspect"]) == ("draft", "9:16")
    await call(app, "estimate", {"request": REQUEST})
    assert "tiers" not in api.requests[-1].url.params


@pytest.mark.anyio
async def test_submit_with_variations_returns_every_job_of_the_generation(api):
    result = await call(make_app(api), "submit", {"request": {**REQUEST, "count": 2}})
    assert result == {"job_id": "job-1", "state": "queued", "generation_id": "job-1", "job_ids": ["job-1", "job-2"]}
    assert json.loads(api.requests[0].content)["count"] == 2
    assert (api.requests[1].url.path, api.requests[1].url.params["generation_id"]) == ("/api/v1/jobs", "job-1")


@pytest.mark.anyio
async def test_remix_request_returns_the_request_that_made_an_asset(api):
    remix = await call(make_app(api), "remix_request", {"sha256": SHA})
    assert remix["prompt"] == REQUEST["prompt"] and remix["params"]["seed"] is None
    assert api.requests[-1].url.path == f"/api/v1/assets/{SHA}/remix-request"


@pytest.mark.anyio
async def test_search_library_passes_the_filters_and_returns_compact_items(api):
    found = await call(make_app(api), "search_library", {"q": "light", "media": "image", "favourite": True, "limit": 5})
    sent = api.requests[-1]
    assert sent.url.path == "/api/v1/assets"
    assert dict(sent.url.params) == {"limit": "5", "q": "light", "media": "image", "favourite": "true"}
    assert found["items"] == [
        {
            "sha256": SHA,
            "media_type": "image/png",
            "created_at": found["items"][0]["created_at"],
            "favourite": False,
            "prompt": "A lighthouse at dusk",
        }
    ]
    assert found["totals"] == {"count": 7, "size_bytes": 99}


@pytest.mark.anyio
async def test_content_url_follows_the_core_url(api):
    other_port = build_mcp_app(httpx.AsyncClient(transport=httpx.MockTransport(api), base_url="http://127.0.0.1:9100"))
    assert (await call(other_port, "fetch_asset", {"sha256": SHA}))["content_url"].startswith("http://127.0.0.1:9100/api/v1/assets/")
    explicit = build_mcp_app(httpx.AsyncClient(transport=httpx.MockTransport(api), base_url=HOST), public_url="http://localhost:9200/")
    assert (await call(explicit, "fetch_asset", {"sha256": SHA}))["content_url"].startswith("http://localhost:9200/api/v1/assets/")


@pytest.mark.anyio
async def test_problems_become_tool_errors(api):
    app = make_app(api)
    with pytest.raises(ToolError, match=r"Not implemented yet \(HTTP 501\): Recipes arrive in phase 2\."):
        await app.server.call_tool("list_recipes", {})
    with pytest.raises(ToolError):
        await app.server.call_tool("fetch_asset", {"sha256": "../../etc"})
    with pytest.raises(ToolError, match="HTTP 404"):
        await app.server.call_tool("job_status", {"job_id": "a/../../assets"})
    assert api.requests[-1].url.raw_path == b"/api/v1/jobs/a%2F..%2F..%2Fassets"


@pytest.mark.anyio
async def test_job_status_adds_the_running_jobs_preview_as_image_content(api):
    app = make_app(api)
    result = await call_result(app, "job_status", {"job_id": "job-1"})
    [image] = images(result)
    assert (image.mime_type, image.data) == ("image/png", PREVIEW["data_base64"])
    assert result.structured_content["state"] == "running"

    api.preview = None  # the core keeps none yet: 404, which is no error
    assert images(await call_result(app, "job_status", {"job_id": "job-1"})) == []
    for bad in (
        {"media_type": "text/html", "data_base64": PREVIEW["data_base64"]},
        {"media_type": "image/png", "data_base64": "D:\\clips\\start.png"},
        {"media_type": "image/png", "data_base64": base64.b64encode(b"x" * (256 * 1024 + 1)).decode()},
        {"media_type": "image/png"},
    ):
        api.preview = bad  # the core passes on what the worker sent unchecked
        assert images(await call_result(app, "job_status", {"job_id": "job-1"})) == []

    api.job_state, api.preview = "succeeded", PREVIEW
    before = len(api.requests)
    assert images(await call_result(app, "job_status", {"job_id": "job-1"})) == []
    assert [r.url.path for r in api.requests[before:]] == ["/api/v1/jobs/job-1"]  # only a running job has a preview


@pytest.mark.anyio
async def test_fetch_asset_returns_small_images_as_image_content(api):
    app = make_app(api)
    result = await call_result(app, "fetch_asset", {"sha256": SHA})
    [image] = images(result)
    assert (image.mime_type, base64.b64decode(image.data)) == ("image/png", PNG)
    assert result.structured_content["provenance"]["asset"]["sha256"] == SHA

    for media_type, size in (("video/mp4", len(PNG)), ("image/png", 1024**2 + 1)):
        api.asset = asset(media_type=media_type, size_bytes=size)
        before = len(api.requests)
        result = await call_result(app, "fetch_asset", {"sha256": SHA})
        assert images(result) == [] and "content_url" in result.structured_content
        assert [r.url.path for r in api.requests[before:]] == [f"/api/v1/assets/{SHA}"]  # the content is never fetched


@pytest.mark.anyio
async def test_tool_output_schemas_stay_json_objects(api):
    tools = {tool.name: tool for tool in await make_app(api).server.list_tools()}
    for name in ("job_status", "fetch_asset"):  # returning a CallToolResult keeps the structured output schema
        assert tools[name].output_schema == {"additionalProperties": True, "title": f"{name}DictOutput", "type": "object"}


@pytest.mark.anyio
async def test_upload_asset_posts_the_decoded_bytes_attributed_to_the_agent(api):
    app = make_app(api)
    arguments = {"content_base64": base64.b64encode(PNG).decode(), "media_type": "image/png"}
    uploaded = await call(app, "upload_asset", arguments)
    assert uploaded == {"sha256": SHA, "media_type": "image/png", "size_bytes": len(PNG), "data_class": "private"}
    posted = api.requests[-1]
    assert (posted.method, posted.url.path, posted.url.params["data_class"]) == ("POST", "/api/v1/assets", "private")
    assert posted.content == PNG and posted.headers["content-type"] == "image/png"
    assert posted.headers[CLIENT_HEADER] == "mcp" and "x-cinewright-agent" not in posted.headers

    await call(app, "upload_asset", {**arguments, "data_class": "biometric"})
    assert api.requests[-1].url.params["data_class"] == "biometric"


def test_upload_asset_takes_no_file_name():
    lines = {line.split("(", 1)[0]: json.loads(line.split("(", 1)[1][:-1]) for line in tool_surface()}
    schema = lines["upload_asset"]
    assert sorted(schema["properties"]) == ["content_base64", "data_class", "media_type"]
    assert schema["required"] == ["content_base64", "media_type"]
    assert schema["properties"]["media_type"]["enum"] == sorted(UPLOAD_MEDIA_TYPES)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"content_base64": "D:\\clips\\start.png", "media_type": "image/png"}, "not strict base64"),
        ({"content_base64": "file:///C:/Users/me/start.png", "media_type": "image/png"}, "not strict base64"),
        ({"content_base64": "data:image/png;base64," + base64.b64encode(PNG).decode(), "media_type": "image/png"}, "not strict base64"),
        ({"content_base64": base64.encodebytes(PNG * 20).decode(), "media_type": "image/png"}, "not strict base64"),  # line breaks
        ({"content_base64": base64.b64encode(PNG).decode().rstrip("="), "media_type": "image/png"}, "not strict base64"),
        ({"content_base64": base64.b64encode(b"\0" * (MAX_UPLOAD_BYTES + 1)).decode(), "media_type": "image/png"}, "exceeds 25 MiB"),
        ({"content_base64": base64.b64encode(PNG).decode(), "media_type": "text/html"}, "media_type"),
    ],
    ids=["windows-path", "file-url", "data-url", "line-breaks", "unpadded", "too-large", "media-type"],
)
async def test_upload_asset_refuses_what_is_not_strict_base64_content(api, arguments, message):
    with pytest.raises(ToolError, match=message):
        await make_app(api).server.call_tool("upload_asset", arguments)
    assert api.requests == []  # nothing reached the core, so nothing was stored


def test_tool_surface_is_stable():
    lines = tool_surface()
    assert lines == tool_surface() == sorted(lines)
    assert [line.split("(", 1)[0] for line in lines] == TOOLS
    by_name = {line.split("(", 1)[0]: json.loads(line.split("(", 1)[1][:-1]) for line in lines}
    assert by_name["submit"]["required"] == ["request"]
    assert "ctx" not in by_name["submit"]["properties"]
    assert by_name["fetch_asset"]["properties"]["sha256"]["pattern"] == "^[0-9a-f]{64}$"
    assert by_name["list_capabilities"]["properties"] == {}


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"authorization": "Bearer cwa_x"}, "Bearer cwa_x"),
        ({"authorization": ""}, None),
        ({}, None),
        (None, None),
    ],
)
def test_authorization_comes_from_the_tool_calls_http_request(headers, expected):
    assert authorization(SimpleNamespace(headers=headers)) == expected
    assert authorization(None) is None


# ---------------------------------------------------------------------- streamable HTTP transport


def sse_messages(response: httpx.Response) -> list[dict]:
    if response.headers["content-type"].startswith("application/json"):
        return [response.json()]
    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:") and line[5:].strip()]


def rpc(method: str, params: dict | None = None, id: int | None = None) -> dict:  # noqa: A002 - JSON-RPC field name
    message = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        message["params"] = params
    if id is not None:
        message["id"] = id
    return message


HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json", "MCP-Protocol-Version": PROTOCOL}


@pytest.mark.anyio
async def test_http_round_trip_passes_the_requests_token_on(api):
    mcp_app = make_app(api)
    core = FastAPI()
    core.add_route("/mcp", mcp_app.asgi_app)
    async with mcp_app.lifespan(), httpx.AsyncClient(transport=httpx.ASGITransport(app=core), base_url=HOST) as client:
        init = {"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "Claude\x07 Desktop\n", "version": "1"}}
        response = await client.post("/mcp", json=rpc("initialize", init, id=1), headers={**HEADERS, "Authorization": "Bearer first"})
        assert response.status_code == 200
        assert sse_messages(response)[0]["result"]["serverInfo"]["name"] == "cinewright"
        # Each tool call passes on the token of its own HTTP request, not the one the session started with.
        session = {**HEADERS, "Mcp-Session-Id": response.headers["mcp-session-id"], "Authorization": "Bearer cwa_token"}
        assert (await client.post("/mcp", json=rpc("notifications/initialized"), headers=session)).status_code == 202

        listed = sse_messages(await client.post("/mcp", json=rpc("tools/list", id=2), headers=session))[0]
        assert sorted(tool["name"] for tool in listed["result"]["tools"]) == TOOLS

        called = await client.post(
            "/mcp", json=rpc("tools/call", {"name": "submit", "arguments": {"request": REQUEST}}, id=3), headers=session
        )
        result = sse_messages(called)[0]["result"]
        assert result["isError"] is False and result["structuredContent"] == {
            "job_id": "job-1",
            "state": "queued",
            "generation_id": "job-1",
            "job_ids": ["job-1"],
        }
        submitted = api.requests[-1]
        assert submitted.url.path == "/api/v1/jobs"
        assert (submitted.headers[CLIENT_HEADER], submitted.headers["authorization"]) == ("mcp", "Bearer cwa_token")
        assert "x-cinewright-agent" not in submitted.headers  # the declared clientInfo.name is not passed on

        failed = await client.post("/mcp", json=rpc("tools/call", {"name": "list_recipes", "arguments": {}}, id=4), headers=session)
        assert sse_messages(failed)[0]["result"]["isError"] is True


@pytest.mark.anyio
async def test_mount_serves_the_mount_root(api):
    mcp_app = make_app(api)
    core = FastAPI()
    core.mount("/mcp", mcp_app.asgi_app)
    init = {"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
    async with mcp_app.lifespan(), httpx.AsyncClient(transport=httpx.ASGITransport(app=core), base_url=HOST) as client:
        response = await client.post("/mcp/", json=rpc("initialize", init, id=1), headers=HEADERS)
        assert response.status_code == 200


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("headers", "status"),
    [({"Host": "evil.example:8737"}, 421), ({"Origin": "http://evil.example"}, 403), ({"Content-Type": "text/plain"}, 400)],
)
async def test_transport_security_rejects_foreign_requests(api, headers, status):
    mcp_app = make_app(api)
    core = FastAPI()
    core.add_route("/mcp", mcp_app.asgi_app)
    init = {"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
    async with mcp_app.lifespan(), httpx.AsyncClient(transport=httpx.ASGITransport(app=core), base_url=HOST) as client:
        response = await client.post("/mcp", content=json.dumps(rpc("initialize", init, id=1)), headers={**HEADERS, **headers})
        assert response.status_code == status
    assert api.requests == []
