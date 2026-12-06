"""MCP server: thin tools over the internal API, served as streamable HTTP.

Each tool calls the internal API through the `httpx.AsyncClient` the core passes in; the server has
no logic of its own beyond checking what an agent uploads before it reaches the core. Every request to
`/mcp` carries an agent token (`Authorization: Bearer <token>`, created in Settings), which the core's
`AgentTokenGate` checks before the request reaches this server. `submit` and `upload_asset` send the
header `X-Cinewright-Client: mcp` and pass the current request's `Authorization` header on, so the core
records the job, the uploaded input and their provenance under the token's agent and applies its quota
and budget. The `clientInfo.name` an MCP client declares plays no part.

`upload_asset` takes content only as base64, never a file path, so a prompt-injected agent cannot make
Cinewright read local files. `job_status` and `fetch_asset` keep their JSON as structured content and add
a small image (a running job's latest preview, an image asset of at most 1 MiB) as an extra content block.

The core serves `MCPApp.asgi_app` at `/mcp` and enters `MCPApp.lifespan()` inside its own lifespan.
`asgi_app` answers on any path, so either form works:

    app.add_route("/mcp", mcp_app.asgi_app)   # serves exactly /mcp
    app.mount("/mcp", mcp_app.asgi_app)       # serves /mcp/ and redirects /mcp with 307

DNS-rebinding protection accepts only `Host` 127.0.0.1:* / localhost:* and origins on those hosts.
"""

from __future__ import annotations

import base64
import binascii
import json
import urllib.parse
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from typing import Annotated, Any, Literal

import httpx
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools import Tool
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import CallToolResult, ContentBlock, ImageContent, TextContent
from pydantic import Field

from cinewright import __version__
from cinewright.api.deps import UPLOAD_MEDIA_TYPES
from cinewright.api.schemas import API_PREFIX, DEFAULT_PORT, MAX_RECIPE_STEPS, DataClass, JobRequest, JobState, MediaKind, Sha256

DEFAULT_PUBLIC_URL = f"http://127.0.0.1:{DEFAULT_PORT}"
CLIENT_HEADER = "X-Cinewright-Client"
TRANSPORT_SECURITY = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=["127.0.0.1:*", "localhost:*"],
    allowed_origins=["http://127.0.0.1:*", "http://localhost:*"],
)
MAX_UPLOAD_BYTES = 25 * 1024**2  # decoded content of one upload_asset call
MAX_PREVIEW_BYTES = 256 * 1024  # the worker's limit, `cinewright_worker.loop.MAX_PREVIEW_BYTES`
MAX_INLINE_IMAGE_BYTES = 1024**2  # images that fetch_asset returns as content
INLINE_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
# The streamable HTTP transport buffers a request body whole (4 MiB by default); one upload in base64
# plus the JSON-RPC envelope must fit.
MAX_REQUEST_BODY_BYTES = 4 * -(-MAX_UPLOAD_BYTES // 3) + 1024**2
INSTRUCTIONS = (
    "Cinewright generates images and videos locally with open-weight models. Jobs run asynchronously: "
    "submit returns a job id; job_status reports progress and output hashes, and the latest preview frame while "
    "the job runs; fetch_asset returns an asset's provenance and content URL, and small images as image content. "
    "For image-to-video or image-to-image, send the start image with upload_asset first (base64 content, at most "
    "25 MiB), then submit with the returned sha256 in request.inputs as {sha256, role: start}, poll job_status until the job has ended, "
    "and fetch its outputs with fetch_asset. To extend a clip, submit image-to-video with the clip's sha256 as the start "
    "input: the new clip continues from its last frame. An end frame ({sha256, role: end} next to the start) makes the "
    "clip end on that image; list_capabilities marks the models whose end frames did not pass the visual QA as "
    "end_frame_experimental (they often fake the motion with a crossfade or a cut), and Auto takes a checked model first."
)

JobId = Annotated[str, Field(min_length=1, max_length=128, description="Job id returned by submit")]
UploadMediaType = Literal[tuple(sorted(UPLOAD_MEDIA_TYPES))]  # type: ignore[valid-type]
ContentBase64 = Annotated[
    str,
    Field(
        min_length=1,
        description="The file's bytes as standard base64 (RFC 4648, padded, no line breaks, no data: prefix), "
        "at most 25 MiB decoded. File paths are not accepted.",
    ),
]


class MCPApp:
    """The MCP server as the core mounts it: `asgi_app` plus the `lifespan()` that must wrap its use."""

    def __init__(self, server: MCPServer) -> None:
        self.server = server
        # Creates the session manager.
        server.streamable_http_app(transport_security=TRANSPORT_SECURITY, max_request_body_size=MAX_REQUEST_BODY_BYTES)
        self.asgi_app = StreamableHTTPASGIApp(server.session_manager)

    def lifespan(self) -> AbstractAsyncContextManager[None]:
        """Run the session manager; works once per `MCPApp`."""
        return self.server.session_manager.run()


def build_mcp_app(api_client: httpx.AsyncClient, *, public_url: str | None = None) -> MCPApp:
    """Build the MCP server around a client of the internal API.

    `public_url` is the core URL that content links in `fetch_asset` point at; it defaults to the
    client's base URL, else `http://127.0.0.1:8737`.
    """
    base = (public_url or str(api_client.base_url)).rstrip("/") or DEFAULT_PUBLIC_URL
    server = MCPServer(name="cinewright", title="Cinewright", version=__version__, instructions=INSTRUCTIONS)
    for tool in _tool_functions(api_client, base):
        server.add_tool(tool)
    return MCPApp(server)


def tool_surface() -> list[str]:
    """One sorted line per tool, `<name>(<JSON schema of its inputs, sorted keys>)`, for the surface check."""
    tools = [Tool.from_function(fn) for fn in _tool_functions(None, DEFAULT_PUBLIC_URL)]
    return sorted(f"{tool.name}({json.dumps(tool.parameters, sort_keys=True)})" for tool in tools)


def authorization(ctx: Context | None) -> str | None:
    """The `Authorization` header of the HTTP request that carries the current tool call; None without one."""
    try:
        headers = ctx.headers if ctx is not None else None
    except (AttributeError, ValueError):  # no request context, e.g. a direct call
        headers = None
    value = headers.get("authorization") if headers is not None else None
    return value if isinstance(value, str) and value else None


def _tool_functions(api: httpx.AsyncClient | None, public_url: str) -> list[Callable[..., Any]]:
    async def send(method: str, path: str, *, missing_ok: bool = False, **kwargs: Any) -> httpx.Response | None:
        """One internal API request. A problem response becomes a ToolError; a 404 becomes None when `missing_ok`."""
        if api is None:
            raise ToolError("No internal API client is configured.")
        try:
            response = await api.request(method, f"{API_PREFIX}{path}", **kwargs)
        except httpx.HTTPError as exc:
            raise ToolError(f"The Cinewright core is not reachable: {exc}") from exc
        if missing_ok and response.status_code == 404:
            return None
        if response.is_error:
            raise ToolError(_problem_text(response))
        return response

    async def call(method: str, path: str, *, body: Any = None, headers: dict[str, str] | None = None) -> Any:
        response = await send(method, path, json=body, headers=headers)
        assert response is not None  # only `missing_ok` gives None
        return response.json()

    async def list_capabilities() -> dict[str, Any]:
        """List what this installation can generate: capability, model, quantization, limits and calibration status."""
        return await call("GET", "/capabilities")

    async def estimate(
        request: JobRequest,
        tiers: Annotated[bool, Field(description="Also estimate the request at each quality tier (draft, balanced, best)")] = False,
    ) -> dict[str, Any]:
        """Check a job request without starting it: feasibility, chosen model and host, parameters, runtime, peak VRAM and cost."""
        path = "/estimate?tiers=true" if tiers else "/estimate"
        return await call("POST", path, body=_body(request))

    async def submit(request: JobRequest, ctx: Context) -> dict[str, Any]:
        """Start a job, one per variation (count) or one per recipe step (recipe); returns job ids, state and generation."""
        job = await call("POST", "/jobs", body=_body(request), headers=_attribution(ctx))
        job_ids = [job["id"]]
        if request.count > 1 or request.recipe is not None:
            limit = request.count if request.recipe is None else MAX_RECIPE_STEPS
            path = f"/jobs?generation_id={urllib.parse.quote(job['generation_id'], safe='')}&limit={limit}"
            job_ids = [item["id"] for item in sorted((await call("GET", path))["items"], key=lambda item: item.get("variation", 0))]
        return {"job_id": job["id"], "state": job["state"], "generation_id": job["generation_id"], "job_ids": job_ids}

    async def upload_asset(
        content_base64: ContentBase64,
        media_type: Annotated[UploadMediaType, Field(description="Media type of the content")],
        ctx: Context,
        data_class: Annotated[DataClass, Field(description="Data class of the input: biometric for faces and voices")] = DataClass.PRIVATE,
    ) -> dict[str, Any]:
        """Store an input file sent as base64, e.g. an I2V start image; returns the sha256 for submit's request.inputs."""
        if media_type not in UPLOAD_MEDIA_TYPES:  # the input schema refuses it already; this guards direct calls
            raise ToolError(f"Unsupported media type {media_type}; use one of {', '.join(sorted(UPLOAD_MEDIA_TYPES))}.")
        content = _decode_upload(content_base64)
        params = {"data_class": DataClass(data_class).value}
        headers = {**_attribution(ctx), "Content-Type": media_type}
        response = await send("POST", "/assets", content=content, params=params, headers=headers)
        assert response is not None
        asset = response.json()
        return {key: asset.get(key) for key in ("sha256", "media_type", "size_bytes", "data_class")}

    async def search_library(
        q: Annotated[str | None, Field(max_length=200, description="Words of the prompt; each matches as a prefix")] = None,
        media: Annotated[MediaKind | None, Field(description="Only images, videos or audio")] = None,
        made_by: Annotated[str | None, Field(max_length=80, description="`human` (web UI), or an agent's name")] = None,
        favourite: Annotated[bool, Field(description="Only favourites")] = False,
        limit: Annotated[int, Field(ge=1, le=50, description="Most results, newest first")] = 20,
    ) -> dict[str, Any]:
        """Search the Library by prompt words and filters, newest first: hash, media type, prompt, date and favourite."""
        params: dict[str, Any] = {"limit": limit}
        for key, value in (("q", q), ("media", media), ("made_by", made_by)):
            if value:
                params[key] = str(value)
        if favourite:
            params["favourite"] = "true"
        page = await send("GET", "/assets", params=params)
        assert page is not None
        body = page.json()
        keys = ("sha256", "media_type", "created_at", "favourite")
        items = [{**{key: item.get(key) for key in keys}, "prompt": (item.get("provenance") or {}).get("prompt")} for item in body["items"]]
        return {"items": items, "totals": body.get("totals")}

    async def remix_request(sha256: Sha256) -> dict[str, Any]:
        """The request that made an asset, with a new seed: change it if you like, then pass it to submit (Remix)."""
        return await call("GET", f"/assets/{sha256}/remix-request")

    async def job_status(job_id: JobId) -> Annotated[CallToolResult, dict[str, Any]]:
        """State, progress, ETA in seconds, output hashes and error of a job; while it runs, its latest preview frame."""
        if job_id in (".", ".."):
            raise ToolError("Invalid job id.")
        path = f"/jobs/{urllib.parse.quote(job_id, safe='')}"
        job = await call("GET", path)
        status = {key: job.get(key) for key in ("id", "state", "progress", "eta_seconds", "outputs", "error")}
        if job.get("step"):  # a step of a recipe run
            status["step"] = job["step"]
        image = None
        if job.get("state") == JobState.RUNNING:
            response = await send("GET", f"{path}/preview", missing_ok=True)  # 404: no preview (yet), not an error
            if response is not None:
                preview = response.json()
                image = _image(preview.get("media_type"), preview.get("data_base64"), MAX_PREVIEW_BYTES)
        return _result(status, image)

    async def fetch_asset(sha256: Sha256) -> Annotated[CallToolResult, dict[str, Any]]:
        """Metadata, provenance and content URL of an asset; an image of at most 1 MiB also comes back as image content."""
        asset = await call("GET", f"/assets/{sha256}")
        result = {**asset, "content_url": f"{public_url}{API_PREFIX}/assets/{sha256}/content"}
        image = None
        media_type = str(asset.get("media_type") or "").lower()
        if media_type in INLINE_IMAGE_TYPES and int(asset.get("size_bytes") or 0) <= MAX_INLINE_IMAGE_BYTES:
            response = await send("GET", f"/assets/{sha256}/content", missing_ok=True)  # deleted meanwhile: metadata only
            if response is not None and 0 < len(response.content) <= MAX_INLINE_IMAGE_BYTES:
                image = ImageContent(type="image", data=base64.b64encode(response.content).decode("ascii"), mime_type=media_type)
        return _result(result, image)

    async def list_recipes() -> dict[str, Any]:
        """List the recipes (multi-step workflows) with their steps, parameters and the inputs a request sends."""
        return await call("GET", "/recipes")

    async def list_apps() -> dict[str, Any]:
        """List the apps (ready-made workflows): inputs, prompt, typed parameters, output. Run one with submit and its recipe."""
        return await call("GET", "/apps")

    async def list_cast() -> dict[str, Any]:
        """List the cast entries (characters, real people, products, pets, places, styles) to name in submit's request.cast."""
        listed = await call("GET", "/cast")
        # Compact, and without the consent record: who agreed is no business of an agent.
        keys = ("id", "kind", "name", "description", "data_class", "shots")
        items = [{**{key: item.get(key) for key in keys}, "references": len(item.get("references") or [])} for item in listed["items"]]
        return {"items": items}

    async def list_loras() -> dict[str, Any]:
        """List the LoRAs (style and camera add-ons) and their install state; pass installed ones to `submit` in `loras`."""
        return await call("GET", "/loras")

    return [
        list_capabilities,
        estimate,
        submit,
        upload_asset,
        job_status,
        fetch_asset,
        search_library,
        remix_request,
        list_recipes,
        list_apps,
        list_cast,
        list_loras,
    ]


def _attribution(ctx: Context | None) -> dict[str, str]:
    """The headers that make the core record a job or an upload under the agent of this request's token."""
    headers = {CLIENT_HEADER: "mcp"}
    token = authorization(ctx)
    if token is not None:  # without one the core refuses client `mcp` (401), which becomes a ToolError
        headers["Authorization"] = token
    return headers


def _decode_upload(content_base64: str) -> bytes:
    """Strict base64 to bytes; refuses anything else (a file path, a data: URL), empty content and content above 25 MiB."""
    if len(content_base64) > 4 * -(-MAX_UPLOAD_BYTES // 3):
        raise ToolError("The content exceeds 25 MiB; nothing was stored.")
    try:
        content = base64.b64decode(content_base64, validate=True)
    except (binascii.Error, ValueError):
        raise ToolError(
            "content_base64 is not strict base64, so nothing was stored. Send the file's bytes base64-encoded "
            "(no data: prefix, no line breaks); file paths are not accepted."
        ) from None
    if not content:
        raise ToolError("The content is empty; nothing was stored.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ToolError("The content exceeds 25 MiB; nothing was stored.")
    return content


def _image(media_type: Any, data_base64: Any, limit: int) -> ImageContent | None:
    """An image content block from base64 data; None unless it is valid PNG, JPEG or WebP base64 of at most `limit` bytes."""
    if not isinstance(media_type, str) or media_type.lower() not in INLINE_IMAGE_TYPES or not isinstance(data_base64, str):
        return None
    if len(data_base64) > 4 * -(-limit // 3):
        return None
    try:
        data = base64.b64decode(data_base64, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not data or len(data) > limit:
        return None
    return ImageContent(type="image", data=data_base64, mime_type=media_type.lower())


def _result(structured: dict[str, Any], image: ImageContent | None) -> CallToolResult:
    """The JSON as structured content and as a text block, as the other tools return it, plus the image as a second block."""
    content: list[ContentBlock] = [TextContent(type="text", text=json.dumps(structured, indent=2, ensure_ascii=False))]
    if image is not None:
        content.append(image)
    return CallToolResult(content=content, structured_content=structured)


def _body(request: JobRequest) -> dict[str, Any]:
    return request.model_dump(mode="json", exclude_none=True)


def _problem_text(response: httpx.Response) -> str:
    """One readable line from an RFC 9457 problem response."""
    try:
        problem = response.json()
    except ValueError:
        problem = {}
    if not isinstance(problem, dict):
        problem = {}
    text = f"{problem.get('title') or response.reason_phrase} (HTTP {response.status_code})"
    if problem.get("detail"):
        text += f": {problem['detail']}"
    reasons = problem.get("reasons") or [f"{'.'.join(map(str, e.get('loc', [])))}: {e.get('msg')}" for e in problem.get("errors", [])]
    if reasons:
        text += " Reasons: " + "; ".join(str(reason) for reason in reasons)
    return text
