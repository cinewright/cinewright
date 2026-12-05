"""Asset store: input uploads, listing, deletion, content and provenance sidecars."""

from __future__ import annotations

from fastapi import APIRouter, Header, Path, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from cinewright.api.deps import UPLOAD_MEDIA_TYPES, Core, binary_body, mcp_agent, receive_upload, upload_media_type
from cinewright.api.problems import PROBLEM_RESPONSE
from cinewright.api.routes.jobs import AGENT_DESCRIPTION, AGENT_HEADER, AGENT_PATTERN, AUTHORIZATION_DESCRIPTION, CLIENT_HEADER
from cinewright.api.schemas import Asset, AssetList, AssetPatch, ClientKind, DataClass, JobRequest, MediaKind, Provenance
from cinewright.core.core import LibraryQuery

router = APIRouter(tags=["assets"], responses={404: PROBLEM_RESPONSE, 422: PROBLEM_RESPONSE})

ShaPath = Path(pattern=r"^[0-9a-f]{64}$")
GENERIC_MEDIA_TYPE = "application/octet-stream"
# Asset bytes never run as a page in the UI's origin, even if a browser renders them as a document.
# Framing stays forbidden by the middleware's X-Frame-Options: DENY.
CONTENT_SECURITY_POLICY = "sandbox; default-src 'none'"


@router.post(
    "/assets",
    response_model=Asset,
    status_code=201,
    operation_id="uploadAsset",
    responses={401: PROBLEM_RESPONSE},
    openapi_extra=binary_body("Input file (image, clip or audio) as raw bytes; Content-Type names the media type."),
)
async def upload_asset(
    request: Request,
    core: Core,
    data_class: DataClass = Query(default=DataClass.PRIVATE),
    client: ClientKind | None = Header(
        default=None, alias=CLIENT_HEADER, description="Client that uploads the input; without it (the web UI) the provenance names none"
    ),
    agent: str | None = Header(default=None, alias=AGENT_HEADER, pattern=AGENT_PATTERN, description=AGENT_DESCRIPTION),
    authorization: str | None = Header(default=None, description=AUTHORIZATION_DESCRIPTION),
) -> Asset:
    """Store an input file. Identical bytes are one asset: uploading them again keeps the first provenance.

    Client `mcp` needs an agent token (401 without a valid one); the provenance names the token's agent."""
    media_type = upload_media_type(request)
    uploader: list[str | None] = []

    def identify() -> None:  # before anything is written; a refused body is drained so the client reads the answer
        uploader.append(mcp_agent(core, client, authorization))

    async with receive_upload(request, core, identify) as upload:
        # Placing the file and recording it must not block the event loop (SSE, leases, heartbeats).
        return await run_in_threadpool(core.add_asset, upload, media_type, data_class, client, uploader[0])


@router.get("/assets", response_model=AssetList, operation_id="listAssets")
def list_assets(
    core: Core,
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    q: str | None = Query(default=None, max_length=200, description="Words of the prompt; each matches as a prefix"),
    media: MediaKind | None = Query(default=None),
    made_by: str | None = Query(default=None, max_length=80, description="`human` (web UI), or an agent's name"),
    data_class: DataClass | None = Query(default=None),
    favourite: bool = Query(default=False, description="Only favourites"),
    preset: str | None = Query(default=None, max_length=80, description="A preset's (or recipe's) id: the assets made with it (#13)"),
    cast: str | None = Query(default=None, max_length=80, description="Phase 2: no asset names a cast member yet, so the list is empty"),
) -> AssetList:
    """The Library, newest first, narrowed by the filters (all must hold), with the whole Library's totals."""
    query = LibraryQuery(text=q, media=media, made_by=made_by, data_class=data_class, favourite=favourite, preset=preset, cast=cast)
    return core.list_assets(cursor, limit, query)


@router.get("/assets/{sha256}", response_model=Asset, operation_id="getAsset")
def get_asset(core: Core, sha256: str = ShaPath) -> Asset:
    return core.get_asset(sha256)


@router.patch("/assets/{sha256}", response_model=Asset, operation_id="updateAsset")
def update_asset(patch: AssetPatch, core: Core, sha256: str = ShaPath) -> Asset:
    """Mark or unmark the asset as a favourite."""
    return core.update_asset(sha256, patch)


@router.get(
    "/assets/{sha256}/poster",
    operation_id="getAssetPoster",
    response_class=FileResponse,
    responses={200: {"description": "The video's poster frame", "content": {"image/jpeg": {}}}},
)
def get_asset_poster(core: Core, sha256: str = ShaPath) -> FileResponse:
    """The first frame of a video as a small JPEG, for grids; 404 for an asset without one (not a video, or not made yet)."""
    return FileResponse(core.poster_path(sha256), media_type="image/jpeg", headers={"Content-Security-Policy": CONTENT_SECURITY_POLICY})


@router.get(
    "/assets/{sha256}/last-frame",
    operation_id="getAssetLastFrame",
    response_class=FileResponse,
    responses={200: {"description": "The clip's last frame", "content": {"image/png": {}}}, 409: PROBLEM_RESPONSE},
)
def get_asset_last_frame(core: Core, sha256: str = ShaPath) -> FileResponse:
    """The last frame of a clip at its own size, as a PNG: the frame an image-to-video job with this clip as its `start`
    input continues from (#148). Made with the engine's ffmpeg on the first request; 409 while the engine is not ready,
    422 for an asset that is no clip or a file ffmpeg cannot read."""
    path = core.last_frame_path(sha256)
    return FileResponse(path, media_type="image/png", headers={"Content-Security-Policy": CONTENT_SECURITY_POLICY})


@router.delete("/assets/{sha256}", status_code=204, operation_id="deleteAsset", responses={409: PROBLEM_RESPONSE})
def delete_asset(core: Core, sha256: str = ShaPath) -> Response:
    """Delete an asset for good: its record, its file and the job output records of it. There is no recycle bin.

    Jobs that made or used it keep their state and events but no longer list it as an output; assets made from it keep
    their provenance, whose `parents` still name it. Refused with 409 while a job that has not ended (awaiting approval,
    queued, leased or running) uses it as an input, and while its file stays open elsewhere, for example in a player.
    """
    core.delete_asset(sha256)
    return Response(status_code=204)


@router.get(
    "/assets/{sha256}/content",
    operation_id="getAssetContent",
    response_class=FileResponse,
    responses={200: {"description": "The asset's bytes", "content": {"application/octet-stream": {}}}},
)
def get_asset_content(core: Core, sha256: str = ShaPath) -> FileResponse:
    asset = core.get_asset(sha256)
    headers = {"Content-Security-Policy": CONTENT_SECURITY_POLICY}
    media_type = asset.media_type.lower()
    if media_type not in UPLOAD_MEDIA_TYPES:  # recorded before the allow-list existed, or by a bug: a download only
        media_type = GENERIC_MEDIA_TYPE
        headers["Content-Disposition"] = f'attachment; filename="{sha256[:12]}.bin"'
    return FileResponse(core.asset_path(sha256), media_type=media_type, headers=headers)


@router.get(
    "/assets/{sha256}/remix-request",
    response_model=JobRequest,
    operation_id="getAssetRemixRequest",
    responses={409: PROBLEM_RESPONSE},
)
def get_asset_remix_request(core: Core, sha256: str = ShaPath) -> JobRequest:
    """The request that made the asset with a new seed and one variation, to submit as is or change first (Remix). It names
    the model and quantization that made the asset while both are still installed. 409 `not_generated` for an asset no
    job here made, such as an upload."""
    return core.remix_request(sha256)


@router.get("/assets/{sha256}/provenance", response_model=Provenance, operation_id="getAssetProvenance")
def get_asset_provenance(core: Core, sha256: str = ShaPath) -> JSONResponse:
    asset = core.get_asset(sha256)
    body = asset.provenance.model_dump(mode="json", by_alias=True)
    headers = {"Content-Disposition": f'attachment; filename="{sha256[:12]}.provenance.json"'}
    return JSONResponse(body, headers=headers)
