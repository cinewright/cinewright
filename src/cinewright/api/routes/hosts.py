"""Hosts, approvals and the phase 2 libraries (recipes, cast, presets)."""

from __future__ import annotations

from fastapi import APIRouter, Path, Response
from fastapi.responses import PlainTextResponse

from cinewright.api.deps import Core
from cinewright.api.problems import PROBLEM_RESPONSE
from cinewright.api.schemas import ApprovalList, CastList, HostList, HostPatch, PresetList, RecipeImport, RecipeImported, RecipeList

router = APIRouter(responses={404: PROBLEM_RESPONSE, 422: PROBLEM_RESPONSE, 501: PROBLEM_RESPONSE})


@router.get("/hosts", response_model=HostList, tags=["hosts"], operation_id="listHosts")
def list_hosts(core: Core) -> HostList:
    return core.list_hosts()


@router.patch("/hosts/{host_id}", status_code=202, tags=["hosts"], operation_id="updateHost", responses={409: PROBLEM_RESPONSE})
def update_host(host_id: str, patch: HostPatch, core: Core) -> Response:
    """Change a host's settings. A new `text_encoder_variant` is switched in the background.

    Checks first and refuses with 409 while a job runs on the host or a model is being installed, and when the
    variant's files do not fit on the drive of the model store. `GET /hosts` shows the switch as the host's
    `text_encoder_switch` while it runs or after it failed, and the new `text_encoder_variant` once it is done.
    """
    core.update_host(host_id, patch)
    return Response(status_code=202)


@router.post("/hosts", status_code=201, tags=["hosts"], operation_id="addHost")
def add_host(core: Core) -> Response:
    core.add_host()
    return Response(status_code=201)


@router.get("/approvals", response_model=ApprovalList, tags=["approvals"], operation_id="listApprovals")
def list_approvals(core: Core) -> ApprovalList:
    return core.list_approvals()


@router.post("/approvals/{approval_id}/approve", status_code=204, tags=["approvals"], operation_id="approve")
def approve(approval_id: str, core: Core) -> Response:
    core.decide_approval(approval_id, True)
    return Response(status_code=204)


@router.post("/approvals/{approval_id}/decline", status_code=204, tags=["approvals"], operation_id="decline")
def decline(approval_id: str, core: Core) -> Response:
    core.decide_approval(approval_id, False)
    return Response(status_code=204)


@router.get("/recipes", response_model=RecipeList, tags=["library"], operation_id="listRecipes")
def list_recipes(core: Core) -> RecipeList:
    return core.list_recipes()


@router.post(
    "/recipes",
    response_model=RecipeImported,
    status_code=201,
    tags=["library"],
    operation_id="importRecipe",
    responses={409: PROBLEM_RESPONSE},
)
def import_recipe(body: RecipeImport, core: Core) -> RecipeImported:
    """Import a recipe or preset file (#13) into the data folder's `recipes`. Refused with 422 when it is not a valid recipe
    file and with 409 (`recipe_exists`) when its id and version exist already; a new version of a recipe is a new file."""
    return core.import_recipe(body.text)


@router.get(
    "/recipes/{recipe_id}/versions/{version}/file",
    response_class=PlainTextResponse,
    tags=["library"],
    operation_id="exportRecipe",
    responses={200: {"content": {"application/yaml": {}}, "description": "The recipe file as stored"}},
)
def export_recipe(
    core: Core, recipe_id: str = Path(max_length=80, pattern=r"^[a-z0-9]+(?:-[a-z0-9.]+)*$"), version: int = Path(ge=1)
) -> PlainTextResponse:
    """A recipe or preset file as stored (#13): YAML that names models and LoRAs by registry id, so it holds no code and no
    file paths, and every file it uses is hash-pinned in the registry."""
    headers = {"Content-Disposition": f'attachment; filename="{recipe_id}-v{version}.yaml"'}
    return PlainTextResponse(core.recipe_file(recipe_id, version), media_type="application/yaml", headers=headers)


@router.get("/cast", response_model=CastList, tags=["library"], operation_id="listCast")
def list_cast(core: Core) -> CastList:
    return core.list_cast()


@router.get("/presets", response_model=PresetList, tags=["library"], operation_id="listPresets")
def list_presets(core: Core) -> PresetList:
    return core.list_presets()
