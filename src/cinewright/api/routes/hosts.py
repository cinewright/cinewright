"""Hosts, approvals and the phase 2 libraries (recipes, cast, presets, apps)."""

from __future__ import annotations

from fastapi import APIRouter, Path, Response
from fastapi.responses import PlainTextResponse

from cinewright.api.deps import Core
from cinewright.api.problems import PROBLEM_RESPONSE
from cinewright.api.schemas import (
    AppList,
    ApprovalList,
    CastConsentText,
    CastCreate,
    CastList,
    CastPatch,
    CastSummary,
    HostList,
    HostPatch,
    Job,
    LikenessList,
    LikenessRequest,
    PresetList,
    RecipeImport,
    RecipeImported,
    RecipeList,
)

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


CAST_ID = Path(pattern=r"^[0-9a-f]{32}$")


@router.get("/cast", response_model=CastList, tags=["library"], operation_id="listCast")
def list_cast(core: Core) -> CastList:
    """Cast entries (#14): characters, real people, products and pets, with reference images, by name."""
    return core.list_cast()


@router.get("/cast/consent", response_model=CastConsentText, tags=["library"], operation_id="getCastConsentText")
def cast_consent_text(core: Core) -> CastConsentText:
    """The consent text a user confirms for a real person's entry, with its version."""
    return core.cast_consent_text()


@router.post(
    "/cast", status_code=201, response_model=CastSummary, tags=["library"], operation_id="createCast", responses={409: PROBLEM_RESPONSE}
)
def create_cast(spec: CastCreate, core: Core) -> CastSummary:
    """Create a cast entry from uploaded images. A `person` (a real person) is `biometric`, so its jobs stay on local hosts,
    and needs `consent` for the current consent text; 409 `cast_exists` when the name is taken."""
    return core.create_cast(spec)


@router.get("/cast/{cast_id}", response_model=CastSummary, tags=["library"], operation_id="getCast")
def get_cast(core: Core, cast_id: str = CAST_ID) -> CastSummary:
    return core.get_cast(cast_id)


@router.patch("/cast/{cast_id}", response_model=CastSummary, tags=["library"], operation_id="updateCast", responses={409: PROBLEM_RESPONSE})
def update_cast(patch: CastPatch, core: Core, cast_id: str = CAST_ID) -> CastSummary:
    """Change an entry's name, description, reference images or data class; jobs queued before keep the entry as it was."""
    return core.update_cast(cast_id, patch)


@router.delete("/cast/{cast_id}", status_code=204, tags=["library"], operation_id="deleteCast")
def delete_cast(core: Core, cast_id: str = CAST_ID) -> Response:
    """Delete an entry. Its consent record stays, marked revoked, as earlier outputs' provenance names it; its reference
    images stay in the Library. Its trained LoRAs are deleted with their files (#15). Jobs queued before still run with
    it, without its LoRAs."""
    core.delete_cast(cast_id)
    return Response(status_code=204)


@router.delete("/cast/{cast_id}/loras/{lora_id}", status_code=204, tags=["library"], operation_id="deleteCastLora")
def delete_cast_lora(core: Core, cast_id: str = CAST_ID, lora_id: str = Path(pattern=r"^[0-9a-f]{32}$")) -> Response:
    """Delete one trained LoRA of an entry with its file (#15); a queued job that applies it runs without it."""
    core.delete_cast_lora(cast_id, lora_id)
    return Response(status_code=204)


@router.post(
    "/cast/{cast_id}/likeness",
    status_code=202,
    response_model=Job,
    tags=["library"],
    operation_id="checkCastLikeness",
    responses={409: PROBLEM_RESPONSE},
)
def check_cast_likeness(spec: LikenessRequest, core: Core, cast_id: str = CAST_ID) -> Job:
    """Queue a likeness check (#14): the local vision-language model rates how closely each candidate image shows the
    entry, compared with its first four reference photos; the job runs on this computer only and makes no outputs. Its
    scores land in `GET /cast/{cast_id}/likeness`. 409 when no such model is installed. A hint: the person decides."""
    return core.check_likeness(cast_id, spec)


@router.get("/cast/{cast_id}/likeness", response_model=LikenessList, tags=["library"], operation_id="listCastLikeness")
def list_cast_likeness(core: Core, cast_id: str = CAST_ID) -> LikenessList:
    """The latest likeness score of each image rated against the entry, best first."""
    return core.cast_likeness(cast_id)


@router.get("/presets", response_model=PresetList, tags=["library"], operation_id="listPresets")
def list_presets(core: Core) -> PresetList:
    return core.list_presets()


@router.get("/apps", response_model=AppList, tags=["library"], operation_id="listApps")
def list_apps(core: Core) -> AppList:
    """Apps (#150): ready-made workflows, each a recipe with typed inputs and an output description, the featured one first.
    Run one with `POST /jobs`: `recipe` (with the parameters in `recipe.params`), the app's `capability`, the prompt (the
    app's `prompt.default` when the user writes none) and its inputs by role."""
    return core.list_apps()
