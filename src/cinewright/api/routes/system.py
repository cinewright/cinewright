"""System, health, licences, settings, engine provisioning and shutdown."""

from __future__ import annotations

from fastapi import APIRouter, Request

from cinewright.api.deps import Core
from cinewright.api.problems import PROBLEM_RESPONSE
from cinewright.api.schemas import (
    EngineInfo,
    Health,
    LicenseNotices,
    Settings,
    SettingsPatch,
    ShutdownRequest,
    ShutdownStarted,
    SystemInfo,
    UpdateInstallRequest,
    UpdateInstallStarted,
)
from cinewright.core.errors import Conflict

router = APIRouter(tags=["system"], responses={422: PROBLEM_RESPONSE})


@router.get("/health", response_model=Health, operation_id="getHealth")
def get_health(core: Core) -> Health:
    return core.health()


@router.get("/system", response_model=SystemInfo, operation_id="getSystem")
def get_system(core: Core) -> SystemInfo:
    return core.system_info()


@router.post(
    "/system/shutdown",
    response_model=ShutdownStarted,
    status_code=202,
    operation_id="shutdownSystem",
    responses={409: PROBLEM_RESPONSE},
)
def shutdown_system(_: ShutdownRequest, core: Core, request: Request) -> ShutdownStarted:
    """Quit Cinewright: grant no more leases, return running jobs to the queue, then stop the server.

    Answers before the server stops. The worker stops and the database closes as the server ends; the launcher then
    exits with code 0. The browser protection applies as everywhere: only the web UI's own origin or a local client
    without browser headers can call it, and only with a JSON body. 409 when this core was not started by the launcher,
    which is the only one that can end it.
    """
    request_exit = getattr(request.app.state, "request_exit", None)
    if request_exit is None:
        raise Conflict("This Cinewright was not started by its launcher, so it cannot stop itself; stop the process that runs it.")
    requeued = core.begin_shutdown()
    request_exit()  # uvicorn finishes this response before it stops
    return ShutdownStarted(requeued=requeued)


@router.post(
    "/system/update/install",
    response_model=UpdateInstallStarted,
    status_code=202,
    operation_id="installUpdate",
    responses={409: PROBLEM_RESPONSE},
)
def install_update(_: UpdateInstallRequest, core: Core) -> UpdateInstallStarted:
    """Start the setup wizard of the update the last check downloaded and verified (#9), and nothing else.

    The installer's SHA-256 is checked again right before it starts; the wizard then asks this Cinewright to quit. 409
    when no update is ready, when the downloaded installer is missing or changed (also recorded as the last check's
    result), or when this Cinewright does not check for updates. Like shutdown, it needs a JSON body, so a browser can
    send it only from the web UI's own origin.
    """
    return core.install_update()


@router.post(
    "/engines/{engine_id}/provision",
    response_model=EngineInfo,
    status_code=202,
    operation_id="provisionEngine",
    responses={404: PROBLEM_RESPONSE},
)
def provision_engine(engine_id: str, core: Core) -> EngineInfo:
    """Start provisioning the engine (the Setup view's retry) unless it is ready or already provisioning.

    Returns the engine's state; progress and the result follow as `engine` events on `GET /events`.
    """
    return core.provision_engine(engine_id)


@router.get("/licenses", response_model=LicenseNotices, operation_id="getLicenses")
def get_licenses(core: Core) -> LicenseNotices:
    return core.license_notices()


@router.get("/settings", response_model=Settings, operation_id="getSettings")
def get_settings(core: Core) -> Settings:
    return core.get_settings()


@router.patch("/settings", response_model=Settings, operation_id="updateSettings")
def update_settings(patch: SettingsPatch, core: Core) -> Settings:
    return core.update_settings(patch)
