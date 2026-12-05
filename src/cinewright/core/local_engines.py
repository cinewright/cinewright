"""The engines the core runs on this computer: one `LocalEngine` per engine id, each with its provisioner and the
supervisor of its local worker.

The core keeps a table of them instead of one fixed engine, so a further engine adds a provisioner (any object that
meets `Provisioner`) and its worker adapter (`cinewright_worker.engines.ADAPTERS`), and the core provisions it,
reports it in `GET /system` and starts, restarts and stops its worker like the others. Each engine runs its own
worker process; the scheduler lets one engine process at a time hold a host's GPU (#170).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from cinewright.core.clock import Clock
from cinewright.core.engines import AnyEnginePin, EnginePin, ReleasePin
from cinewright.core.provisioning import ENGINE_ID as WAN2GP
from cinewright.core.provisioning import EngineProvisioner, ProvisioningStatus, bundled_uv
from cinewright.core.release_engines import ReleaseProvisioner
from cinewright.core.supervisor import WorkerLaunch, WorkerSupervisor
from cinewright.paths import DataPaths

log = logging.getLogger(__name__)

# How setup messages name an engine whose pin `name` is longer than needed there; others use the pin's name.
ENGINE_LABELS = {WAN2GP: "WanGP"}


class Provisioner(Protocol):
    """Installs one engine and says how its worker starts. `EngineProvisioner` is the one for source-archive pins."""

    engine_id: str
    name: str
    notice: str | None
    # Every new state and progress step; the core sets it.
    on_change: Callable[[ProvisioningStatus], None] | None
    # The local GPU driver version when the engine can run on it, else None; the core sets it.
    driver: Callable[[], str | None]

    def status(self) -> ProvisioningStatus:
        """`not_installed`, `provisioning`, `ready` or `failed`, with progress and error."""

    def start(self) -> bool:
        """Start provisioning in the background unless the engine is ready, provisioning runs, or it cannot run here."""

    def retry_optional(self) -> bool:
        """On a ready engine, retry optional parts an earlier run missed, before any worker runs on it."""

    def worker_launch(self) -> WorkerLaunch | None:
        """How the engine's local worker starts; None unless the engine is ready."""

    def ffmpeg(self) -> Path | None:
        """The ffmpeg the engine brings, if it brings one and is ready; the core uses it only without its own."""

    def stop(self, timeout: float = ...) -> None:
        """Stop a running provisioning and wait for it (shutdown); the next start resumes it."""


@dataclass
class LocalEngine:
    provisioner: Provisioner
    # The supervisor of the engine's local worker while there is one: given to the app, or started by the core.
    supervisor: WorkerSupervisor | None = None
    # The supervisor the core started itself, which it also stops.
    own_supervisor: WorkerSupervisor | None = None

    @property
    def id(self) -> str:
        return self.provisioner.engine_id


def default_provisioners(
    paths: DataPaths, pins: Mapping[str, AnyEnginePin], *, clock: Clock, given: Provisioner | None = None
) -> list[Provisioner]:
    """One provisioner per engine pin whose kind the core can provision, in the pins' order.

    A source-archive pin (a GitHub source archive with a hash-locked Python environment: Wan2GP, musubi-tuner) gets
    `EngineProvisioner`, which `given` replaces for Wan2GP (tests); a release pin (prebuilt binaries, llama.cpp) gets
    `ReleaseProvisioner`. A pin of another kind needs its provisioner here first, and is skipped with a warning.
    """
    provisioners: list[Provisioner] = []
    for engine_id, pin in pins.items():
        if engine_id == WAN2GP and isinstance(pin, EnginePin):
            provisioners.append(given if given is not None else EngineProvisioner(paths, pin, uv=bundled_uv(), clock=clock))
        elif isinstance(pin, EnginePin):
            label = ENGINE_LABELS.get(engine_id, pin.name)
            provisioners.append(EngineProvisioner(paths, pin, uv=bundled_uv(), clock=clock, engine_id=engine_id, label=label))
        elif isinstance(pin, ReleasePin):
            provisioners.append(ReleaseProvisioner(paths, engine_id, pin))
        else:
            log.warning("Engine %s has a pin but no provisioner the core knows, so it is not set up.", engine_id)
    return provisioners
