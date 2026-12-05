"""Several local engines: the core keeps a table of engines, each with its provisioner and its own local worker."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from conftest import fake_detect, no_network

from cinewright.config import Config
from cinewright.core.core import Core
from cinewright.core.errors import NotFound
from cinewright.core.provisioning import ProvisioningStatus
from cinewright.core.registry import Registry
from cinewright.core.supervisor import SupervisorStatus, WorkerLaunch


class FakeProvisioner:
    """An engine of any kind: ready at once when started, with a worker launch and maybe an ffmpeg."""

    def __init__(self, engine_id: str, *, ready: bool = False, ffmpeg: Path | None = None) -> None:
        self.engine_id = engine_id
        self.name = f"Engine {engine_id}"
        self.notice = f"Uses {engine_id}."
        self.on_change = None
        self.driver = lambda: None
        self._state = "ready" if ready else "not_installed"
        self._ffmpeg = ffmpeg
        self.started = 0
        self.retried = 0
        self.stopped = 0

    def status(self) -> ProvisioningStatus:
        return ProvisioningStatus(self._state, version="1" if self._state == "ready" else None)

    def start(self) -> bool:
        if self._state == "ready":
            return False
        self.started += 1
        self._state = "ready"
        assert self.on_change is not None
        self.on_change(self.status())
        return True

    def retry_optional(self) -> bool:
        self.retried += 1
        return False

    def worker_launch(self) -> WorkerLaunch | None:
        return WorkerLaunch(python=Path("python"), engine="mock", engine_root=Path(self.engine_id)) if self._state == "ready" else None

    def ffmpeg(self) -> Path | None:
        return self._ffmpeg if self._state == "ready" else None

    def stop(self, timeout: float = 0.0) -> None:
        self.stopped += 1


class FakeSupervisor:
    def __init__(self, launch: WorkerLaunch) -> None:
        self.launch = launch
        self.restarts = 0
        self.stops = 0

    def start(self, **kwargs) -> None:
        pass

    def status(self) -> SupervisorStatus:
        return SupervisorStatus("starting")

    def restart(self) -> None:
        self.restarts += 1

    def stop(self) -> None:
        self.stops += 1


@pytest.fixture
def engines(tmp_path: Path, registry_dir: Path):
    first, second = FakeProvisioner("wan2gp", ready=True), FakeProvisioner("other_engine")
    supervisors: list[FakeSupervisor] = []

    def build(launch: WorkerLaunch) -> FakeSupervisor:
        supervisors.append(FakeSupervisor(launch))
        return supervisors[-1]

    core = Core(
        Config(home=tmp_path / "data"),
        registry=Registry.load(registry_dir),
        detect=fake_detect,
        download_transport=httpx.MockTransport(no_network),
        provisioners=[first, second],
        worker_supervisor=build,
    )
    yield core, first, second, supervisors
    core.close()


def test_system_info_lists_every_local_engine_in_order(engines):
    core, first, second, _ = engines
    listed = core.system_info().engines
    assert [(e.id, e.name, e.state, e.notice) for e in listed] == [
        ("wan2gp", "Engine wan2gp", "ready", "Uses wan2gp."),
        ("other_engine", "Engine other_engine", "not_installed", "Uses other_engine."),
    ]


def test_each_engine_is_provisioned_by_its_id(engines):
    core, first, second, _ = engines
    assert core.provision_engine("other_engine").state == "ready"
    assert second.started == 1 and first.started == 0
    with pytest.raises(NotFound, match="wan2gp, other_engine"):
        core.provision_engine("comfyui")


def test_every_ready_engine_gets_its_own_local_worker(engines):
    core, first, second, supervisors = engines
    core.run_local_worker_when_ready("http://127.0.0.1:1")
    assert [s.launch.engine_root for s in supervisors] == [Path("wan2gp")]  # the other engine is not ready yet

    core.start_provisioning()  # provisions the other engine; ready starts its worker
    assert [s.launch.engine_root for s in supervisors] == [Path("wan2gp"), Path("other_engine")]
    assert first.retried == 0  # its worker runs, so no optional retry
    assert core.engines["other_engine"].supervisor is supervisors[1]

    core.restart_local_worker()  # a model store change: both workers register again
    assert [s.restarts for s in supervisors] == [1, 1]

    core.stop_local_worker()
    assert [s.stops for s in supervisors] == [1, 1]
    assert all(engine.supervisor is None for engine in core.engines.values())


def test_two_provisioners_for_one_engine_are_refused(tmp_path, registry_dir):
    with pytest.raises(ValueError, match="two provisioners"):
        Core(
            Config(home=tmp_path / "data"),
            registry=Registry.load(registry_dir),
            detect=fake_detect,
            provisioners=[FakeProvisioner("wan2gp"), FakeProvisioner("wan2gp")],
        )


def test_posters_use_an_engines_ffmpeg_while_the_core_has_none_of_its_own(tmp_path, registry_dir):
    ffmpeg = tmp_path / "engine" / "ffmpeg"
    ffmpeg.parent.mkdir()
    ffmpeg.write_bytes(b"")
    engine = FakeProvisioner("other_engine", ffmpeg=ffmpeg)
    core = Core(Config(home=tmp_path / "data"), registry=Registry.load(registry_dir), detect=fake_detect, provisioners=[engine])
    try:
        core.ffmpeg._which = lambda name: None
        assert core.ffmpeg.path() is None  # not ready yet
        core.provision_engine("other_engine")
        assert core.ffmpeg.path() == ffmpeg
    finally:
        core.close()
