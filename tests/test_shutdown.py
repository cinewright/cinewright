"""Quitting Cinewright (#42): `POST /api/v1/system/shutdown`, the launcher's `--quit` and the installer's use of it."""

from __future__ import annotations

import asyncio
import os
import re
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest
from conftest import API, BASE_URL, leased_job, mark_installed

from cinewright import launcher
from cinewright.api.schemas import ClientKind, JobRequest, JobState, LeaseRequest, WorkerEvents, WorkerRegistration
from cinewright.app import create_app
from cinewright.config import Config
from cinewright.core.errors import CoreError
from cinewright.core.supervisor import SupervisorStatus
from cinewright.launcher import ProcessInfo, QuitResult

ROOT = Path(__file__).resolve().parents[1]
NSI = ROOT / "installer" / "cinewright.nsi"
SHUTDOWN = f"{API}/system/shutdown"
REGISTRATION = WorkerRegistration(host_id="local", engine="wan2gp", models=["test_image"], health={"state": "ready"})
STARTUP_TIMEOUT_S = 60  # hardware detection in the lifespan


# --------------------------------------------------------------------------- the route


@pytest.fixture
def exits(client) -> list[bool]:
    calls: list[bool] = []
    client.app.state.request_exit = lambda: calls.append(True)
    return calls


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
    ],
)
def test_the_route_refuses_cross_site_requests(client, exits, headers):
    response = client.post(SHUTDOWN, json={}, headers=headers)
    assert response.status_code == 403
    assert exits == []


@pytest.mark.parametrize("content_type", ["application/x-www-form-urlencoded", "multipart/form-data; boundary=x", "text/plain"])
def test_the_route_refuses_bodies_a_foreign_page_can_send(client, exits, content_type):
    response = client.post(SHUTDOWN, content=b"{}", headers={"Content-Type": content_type})
    assert response.status_code == 415
    assert exits == []


def test_the_route_needs_a_json_body(client, exits):
    assert client.post(SHUTDOWN).status_code == 422
    assert client.post(SHUTDOWN, json={"now": True}).status_code == 422  # unknown fields are refused
    assert exits == []


def test_a_same_origin_json_request_stops_the_core(client, exits):
    response = client.post(SHUTDOWN, json={}, headers={"Origin": BASE_URL, "Sec-Fetch-Site": "same-origin"})
    assert response.status_code == 202, response.text
    assert response.json() == {"requeued": 0}
    assert exits == [True]


def test_a_core_not_started_by_the_launcher_refuses(client, core):
    core.register_worker(REGISTRATION, core.enrollment_token)
    response = client.post(SHUTDOWN, json={})
    assert response.status_code == 409
    assert "launcher" in response.json()["detail"]
    job = core.submit_job(JobRequest(capability="t2i", prompt="a lighthouse"), ClientKind.UI, None)
    assert core.get_job(job.id).state is JobState.QUEUED  # leasing goes on: nothing was stopped


# --------------------------------------------------------------------------- the core


def test_shutdown_returns_running_jobs_to_the_queue_without_counting_the_attempt(core):
    worker_id, job_id, lease_id = leased_job(core)
    before = core.db.query("SELECT attempts FROM jobs WHERE id = ?", (job_id,))[0]["attempts"]

    assert core.begin_shutdown() == 1

    job = core.get_job(job_id)
    assert job.state is JobState.QUEUED and job.progress is None
    row = core.db.query("SELECT attempts, worker_id, lease_id FROM jobs WHERE id = ?", (job_id,))[0]
    assert (row["attempts"], row["worker_id"], row["lease_id"]) == (before - 1, None, None)
    # The worker still runs the job: its reports are refused, and it gets no new lease.
    with pytest.raises(CoreError):
        core.worker_events(
            worker_id, job_id, WorkerEvents(lease_id=lease_id, events=[{"kind": "progress", "data": {"phase": "x", "percent": 5}}])
        )
    assert asyncio.run(core.lease(worker_id, LeaseRequest(wait_seconds=0))) is None


def test_shutdown_cancels_a_running_job_whose_cancellation_was_requested(core):
    _, job_id, _ = leased_job(core)
    core.cancel_job(job_id)  # requested; the worker has not confirmed yet
    assert core.begin_shutdown() == 1
    assert core.get_job(job_id).state is JobState.CANCELLED


def test_shutdown_leaves_queued_jobs_alone(core):
    core.register_worker(REGISTRATION, core.enrollment_token)
    job = core.submit_job(JobRequest(capability="t2i", prompt="a lighthouse"), ClientKind.UI, None)
    assert core.begin_shutdown() == 0
    assert core.get_job(job.id).state is JobState.QUEUED


# --------------------------------------------------------------------------- over real HTTP, with the launcher's server


class FakeSupervisor:
    def __init__(self) -> None:
        self.started = self.stopped = False

    def start(self, **_) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def restart(self) -> None:
        pass

    def status(self) -> SupervisorStatus:
        return SupervisorStatus("stopped" if self.stopped else "running")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_quit_over_http_requeues_the_job_stops_the_worker_and_closes_the_database(home):
    config = Config(home=home, port=free_port())
    supervisor = FakeSupervisor()
    app = create_app(config=config, supervisor=supervisor)
    server = launcher.build_server(config, app)
    thread = threading.Thread(target=server.run, daemon=True, name="uvicorn")
    thread.start()
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.05)
    core = app.state.core
    mark_installed(core, ("z-image-turbo", "int8"))
    with httpx.Client(base_url=config.base_url, timeout=30, trust_env=False) as http:
        registered = http.post(
            f"{API}/worker/register",
            json={"host_id": "local", "engine": "wan2gp", "engine_version": "t", "models": ["z_image"], "health": {"state": "ready"}},
            headers={"Authorization": f"Bearer {app.state.enrollment_token}"},
        )
        assert registered.status_code == 201, registered.text
        auth = {"Authorization": f"Bearer {registered.json()['token']}"}
        job = http.post(f"{API}/jobs", json={"capability": "t2i", "prompt": "a lighthouse", "model": "z-image-turbo"})
        assert job.status_code == 202, job.text
        lease = http.post(f"{API}/worker/lease", json={"wait_seconds": 0}, headers=auth)
        assert lease.status_code == 200, lease.text

        response = http.post(SHUTDOWN, json={})

    assert response.status_code == 202, response.text
    assert response.json() == {"requeued": 1}
    thread.join(timeout=20)
    assert not thread.is_alive(), "the server did not stop"
    assert supervisor.stopped
    assert app.state.core is None  # the lifespan closed the core it owned, and with it the database
    with sqlite3.connect(config.paths.db_file) as conn:
        state, attempts = conn.execute("SELECT state, attempts FROM jobs WHERE id = ?", (job.json()["id"],)).fetchone()
    assert (state, attempts) == ("queued", 0)


# --------------------------------------------------------------------------- the launcher's --quit


class FakeProcesses:
    def __init__(self, listening: list[ProcessInfo], alive_after: list[ProcessInfo] | None = None) -> None:
        self._listening = listening
        self.alive_after = alive_after or []
        self.waited: list[ProcessInfo] = []
        self.stopped: list[ProcessInfo] = []

    def listening(self, port: int) -> list[ProcessInfo]:
        return list(self._listening)

    def stop(self, processes: Sequence[ProcessInfo], timeout: float) -> list[ProcessInfo]:
        self.stopped += processes
        return []

    def wait(self, processes: Sequence[ProcessInfo], timeout: float) -> list[ProcessInfo]:
        self.waited += processes
        return list(self.alive_after)


CORE_PROCESS = ProcessInfo(4242, r"C:\Cinewright\python\python.exe")


@pytest.fixture
def quit_config(home) -> Config:
    return Config(home=home, port=free_port())


def answers(monkeypatch, versions: list[str | None]) -> None:
    """`running_version` answers these in turn, then the last one forever."""
    remaining = list(versions)
    monkeypatch.setattr(launcher, "running_version", lambda config: remaining.pop(0) if len(remaining) > 1 else remaining[0])
    monkeypatch.setattr(launcher, "POLL_S", 0.0)


def posting(monkeypatch, status: int) -> list[str]:
    urls: list[str] = []

    def post(url: str, **kwargs) -> httpx.Response:
        urls.append(url)
        assert kwargs["json"] == {}
        return httpx.Response(status)

    monkeypatch.setattr(launcher.httpx, "post", post)
    return urls


def test_quit_does_nothing_when_no_core_answers(monkeypatch, quit_config):
    answers(monkeypatch, [None])
    urls = posting(monkeypatch, 202)
    assert launcher.quit_running(quit_config, FakeProcesses([]), None) is QuitResult.STOPPED
    assert urls == []


def test_quit_asks_the_core_to_stop_and_waits_for_its_process(monkeypatch, quit_config):
    answers(monkeypatch, ["0.3.0", "0.3.0", None])
    urls = posting(monkeypatch, 202)
    processes = FakeProcesses([CORE_PROCESS])
    assert launcher.quit_running(quit_config, processes, None) is QuitResult.STOPPED
    assert urls == [f"{quit_config.base_url}{SHUTDOWN}"]
    assert processes.waited == [CORE_PROCESS]
    assert processes.stopped == []  # it stops by itself; setup closes what is left


def test_quit_fails_when_the_process_outlives_the_server(monkeypatch, quit_config):
    answers(monkeypatch, ["0.3.0", None])
    posting(monkeypatch, 202)
    assert launcher.quit_running(quit_config, FakeProcesses([CORE_PROCESS], alive_after=[CORE_PROCESS]), None) is QuitResult.FAILED


def test_quit_fails_when_the_core_keeps_answering(monkeypatch, quit_config):
    answers(monkeypatch, ["0.3.0"])
    posting(monkeypatch, 202)
    assert launcher.quit_running(quit_config, FakeProcesses([CORE_PROCESS]), None, timeout=0.05) is QuitResult.FAILED


def test_quit_from_an_installation_stops_only_a_core_of_that_installation(monkeypatch, quit_config, tmp_path):
    answers(monkeypatch, ["0.3.0"])
    urls = posting(monkeypatch, 202)
    folder = tmp_path / "Cinewright"
    other = ProcessInfo(7, str(tmp_path / "checkout" / "python.exe"))
    assert launcher.quit_running(quit_config, FakeProcesses([other]), folder) is QuitResult.NOT_THIS_INSTALLATION
    assert launcher.quit_running(quit_config, FakeProcesses([]), folder) is QuitResult.NOT_THIS_INSTALLATION
    assert urls == []
    ours = ProcessInfo(8, str(folder / "python" / "python.exe"))
    answers(monkeypatch, ["0.3.0", None])
    assert launcher.quit_running(quit_config, FakeProcesses([ours]), folder) is QuitResult.STOPPED
    assert len(urls) == 1


def test_quit_reports_an_older_core_without_the_route(monkeypatch, quit_config):
    answers(monkeypatch, ["0.2.0"])
    posting(monkeypatch, 404)
    assert launcher.quit_running(quit_config, FakeProcesses([CORE_PROCESS]), None) is QuitResult.UNSUPPORTED


def test_quit_fails_when_the_core_refuses(monkeypatch, quit_config):
    answers(monkeypatch, ["0.3.0"])
    posting(monkeypatch, 409)
    assert launcher.quit_running(quit_config, FakeProcesses([CORE_PROCESS]), None) is QuitResult.FAILED


def test_main_quit_never_starts_a_core(monkeypatch, capsys):
    answers(monkeypatch, [None])

    def serve(config):
        raise AssertionError("--quit started a core")

    monkeypatch.setattr(launcher, "serve", serve)
    assert launcher.main(["--quit"], processes=FakeProcesses([])) == 0
    assert "not running" in capsys.readouterr().out


def test_the_launcher_exits_with_0_after_a_quit(home, tmp_path):
    """The real launcher process: `python -m cinewright` serves, `python -m cinewright --quit` stops it."""
    env = {
        **os.environ,
        "CINEWRIGHT_HOME": str(home),
        "CINEWRIGHT_PORT": str(free_port()),
        "BROWSER": "true" if sys.platform != "win32" else "",  # no browser window from the test
    }
    env.pop("CINEWRIGHT_HOST", None)
    config = Config(home=home, port=int(env["CINEWRIGHT_PORT"]))
    core = subprocess.Popen([sys.executable, "-m", "cinewright"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while launcher.running_version(config) is None:
            assert core.poll() is None, "the launcher stopped during startup"
            assert time.monotonic() < deadline, "the core did not start in time"
            time.sleep(0.1)
        quit_run = subprocess.run([sys.executable, "-m", "cinewright", "--quit"], env=env, capture_output=True, text=True, timeout=60)
        assert quit_run.returncode == 0, quit_run.stdout + quit_run.stderr
        assert core.wait(timeout=30) == 0
        # A second --quit finds nothing and starts nothing.
        again = subprocess.run([sys.executable, "-m", "cinewright", "--quit"], env=env, capture_output=True, text=True, timeout=60)
        assert again.returncode == 0
        assert launcher.running_version(config) is None
    finally:
        if core.poll() is None:
            core.kill()
            core.wait(timeout=10)


# --------------------------------------------------------------------------- the installer


def section(script: str, name: str) -> str:
    match = re.search(rf'^Section "{name}".*?^SectionEnd', script, re.MULTILINE | re.DOTALL)
    assert match, f"no section {name}"
    return match.group(0)


@pytest.mark.parametrize("name", ["Cinewright", "Uninstall"])
def test_setup_and_the_uninstaller_quit_cinewright_before_they_rename_the_runtime(name):
    script = NSI.read_text(encoding="utf-8")
    body = section(script, name)
    quit_at = body.find("!insertmacro QUIT_CINEWRIGHT")
    assert quit_at != -1, f"{name} does not quit Cinewright"
    assert quit_at < body.find("!insertmacro STOP_RUNNING_CINEWRIGHT") < body.find('Rename "$INSTDIR\\runtime"')
    macro = re.search(r"^!macro QUIT_CINEWRIGHT.*?^!macroend", script, re.MULTILINE | re.DOTALL)
    assert macro and "-m cinewright --quit" in macro.group(0)
