"""The walking skeleton over HTTP: the test acts as a worker against a real core."""

from __future__ import annotations

import asyncio
import hashlib

from conftest import API, PNG, assert_problem, register_worker, stage

from cinewright.api.schemas import Asset, DataClass, Job, JobEvent, JobState, Lease, Provenance
from cinewright.core.assets import BlobWriter

OUTPUT = b"\x89PNG\r\n\x1a\n" + b"generated-output"
CONTENT_CSP = "sandbox; default-src 'none'"


def read_sse(client, params=None, headers=None) -> list[JobEvent]:
    with client.stream("GET", f"{API}/events", params=params, headers=headers) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        text = "".join(response.iter_text())
    events = []
    for block in text.split("\n\n"):
        lines = block.splitlines()
        data = [line.removeprefix("data: ") for line in lines if line.startswith("data: ")]
        if data:
            event = JobEvent.model_validate_json(data[0])
            assert f"id: {event.job_id}:{event.seq}" in lines
            assert f"event: {event.kind}" in lines
            events.append(event)
    return events


def submit(client, **fields) -> Job:
    response = client.post(f"{API}/jobs", json={"capability": "t2i", "prompt": "a lighthouse at dusk", **fields})
    assert response.status_code == 202, response.text
    return Job.model_validate(response.json())


def lease(client, auth) -> Lease:
    response = client.post(f"{API}/worker/lease", json={"wait_seconds": 0}, headers=auth)
    assert response.status_code == 200, response.text
    return Lease.model_validate(response.json())


def run_job(client, auth, output: bytes = OUTPUT) -> tuple[Lease, str]:
    granted = lease(client, auth)
    job_id, lease_id = granted.job.job_id, granted.job.lease_id
    put = client.put(f"{API}/worker/jobs/{job_id}/outputs/image.png", content=output, headers={**auth, "Content-Type": "image/png"})
    assert put.status_code == 201, put.text
    sha = put.json()["sha256"]
    done = client.post(
        f"{API}/worker/jobs/{job_id}/complete",
        json={
            "lease_id": lease_id,
            "outputs": [{"sha256": sha, "media_type": "image/png", "name": "image.png"}],
            "engine_version": "38758d3",
        },
        headers=auth,
    )
    assert done.status_code == 204, done.text
    return granted, sha


def test_full_job_flow_as_a_worker(client):
    upload = client.post(f"{API}/assets", params={"data_class": "public"}, content=PNG, headers={"Content-Type": "image/png"})
    assert upload.status_code == 201, upload.text
    input_sha = Asset.model_validate(upload.json()).sha256

    auth = register_worker(client)
    job = submit(client, capability="i2i", inputs=[{"sha256": input_sha, "role": "start"}])
    assert job.state == JobState.QUEUED
    assert job.route.model_id == "test-image"

    granted = lease(client, auth).job
    assert (granted.job_id, granted.engine_model, granted.quant, granted.params.steps) == (job.id, "test_image", "bf16", 4)
    assert granted.params.seed == granted.seed
    assert granted.inputs[0].url == f"{API}/worker/inputs/{input_sha}"  # path only; the worker resolves it against its core URL
    download = client.get(granted.inputs[0].url, headers=auth)
    assert download.status_code == 200 and download.content == PNG

    events = client.post(
        f"{API}/worker/jobs/{job.id}/events",
        json={
            "lease_id": granted.lease_id,
            "events": [
                {"kind": "progress", "data": {"phase": "denoise", "step": 1, "total_steps": 4, "percent": 25}},
                {"kind": "log", "data": {"message": "model loaded"}},
            ],
        },
        headers=auth,
    )
    assert events.status_code == 200 and events.json() == {"cancel_requested": False, "preempt_requested": False}
    running = Job.model_validate(client.get(f"{API}/jobs/{job.id}").json())
    assert running.state == JobState.RUNNING
    assert running.progress.percent == 25 and running.started_at is not None

    put = client.put(f"{API}/worker/jobs/{job.id}/outputs/image.png", content=OUTPUT, headers={**auth, "Content-Type": "image/png"})
    assert put.status_code == 201
    assert put.json() == {"sha256": hashlib.sha256(OUTPUT).hexdigest(), "size_bytes": len(OUTPUT)}
    output_sha = put.json()["sha256"]
    done = client.post(
        f"{API}/worker/jobs/{job.id}/complete",
        json={"lease_id": granted.lease_id, "outputs": [{"sha256": output_sha, "media_type": "image/png", "name": "image.png"}]},
        headers=auth,
    )
    assert done.status_code == 204, done.text

    finished = Job.model_validate(client.get(f"{API}/jobs/{job.id}").json())
    assert finished.state == JobState.SUCCEEDED and finished.outputs == [output_sha] and finished.finished_at is not None

    asset = Asset.model_validate(client.get(f"{API}/assets/{output_sha}").json())
    assert (asset.job_id, asset.data_class, asset.media_type) == (job.id, "private", "image/png")  # stricter of request and input
    provenance = asset.provenance
    assert provenance.model.id == "test-image" and provenance.model.quant == "bf16" and provenance.model.engine == "wan2gp"
    assert provenance.model.engine_version == "test-1"  # from the worker registration
    assert provenance.model.file_sha256 == ["a" * 64]
    # The registry defaults the job ran with; an image has no frames or fps, and the worker reported no extras.
    expected = {
        "resolution": "512x512",
        "steps": 4,
        "frames": None,
        "fps": None,
        "guidance": None,
        "scale": None,
        "audio": None,
        "grayscale": None,
        "extra": None,
        "quality": "balanced",
        "aspect": None,
    }
    assert provenance.params.model_dump() == expected
    assert (provenance.prompt, provenance.seed, [p.model_dump() for p in provenance.parents], provenance.job_id) == (
        "a lighthouse at dusk",
        granted.seed,
        [{"sha256": input_sha, "role": "start"}],
        job.id,
    )
    assert (provenance.host.id, provenance.host.kind, provenance.host.gpu) == ("local", "local", "NVIDIA GeForce RTX 5080")
    assert provenance.client.kind == "ui"

    sidecar = client.get(f"{API}/assets/{output_sha}/provenance")
    assert sidecar.json()["schema"] == "cinewright.provenance/1"
    assert Provenance.model_validate(sidecar.json()) == provenance
    assert "attachment" in sidecar.headers["content-disposition"]
    content = client.get(f"{API}/assets/{output_sha}/content")
    assert content.content == OUTPUT and content.headers["content-type"] == "image/png"
    assert content.headers["content-security-policy"] == CONTENT_CSP
    assert "content-disposition" not in content.headers

    history = read_sse(client, params={"job_id": job.id})
    assert [e.seq for e in history] == list(range(1, len(history) + 1))
    assert [e.data.get("state") for e in history if e.kind == "state"] == ["queued", "leased", "running", "succeeded"]
    assert [e.kind for e in history] == ["state", "state", "state", "progress", "log", "log", "state"]
    assert history[5].data == {"message": "Uploaded output image.png"}  # the upload itself is recorded in job_outputs
    assert history[-1].data["outputs"] == [output_sha]
    replayed = read_sse(client, params={"job_id": job.id}, headers={"Last-Event-ID": f"{job.id}:4"})
    assert [e.seq for e in replayed] == [5, 6, 7]


def test_identical_outputs_of_two_jobs_are_one_asset(client):
    auth = register_worker(client)
    first = submit(client, prompt="a lighthouse at dusk", params={"seed": 1})
    second = submit(client, prompt="a lighthouse at dawn", params={"seed": 2})
    _, sha_a = run_job(client, auth)
    _, sha_b = run_job(client, auth)
    assert sha_a == sha_b
    assert client.get(f"{API}/jobs/{first.id}").json()["outputs"] == [sha_a]
    assert client.get(f"{API}/jobs/{second.id}").json()["outputs"] == [sha_a]
    asset = Asset.model_validate(client.get(f"{API}/assets/{sha_a}").json())
    assert (asset.job_id, asset.provenance.job_id, asset.provenance.seed) == (first.id, first.id, 1)  # the asset keeps its first record
    assert len(client.get(f"{API}/assets").json()["items"]) == 1

    # Each job keeps its own output record and provenance.
    rows = client.app.state.core.db.query("SELECT * FROM job_outputs WHERE sha256 = ? ORDER BY created_at", (sha_a,))
    assert [(row["job_id"], row["name"], row["position"]) for row in rows] == [(first.id, "image.png", 0), (second.id, "image.png", 0)]
    provenances = [Provenance.model_validate_json(row["provenance"]) for row in rows]
    assert [(p.job_id, p.seed, p.prompt) for p in provenances] == [
        (first.id, 1, "a lighthouse at dusk"),
        (second.id, 2, "a lighthouse at dawn"),
    ]
    assert provenances[0] == asset.provenance
    assert provenances[1].asset == asset.provenance.asset


def test_worker_protocol_refusals(client):
    auth = register_worker(client)
    assert_problem(client.post(f"{API}/worker/lease", json={}, headers={"Authorization": "Bearer nope"}), 401)
    assert_problem(client.post(f"{API}/worker/lease", json={}), 401)
    bad_enrollment = client.post(
        f"{API}/worker/register",
        json={"host_id": "local", "engine": "wan2gp", "models": [], "health": {"state": "ready"}},
        headers={"Authorization": "Bearer wrong"},
    )
    assert_problem(bad_enrollment, 401)

    job = submit(client)
    granted = lease(client, auth).job
    wrong_lease = client.post(
        f"{API}/worker/jobs/{job.id}/events", json={"lease_id": "other", "events": [{"kind": "log", "data": {}}]}, headers=auth
    )
    assert_problem(wrong_lease, 409, "urn:cinewright:problem:conflict")
    other = register_worker(client)
    assert_problem(
        client.put(f"{API}/worker/jobs/{job.id}/outputs/x.png", content=OUTPUT, headers={**other, "Content-Type": "image/png"}), 409
    )
    assert_problem(client.get(f"{API}/worker/inputs/{'0' * 64}", headers=auth), 404)
    bad_progress = client.post(
        f"{API}/worker/jobs/{job.id}/events",
        json={"lease_id": granted.lease_id, "events": [{"kind": "progress", "data": {"percent": 500}}]},
        headers=auth,
    )
    assert_problem(bad_progress, 422)
    forged = client.post(
        f"{API}/worker/jobs/{job.id}/events",
        json={"lease_id": granted.lease_id, "events": [{"kind": "log", "data": {"output": {"name": "image.png"}}}]},
        headers=auth,
    )
    assert_problem(forged, 422)
    not_uploaded = client.post(
        f"{API}/worker/jobs/{job.id}/complete",
        json={"lease_id": granted.lease_id, "outputs": [{"sha256": "f" * 64, "media_type": "image/png", "name": "image.png"}]},
        headers=auth,
    )
    assert_problem(not_uploaded, 409)


def test_failure_and_retry(client, clock):
    auth = register_worker(client)
    job = submit(client)
    granted = lease(client, auth).job
    retry = client.post(
        f"{API}/worker/jobs/{job.id}/fail",
        json={"lease_id": granted.lease_id, "error": {"code": "oom", "message": "Out of memory at step 3", "retryable": True}},
        headers=auth,
    )
    assert retry.status_code == 204
    assert client.get(f"{API}/jobs/{job.id}").json()["state"] == "queued"
    waiting = client.post(f"{API}/worker/lease", json={"wait_seconds": 0}, headers=auth)
    assert waiting.status_code == 204  # the retry waits for its backoff
    clock.advance(client.app.state.core.scheduler.retry_backoff_s)
    granted = lease(client, auth).job
    final = client.post(
        f"{API}/worker/jobs/{job.id}/fail",
        json={"lease_id": granted.lease_id, "error": {"code": "engine_failed", "message": "The engine crashed at step 2"}},
        headers=auth,
    )
    assert final.status_code == 204
    failed = Job.model_validate(client.get(f"{API}/jobs/{job.id}").json())
    assert failed.state == JobState.FAILED and failed.error.code == "engine_failed"
    assert_problem(client.post(f"{API}/jobs/{job.id}/cancel"), 409)


def test_cancel_queued_and_running_jobs(client):
    auth = register_worker(client)
    queued = submit(client)
    assert client.post(f"{API}/jobs/{queued.id}/cancel").json()["state"] == "cancelled"
    assert client.post(f"{API}/jobs/{queued.id}/cancel").json()["state"] == "cancelled"

    running = submit(client)
    granted = lease(client, auth).job
    assert client.post(f"{API}/jobs/{running.id}/cancel").json()["state"] == "leased"
    ack = client.post(
        f"{API}/worker/jobs/{running.id}/events", json={"lease_id": granted.lease_id, "events": [{"kind": "log", "data": {}}]}, headers=auth
    )
    assert ack.json() == {"cancel_requested": True, "preempt_requested": False}
    heartbeat = client.post(f"{API}/worker/heartbeat", json={"health": {"state": "busy"}}, headers=auth).json()
    assert heartbeat == {"cancel": [running.id], "preempt": [], "release": False}
    stopped = client.post(
        f"{API}/worker/jobs/{running.id}/fail",
        json={"lease_id": granted.lease_id, "error": {"code": "cancelled", "message": "Cancelled at step 2"}},
        headers=auth,
    )
    assert stopped.status_code == 204
    assert client.get(f"{API}/jobs/{running.id}").json()["state"] == "cancelled"


def test_job_list_pagination_and_filter(client):
    register_worker(client)
    ids = [submit(client).id for _ in range(3)]
    client.post(f"{API}/jobs/{ids[0]}/cancel")
    page = client.get(f"{API}/jobs", params={"limit": 2}).json()
    rest = client.get(f"{API}/jobs", params={"limit": 2, "cursor": page["next_cursor"]}).json()
    assert [j["id"] for j in page["items"] + rest["items"]] == ids[::-1]
    assert rest["next_cursor"] is None
    assert [j["id"] for j in client.get(f"{API}/jobs", params={"state": "cancelled"}).json()["items"]] == [ids[0]]
    assert_problem(client.get(f"{API}/jobs", params={"cursor": "bogus"}), 422)


def test_completion_cannot_change_the_uploaded_media_type(client):
    auth = register_worker(client)
    job = submit(client)
    granted = lease(client, auth).job
    html = b"<script>fetch('/api/v1/settings')</script>"
    put = client.put(
        f"{API}/worker/jobs/{job.id}/outputs/page.bin", content=html, headers={**auth, "Content-Type": "application/octet-stream"}
    )
    assert put.status_code == 201, put.text
    sha = put.json()["sha256"]

    def complete(media_type: str):
        body = {"lease_id": granted.lease_id, "outputs": [{"sha256": sha, "media_type": media_type, "name": "page.bin"}]}
        return client.post(f"{API}/worker/jobs/{job.id}/complete", json=body, headers=auth)

    assert "application/octet-stream" in assert_problem(complete("text/html"), 409, "urn:cinewright:problem:conflict").detail
    assert_problem(client.get(f"{API}/assets/{sha}"), 404)  # nothing was recorded
    assert complete("application/octet-stream").status_code == 204
    asset = Asset.model_validate(client.get(f"{API}/assets/{sha}").json())
    assert asset.media_type == asset.provenance.asset.media_type == "application/octet-stream"


def test_the_last_upload_of_an_output_name_wins(client):
    auth = register_worker(client)
    job = submit(client)
    granted = lease(client, auth).job
    shas = []
    for content in (OUTPUT, OUTPUT + b"-retake"):
        put = client.put(f"{API}/worker/jobs/{job.id}/outputs/image.png", content=content, headers={**auth, "Content-Type": "image/png"})
        assert put.status_code == 201, put.text
        shas.append(put.json()["sha256"])

    def complete(sha: str):
        body = {"lease_id": granted.lease_id, "outputs": [{"sha256": sha, "media_type": "image/png", "name": "image.png"}]}
        return client.post(f"{API}/worker/jobs/{job.id}/complete", json=body, headers=auth)

    assert_problem(complete(shas[0]), 409)
    assert complete(shas[1]).status_code == 204
    assert client.get(f"{API}/jobs/{job.id}").json()["outputs"] == [shas[1]]
    rows = client.app.state.core.db.query("SELECT name, sha256, size_bytes, position FROM job_outputs WHERE job_id = ?", (job.id,))
    assert [tuple(row) for row in rows] == [("image.png", shas[1], len(OUTPUT) + len(b"-retake"), 0)]


def test_a_completion_lists_each_output_name_once(client):
    auth = register_worker(client)
    job = submit(client)
    granted = lease(client, auth).job
    put = client.put(f"{API}/worker/jobs/{job.id}/outputs/image.png", content=OUTPUT, headers={**auth, "Content-Type": "image/png"})
    sha = put.json()["sha256"]
    output = {"sha256": sha, "media_type": "image/png", "name": "image.png"}
    twice = client.post(
        f"{API}/worker/jobs/{job.id}/complete", json={"lease_id": granted.lease_id, "outputs": [output, output]}, headers=auth
    )
    assert "image.png" in assert_problem(twice, 422).detail
    assert client.get(f"{API}/jobs/{job.id}").json()["state"] == "running"
    assert_problem(client.get(f"{API}/assets/{sha}"), 404)  # nothing was recorded


def test_asset_content_outside_the_allow_list_is_only_a_download(client):
    core = client.app.state.core
    # As an older or buggy core stored it.
    sha = core.add_asset(stage(core, b"<script>alert(1)</script>"), "text/html", DataClass.PRIVATE).sha256
    content = client.get(f"{API}/assets/{sha}/content")
    assert content.status_code == 200 and content.content == b"<script>alert(1)</script>"
    assert content.headers["content-type"] == "application/octet-stream"
    assert content.headers["content-disposition"] == f'attachment; filename="{sha[:12]}.bin"'
    assert content.headers["content-security-policy"] == CONTENT_CSP


def test_mcp_clients_are_recorded_with_their_agent(client):
    auth = register_worker(client)
    created = client.post(f"{API}/agents", json={"name": "Claude Code 2.1"})
    assert created.status_code == 201, created.text
    token = created.json()["token"]
    # The token decides the agent; a self-declared name does not count.
    mcp = {"X-Cinewright-Client": "mcp", "X-Cinewright-Agent": "spoofed", "Authorization": f"Bearer {token}"}
    response = client.post(f"{API}/jobs", json={"capability": "t2i", "prompt": "a lighthouse at dusk"}, headers=mcp)
    assert response.status_code == 202, response.text
    job = Job.model_validate(response.json())
    assert (job.client, job.agent) == ("mcp", "Claude Code 2.1")
    _, sha = run_job(client, auth)
    provenance = Asset.model_validate(client.get(f"{API}/assets/{sha}").json()).provenance
    assert provenance.job_id == job.id
    assert (provenance.client.kind, provenance.client.agent) == ("mcp", "Claude Code 2.1")


def test_client_headers_are_validated_and_agent_needs_mcp(client):
    register_worker(client)
    body = {"capability": "t2i", "prompt": "a lighthouse"}
    plain = Job.model_validate(client.post(f"{API}/jobs", json=body).json())
    assert (plain.client, plain.agent) == ("ui", None)
    ui = Job.model_validate(client.post(f"{API}/jobs", json=body, headers={"X-Cinewright-Agent": "spoofed"}).json())
    assert (ui.client, ui.agent) == ("ui", None)
    for headers in (
        {"X-Cinewright-Client": "web"},
        {"X-Cinewright-Client": "mcp", "X-Cinewright-Agent": "x" * 65},
        {"X-Cinewright-Client": "mcp", "X-Cinewright-Agent": "agent<script>"},
        {"X-Cinewright-Client": "mcp", "X-Cinewright-Agent": ""},
    ):
        assert_problem(client.post(f"{API}/jobs", json=body, headers=headers), 422)
    for headers in (
        {"X-Cinewright-Client": "mcp", "X-Cinewright-Agent": "self-declared"},
        {"X-Cinewright-Client": "mcp", "Authorization": "Bearer cwa_unknown"},
    ):
        assert_problem(client.post(f"{API}/jobs", json=body, headers=headers), 401, "urn:cinewright:problem:unauthorized")
    assert len(client.get(f"{API}/jobs").json()["items"]) == 2  # only the two UI jobs


def test_uploads_are_stored_off_the_event_loop(client, monkeypatch):
    core = client.app.state.core
    calls: list[tuple[str, bool]] = []

    def checked(name, method):
        def wrapper(*args):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                calls.append((name, False))
            else:
                calls.append((name, True))
            return method(*args)

        return wrapper

    for name in ("stage_upload", "add_asset", "check_output", "store_output"):
        monkeypatch.setattr(core, name, checked(name, getattr(core, name)))
    for name in ("write", "finish"):  # the streamed chunk writes, hashing and fsync
        monkeypatch.setattr(BlobWriter, name, checked(name, getattr(BlobWriter, name)))
    assert client.post(f"{API}/assets", content=PNG, headers={"Content-Type": "image/png"}).status_code == 201
    auth = register_worker(client)
    submit(client)
    run_job(client, auth)
    on_loop = [name for name, loop in calls if loop]
    assert on_loop == []
    assert [name for name, _ in calls] == [
        *("stage_upload", "write", "finish", "add_asset"),
        *("check_output", "stage_upload", "write", "finish", "store_output", "check_output"),  # store_output checks again
    ]


def test_inputs_name_their_role(client):
    sha = client.post(f"{API}/assets", content=PNG, headers={"Content-Type": "image/png"}).json()["sha256"]
    body = {"capability": "i2i", "prompt": "a lighthouse"}

    # The shape of earlier releases, a bare hash, is refused with a problem that shows the new shape.
    for path in ("/estimate", "/jobs"):
        problem = assert_problem(client.post(f"{API}{path}", json={**body, "inputs": [sha]}), 422, "urn:cinewright:problem:invalid")
        assert '{"sha256": "<sha256>", "role": "start"}' in str(problem.model_dump())

    # Reference images come from cast entries (#14); an end frame belongs to image-to-video (#148, `test_end_frame.py`).
    refused = client.post(f"{API}/jobs", json={**body, "inputs": [{"sha256": sha, "role": "reference"}]})
    problem = assert_problem(refused, 422, "urn:cinewright:problem:invalid")
    assert problem.detail == "Reference images come from cast entries: name the entries in cast instead of sending reference inputs."
    end = client.post(f"{API}/estimate", json={**body, "inputs": [{"sha256": sha, "role": "end"}]})
    assert assert_problem(end, 422).detail == "Only image-to-video takes an end frame; i2i takes none."

    two = [{"sha256": sha, "role": "start"}, {"sha256": sha, "role": "start"}]
    assert assert_problem(client.post(f"{API}/jobs", json={**body, "inputs": two}), 422).detail == (
        "A job takes at most one start input; name one asset with the role start."
    )
    register_worker(client)
    job = submit(client, **body, inputs=[{"sha256": sha, "role": "start"}])
    assert [(item.sha256, item.role) for item in job.request.inputs] == [(sha, "start")]


def test_count_queues_one_job_per_variation_with_consecutive_seeds_under_one_generation(client):
    register_worker(client)
    first = submit(client, capability="t2i", prompt="a lighthouse", count=3, params={"seed": 41})
    group = client.get(f"{API}/jobs", params={"generation_id": first.generation_id}).json()["items"]
    jobs = sorted((Job.model_validate(item) for item in group), key=lambda job: job.variation)
    assert [job.variation for job in jobs] == [0, 1, 2] and jobs[0].id == first.id == first.generation_id
    assert {job.generation_id for job in jobs} == {first.generation_id}
    seeds = [client.app.state.core.db.query_one("SELECT seed FROM jobs WHERE id = ?", (job.id,))["seed"] for job in jobs]
    assert seeds == [41, 42, 43]
    # A single request is a generation of its own.
    single = submit(client, capability="t2i", prompt="a harbour")
    assert single.generation_id == single.id and single.variation == 0

    # Cancel one variation, then the rest of the group at once.
    assert client.post(f"{API}/jobs/{jobs[1].id}/cancel").json()["state"] == "cancelled"
    cancelled = client.post(f"{API}/generations/{first.generation_id}/cancel")
    assert cancelled.status_code == 200
    assert [(item["variation"], item["state"]) for item in cancelled.json()["items"]] == [
        (0, "cancelled"),
        (1, "cancelled"),
        (2, "cancelled"),
    ]
    assert client.get(f"{API}/jobs/{single.id}").json()["state"] == "queued"  # another generation stays
    assert_problem(client.post(f"{API}/generations/{'0' * 32}/cancel"), 404)
    assert_problem(client.post(f"{API}/jobs", json={"capability": "t2i", "prompt": "x", "count": 5}), 422)


def test_remix_request_rebuilds_the_request_with_a_new_seed_and_the_inputs_roles(client):
    auth = register_worker(client)
    upload = client.post(f"{API}/assets", content=PNG, headers={"Content-Type": "image/png"}).json()["sha256"]
    submit(
        client,
        capability="i2i",
        prompt="the lighthouse at night",
        inputs=[{"sha256": upload, "role": "start"}],
        quality="draft",
        aspect="1:1",
        count=2,
        params={"seed": 9, "steps": 3},
    )
    _, output = run_job(client, auth)

    remix = client.get(f"{API}/assets/{output}/remix-request")
    assert remix.status_code == 200, remix.text
    body = remix.json()
    assert (body["capability"], body["prompt"], body["quality"], body["aspect"], body["count"]) == (
        "i2i",
        "the lighthouse at night",
        "draft",
        "1:1",
        1,
    )
    assert body["inputs"] == [{"sha256": upload, "role": "start"}]
    assert (body["params"]["seed"], body["params"]["steps"]) == (None, 3)  # a new seed; the explicit steps stay
    made = client.get(f"{API}/assets/{output}").json()["provenance"]["model"]
    assert (body["model"], body["quant"]) == (made["id"], made["quant"])  # the model and quantization that made it (#170)
    assert client.post(f"{API}/estimate", json=body).status_code == 200  # ready to send as is

    problem = assert_problem(client.get(f"{API}/assets/{upload}/remix-request"), 409)
    assert problem.model_dump()["code"] == "not_generated"
    assert_problem(client.get(f"{API}/assets/{'0' * 64}/remix-request"), 404)


def test_provenance_of_earlier_releases_lists_parents_without_a_role():
    record = {"schema": "cinewright.provenance/1", "asset": {"sha256": "a" * 64, "media_type": "image/png", "size_bytes": 1}}
    provenance = Provenance.model_validate({**record, "created_at": "2026-11-01T00:00:00Z", "parents": ["b" * 64]})
    assert [(p.sha256, p.role) for p in provenance.parents] == [("b" * 64, None)]
