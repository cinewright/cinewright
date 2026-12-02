"""The Library index (#141): search over prompts, filters, favourites, totals and poster frames of videos."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from conftest import API, PNG, assert_problem, register_worker, stage
from test_api_job_flow import submit

from cinewright.api.schemas import DataClass
from cinewright.core import posters

MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32


def run(client, auth, prompt: str, output: bytes) -> str:
    """Submit a t2i job with `prompt`, let the worker deliver `output` and return its asset's sha256."""
    submit(client, prompt=prompt)
    granted = client.post(f"{API}/worker/lease", json={"wait_seconds": 0}, headers=auth).json()["job"]
    put = client.put(
        f"{API}/worker/jobs/{granted['job_id']}/outputs/image.png", content=output, headers={**auth, "Content-Type": "image/png"}
    )
    sha = put.json()["sha256"]
    done = client.post(
        f"{API}/worker/jobs/{granted['job_id']}/complete",
        json={"lease_id": granted["lease_id"], "outputs": [{"sha256": sha, "media_type": "image/png", "name": "image.png"}]},
        headers=auth,
    )
    assert done.status_code == 204, done.text
    return sha


def listed(client, **params) -> list[str]:
    response = client.get(f"{API}/assets", params=params)
    assert response.status_code == 200, response.text
    return [item["sha256"] for item in response.json()["items"]]


def test_search_filters_favourites_and_totals(client):
    auth = register_worker(client)
    lighthouse = run(client, auth, "A lighthouse at dusk, waves breaking", PNG + b"1")
    coupe = run(client, auth, "Red coupé at sunset", PNG + b"2")
    upload = client.post(f"{API}/assets", content=PNG + b"3", headers={"Content-Type": "image/png"}).json()["sha256"]

    assert listed(client, q="light") == [lighthouse]  # a word matches as a prefix
    assert listed(client, q="coupe sunset") == [coupe]  # every word, diacritics aside
    assert listed(client, q="lighthouse sunset") == []
    assert listed(client, q="!!!") == []  # no words, no match
    assert set(listed(client, media="image")) == {lighthouse, coupe, upload}
    assert listed(client, media="video") == []
    assert set(listed(client, made_by="human")) == {lighthouse, coupe, upload}
    assert listed(client, made_by="claude-code") == []
    assert listed(client, data_class="biometric") == []
    assert listed(client, preset="dolly-in") == [] and listed(client, cast="mara") == []  # phase 2

    marked = client.patch(f"{API}/assets/{coupe}", json={"favourite": True})
    assert marked.status_code == 200 and marked.json()["favourite"] is True
    assert listed(client, favourite="true") == [coupe]
    assert client.patch(f"{API}/assets/{coupe}", json={"favourite": False}).json()["favourite"] is False
    assert_problem(client.patch(f"{API}/assets/{'0' * 64}", json={"favourite": True}), 404)

    body = client.get(f"{API}/assets", params={"q": "light", "limit": 1}).json()
    assert body["totals"]["count"] == 3  # the whole Library, whatever the filters
    assert body["totals"]["size_bytes"] == sum(len(PNG) + 1 for _ in range(3))

    # Filters and pages work together.
    first = client.get(f"{API}/assets", params={"media": "image", "limit": 2}).json()
    rest = client.get(f"{API}/assets", params={"media": "image", "limit": 2, "cursor": first["next_cursor"]}).json()
    assert len(first["items"]) == 2 and len(rest["items"]) == 1 and rest["next_cursor"] is None
    assert_problem(client.get(f"{API}/assets/{upload}/poster"), 404)  # an image has no poster


def test_videos_get_a_poster_frame_once_and_a_file_ffmpeg_cannot_read_is_not_tried_again(core, client):
    video = core.add_asset(stage(core, MP4), "video/mp4", DataClass.PRIVATE).sha256
    broken = core.add_asset(stage(core, MP4 + b"broken"), "video/mp4", DataClass.PRIVATE).sha256
    calls: list[Path] = []

    def unavailable(path: Path) -> bytes | None:
        calls.append(path)
        return None

    core._poster_maker = unavailable  # the engine (and its ffmpeg) is not ready: nothing is made, nothing is marked
    assert core.make_posters() == 0 and len(calls) == 1
    assert core.get_asset(video).poster is False

    def maker(path: Path) -> bytes:
        calls.append(path)
        if path.name == broken:
            raise posters.PosterError("ffmpeg made no poster: moov atom not found")
        return b"\xff\xd8\xff\xe0poster-of-" + path.name.encode()[:8]

    core._poster_maker = maker
    assert core.make_posters() == 1
    assert core.get_asset(video).poster is True and core.get_asset(broken).poster is False
    poster = client.get(f"{API}/assets/{video}/poster")
    assert poster.status_code == 200 and poster.headers["content-type"] == "image/jpeg"
    assert poster.content.startswith(b"\xff\xd8")
    before = len(calls)
    assert core.make_posters() == 0 and len(calls) == before  # the broken file keeps its reason and is not tried again
    assert core.db.query_one("SELECT poster_error FROM assets WHERE sha256 = ?", (broken,))["poster_error"].startswith("ffmpeg made")

    # Deleting the video deletes its poster frame's file too.
    poster_sha = core.db.query_one("SELECT poster_sha256 FROM assets WHERE sha256 = ?", (video,))["poster_sha256"]
    assert core.blobs.exists(poster_sha)
    assert client.delete(f"{API}/assets/{video}").status_code == 204
    assert not core.blobs.exists(poster_sha)


def test_ffmpeg_poster_reports_a_tool_that_makes_no_image():
    # The test interpreter stands in for ffmpeg: it rejects ffmpeg's options and prints no JPEG.
    with pytest.raises(posters.PosterError, match="ffmpeg made no poster"):
        posters.ffmpeg_poster(Path(sys.executable), Path("missing.mp4"), timeout=30)
    with pytest.raises(posters.PosterError, match="ffmpeg did not start"):
        posters.ffmpeg_poster(Path("Z:/no/such/ffmpeg.exe"), Path("missing.mp4"))
