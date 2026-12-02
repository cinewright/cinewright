"""The update check (#9): release feed, version order, SHA-256 and build provenance, state, API and "Install update".

Everything runs against a fake release feed (httpx.MockTransport), generated certificates and real recorded attestations;
nothing reaches the network and no installer is started (`launch` is a fake; conftest makes the real one fail).

`data/sigstore/` holds, recorded once from the public API on 2026-12-01:
- `attestations-0.3.0.json`: `GET /repos/cinewright/cinewright/attestations/sha256:d939aa8c...` for `CinewrightSetup-0.3.0.exe`,
  attested by this repository's `release.yml`;
- `attestations-0.1.0.json`: the same for `CinewrightSetup-0.1.0.exe`, attested by the earlier governance workflow of
  another repository (`nullthrone/governance`), which the updater refuses (in both, the query string of the short-lived
  signed `bundle_url` is removed; the tests read only the inline `bundle`);
- `trusted_root.json`: the public-good Sigstore trusted root (from `tuf-repo-cdn.sigstore.dev`), so sigstore verifies
  signatures, certificate chains, SCTs and log proofs offline. Its keys stay valid for entries made in their time.
"""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import API, BASE_URL, assert_problem
from cryptography import x509
from cryptography.hazmat import asn1
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient
from packaging.version import Version

from cinewright.api.schemas import UpdateCheckResult
from cinewright.core import updates
from cinewright.core.core import Core
from cinewright.core.errors import Conflict
from cinewright.core.updates import (
    ATTESTATIONS_URL,
    LATEST_RELEASE_URL,
    AttestationRejected,
    ReleaseFeed,
    ReleaseIncomplete,
    ReleaseSignerPolicy,
    SigstoreVerifier,
    Updater,
    UpdateRefused,
    check_statement,
    is_newer,
    parse_release,
    tag_version,
)

INSTALLER = b"MZ fake Cinewright installer"
INSTALLER_SHA = hashlib.sha256(INSTALLER).hexdigest()
DOWNLOAD = "https://github.com/cinewright/cinewright/releases/download/{tag}/CinewrightSetup-{version}.exe"
ASSET_HOST = "https://release-assets.githubusercontent.com/github-production-release-asset/1/installer"


def release_json(version: str = "0.4.0", tag: str | None = None, digest: str | None = None, **extra: Any) -> dict[str, Any]:
    tag = tag or f"v{version}"
    return {
        "tag_name": tag,
        "draft": False,
        "prerelease": False,
        "assets": [
            {
                "name": "SHA256SUMS.txt",
                "browser_download_url": "https://github.com/cinewright/cinewright/releases/download/x/SHA256SUMS.txt",
            },
            {
                "name": f"CinewrightSetup-{version}.exe",
                "browser_download_url": DOWNLOAD.format(tag=tag, version=version),
                "digest": f"sha256:{INSTALLER_SHA if digest is None else digest}",
                "size": len(INSTALLER),
            },
        ],
        **extra,
    }


class FakeGitHub:
    """GitHub's API and release downloads as the updater sees them; records every URL asked for."""

    def __init__(self, release: dict[str, Any], body: bytes = INSTALLER, redirect: str = ASSET_HOST) -> None:
        self.release = release
        self.body = body
        self.redirect = redirect
        self.urls: list[str] = []
        self.attestations: dict[str, Any] | None = {
            "attestations": [{"bundle": {"mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json"}}]
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.urls.append(url)
        if url == LATEST_RELEASE_URL:
            return httpx.Response(200, json=self.release)
        if url.startswith("https://github.com/cinewright/cinewright/releases/download/"):
            return httpx.Response(302, headers={"Location": self.redirect})
        if url == self.redirect:
            return httpx.Response(200, content=self.body)
        if url.startswith(ATTESTATIONS_URL.format(sha256="")):
            return httpx.Response(404) if self.attestations is None else httpx.Response(200, json=self.attestations)
        return httpx.Response(404)

    def feed(self) -> ReleaseFeed:
        return ReleaseFeed(transport=lambda: httpx.MockTransport(self))


class Verdict:
    """A fake attestation verifier: passes, or refuses as a failed Sigstore check does."""

    def __init__(self, refuse: str | None = None) -> None:
        self.refuse = refuse
        self.calls: list[tuple[str, int]] = []

    def verify(self, sha256: str, asset_name: str, bundles: Any) -> None:
        self.calls.append((sha256, asset_name, len(bundles)))
        if self.refuse:
            raise UpdateRefused("attestation_invalid", self.refuse)


def make_updater(core: Core, github: FakeGitHub, verifier: Any = None, **kwargs: Any) -> tuple[Updater, list[Path]]:
    launched: list[Path] = []
    updater = Updater(
        core.paths,
        feed=github.feed(),
        verifier=verifier or Verdict(),
        launch=kwargs.pop("launch", launched.append),
        current_version=kwargs.pop("current_version", "0.3.0"),
        **kwargs,
    )
    return updater, launched


def stopped(updater: Updater, stop: bool) -> bool:
    """What a fake wake event's `wait` returns: True after `stop` was called (here: when `stop` is true)."""
    if stop:
        updater._stop.set()
    return stop


# --------------------------------------------------------------------------- versions


@pytest.mark.parametrize(
    ("tag", "version"),
    [("v0.3.0", "0.3.0"), ("cinewright-v0.0.1", "0.0.1"), ("v0.1.0rc1", "0.1.0rc1"), ("v1.2.3", "1.2.3")],
)
def test_both_tag_formats_parse(tag, version):
    assert tag_version(tag) == Version(version)


@pytest.mark.parametrize("tag", ["0.3.0", "release-0.3.0", "cinewright-0.3.0", "vnext", "v0.3.0 ", ""])
def test_other_tags_are_refused(tag):
    with pytest.raises(UpdateRefused):
        tag_version(tag)


def test_release_versions_come_from_the_asset_name():
    release = parse_release(release_json("0.4.0"))
    assert release.version == Version("0.4.0")
    assert release.asset_name == "CinewrightSetup-0.4.0.exe"
    assert release.sha256 == INSTALLER_SHA
    legacy = parse_release(release_json("0.0.1", tag="cinewright-v0.0.1"))
    assert legacy.version == Version("0.0.1")


def test_pre_release_versions_order_by_pep_440():
    assert Version("0.1.0rc1") < Version("0.1.0")
    assert not is_newer(Version("0.1.0rc1"), "0.1.0")
    assert is_newer(Version("0.1.0"), "0.1.0rc1")
    assert is_newer(Version("0.10.0"), "0.9.1")
    assert not is_newer(Version("0.3.0"), "0.3.0")
    assert not is_newer(Version("0.2.9"), "0.3.0")
    assert not is_newer(Version("9.0.0"), "not a version")


@pytest.mark.parametrize(
    ("release", "code"),
    [
        (release_json("0.4.0", tag="v0.4.1"), "version_mismatch"),
        (
            {**release_json("0.4.0"), "assets": [{**release_json("0.4.0")["assets"][1], "digest": "md5:0123456789abcdef"}]},
            "no_digest",
        ),
        (release_json("0.4.0", prerelease=True), "not_stable"),
        ({**release_json("0.4.0"), "assets": release_json("0.4.0")["assets"] * 2}, "no_installer"),
        (
            {
                **release_json("0.4.0"),
                "assets": [{**release_json("0.4.0")["assets"][1], "browser_download_url": "https://evil.example/x.exe"}],
            },
            "invalid_url",
        ),
    ],
)
def test_releases_that_cannot_be_verified_are_refused(release, code):
    with pytest.raises(UpdateRefused) as refused:
        parse_release(release)
    assert refused.value.code == code


def without_installer() -> dict[str, Any]:
    return {**release_json("0.4.0"), "assets": release_json("0.4.0")["assets"][:1]}


def installer_with(**fields: Any) -> dict[str, Any]:
    release = release_json("0.4.0")
    return {**release, "assets": [{**release["assets"][1], **fields}]}


# A release the release workflow is still publishing: created first, its installer built, attested and uploaded later.
UNFINISHED_RELEASES = [
    pytest.param({**release_json("0.4.0"), "assets": []}, id="no-assets"),
    pytest.param(without_installer(), id="no-installer-yet"),
    pytest.param(installer_with(state="starter", digest=None), id="uploading"),
    pytest.param(installer_with(state="open"), id="upload-open"),
    pytest.param(installer_with(digest=None), id="no-digest-yet"),
    pytest.param(installer_with(digest=""), id="empty-digest"),
]


@pytest.mark.parametrize("release", UNFINISHED_RELEASES)
def test_a_release_still_being_published_is_incomplete_not_refused(release):
    with pytest.raises(ReleaseIncomplete):
        parse_release(release)


@pytest.mark.parametrize("release", UNFINISHED_RELEASES)
def test_a_check_during_publishing_fails_retries_soon_and_keeps_a_verified_update(core: Core, release):
    feed = FakeGitHub(release_json("0.3.5"))
    updater, _ = make_updater(core, feed)
    assert updater.check() is UpdateCheckResult.READY
    feed.release = release  # 0.4.0 is being published
    assert updater.check() is UpdateCheckResult.FAILED  # so the thread checks again after `retry_s`, not a day
    assert updater.ready_version == "0.3.5"
    assert (core.paths.root / "updates" / "CinewrightSetup-0.3.5.exe").is_file()
    status = updater.status()
    assert status.last_check_result is UpdateCheckResult.FAILED
    assert "v0.4.0" in status.detail and "next check tries again" in status.detail
    feed.release = release_json("0.4.0")  # published
    assert updater.check() is UpdateCheckResult.READY
    assert updater.ready_version == "0.4.0"


class Clock:
    """A settable clock for the updater."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def test_a_release_incomplete_for_over_a_day_is_checked_daily_not_hourly(core: Core):
    clock = Clock()
    feed = FakeGitHub(installer_with(digest=None))  # v0.4.0 never gets its SHA-256
    updater, _ = make_updater(core, feed, clock=clock, interval_s=86400.0, retry_s=3600.0)
    assert updater.check() is UpdateCheckResult.FAILED
    assert updater.next_delay(UpdateCheckResult.FAILED) == 3600.0
    clock.now += timedelta(hours=23)
    assert updater.check() is UpdateCheckResult.FAILED
    assert updater.next_delay(UpdateCheckResult.FAILED) == 3600.0  # the release workflow may still be running

    # A restart in between: how long the release has been incomplete is kept in state.json.
    restarted, _ = make_updater(core, feed, clock=clock, interval_s=86400.0, retry_s=3600.0)
    clock.now += timedelta(hours=1, seconds=1)
    assert restarted.check() is UpdateCheckResult.FAILED
    assert restarted.next_delay(UpdateCheckResult.FAILED) == 86400.0
    status = restarted.status()
    assert status.last_check_result is UpdateCheckResult.FAILED  # still not a refusal
    assert "incomplete for more than a day" in status.detail and "checks again daily" in status.detail

    # A plain connection failure is not about the release: it neither backs off nor forgets the release.
    feed.release = None  # GitHub answers 200 with something that is not an object
    assert restarted.check() is UpdateCheckResult.FAILED
    assert restarted.next_delay(UpdateCheckResult.FAILED) == 3600.0
    feed.release = installer_with(digest=None)
    assert restarted.check() is UpdateCheckResult.FAILED
    assert restarted.next_delay(UpdateCheckResult.FAILED) == 86400.0

    # Another release that is still being published starts its own hour-by-hour day.
    feed.release = {**installer_with(digest=None), "tag_name": "v0.4.1"}
    feed.release["assets"][0] = {**feed.release["assets"][0], "name": "CinewrightSetup-0.4.1.exe"}
    feed.release["assets"][0]["browser_download_url"] = DOWNLOAD.format(tag="v0.4.1", version="0.4.1")
    assert restarted.check() is UpdateCheckResult.FAILED
    assert "v0.4.1" in restarted.status().detail
    assert restarted.next_delay(UpdateCheckResult.FAILED) == 3600.0

    # Once published, the next check completes and the count is gone.
    feed.release = release_json("0.4.0")
    assert restarted.check() is UpdateCheckResult.READY
    assert restarted.next_delay(UpdateCheckResult.READY) == 86400.0
    feed.release = installer_with(digest=None)
    clock.now += timedelta(days=3)
    assert restarted.check() is UpdateCheckResult.FAILED
    assert restarted.next_delay(UpdateCheckResult.FAILED) == 3600.0


def test_the_updater_thread_waits_a_day_after_a_release_incomplete_for_over_a_day(core: Core):
    clock = Clock()
    feed = FakeGitHub(installer_with(digest=None))
    updater, _ = make_updater(core, feed, clock=clock, first_delay_s=15.0, interval_s=86400.0, retry_s=3600.0)
    waits: list[float] = []

    class Event:
        def clear(self) -> None:
            pass

        def wait(self, delay: float) -> bool:
            waits.append(delay)
            clock.now += timedelta(hours=25)  # the time the thread sleeps, rounded up
            return stopped(updater, len(waits) > 2)  # stopped during the third wait

    updater._wake = Event()  # type: ignore[assignment]
    updater._run()
    assert waits == [15.0, 3600.0, 86400.0]  # first sight: an hour; 25 h later still incomplete: a day


def test_a_refused_release_forgets_since_when_the_latest_release_was_incomplete(core: Core):
    feed = FakeGitHub(installer_with(digest=None))
    updater, _ = make_updater(core, feed)
    assert updater.check() is UpdateCheckResult.FAILED
    assert updates.read_incomplete(core.paths) is not None
    feed.release = release_json("0.4.0", tag="v0.4.1")  # refused by parse_release itself
    assert updater.check() is UpdateCheckResult.REFUSED
    assert updates.read_incomplete(core.paths) is None


def failing_state_replace(monkeypatch: pytest.MonkeyPatch, failures: int | None) -> list[Path]:
    """`os.replace` onto state.json fails like Windows while a reader has the file open (WinError 5), `failures` times."""
    real_replace = updates.os.replace
    attempts: list[Path] = []

    def replace(source: Any, target: Any) -> None:
        if Path(target).name == updates.STATE_FILE:
            attempts.append(Path(target))
            if failures is None or len(attempts) <= failures:
                raise PermissionError(13, "Access is denied")
        real_replace(source, target)

    monkeypatch.setattr(updates.os, "replace", replace)
    monkeypatch.setattr(updates.time, "sleep", lambda seconds: None)
    return attempts


def test_a_state_write_that_meets_a_reader_on_windows_is_retried(core: Core, monkeypatch: pytest.MonkeyPatch):
    attempts = failing_state_replace(monkeypatch, failures=2)
    updater, _ = make_updater(core, FakeGitHub(release_json("0.4.0")))
    assert updater.check() is UpdateCheckResult.READY
    assert len(attempts) == 3
    assert updater.status().last_check_result is UpdateCheckResult.READY


def test_a_ready_update_stays_ready_when_state_json_cannot_be_written(core: Core, monkeypatch: pytest.MonkeyPatch):
    failing_state_replace(monkeypatch, failures=None)
    updater, _ = make_updater(core, FakeGitHub(release_json("0.4.0")))
    assert updater.check() is UpdateCheckResult.READY  # not FAILED next to a ready update
    assert updater.ready_version == "0.4.0"
    assert updater.next_delay(UpdateCheckResult.READY) == updater.interval_s


@pytest.mark.parametrize("version", ["0.3.0", "0.2.0", "0.3.0rc1"])
def test_no_update_to_an_older_or_equal_version(core: Core, version):
    github = FakeGitHub(release_json(version))
    updater, launched = make_updater(core, github)
    assert updater.check() is UpdateCheckResult.UP_TO_DATE
    assert updater.ready is None
    assert github.urls == [LATEST_RELEASE_URL]  # nothing downloaded
    with pytest.raises(Conflict):
        updater.install()
    assert launched == []


def test_a_pre_release_of_the_running_version_is_updated_to_its_final_release(core: Core):
    updater, _ = make_updater(core, FakeGitHub(release_json("0.1.0")), current_version="0.1.0rc1")
    assert updater.check() is UpdateCheckResult.READY
    assert updater.ready_version == "0.1.0"


# --------------------------------------------------------------------------- download and SHA-256


def test_a_newer_verified_release_is_downloaded_into_the_data_folder_and_ready(core: Core):
    github = FakeGitHub(release_json("0.4.0"))
    verifier = Verdict()
    updater, launched = make_updater(core, github, verifier)

    assert updater.check() is UpdateCheckResult.READY
    installer = core.paths.root / "updates" / "CinewrightSetup-0.4.0.exe"
    assert installer.read_bytes() == INSTALLER
    assert verifier.calls == [(INSTALLER_SHA, "CinewrightSetup-0.4.0.exe", 1)]
    assert ASSET_HOST in github.urls  # github.com redirected to the asset host
    assert updater.ready_version == "0.4.0"
    assert launched == []  # a check never starts the installer


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"MZ something else", id="other-size"),
        pytest.param(bytes(len(INSTALLER)), id="same-size"),  # passes the size check, so only the digest refuses it
    ],
)
def test_a_sha256_mismatch_with_the_asset_digest_refuses_the_update(core: Core, body):
    github = FakeGitHub(release_json("0.4.0"), body=body)
    verifier = Verdict()
    updater, launched = make_updater(core, github, verifier)

    assert updater.check() is UpdateCheckResult.REFUSED
    assert updater.ready is None
    assert verifier.calls == []  # refused before the attestation
    assert not list((core.paths.root / "updates").glob("CinewrightSetup-*"))
    with pytest.raises(Conflict):
        updater.install()
    assert launched == []
    status = updater.status()
    assert status.last_check_result is UpdateCheckResult.REFUSED
    assert status.ready_version is None
    assert "does not match the SHA-256" in status.detail


def test_a_release_naming_an_installer_over_the_size_limit_is_refused_before_any_download(core: Core):
    release = installer_with(size=updates.MAX_INSTALLER_BYTES + 1)
    with pytest.raises(UpdateRefused) as refused:
        parse_release(release)
    assert refused.value.code == "installer_too_large"
    assert parse_release(installer_with(size=updates.MAX_INSTALLER_BYTES)).size == updates.MAX_INSTALLER_BYTES

    github = FakeGitHub(release)
    updater, _ = make_updater(core, github)
    assert updater.check() is UpdateCheckResult.REFUSED
    assert not any(url.startswith(DOWNLOAD.format(tag="v0.4.0", version="0.4.0")) for url in github.urls)
    assert ASSET_HOST not in github.urls
    assert updater.ready is None
    assert "512 MB" in updater.status().detail


def test_an_installer_download_stops_at_the_size_limit_whatever_size_the_release_names(core: Core, monkeypatch: pytest.MonkeyPatch):
    # The release names the size it was uploaded with; the download is still capped at MAX_INSTALLER_BYTES.
    big = b"MZ" + bytes(4096)
    digest = hashlib.sha256(big).hexdigest()
    release = release_json("0.4.0", digest=digest)
    release["assets"][1]["size"] = len(big)
    github = FakeGitHub(release, body=big)
    feed = github.feed()
    parsed = parse_release(release)
    monkeypatch.setattr(updates, "MAX_INSTALLER_BYTES", 1024)
    target = core.paths.root / "updates" / "CinewrightSetup-0.4.0.exe"
    with pytest.raises(UpdateRefused) as refused:
        feed.download(parsed, target)
    assert refused.value.code == "digest_mismatch"
    assert not list(target.parent.glob("CinewrightSetup-*"))


def test_an_oversized_answer_from_githubs_api_is_not_read_further(core: Core, monkeypatch: pytest.MonkeyPatch):
    github = FakeGitHub(release_json("0.4.0"))
    github.attestations = {"attestations": [{"bundle": {"padding": "x" * 4096}}]}
    monkeypatch.setattr(updates, "MAX_API_RESPONSE_BYTES", 2048)
    updater, launched = make_updater(core, github)
    assert updater.check() is UpdateCheckResult.FAILED
    assert updater.ready is None and launched == []
    assert "larger than" in updater.status().detail

    monkeypatch.setattr(updates, "MAX_API_RESPONSE_BYTES", 8 * 1024 * 1024)
    assert updater.check() is UpdateCheckResult.READY


def test_a_refusal_also_deletes_an_installer_verified_before(core: Core):
    feed = FakeGitHub(release_json("0.3.5"))
    updater, _ = make_updater(core, feed)
    assert updater.check() is UpdateCheckResult.READY
    feed.release = release_json("0.4.0", tag="v0.4.1")  # a version mismatch
    assert updater.check() is UpdateCheckResult.REFUSED
    assert updater.ready is None
    assert not list((core.paths.root / "updates").glob("CinewrightSetup-*"))


def test_a_download_lands_under_a_staging_name_until_its_attestation_passes(core: Core):
    folder = core.paths.root / "updates"
    seen: list[list[str]] = []

    class Watching(Verdict):
        def verify(self, sha256: str, asset_name: str, bundles: Any) -> None:
            seen.append(sorted(p.name for p in folder.glob("CinewrightSetup-*")))
            super().verify(sha256, asset_name, bundles)

    updater, _ = make_updater(core, FakeGitHub(release_json("0.4.0")), Watching())
    assert updater.check() is UpdateCheckResult.READY
    assert seen == [["CinewrightSetup-0.4.0.exe.unverified"]]  # the name Install update starts does not exist yet
    assert sorted(p.name for p in folder.glob("CinewrightSetup-*")) == ["CinewrightSetup-0.4.0.exe"]


def test_a_replaced_asset_never_overwrites_the_ready_installer_before_it_passes(core: Core):
    replaced = b"MZ replaced asset of the same name"
    release = release_json("0.4.0", digest=hashlib.sha256(replaced).hexdigest())
    release["assets"][1]["size"] = len(replaced)
    feed = FakeGitHub(release, body=replaced)

    updater, launched, installer = ready_updater(core)
    updater.feed = feed.feed()
    updater.verifier = Verdict(refuse="it was signed by another workflow")
    assert updater.check() is UpdateCheckResult.REFUSED
    assert updater.ready is None and launched == []
    assert not list((core.paths.root / "updates").glob("CinewrightSetup-*"))

    updater, launched, installer = ready_updater(core)
    seen: list[bytes] = []

    class Watching(Verdict):
        def verify(self, sha256: str, asset_name: str, bundles: Any) -> None:
            seen.append(installer.read_bytes())
            super().verify(sha256, asset_name, bundles)

    updater.feed = feed.feed()
    updater.verifier = Watching()
    assert updater.check() is UpdateCheckResult.READY
    assert seen == [INSTALLER]  # the verified bytes kept the installer's name while the new ones were checked
    assert installer.read_bytes() == replaced
    updater.install()
    assert launched == [installer]


def test_a_full_disk_is_a_failed_check_that_settings_show(core: Core, monkeypatch: pytest.MonkeyPatch):
    updater, launched = make_updater(core, FakeGitHub(release_json("0.4.0")))
    real_open = Path.open

    def full(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self.name.endswith(".part") and ("w" in mode or "a" in mode):
            raise OSError(28, "No space left on device")
        return real_open(self, mode, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "open", full)
        assert updater.check() is UpdateCheckResult.FAILED
    status = updater.status()
    assert status.last_check_result is UpdateCheckResult.FAILED
    assert "could not be saved" in status.detail and "next check tries again" in status.detail
    assert updater.ready is None and launched == []


def test_an_unexpected_error_is_recorded_as_a_failed_check(core: Core, monkeypatch: pytest.MonkeyPatch):
    updater, _ = make_updater(core, FakeGitHub(release_json("0.4.0")))
    waits: list[float] = []

    class Event:
        def clear(self) -> None:
            pass

        def wait(self, delay: float) -> bool:
            waits.append(delay)
            return stopped(updater, len(waits) > 1)

    def broken() -> UpdateCheckResult:
        raise RuntimeError("bug")

    updater._wake = Event()  # type: ignore[assignment]
    monkeypatch.setattr(updater, "check", broken)
    updater._run()
    assert waits == [updater.first_delay_s, updater.retry_s]
    status = updater.status()
    assert status.last_check_result is UpdateCheckResult.FAILED
    assert "RuntimeError" in status.detail


def test_downloads_go_only_to_github_hosts(core: Core):
    github = FakeGitHub(release_json("0.4.0"), redirect="https://evil.example/installer.exe")
    updater, launched = make_updater(core, github)
    assert updater.check() is UpdateCheckResult.FAILED
    assert "https://evil.example/installer.exe" not in github.urls  # refused before the request
    assert updater.ready is None and launched == []


def test_no_connection_is_a_failed_check_that_keeps_a_verified_update(core: Core):
    github = FakeGitHub(release_json("0.4.0"))
    updater, _ = make_updater(core, github)
    assert updater.check() is UpdateCheckResult.READY

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    updater.feed = ReleaseFeed(transport=lambda: httpx.MockTransport(offline))
    assert updater.check() is UpdateCheckResult.FAILED
    assert updater.ready_version == "0.4.0"  # still verified and on disk
    assert "next check tries again" in updater.status().detail


def test_a_later_check_removes_installers_it_no_longer_offers(core: Core):
    github = FakeGitHub(release_json("0.4.0"))
    updater, _ = make_updater(core, github)
    folder = core.paths.root / "updates"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "CinewrightSetup-0.3.5.exe").write_bytes(b"old")
    assert updater.check() is UpdateCheckResult.READY
    assert sorted(p.name for p in folder.glob("CinewrightSetup-*")) == ["CinewrightSetup-0.4.0.exe"]
    github.release = release_json("0.3.0")  # e.g. after the update: the running version is the newest
    assert updater.check() is UpdateCheckResult.UP_TO_DATE
    assert not list(folder.glob("CinewrightSetup-*")) and updater.ready is None


# --------------------------------------------------------------------------- build provenance


def test_a_failed_attestation_check_refuses_the_update(core: Core):
    github = FakeGitHub(release_json("0.4.0"))
    updater, launched = make_updater(core, github, Verdict(refuse="it was signed by another workflow"))
    assert updater.check() is UpdateCheckResult.REFUSED
    assert not (core.paths.root / "updates" / "CinewrightSetup-0.4.0.exe").exists()
    assert updater.ready is None and launched == []
    assert "another workflow" in updater.status().detail


@pytest.mark.parametrize("answer", [None, {"attestations": []}], ids=["http-404", "empty-list"])
def test_a_release_without_attestation_yet_fails_and_keeps_a_verified_update(core: Core, answer):
    # GitHub may answer so for a while after a release: like a release still being published, not a refusal.
    github = FakeGitHub(release_json("0.3.5"))
    updater, launched = make_updater(core, github)
    assert updater.check() is UpdateCheckResult.READY
    github.release = release_json("0.4.0")
    github.attestations = answer
    assert updater.check() is UpdateCheckResult.FAILED
    assert updater.ready_version == "0.3.5" and launched == []
    folder = core.paths.root / "updates"
    assert sorted(p.name for p in folder.iterdir() if p.name.startswith("CinewrightSetup-")) == ["CinewrightSetup-0.3.5.exe"]
    status = updater.status()
    assert "no build provenance attestation" in status.detail and "v0.4.0" in status.detail


GOOD_CLAIMS = {
    updates.OID_ISSUER_V2: "https://token.actions.githubusercontent.com",
    updates.OID_SOURCE_REPOSITORY_URI: "https://github.com/cinewright/cinewright",
    updates.OID_SOURCE_REPOSITORY_REF: "refs/heads/main",
    updates.OID_BUILD_SIGNER_URI: "https://github.com/cinewright/cinewright/.github/workflows/release.yml@refs/heads/main",
    updates.OID_SOURCE_REPOSITORY_ID: "1467594690",
}


def fulcio_like_cert(**overrides: str | None) -> x509.Certificate:
    """A certificate carrying Fulcio's V2 extensions (DER UTF8String values), like a GitHub Actions signing certificate."""
    claims = {**GOOD_CLAIMS, **{getattr(updates, key): value for key, value in overrides.items()}}
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, "sigstore.dev")])
    now = datetime.now(UTC)
    builder = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(minutes=10))
    )
    for oid, value in claims.items():
        if value is not None:
            builder = builder.add_extension(x509.UnrecognizedExtension(x509.ObjectIdentifier(oid), asn1.encode_der(value)), critical=False)
    return builder.sign(key, hashes.SHA256())


ASSET_NAME = "CinewrightSetup-0.4.0.exe"


def statement(sha256: str = INSTALLER_SHA, predicate: str = "https://slsa.dev/provenance/v1", name: str = ASSET_NAME) -> bytes:
    return json.dumps(
        {
            "_type": "https://in-toto.io/Statement/v1",
            "subject": [{"name": name, "digest": {"sha256": sha256}}],
            "predicateType": predicate,
            "predicate": {},
        }
    ).encode()


class RecordedBundles:
    """Stands in for sigstore's `Verifier` and `Bundle.from_json`: each bundle names its signing certificate and payload.

    The signature and log proofs are what sigstore checks; this checks what Cinewright adds on top: the policy on the
    certificate and the statement.
    """

    def __init__(self, bundles: dict[str, tuple[x509.Certificate, bytes]]) -> None:
        self.bundles = bundles

    def load(self, raw: str) -> str:
        return json.loads(raw)["id"]

    def verify_dsse(self, bundle: str, policy: Any) -> tuple[str, bytes]:
        cert, payload = self.bundles[bundle]
        policy.verify(cert)
        return updates.INTOTO_PAYLOAD_TYPE, payload


def sigstore_verifier(bundles: dict[str, tuple[x509.Certificate, bytes]]) -> SigstoreVerifier:
    recorded = RecordedBundles(bundles)
    return SigstoreVerifier(verifier=lambda: recorded, load_bundle=recorded.load)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"OID_SOURCE_REPOSITORY_URI": "https://github.com/someone/fork"}, "source repository"),
        ({"OID_BUILD_SIGNER_URI": "https://github.com/cinewright/cinewright/.github/workflows/ci.yml@refs/heads/main"}, "signed by"),
        ({"OID_BUILD_SIGNER_URI": "https://github.com/someone/fork/.github/workflows/release.yml@refs/heads/main"}, "signed by"),
        ({"OID_BUILD_SIGNER_URI": "https://github.com/cinewright/cinewright/.github/workflows/release.yml"}, "signed by"),
        ({"OID_SOURCE_REPOSITORY_REF": "refs/heads/feature"}, "source ref"),
        ({"OID_ISSUER_V2": "https://accounts.google.com"}, "OIDC issuer"),
        ({"OID_SOURCE_REPOSITORY_URI": None}, "no extension"),
        # The right names, but another repository: e.g. a new `cinewright/cinewright` after a rename (repojacking).
        ({"OID_SOURCE_REPOSITORY_ID": "999999999"}, "repository ID is 999999999, not 1467594690"),
        ({"OID_SOURCE_REPOSITORY_ID": None}, "no extension 1.3.6.1.4.1.57264.1.15"),
    ],
)
def test_a_bundle_from_another_repository_or_signer_workflow_is_refused(overrides, reason):
    verifier = sigstore_verifier({"b1": (fulcio_like_cert(**overrides), statement())})
    with pytest.raises(UpdateRefused) as refused:
        verifier.verify(INSTALLER_SHA, ASSET_NAME, [{"id": "b1"}])
    assert refused.value.code == "attestation_invalid"
    assert reason in refused.value.message


def test_the_release_workflow_at_any_ref_passes():
    for ref in ("refs/heads/main", "refs/tags/v0.4.0", "0123456789abcdef"):
        cert = fulcio_like_cert(OID_BUILD_SIGNER_URI=f"https://github.com/cinewright/cinewright/.github/workflows/release.yml@{ref}")
        ReleaseSignerPolicy().verify(cert)


def test_one_good_bundle_among_others_is_enough():
    verifier = sigstore_verifier(
        {
            "fork": (fulcio_like_cert(OID_SOURCE_REPOSITORY_URI="https://github.com/someone/fork"), statement()),
            "good": (fulcio_like_cert(), statement()),
        }
    )
    verifier.verify(INSTALLER_SHA, ASSET_NAME, [{"id": "fork"}, {"id": "good"}])


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (statement(sha256="0" * 64), "not this installer"),
        # An older attested installer published again under a newer version: the digest matches, the name does not.
        (statement(name="CinewrightSetup-0.3.0.exe"), "as CinewrightSetup-0.3.0.exe, not as CinewrightSetup-0.4.0.exe"),
        (statement(predicate="https://spdx.dev/Document/v2.3"), "not SLSA build provenance"),
        (b"not json", "not JSON"),
    ],
)
def test_the_statement_must_attest_provenance_of_this_installer(payload, reason):
    verifier = sigstore_verifier({"b1": (fulcio_like_cert(), payload)})
    with pytest.raises(UpdateRefused) as refused:
        verifier.verify(INSTALLER_SHA, ASSET_NAME, [{"id": "b1"}])
    assert reason in refused.value.message


def test_only_in_toto_payloads_are_statements():
    with pytest.raises(AttestationRejected):
        check_statement("application/json", statement(), INSTALLER_SHA, ASSET_NAME)


def test_an_invalid_signature_refuses():
    class BadSignature(RecordedBundles):
        def verify_dsse(self, bundle: str, policy: Any) -> tuple[str, bytes]:
            raise ValueError("signature does not verify")

    recorded = BadSignature({})
    verifier = SigstoreVerifier(verifier=lambda: recorded, load_bundle=recorded.load)
    with pytest.raises(UpdateRefused, match="signature or log proof is invalid"):
        verifier.verify(INSTALLER_SHA, ASSET_NAME, [{"id": "x"}])


def test_a_production_updater_verifies_with_sigstore(core: Core):
    # No verifier injected, as app.py builds it: sigstore's own Verifier.production() and Bundle.from_json are used.
    verifier = Updater(core.paths).verifier
    assert type(verifier) is SigstoreVerifier
    assert verifier._verifier is None and verifier._load_bundle is None


def test_sigstore_is_the_default_and_refuses_a_bundle_it_cannot_read():
    from sigstore.verify import Verifier

    assert callable(Verifier.production) and callable(Verifier.verify_dsse)
    never = RecordedBundles({})
    verifier = SigstoreVerifier(verifier=lambda: never)  # sigstore's own Bundle.from_json reads the bundle
    with pytest.raises(UpdateRefused, match="signature or log proof is invalid"):
        verifier.verify(INSTALLER_SHA, ASSET_NAME, [{"mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json"}])


# --------------------------------------------------------------------------- real recorded attestations, offline

SIGSTORE_DATA = Path(__file__).resolve().parent / "data" / "sigstore"
SHA_030 = "d939aa8cb9e53cdff36f62afd541165199105129475ee8917551c48ffb78a33f"
SHA_010 = "e290ae4604631b0d79aa4a892f02a3743d6d25ec32184d4c70f2d4393754e60e"


def recorded(version: str) -> dict[str, Any]:
    return json.loads((SIGSTORE_DATA / f"attestations-{version}.json").read_text(encoding="utf-8"))


@pytest.fixture
def offline_sigstore(monkeypatch: pytest.MonkeyPatch):
    """sigstore's own `Verifier` and `Bundle.from_json` on the pinned trusted root, with every socket connection refused.

    A refused connection inside sigstore would only turn into a refusal, so the attempts are recorded and must be none.
    """
    from sigstore.models import TrustedRoot
    from sigstore.verify import Verifier

    attempts: list[Any] = []

    def refuse(*args: Any, **kwargs: Any) -> Any:
        attempts.append(args)
        raise OSError("tests never reach the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    root = TrustedRoot.from_file(str(SIGSTORE_DATA / "trusted_root.json"))
    yield SigstoreVerifier(verifier=lambda: Verifier(trusted_root=root))
    assert attempts == []


def recorded_bundles(version: str, sha256: str) -> list[Any]:
    """The bundles as the updater reads them from GitHub's answer (served by the fake feed)."""
    github = FakeGitHub(release_json("0.4.0"))
    github.attestations = recorded(version)
    return github.feed().attestation_bundles(sha256)


def test_the_real_0_3_0_attestation_passes_offline(offline_sigstore: SigstoreVerifier):
    offline_sigstore.verify(SHA_030, "CinewrightSetup-0.3.0.exe", recorded_bundles("0.3.0", SHA_030))


def test_the_pinned_repository_id_is_the_one_in_the_recorded_certificates():
    for version in ("0.3.0", "0.1.0"):
        for item in recorded(version)["attestations"]:
            material = item["bundle"]["verificationMaterial"]
            cert = x509.load_der_x509_certificate(base64.b64decode(material["certificate"]["rawBytes"]))
            assert updates._extension_text(cert, updates.OID_SOURCE_REPOSITORY_ID) == updates.SOURCE_REPOSITORY_ID == "1467594690"


def test_the_real_attestation_is_refused_for_another_digest(offline_sigstore: SigstoreVerifier):
    other = SHA_030[:-1] + ("0" if SHA_030[-1] != "0" else "1")
    with pytest.raises(UpdateRefused, match="its subject is not this installer"):
        offline_sigstore.verify(other, "CinewrightSetup-0.3.0.exe", recorded_bundles("0.3.0", SHA_030))


def test_the_real_attestation_is_refused_under_a_newer_version(offline_sigstore: SigstoreVerifier):
    # The 0.3.0 installer published again as release v99.0.0: same bytes, same attestation, another asset name.
    with pytest.raises(UpdateRefused, match="as CinewrightSetup-0.3.0.exe, not as CinewrightSetup-99.0.0.exe"):
        offline_sigstore.verify(SHA_030, "CinewrightSetup-99.0.0.exe", recorded_bundles("0.3.0", SHA_030))


def test_a_real_attestation_from_another_signer_workflow_is_refused(offline_sigstore: SigstoreVerifier):
    # Signature, chain and log proof are valid; the signer is the governance workflow of another repository.
    with pytest.raises(UpdateRefused, match="signed by https://github.com/nullthrone/governance/.github/workflows/release.yml@"):
        offline_sigstore.verify(SHA_010, "CinewrightSetup-0.1.0.exe", recorded_bundles("0.1.0", SHA_010))


def test_a_real_attestation_with_a_changed_statement_is_refused(offline_sigstore: SigstoreVerifier):

    (bundle,) = recorded_bundles("0.3.0", SHA_030)
    envelope = bundle["dsseEnvelope"]
    statement_data = json.loads(base64.b64decode(envelope["payload"]))
    statement_data["subject"][0]["name"] = "CinewrightSetup-99.0.0.exe"
    forged = {**bundle, "dsseEnvelope": {**envelope, "payload": base64.b64encode(json.dumps(statement_data).encode()).decode()}}
    with pytest.raises(UpdateRefused, match="signature or log proof is invalid"):
        offline_sigstore.verify(SHA_030, "CinewrightSetup-99.0.0.exe", [forged])


def feed_with_installer(github: FakeGitHub) -> ReleaseFeed:
    """The fake feed, with the installer's download replaced: the real 0.3.0 installer is not part of the tests."""
    feed = github.feed()

    def download(release: Any, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(INSTALLER)
        return target

    feed.download = download  # type: ignore[method-assign]
    return feed


@pytest.mark.parametrize(("version", "result"), [("0.3.0", UpdateCheckResult.READY), ("99.0.0", UpdateCheckResult.REFUSED)])
def test_a_check_verifies_the_real_attestation_against_the_release(core: Core, offline_sigstore: SigstoreVerifier, version, result):
    github = FakeGitHub(release_json(version, digest=SHA_030))
    github.attestations = recorded("0.3.0")
    updater, launched = make_updater(core, github, offline_sigstore, current_version="0.2.0")
    updater.feed = feed_with_installer(github)
    assert updater.check() is result
    if result is UpdateCheckResult.REFUSED:
        assert "not as CinewrightSetup-99.0.0.exe" in updater.status().detail
        assert updater.ready is None and launched == []


def test_an_attestation_offered_only_as_a_link_is_refused(core: Core):
    # GitHub sends each bundle inline next to a `bundle_url` on another host, which the updater does not contact.
    github = FakeGitHub(release_json("0.4.0"))
    github.attestations = {"attestations": [{"repository_id": 1, "bundle_url": "https://tmaproduction.blob.core.windows.net/x"}]}
    updater, launched = make_updater(core, github)
    assert updater.check() is UpdateCheckResult.REFUSED
    assert "only as a link" in updater.status().detail
    assert launched == []


# --------------------------------------------------------------------------- Install update


def ready_updater(core: Core, **kwargs: Any) -> tuple[Updater, list[Path], Path]:
    updater, launched = make_updater(core, FakeGitHub(release_json("0.4.0")), **kwargs)
    assert updater.check() is UpdateCheckResult.READY
    return updater, launched, core.paths.root / "updates" / "CinewrightSetup-0.4.0.exe"


def test_install_update_starts_the_verified_installer_and_nothing_else(core: Core):
    updater, launched, installer = ready_updater(core)
    assert updater.install() == "0.4.0"
    assert launched == [installer]
    assert installer.is_file()  # left alone: the wizard runs from it
    assert updater.status().last_check_result is UpdateCheckResult.READY


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda path: path.write_bytes(b"MZ replaced after the check"), "has changed since it was verified"),
        (lambda path: path.write_bytes(INSTALLER + b"\0"), "has changed since it was verified"),
        (lambda path: path.unlink(), "is missing"),
    ],
)
def test_install_update_refuses_a_changed_or_missing_installer(core: Core, change, reason):
    updater, launched, installer = ready_updater(core)
    change(installer)
    with pytest.raises(Conflict) as refused:
        updater.install()
    assert refused.value.extensions["code"] == "installer_changed"
    assert reason in refused.value.detail
    assert launched == []
    assert not installer.exists()
    status = updater.status()
    assert status.last_check_result is UpdateCheckResult.REFUSED
    assert status.ready_version is None
    assert reason in status.detail and "was not started" in status.detail


def test_a_refused_installer_brings_the_next_check_forward(core: Core, monkeypatch: pytest.MonkeyPatch):
    updater, launched, installer = ready_updater(core, first_delay_s=15.0, interval_s=86400.0, retry_s=3600.0)
    waits: list[float] = []
    results = iter([UpdateCheckResult.READY] * 3)

    class Event:
        flag = False

        def set(self) -> None:
            self.flag = True

        def clear(self) -> None:
            self.flag = False

        def wait(self, delay: float) -> bool:
            waits.append(delay)
            if len(waits) == 2:  # the thread sleeps a day after the ready check; the user clicks Install update
                installer.write_bytes(b"MZ quarantined and replaced")
                with pytest.raises(Conflict):
                    updater.install()
                return self.flag
            return stopped(updater, len(waits) > 4)

    updater._wake = Event()  # type: ignore[assignment]
    monkeypatch.setattr(updater, "check", lambda: next(results))
    updater._run()
    assert launched == []
    assert waits == [15.0, 86400.0, 3600.0, 86400.0, 86400.0]  # woken: the next check runs within an hour, not a day later
    assert "within an hour" in updater.status().detail


def test_stop_wakes_the_updater_thread_at_once(core: Core):
    updater, _ = make_updater(core, FakeGitHub(release_json("0.3.0")), first_delay_s=3600.0)
    updater.start()
    updater.stop()
    assert updater._thread is not None and not updater._thread.is_alive()


def test_install_update_refuses_a_changed_installer_even_when_state_json_is_locked(core: Core, monkeypatch: pytest.MonkeyPatch):
    updater, launched, installer = ready_updater(core)
    installer.write_bytes(b"MZ replaced after the check")
    failing_state_replace(monkeypatch, failures=None)  # Settings is reading state.json at that moment, every time
    with pytest.raises(Conflict) as refused:
        updater.install()
    assert refused.value.extensions["code"] == "installer_changed"  # a 409, not a 500
    assert launched == [] and updater.ready is None


class Wizard:
    """A started setup wizard as `start_installer` returns it: a process that runs until it is told it ended."""

    def __init__(self) -> None:
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode


def test_install_update_starts_one_setup_wizard_while_it_runs(core: Core, client):
    wizards: list[Wizard] = []

    def launch(path: Path) -> Wizard:
        wizards.append(Wizard())
        return wizards[-1]

    updater, _, _ = ready_updater(core, launch=launch)
    assert updater.status().setup_running is False
    assert updater.install() == "0.4.0"
    assert updater.status().setup_running is True  # so Settings keeps the button disabled after a reload
    core.updater = updater
    try:
        assert client.get(f"{API}/system").json()["update"]["setup_running"] is True
        problem = assert_problem(client.post(INSTALL, json={}, headers=SAME_ORIGIN), 409)
    finally:
        core.updater = None
    assert "already running" in problem.detail
    assert len(wizards) == 1
    wizards[0].returncode = 1  # the user cancelled the wizard
    assert updater.status().setup_running is False
    assert updater.install() == "0.4.0"
    assert len(wizards) == 2


def test_a_setup_wizard_that_cannot_be_tracked_counts_as_running_for_ten_minutes(core: Core):
    clock = Clock()
    updater, launched, installer = ready_updater(core, clock=clock)  # the fake launch returns nothing to poll
    updater.install()
    clock.now += timedelta(minutes=9, seconds=59)
    with pytest.raises(Conflict) as refused:
        updater.install()
    assert refused.value.extensions["code"] == "setup_running"
    assert updater.status().setup_running is True
    clock.now += timedelta(seconds=2)
    assert updater.status().setup_running is False
    updater.install()
    assert launched == [installer, installer]


def test_install_update_reports_an_installer_that_cannot_start(core: Core):
    def broken(path: Path) -> None:
        raise OSError("not a valid application")

    updater, _, _ = ready_updater(core)
    updater._launch = broken
    with pytest.raises(Conflict, match="could not be started"):
        updater.install()
    assert updater.status().setup_running is False  # a wizard that never started is not remembered


def test_install_update_uses_start_installer_when_nothing_is_injected(core: Core, monkeypatch: pytest.MonkeyPatch):
    started: list[Path] = []
    monkeypatch.setattr(updates, "start_installer", started.append)
    updater = Updater(core.paths, feed=FakeGitHub(release_json("0.4.0")).feed(), verifier=Verdict(), current_version="0.3.0")
    assert updater.check() is UpdateCheckResult.READY
    updater.install()
    assert started == [core.paths.root / "updates" / "CinewrightSetup-0.4.0.exe"]


REAL_START_INSTALLER = updates.start_installer  # conftest replaces the module's one during each test


def test_start_installer_runs_the_setup_wizard_interactively(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    spawned: list[tuple[list[str], dict[str, Any]]] = []
    process = Wizard()
    monkeypatch.setattr(updates.subprocess, "Popen", lambda command, **kwargs: spawned.append((command, kwargs)) or process)
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    installer = tmp_path / "updates" / "CinewrightSetup-0.4.0.exe"
    assert REAL_START_INSTALLER(installer) is process  # so the updater can tell while the wizard runs
    ((command, options),) = spawned
    assert command == [str(installer)]  # no /S: the normal setup wizard
    assert options["cwd"] == str(installer.parent)
    assert "PYTHONPATH" not in options["env"]
    assert options["stdin"] is updates.subprocess.DEVNULL
    if updates.sys.platform == "win32":
        assert options["creationflags"] & updates.subprocess.DETACHED_PROCESS


# --------------------------------------------------------------------------- the API


def test_the_api_reports_the_time_and_result_of_the_last_check(core: Core, client):
    before = client.get(f"{API}/system").json()["update"]
    assert before == {
        "enabled": False,
        "last_check_at": None,
        "last_check_result": None,
        "detail": None,
        "latest_version": None,
        "ready_version": None,
        "setup_running": False,
    }
    checked_at = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)
    updater, _ = make_updater(core, FakeGitHub(release_json("0.4.0")), clock=lambda: checked_at)
    updater.check()
    core.updater = updater
    try:
        update = client.get(f"{API}/system").json()["update"]
    finally:
        core.updater = None
    assert update["enabled"] is True
    assert datetime.fromisoformat(update["last_check_at"]) == checked_at
    assert update["last_check_result"] == "ready"
    assert update["latest_version"] == "0.4.0"
    assert update["ready_version"] == "0.4.0"
    assert update["detail"] == "Cinewright 0.4.0 is downloaded and verified; Install update starts its setup."
    # Without a running updater (e.g. a development run) the last check's time still shows, but no ready update, and
    # no `ready` result that would promise one.
    unheld = client.get(f"{API}/system").json()["update"]
    assert datetime.fromisoformat(unheld["last_check_at"]) == checked_at
    assert unheld["last_check_result"] is None
    assert unheld["ready_version"] is None
    assert "No update check runs" in unheld["detail"]


def test_after_a_restart_a_recorded_ready_waits_for_the_first_check(core: Core):
    updater, _ = make_updater(core, FakeGitHub(release_json("0.4.0")))
    assert updater.check() is UpdateCheckResult.READY
    feed = FakeGitHub(release_json("0.4.0"))
    restarted, _ = make_updater(core, feed)  # a new process: nothing held yet
    status = restarted.status()
    assert status.last_check_result is None and status.last_check_at is not None
    assert status.ready_version is None
    assert "Install update appears once that check finishes" in status.detail
    assert restarted.check() is UpdateCheckResult.READY
    assert ASSET_HOST not in feed.urls  # the installer on disk was verified again and reused, not downloaded
    assert restarted.status().ready_version == "0.4.0"


INSTALL = f"{API}/system/update/install"
SAME_ORIGIN = {"Origin": BASE_URL, "Sec-Fetch-Site": "same-origin"}


def test_the_install_route_starts_the_ready_update(core: Core, client):
    updater, launched, installer = ready_updater(core)
    core.updater = updater
    try:
        response = client.post(INSTALL, json={}, headers=SAME_ORIGIN)
    finally:
        core.updater = None
    assert response.status_code == 202, response.text
    assert response.json() == {"version": "0.4.0"}
    assert launched == [installer]


def test_the_install_route_refuses_a_changed_installer_and_settings_say_so(core: Core, client):
    updater, launched, installer = ready_updater(core)
    installer.write_bytes(b"MZ tampered")
    core.updater = updater
    try:
        problem = assert_problem(client.post(INSTALL, json={}, headers=SAME_ORIGIN), 409)
        update = client.get(f"{API}/system").json()["update"]
    finally:
        core.updater = None
    assert "has changed since it was verified" in problem.detail
    assert launched == []
    assert update["last_check_result"] == "refused"
    assert update["ready_version"] is None
    assert "was not started" in update["detail"]


def test_the_install_route_refuses_without_a_ready_update_or_an_update_check(core: Core, client):
    assert "only the installed app" in assert_problem(client.post(INSTALL, json={}), 409).detail
    updater, launched = make_updater(core, FakeGitHub(release_json("0.3.0")))
    updater.check()
    core.updater = updater
    try:
        assert "No verified update is ready" in assert_problem(client.post(INSTALL, json={}), 409).detail
    finally:
        core.updater = None
    assert launched == []


def test_the_install_route_needs_a_json_body_and_refuses_cross_site_requests(core: Core, client):
    updater, launched, _ = ready_updater(core)
    core.updater = updater
    try:
        assert client.post(INSTALL).status_code == 422
        assert client.post(INSTALL, json={"silent": True}).status_code == 422  # unknown fields are refused
        assert client.post(INSTALL, content=b"{}", headers={"Content-Type": "text/plain"}).status_code == 415
        assert client.post(INSTALL, json={}, headers={"Origin": "https://evil.example"}).status_code == 403
    finally:
        core.updater = None
    assert launched == []


def test_the_committed_openapi_json_carries_the_update_fields():
    # test_openapi.py checks the whole document against the code; this names the fields #9 added.
    document = json.loads((Path(__file__).resolve().parent.parent / "openapi.json").read_text(encoding="utf-8"))
    schemas = document["components"]["schemas"]
    assert "update" in schemas["SystemInfo"]["required"]
    assert {"enabled", "last_check_at", "last_check_result", "detail", "latest_version", "ready_version", "setup_running"} <= set(
        schemas["UpdateStatus"]["properties"]
    )
    assert set(schemas["UpdateCheckResult"]["enum"]) == {r.value for r in UpdateCheckResult}
    assert document["paths"]["/api/v1/system/update/install"]["post"]["operationId"] == "installUpdate"


# --------------------------------------------------------------------------- the periodic check and the app


def test_the_updater_checks_at_start_then_daily_and_sooner_after_a_failure(core: Core, monkeypatch: pytest.MonkeyPatch):
    updater, _ = make_updater(core, FakeGitHub(release_json("0.3.0")), first_delay_s=15.0, interval_s=86400.0, retry_s=3600.0)
    waits: list[float] = []
    results = iter([UpdateCheckResult.FAILED, UpdateCheckResult.UP_TO_DATE, UpdateCheckResult.READY])

    class Event:
        def clear(self) -> None:
            pass

        def wait(self, delay: float) -> bool:
            waits.append(delay)
            return stopped(updater, len(waits) > 3)  # stopped during the fourth wait

    updater._wake = Event()  # type: ignore[assignment]
    monkeypatch.setattr(updater, "check", lambda: next(results))
    updater._run()
    assert waits == [15.0, 3600.0, 86400.0, 86400.0]


def test_the_app_runs_the_update_check_in_an_installation(core: Core, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import cinewright.app

    created: list[Any] = []

    class FakeUpdater:
        def __init__(self, paths: Any, **kwargs: Any) -> None:
            self.started = self.stopped = False
            self.kwargs = kwargs
            created.append(self)

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

        def status(self) -> Any:
            return updates.read_status(core.paths, enabled=True)

    monkeypatch.setattr(core, "start_provisioning", lambda: None)
    monkeypatch.setattr(core, "run_local_worker_when_ready", lambda url: None)
    monkeypatch.setattr(cinewright.app, "sys", types.SimpleNamespace(platform="win32"))
    monkeypatch.setattr(cinewright.app, "Updater", FakeUpdater)
    with TestClient(cinewright.app.create_app(core, provision=True, install_dir=tmp_path / "Cinewright"), base_url=BASE_URL) as client:
        (updater,) = created
        assert core.updater is updater and updater.started and not updater.stopped
        assert set(updater.kwargs) <= {"clock"}  # no verifier, feed or launch of its own: the production defaults
        assert client.get(f"{API}/system").json()["update"]["enabled"] is True
    assert updater.stopped and core.updater is None


def test_the_app_runs_no_update_check_outside_an_installation(core: Core, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import cinewright.app

    monkeypatch.setattr(core, "start_provisioning", lambda: None)
    monkeypatch.setattr(core, "run_local_worker_when_ready", lambda url: None)
    monkeypatch.setattr(cinewright.app, "Updater", lambda *a, **k: pytest.fail("no update check without an installation"))
    with TestClient(cinewright.app.create_app(core, provision=True), base_url=BASE_URL):
        assert core.updater is None
    monkeypatch.setattr(cinewright.app, "sys", types.SimpleNamespace(platform="linux"))
    with TestClient(cinewright.app.create_app(core, provision=True, install_dir=tmp_path), base_url=BASE_URL):
        assert core.updater is None


@pytest.mark.parametrize(("value", "checks"), [(None, True), ("1", True), ("0", False)])
def test_the_update_check_follows_the_installation_and_the_switch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value, checks):
    import cinewright.app
    from cinewright import launcher
    from cinewright.config import ENV_UPDATE_CHECK, load_config

    seen: list[Any] = []

    class Server:
        started = True

        def run(self) -> None:
            pass

    if value is not None:
        monkeypatch.setenv(ENV_UPDATE_CHECK, value)
    monkeypatch.setattr(launcher, "installation_dir", lambda: tmp_path / "Cinewright")
    monkeypatch.setattr(launcher, "open_when_ready", lambda config: None)
    monkeypatch.setattr(cinewright.app, "create_app", lambda **kwargs: seen.append(kwargs) or object())
    monkeypatch.setattr(launcher, "build_server", lambda config, app: Server())
    assert launcher.serve(load_config())
    assert seen[0]["install_dir"] == (tmp_path / "Cinewright" if checks else None)
