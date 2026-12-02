"""The update check (#9): find, download and verify a newer stable release; "Install update" starts its setup wizard.

Only a Windows installation started by its launcher checks for updates (`create_app(install_dir=...)`); the core then
runs an `Updater` thread, which checks shortly after the start and then daily. A check:

1. reads the latest stable release of `cinewright/cinewright` (`GET /repos/.../releases/latest`, which skips drafts and
   pre-releases); its tag is `vX.Y.Z` or the legacy `cinewright-vX.Y.Z`, and the version comes from the asset name
   `CinewrightSetup-<version>.exe` (as `scripts/build.py` names it) and must equal the tag's. PEP 440 decides whether it
   is newer than the running version; an older or equal one is never offered.
2. downloads the installer into `<data dir>/updates/` (never into the installation folder) and checks it against the
   SHA-256 the release names for the asset (`digest`, `sha256:<hex>`),
3. verifies its build provenance attestation (`GET /repos/.../attestations/sha256:<hex>`) against the public-good
   Sigstore instance with the `sigstore` library: GitHub Actions' OIDC issuer, this repository, `refs/heads/main`, and
   the release workflow `.github/workflows/release.yml` at any ref as signer; the in-toto statement must name the
   installer as subject of a SLSA provenance predicate, by its SHA-256 and by the asset's file name, so an older attested
   installer published again under a newer version is refused.

A refusal keeps nothing and is the check's result. A latest release that does not list its installer with a SHA-256
yet is still being published (the release workflow creates the release first and uploads the installer later): that
check could not complete, keeps an update verified earlier and tries again an hour later (daily once that release has
been incomplete for more than a day). A download lands under a
staging name (`<asset>.unverified`) and takes the installer's own name only once its attestation passed, so the path
"Install update" starts never holds unverified bytes. A verified installer is the ready update, which Settings offers as
"Update ready: <version>". `Updater.install` checks the file's SHA-256 again and starts it as the normal, interactive
setup wizard, and does nothing else: setup asks the running Cinewright to quit (#106). Silent installs, health checks
and rollbacks are #131.

Network: only HTTPS to `api.github.com`, `github.com` and `release-assets.githubusercontent.com`, redirects included;
the `sigstore` library refreshes its trust root from `tuf-repo-cdn.sigstore.dev`. The last check's time and result live
in `<data dir>/updates/state.json`; the ready update lives in memory only, so after a restart it reappears with the
first check (the downloaded installer is reused when its SHA-256 still matches). Until then a recorded `ready` that no
running check holds reads as "no result" with its time, so Settings never shows an update as ready without its button.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import httpx
from packaging.version import InvalidVersion, Version

from cinewright import __version__
from cinewright.api.schemas import UpdateCheckResult, UpdateStatus
from cinewright.core.clock import Clock, from_iso, utcnow
from cinewright.core.errors import Conflict
from cinewright.core.modelstore import AllowedHosts, network_transport
from cinewright.core.provisioning import Downloader, DownloadError, HashMismatch
from cinewright.paths import DataPaths

log = logging.getLogger(__name__)

REPOSITORY = "cinewright/cinewright"
API_ROOT = "https://api.github.com"
LATEST_RELEASE_URL = f"{API_ROOT}/repos/{REPOSITORY}/releases/latest"
ATTESTATIONS_URL = API_ROOT + "/repos/" + REPOSITORY + "/attestations/sha256:{sha256}"
DOWNLOAD_PREFIX = f"https://github.com/{REPOSITORY}/releases/download/"
# github.com redirects release downloads to release-assets.githubusercontent.com (as of release 0.0.1).
UPDATE_HOSTS = frozenset({"api.github.com", "github.com", "release-assets.githubusercontent.com"})
GITHUB_HEADERS = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "cinewright-updater"}
HTTP_TIMEOUT_S = 30.0
# The installer is about 100 MB; a release naming a larger size is refused before anything is downloaded, and no download
# is written past this, whatever size the release names.
MAX_INSTALLER_BYTES = 512 * 1024 * 1024
# An answer of GitHub's API (the latest release, the attestations with their inline bundles, about 11 KB each) is read
# into memory; a larger answer is not read further and the check fails.
MAX_API_RESPONSE_BYTES = 8 * 1024 * 1024

# What the attestation's signing certificate must say (Fulcio's certificate extensions, OIDs 1.3.6.1.4.1.57264.1.*).
OIDC_ISSUER = "https://token.actions.githubusercontent.com"
SOURCE_REPOSITORY_URI = f"https://github.com/{REPOSITORY}"
SOURCE_REPOSITORY_REF = "refs/heads/main"
SIGNER_WORKFLOW = f"https://github.com/{REPOSITORY}/.github/workflows/release.yml"
OID_ISSUER_V2 = "1.3.6.1.4.1.57264.1.8"
OID_BUILD_SIGNER_URI = "1.3.6.1.4.1.57264.1.9"
OID_SOURCE_REPOSITORY_URI = "1.3.6.1.4.1.57264.1.12"
OID_SOURCE_REPOSITORY_REF = "1.3.6.1.4.1.57264.1.14"
# GitHub's immutable ID of `cinewright/cinewright` (as the recorded 0.3.0 attestation's certificate says). The names above
# could be registered again by someone else after a rename or deletion; the ID could not. A repository transfer keeps it;
# the owner ID (OID .17) would change with a transfer, so it is not pinned.
OID_SOURCE_REPOSITORY_ID = "1.3.6.1.4.1.57264.1.15"
SOURCE_REPOSITORY_ID = "1467594690"
INTOTO_PAYLOAD_TYPE = "application/vnd.in-toto+json"
INTOTO_STATEMENT_TYPES = frozenset({"https://in-toto.io/Statement/v1", "https://in-toto.io/Statement/v0.1"})
SLSA_PROVENANCE_PREFIX = "https://slsa.dev/provenance/"

TAG = re.compile(r"^(?:cinewright-)?v(?P<version>[0-9][0-9A-Za-z.+!-]*)$")
ASSET = re.compile(r"^CinewrightSetup-(?P<version>[0-9][0-9A-Za-z.+!-]*)\.exe$")
DIGEST = re.compile(r"^sha256:(?P<hex>[0-9a-f]{64})$")

STATE_FILE = "state.json"
INSTALLER_GLOB = "CinewrightSetup-*.exe*"  # installers, their `.unverified` staging copies and `.part` files
UNVERIFIED_SUFFIX = ".unverified"
FIRST_CHECK_DELAY_S = 15.0  # after a start: lets the app settle first
CHECK_INTERVAL_S = 24 * 3600.0
RETRY_AFTER_FAILURE_S = 3600.0  # a check that could not complete (no connection) tries again sooner
# A latest release still incomplete after this long is not being published any more: check it daily, not hourly.
INCOMPLETE_FOR_LONG_S = 24 * 3600.0
# A setup wizard whose process cannot be watched counts as running this long after it was started.
SETUP_RUNNING_S = 10 * 60.0
# os.replace onto a file another thread has open fails on Windows (WinError 5); Settings reads state.json every 20 s.
REPLACE_ATTEMPTS = 5
REPLACE_RETRY_S = 0.02


class UpdateRefused(Exception):
    """The release failed a check; nothing is offered. `message` is one sentence for Settings."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class UpdateCheckFailed(Exception):
    """The check could not complete (no connection, GitHub answered with an error); the next check tries again."""


class ReleaseIncomplete(UpdateCheckFailed):
    """The latest release `tag` does not list its installer with a SHA-256 yet: it is still being published."""

    def __init__(self, message: str, tag: str) -> None:
        super().__init__(message)
        self.tag = tag


# --------------------------------------------------------------------------- the release feed


@dataclass(frozen=True)
class Release:
    tag: str
    version: Version
    asset_name: str
    download_url: str
    sha256: str
    size: int | None


def parse_version(text: str) -> Version:
    try:
        return Version(text)
    except InvalidVersion as exc:
        raise UpdateRefused("invalid_version", f"{text!r} is not a valid version.") from exc


def tag_version(tag: str) -> Version:
    """The version of a release tag: `vX.Y.Z`, or the legacy `cinewright-vX.Y.Z` of release 0.0.1."""
    match = TAG.match(tag)
    if match is None:
        raise UpdateRefused("invalid_tag", f"The release tag {tag!r} is neither vX.Y.Z nor cinewright-vX.Y.Z.")
    return parse_version(match.group("version"))


def parse_release(data: Mapping[str, Any]) -> Release:
    """The Windows installer of a release, as the GitHub API describes the release. Raises `UpdateRefused`."""
    if data.get("draft") or data.get("prerelease"):
        raise UpdateRefused("not_stable", "The release is a draft or a pre-release, which the stable channel never offers.")
    tag = str(data.get("tag_name") or "")
    version = tag_version(tag)
    installers = [a for a in data.get("assets") or [] if isinstance(a, Mapping) and ASSET.match(str(a.get("name") or ""))]
    if not installers:
        # The release workflow creates the release first and uploads the installer once it is built and attested.
        raise ReleaseIncomplete(f"Release {tag} does not list its installer yet; it may still be being published.", tag)
    if len(installers) != 1:
        raise UpdateRefused("no_installer", f"Release {tag} does not carry exactly one CinewrightSetup-<version>.exe.")
    asset = installers[0]
    name = str(asset["name"])
    asset_version = parse_version(ASSET.match(name).group("version"))  # type: ignore[union-attr]
    if asset_version != version:
        raise UpdateRefused("version_mismatch", f"Release {tag} carries the installer of version {asset_version}.")
    url = str(asset.get("browser_download_url") or "")
    if not url.startswith(DOWNLOAD_PREFIX) or not url.endswith("/" + name):
        raise UpdateRefused("invalid_url", f"The installer of release {tag} is not offered from this repository's releases.")
    if asset.get("state") not in (None, "uploaded"):  # GitHub lists an asset while it is still being uploaded
        raise ReleaseIncomplete(f"The installer of release {tag} is still being uploaded.", tag)
    raw_digest = asset.get("digest")
    if not raw_digest:  # GitHub names the digest once the upload is complete
        raise ReleaseIncomplete(f"Release {tag} names no SHA-256 for its installer yet; it may still be being published.", tag)
    digest = DIGEST.match(str(raw_digest))
    if digest is None:
        raise UpdateRefused("no_digest", f"Release {tag} names no SHA-256 for its installer, so it cannot be verified.")
    size = asset.get("size")
    if isinstance(size, int) and size > MAX_INSTALLER_BYTES:
        raise UpdateRefused(
            "installer_too_large",
            f"The installer of release {tag} is {size:,} bytes, more than the {MAX_INSTALLER_BYTES // (1024 * 1024)} MB "
            "an update may have, so it was not downloaded.",
        )
    return Release(
        tag=tag,
        version=version,
        asset_name=name,
        download_url=url,
        sha256=digest.group("hex"),
        size=size if isinstance(size, int) and size > 0 else None,
    )


def is_newer(candidate: Version, current: str) -> bool:
    """Whether `candidate` is newer than the running version by PEP 440 (`0.1.0rc1` < `0.1.0`)."""
    try:
        return candidate > Version(current)
    except InvalidVersion:
        return False  # a development build with an unparsable version string is never offered an update


class ReleaseFeed:
    """GitHub's API and release downloads, through a transport that allows HTTPS to `UPDATE_HOSTS` only."""

    def __init__(self, transport: Callable[[], httpx.BaseTransport] | None = None) -> None:
        self._transport = transport  # a factory: an httpx client closes its transport when it closes

    def _new_transport(self) -> httpx.BaseTransport:
        # Resolved at call time, so tests can replace `network_transport` and never reach the network.
        factory = self._transport or network_transport
        return AllowedHosts(factory(), UPDATE_HOSTS)

    def _get_json(self, url: str) -> Any:
        try:
            with httpx.Client(
                transport=self._new_transport(), follow_redirects=True, timeout=HTTP_TIMEOUT_S, headers=GITHUB_HEADERS
            ) as client:
                with client.stream("GET", url) as response:
                    if response.status_code != 200:
                        raise UpdateCheckFailed(f"GitHub answered HTTP {response.status_code}.")
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body += chunk
                        if len(body) > MAX_API_RESPONSE_BYTES:  # also bounds an answer without, or with a false, Content-Length
                            raise UpdateCheckFailed(
                                f"GitHub's answer is larger than {MAX_API_RESPONSE_BYTES // (1024 * 1024)} MB, so it was not read further."
                            )
        except httpx.HTTPError as exc:
            raise UpdateCheckFailed(f"GitHub could not be reached ({type(exc).__name__}).") from exc
        try:
            return json.loads(body)
        except ValueError as exc:
            raise UpdateCheckFailed("GitHub answered with something other than JSON.") from exc

    def latest_release(self) -> Mapping[str, Any]:
        data = self._get_json(LATEST_RELEASE_URL)
        if not isinstance(data, Mapping):
            raise UpdateCheckFailed("GitHub's answer about the latest release is not an object.")
        return data

    def attestation_bundles(self, sha256: str, tag: str = "") -> list[Mapping[str, Any]]:
        """The build provenance bundles GitHub holds for `sha256`.

        None yet (HTTP 404 or an empty list) counts as release `tag` still being published, like an installer without a
        SHA-256: GitHub may answer so for a while after a release, and it must not throw away an update verified before.
        """
        missing = (
            f"GitHub has no build provenance attestation for the installer of {tag or 'the latest release'} yet; "
            "it may still be being published."
        )
        try:
            data = self._get_json(ATTESTATIONS_URL.format(sha256=sha256))
        except UpdateCheckFailed as exc:
            if "HTTP 404" in str(exc):
                raise ReleaseIncomplete(missing, tag) from exc
            raise
        items = [item for item in (data.get("attestations") if isinstance(data, Mapping) else None) or [] if isinstance(item, Mapping)]
        bundles = [item["bundle"] for item in items if isinstance(item.get("bundle"), Mapping)]
        if not bundles and any(item.get("bundle_url") for item in items):
            # GitHub sends each bundle inline today and a `bundle_url` beside it, on another host; fetching that host
            # would be a new outbound connection, which is the owner's decision, so a link alone is a refusal.
            raise UpdateRefused(
                "attestation_not_inline",
                "GitHub sent the installer's build provenance attestation only as a link, which this version does not download.",
            )
        if not bundles:
            raise ReleaseIncomplete(missing, tag)
        return bundles

    def download(self, release: Release, target: Path) -> Path:
        downloader = Downloader(transport=self._new_transport(), timeout=HTTP_TIMEOUT_S)
        try:
            return downloader.fetch(release.download_url, target, sha256=release.sha256, size=release.size, max_bytes=MAX_INSTALLER_BYTES)
        except HashMismatch as exc:
            raise UpdateRefused(
                "digest_mismatch", f"The downloaded installer of {release.version} does not match the SHA-256 its release names."
            ) from exc
        except DownloadError as exc:
            raise UpdateCheckFailed(f"The installer of {release.version} could not be downloaded ({exc}).") from exc
        except OSError as exc:  # e.g. a full disk while writing the `.part` file
            raise UpdateCheckFailed(
                f"The installer of {release.version} could not be saved in the data folder ({type(exc).__name__}; is the disk full?)."
            ) from exc


# --------------------------------------------------------------------------- build provenance


class AttestationVerifier(Protocol):
    def verify(self, sha256: str, asset_name: str, bundles: Sequence[Mapping[str, Any]]) -> None:
        """Return when one bundle proves the release workflow built the installer `asset_name` with `sha256`.

        Else raise `UpdateRefused`.
        """
        ...


class AttestationRejected(Exception):
    """A bundle does not meet the release policy."""


def _extension_text(cert: Any, oid: str) -> str:
    """A Fulcio V2 extension's value: a DER-encoded UTF8String."""
    from cryptography import x509
    from cryptography.hazmat import asn1

    try:
        extension = cert.extensions.get_extension_for_oid(x509.ObjectIdentifier(oid))
    except x509.ExtensionNotFound as exc:
        raise AttestationRejected(f"the signing certificate has no extension {oid}") from exc
    try:
        return asn1.decode_der(str, extension.value.value)
    except Exception as exc:  # noqa: BLE001 - any malformed value is a rejection
        raise AttestationRejected(f"the signing certificate's extension {oid} is malformed") from exc


class ReleaseSignerPolicy:
    """A `sigstore` verification policy: signed by this repository's release workflow (any ref) on `refs/heads/main`.

    "This repository" is its name and its immutable GitHub ID. sigstore's own policies compare whole values; the signer
    workflow's URI ends in `@<ref>`, which may be anything.
    """

    def verify(self, cert: Any) -> None:
        expected = {
            OID_ISSUER_V2: ("OIDC issuer", OIDC_ISSUER),
            OID_SOURCE_REPOSITORY_URI: ("source repository", SOURCE_REPOSITORY_URI),
            OID_SOURCE_REPOSITORY_REF: ("source ref", SOURCE_REPOSITORY_REF),
            OID_SOURCE_REPOSITORY_ID: ("repository ID", SOURCE_REPOSITORY_ID),
        }
        for oid, (label, value) in expected.items():
            found = _extension_text(cert, oid)
            if found != value:
                raise AttestationRejected(f"its {label} is {found}, not {value}")
        signer = _extension_text(cert, OID_BUILD_SIGNER_URI)
        workflow, at, ref = signer.partition("@")
        if workflow != SIGNER_WORKFLOW or not at or not ref:
            raise AttestationRejected(f"it was signed by {signer}, not by {SIGNER_WORKFLOW}")


def check_statement(payload_type: str, payload: bytes, sha256: str, asset_name: str) -> None:
    """The DSSE payload must be an in-toto statement of SLSA provenance with a subject `asset_name` of digest `sha256`.

    The name ties the attestation to the version: the release feed's tag and asset name are not signed, so without it an
    older attested installer, published again as a newer release, would pass (attest-build-provenance records the file
    name, e.g. `CinewrightSetup-0.4.0.exe`).
    """
    if payload_type != INTOTO_PAYLOAD_TYPE:
        raise AttestationRejected(f"its payload is {payload_type}, not an in-toto statement")
    try:
        statement = json.loads(payload)
    except ValueError as exc:
        raise AttestationRejected("its in-toto statement is not JSON") from exc
    if not isinstance(statement, dict) or statement.get("_type") not in INTOTO_STATEMENT_TYPES:
        raise AttestationRejected("its payload is not an in-toto statement")
    if not str(statement.get("predicateType", "")).startswith(SLSA_PROVENANCE_PREFIX):
        raise AttestationRejected(f"it attests {statement.get('predicateType')}, not SLSA build provenance")
    subjects = [s for s in statement.get("subject") or [] if isinstance(s, dict) and isinstance(s.get("digest"), dict)]
    matching = [s for s in subjects if s["digest"].get("sha256") == sha256]
    if not matching:
        raise AttestationRejected("its subject is not this installer")
    if not any(s.get("name") == asset_name for s in matching):
        names = ", ".join(sorted(str(s.get("name")) for s in matching))
        raise AttestationRejected(f"it attests this installer as {names}, not as {asset_name}")


class SigstoreVerifier:
    """Build provenance through the `sigstore` library against the public-good Sigstore instance.

    `verifier` and `load_bundle` default to `sigstore.verify.Verifier.production()` (which refreshes the trust root over
    TUF) and `sigstore.models.Bundle.from_json`; tests replace them. sigstore is imported only when a check verifies.
    """

    def __init__(self, verifier: Callable[[], Any] | None = None, load_bundle: Callable[[str], Any] | None = None) -> None:
        self._verifier = verifier
        self._load_bundle = load_bundle

    def verify(self, sha256: str, asset_name: str, bundles: Sequence[Mapping[str, Any]]) -> None:
        load_bundle = self._load_bundle
        if load_bundle is None:
            from sigstore.models import Bundle

            load_bundle = Bundle.from_json
        try:
            if self._verifier is not None:
                verifier = self._verifier()
            else:
                from sigstore.verify import Verifier

                verifier = Verifier.production()
        except Exception as exc:  # noqa: BLE001 - e.g. the trust root could not be refreshed
            raise UpdateCheckFailed(f"Sigstore's trust root could not be loaded ({type(exc).__name__}).") from exc
        reasons: list[str] = []
        for raw in bundles:
            try:
                bundle = load_bundle(json.dumps(raw))
                payload_type, payload = verifier.verify_dsse(bundle, ReleaseSignerPolicy())
                check_statement(payload_type, payload, sha256, asset_name)
            except AttestationRejected as exc:
                reasons.append(str(exc))
            except Exception as exc:  # noqa: BLE001 - sigstore raises its own errors for invalid signatures and proofs
                reasons.append(f"its signature or log proof is invalid ({type(exc).__name__}: {str(exc)[:200]})")
            else:
                return
        raise UpdateRefused(
            "attestation_invalid", f"The installer's build provenance attestation failed verification: {'; '.join(reasons)}."
        )


# --------------------------------------------------------------------------- state


def updates_dir(paths: DataPaths) -> Path:
    return paths.root / "updates"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Write `data` atomically: a reader sees the old file or the new one, never a part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    for attempt in range(1, REPLACE_ATTEMPTS + 1):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            # On Windows a reader that has `path` open at this moment (GET /system reads state.json) blocks the
            # replace: Python opens files without delete sharing. Reads are short, so a retry a moment later passes.
            if attempt == REPLACE_ATTEMPTS:
                raise
            time.sleep(REPLACE_RETRY_S)


@dataclass(frozen=True)
class Incomplete:
    """The latest release `tag`, still being published (incomplete) since `since`."""

    tag: str
    since: datetime


def write_state(
    paths: DataPaths,
    checked_at: datetime,
    result: UpdateCheckResult,
    detail: str,
    latest: str | None,
    incomplete: Incomplete | None = None,
) -> None:
    state: dict[str, Any] = {"checked_at": checked_at.isoformat(), "result": result.value, "detail": detail, "latest_version": latest}
    if incomplete is not None:
        state["incomplete"] = {"tag": incomplete.tag, "since": incomplete.since.isoformat()}
    _write_json(updates_dir(paths) / STATE_FILE, state)


def read_incomplete(paths: DataPaths) -> Incomplete | None:
    """Since when the latest release has been incomplete, as the last check recorded it; None when it was not."""
    raw = (_read_json(updates_dir(paths) / STATE_FILE) or {}).get("incomplete")
    if not isinstance(raw, dict) or not isinstance(raw.get("tag"), str):
        return None
    try:
        since = from_iso(raw.get("since"))
    except (ValueError, TypeError):
        return None
    return Incomplete(raw["tag"], since) if since is not None else None


def read_status(paths: DataPaths, *, enabled: bool, ready_version: str | None = None, setup_running: bool = False) -> UpdateStatus:
    """The last check as `state.json` records it, and the ready update the running updater holds.

    A recorded `ready` that no running updater holds (after a restart, before the first check verified the installer
    again, or where no check runs) reads as no result with its time, so Settings never shows a ready update without
    "Install update".
    """
    state = _read_json(updates_dir(paths) / STATE_FILE) or {}
    try:
        result = UpdateCheckResult(state["result"]) if state.get("result") else None
        checked = from_iso(state.get("checked_at"))
    except (ValueError, TypeError):
        result, checked = None, None
    detail = state.get("detail") if isinstance(state.get("detail"), str) else None
    latest = state.get("latest_version") if isinstance(state.get("latest_version"), str) else None
    if result is UpdateCheckResult.READY and ready_version is None:
        result = None
        detail = (
            "Cinewright checks the update it verified before the restart again; Install update appears once that check finishes."
            if enabled
            else "No update check runs in this Cinewright, so no update is offered."
        )
    return UpdateStatus(
        enabled=enabled,
        last_check_at=checked,
        last_check_result=result,
        detail=detail,
        latest_version=latest,
        ready_version=ready_version,
        setup_running=setup_running,
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- starting the setup wizard


def start_installer(installer: Path) -> subprocess.Popen[bytes]:
    """Start the setup wizard `installer` as its own process, interactively (no `/S`), and return its process at once.

    The installer installs per user (`RequestExecutionLevel user`), so it needs no elevation. It runs detached and,
    where Windows allows, outside any job the core runs in, so it outlives the core it asks to quit (#106).
    """
    command = [str(installer)]
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("PYTHON") and key.upper() != "VIRTUAL_ENV"}
    log.info("Starting the setup wizard %s", installer)
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            return _spawn(command, installer.parent, env, flags | subprocess.CREATE_BREAKAWAY_FROM_JOB)
        except OSError:
            return _spawn(command, installer.parent, env, flags)
    return _spawn(command, installer.parent, env, 0)


def _spawn(command: list[str], cwd: Path, env: dict[str, str], flags: int) -> subprocess.Popen[bytes]:
    return subprocess.Popen(  # noqa: S603 - the installer this module downloaded and verified
        command,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=flags,
        start_new_session=sys.platform != "win32",
    )


# --------------------------------------------------------------------------- the updater


@dataclass(frozen=True)
class Ready:
    release: Release
    installer: Path


class Updater:
    """Checks for a newer stable release in a thread; `install` starts the verified installer's setup wizard.

    `feed`, `verifier` and `launch` default to GitHub, Sigstore and `start_installer`, each resolved when it is used, so
    tests replace them (or the module's defaults) and never reach the network or start a process.
    """

    def __init__(
        self,
        paths: DataPaths,
        *,
        feed: ReleaseFeed | None = None,
        verifier: AttestationVerifier | None = None,
        launch: Callable[[Path], Any] | None = None,
        current_version: str = __version__,
        clock: Clock = utcnow,
        first_delay_s: float = FIRST_CHECK_DELAY_S,
        interval_s: float = CHECK_INTERVAL_S,
        retry_s: float = RETRY_AFTER_FAILURE_S,
    ) -> None:
        self.paths = paths
        self.feed = feed or ReleaseFeed()
        self.verifier = verifier or SigstoreVerifier()
        self._launch = launch
        self.current_version = current_version
        self.clock = clock
        self.first_delay_s = first_delay_s
        self.interval_s = interval_s
        self.retry_s = retry_s
        self._ready: Ready | None = None
        self._stop = threading.Event()
        # Set by `stop` and by an install that refused the ready installer, so the thread does not sleep out a whole day.
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._check_lock = threading.Lock()  # one check at a time; `install` does not wait for it
        self._state_lock = threading.Lock()  # the ready update, the started setup and state.json
        # The latest release while it is still being published, kept in state.json so a restart does not reset it.
        self._incomplete: Incomplete | None = read_incomplete(paths)
        self._incomplete_for_long = False  # the last check found it incomplete for more than INCOMPLETE_FOR_LONG_S
        self._setup_started_at: datetime | None = None
        self._setup_process: Any = None  # what `launch` returned: a process with `poll()`, or None

    @property
    def ready(self) -> Ready | None:
        return self._ready

    @property
    def ready_version(self) -> str | None:
        ready = self._ready
        return str(ready.release.version) if ready is not None else None

    def setup_running(self) -> bool:
        """Whether the setup wizard `install` started still runs: while its process has not ended, or, when it cannot be
        watched, for `SETUP_RUNNING_S` after its start."""
        started = self._setup_started_at
        if started is None:
            return False
        poll = getattr(self._setup_process, "poll", None)
        if callable(poll):
            try:
                return poll() is None
            except OSError:
                return False
        return (self.clock() - started).total_seconds() < SETUP_RUNNING_S

    def status(self) -> UpdateStatus:
        return read_status(self.paths, enabled=True, ready_version=self.ready_version, setup_running=self.setup_running())

    # ------------------------------------------------------------------ thread

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="update-check", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _run(self) -> None:
        delay = self.first_delay_s
        while True:
            woken = self._wake.wait(delay)
            if woken:
                self._wake.clear()  # before `_stop` is read: `stop` sets `_stop` first, so its wake is never lost
            if self._stop.is_set():
                return
            if woken:
                # Install update refused the ready installer: download it again within `retry_s`, not after a day.
                delay = min(delay, self.retry_s)
                continue
            try:
                result = self.check()
            except Exception as exc:  # noqa: BLE001 - the update check never takes the core down
                log.exception("The update check failed unexpectedly")
                result = UpdateCheckResult.FAILED
                self._incomplete_for_long = False
                try:
                    with self._state_lock:
                        detail = f"The check stopped with an unexpected error ({type(exc).__name__}). The next check tries again."
                        self._record(result, detail, None)
                except Exception:  # noqa: BLE001 - e.g. state.json cannot be written either
                    log.exception("The update check's result could not be recorded")
            delay = self.next_delay(result)

    def next_delay(self, result: UpdateCheckResult) -> float:
        """Seconds until the next check after one with `result`: a day, or an hour after a check that could not complete,
        unless it found the latest release incomplete for more than a day (no longer being published: daily)."""
        if result is UpdateCheckResult.FAILED and not self._incomplete_for_long:
            return self.retry_s
        return self.interval_s

    # ------------------------------------------------------------------ one check

    def _record(self, result: UpdateCheckResult, detail: str, latest: str | None) -> UpdateCheckResult:
        write_state(self.paths, self.clock(), result, detail, latest, self._incomplete)
        log.info("Update check: %s. %s", result.value, detail)
        return result

    def _incomplete_detail(self, exc: ReleaseIncomplete) -> str:
        """Note how long the latest release has been incomplete; past a day, the next check waits a day."""
        now = self.clock()
        known = self._incomplete
        if known is None or known.tag != exc.tag:
            known = self._incomplete = Incomplete(exc.tag, now)
        self._incomplete_for_long = (now - known.since).total_seconds() > INCOMPLETE_FOR_LONG_S
        if self._incomplete_for_long:
            return f"{exc} It has been incomplete for more than a day, so Cinewright checks again daily."
        return f"{exc} The next check tries again."

    def check(self) -> UpdateCheckResult:
        """Check for a newer stable release; download and verify it. Records and returns the result.

        A verified installer becomes the ready update. A check that could not complete keeps an update verified earlier;
        any other result replaces it, and a refusal also deletes the installers downloaded before.

        The installer is downloaded under a staging name and takes its own name only after the attestation passed, under
        the lock `install` holds while it hashes and starts that name, so `install` never starts unverified bytes.
        """
        with self._check_lock:
            latest: str | None = None
            self._incomplete_for_long = False
            try:
                release = parse_release(self.feed.latest_release())
                self._incomplete = None  # the latest release is published completely
                latest = str(release.version)
                if not is_newer(release.version, self.current_version):
                    with self._state_lock:
                        self._ready = None
                        self._remove_installers(keep=None)
                        return self._record(UpdateCheckResult.UP_TO_DATE, f"Cinewright {self.current_version} is up to date.", latest)
                installer = updates_dir(self.paths) / release.asset_name
                staged = self._stage(release, installer)
                try:
                    self.verifier.verify(release.sha256, release.asset_name, self.feed.attestation_bundles(release.sha256, release.tag))
                except (UpdateRefused, UpdateCheckFailed):
                    if staged is not None:
                        _unlink(staged)
                    raise
                with self._state_lock:
                    if staged is not None:
                        try:
                            os.replace(staged, installer)  # fails while a setup wizard still runs from the old file
                        except OSError as exc:
                            raise UpdateCheckFailed(
                                f"The verified installer of {latest} could not take its place in the data folder ({type(exc).__name__})."
                            ) from exc
                    self._ready = Ready(release, installer)
                    self._remove_installers(keep=installer)
                    try:
                        return self._record(
                            UpdateCheckResult.READY,
                            f"Cinewright {latest} is downloaded and verified; Install update starts its setup.",
                            latest,
                        )
                    except OSError:
                        # The update is verified and held; a check result of `failed` beside it would contradict it.
                        log.exception("The ready update of Cinewright %s could not be recorded in state.json", latest)
                        return UpdateCheckResult.READY
            except UpdateRefused as exc:
                with self._state_lock:
                    self._incomplete = None  # a refusal reads the release completely, too
                    self._ready = None
                    self._remove_installers(keep=None)
                    return self._record(UpdateCheckResult.REFUSED, f"{exc.message} The update is not offered.", latest)
            except ReleaseIncomplete as exc:
                with self._state_lock:
                    return self._record(UpdateCheckResult.FAILED, self._incomplete_detail(exc), latest)
            except UpdateCheckFailed as exc:
                with self._state_lock:
                    return self._record(UpdateCheckResult.FAILED, f"{exc} The next check tries again.", latest)
            except OSError as exc:  # e.g. the updates folder cannot be read or written
                with self._state_lock:
                    return self._record(
                        UpdateCheckResult.FAILED,
                        f"The data folder could not be used for the update ({type(exc).__name__}). The next check tries again.",
                        latest,
                    )

    def _stage(self, release: Release, installer: Path) -> Path | None:
        """Download the installer under its staging name; None when `installer` already holds exactly these bytes.

        An installer of the same name with other bytes (the asset was replaced) stays until the new one has passed.
        """
        try:
            if installer.is_file() and file_sha256(installer) == release.sha256:
                return None
        except OSError:
            pass  # unreadable: download it again
        return self.feed.download(release, installer.with_name(installer.name + UNVERIFIED_SUFFIX))

    def _remove_installers(self, keep: Path | None) -> None:
        """Delete downloaded installers other than `keep`; one that is still running (a setup wizard) stays."""
        for old in updates_dir(self.paths).glob(INSTALLER_GLOB):
            if old != keep:
                _unlink(old)

    # ------------------------------------------------------------------ install

    def install(self) -> str:
        """Start the ready update's setup wizard after checking its SHA-256 again; returns its version.

        Conflict when no update is ready, while the setup wizard started before still runs (`setup_running`), or when
        the downloaded installer is missing or changed since it was verified; the latter is recorded as the check's
        result (`refused`), so Settings says so, and the update is no longer ready.
        The state lock is held from the hash through the start, so a check cannot put another file in its place meanwhile;
        a process of the same user could still swap it in that moment (see ARCHITECTURE.md).
        """
        with self._state_lock:
            ready = self._ready
            if ready is None:
                raise Conflict("No verified update is ready to install.", code="no_update_ready")
            version = str(ready.release.version)
            if self.setup_running():
                # Two wizards against one installation folder would fight; the first may be behind the browser.
                raise Conflict(f"The setup of Cinewright {version} is already running.", code="setup_running")
            try:
                matches = file_sha256(ready.installer) == ready.release.sha256
                reason = "has changed since it was verified"
            except OSError:
                matches, reason = False, "is missing"
            if not matches:
                self._ready = None
                _unlink(ready.installer)
                detail = (
                    f"The downloaded installer of Cinewright {version} {reason}, so it was not started. "
                    "The next check, within an hour, downloads it again."
                )
                try:
                    self._record(UpdateCheckResult.REFUSED, detail, version)
                except OSError:  # state.json stayed locked: the refusal still answers 409
                    log.exception("The refused installer could not be recorded in state.json")
                self._wake.set()  # the next check comes sooner and downloads it again
                raise Conflict(detail, code="installer_changed")
            launch = self._launch or start_installer  # resolved now, so tests can replace the module's default
            try:
                self._setup_process = launch(ready.installer)
                self._setup_started_at = self.clock()
            except OSError as exc:
                log.exception("Starting the setup wizard failed")
                raise Conflict(
                    f"The setup of Cinewright {version} could not be started ({type(exc).__name__}).", code="installer_failed"
                ) from exc
            log.info("Started the setup wizard of Cinewright %s", version)
            return version


def _unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:  # e.g. a setup wizard still runs from it
        log.info("Could not delete %s; a later check tries again.", path)
