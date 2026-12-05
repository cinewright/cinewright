"""Licence notices shown in the UI: Cinewright itself, each pinned engine's disclosure and the core's Python dependencies.

The engine notices come from the engine pins (`registry/engines.yaml`, `licence`), so a new engine brings its own.
"""

from __future__ import annotations

import re
from importlib import metadata

from cinewright.api.schemas import LicenseNotice, LicenseNotices
from cinewright.core.engines import AnyEnginePin, load_engine_pins

CINEWRIGHT_LICENSE_URL = "https://github.com/cinewright/cinewright/blob/main/LICENSE"

_REQUIREMENT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


def _dependency_license(dist: metadata.Distribution) -> str:
    meta = dist.metadata
    for key in ("License-Expression", "License"):
        value = (meta.get(key) or "").strip()
        if value and "\n" not in value and len(value) <= 80:
            return value
    classifiers = [c.split(" :: ")[-1] for c in meta.get_all("Classifier") or [] if c.startswith("License :: ")]
    return ", ".join(classifiers) or "unknown"


def dependency_notices() -> list[LicenseNotice]:
    try:
        requirements = metadata.requires("cinewright") or []
    except metadata.PackageNotFoundError:
        return []
    notices = []
    for requirement in requirements:
        if "extra ==" in requirement:
            continue
        match = _REQUIREMENT_NAME.match(requirement)
        if not match:
            continue
        try:
            dist = metadata.distribution(match.group(0))
        except metadata.PackageNotFoundError:
            continue
        notices.append(
            LicenseNotice(component=dist.metadata["Name"], license=_dependency_license(dist), url=dist.metadata.get("Home-page"))
        )
    return sorted(notices, key=lambda n: n.component.lower())


def engine_notice(pin: AnyEnginePin) -> LicenseNotice:
    """The engine's licence and the disclosure its licence requires, verbatim from its pin."""
    return LicenseNotice(component=pin.name, license=pin.licence.name, url=pin.licence.url, notice=pin.licence.notice)


def license_notices(pins: dict[str, AnyEnginePin] | None = None) -> LicenseNotices:
    pins = load_engine_pins() if pins is None else pins
    return LicenseNotices(
        items=[
            LicenseNotice(component="Cinewright", license="MIT", url=CINEWRIGHT_LICENSE_URL),
            *(engine_notice(pin) for pin in pins.values()),
            *dependency_notices(),
        ]
    )
