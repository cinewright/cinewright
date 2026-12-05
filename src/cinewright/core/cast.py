"""Cast entries: characters, real people, products, pets, places and styles that stay the same across jobs (#14).

An entry is a row in `cast_entries` with its reference images in `cast_references` (asset hashes, in order). A `person`
is a real person: the entry is always `biometric`, so every job that names it stays on local hosts (router policy), and
creating it needs a consent record in `cast_consents` (who agreed, when the user confirmed it, which version of
`CONSENT_TEXT`). Deleting an entry keeps its consent record, marked revoked, because the provenance of earlier outputs
names it. Reference images take the entry's data class when it is stricter than their own.

A job resolves the entries it names when it is queued (`snapshot`) and keeps them in `jobs.cast_snapshot`, so a later change of an
entry does not change what a queued job runs or what its outputs record. The description of each entry joins the prompt
(`compose_prompt`); the reference images go to the engine only when the routed model takes them (`reference_images` in
the registry), otherwise the entry is `prompt`-only and the provenance says so.

LoRAs trained for an entry (#15) are rows of `cast_loras`, one per training, each for the family of the model it was
trained on; the file lives in the model store's LoRA folder of that family. A job that names the entry applies the newest
one of the routed model's family (`attach_loras`, at queueing), unless the request turns them off.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime
from uuid import uuid4

from cinewright.api.schemas import (
    CastConsent,
    CastConsentText,
    CastCreate,
    CastKind,
    CastLora,
    CastPatch,
    CastSummary,
    DataClass,
    ProvenanceCast,
)
from cinewright.core.clock import from_iso, to_iso
from cinewright.core.errors import Conflict, Invalid, NotFound
from cinewright.core.router import strictest

CONSENT_TEXT_VERSION = 1
CONSENT_TEXT = (
    "This is a real person's face. The person shown agreed that these photos are kept in Cinewright and used to make "
    "images and videos that show them. The photos, this entry and everything made with it are biometric data: they stay on "
    "this PC and run only on local hosts. I will delete this entry if the person withdraws their agreement."
)


def consent_text() -> CastConsentText:
    return CastConsentText(version=CONSENT_TEXT_VERSION, text=CONSENT_TEXT)


def _consent(row: sqlite3.Row | None) -> CastConsent | None:
    if row is None:
        return None
    return CastConsent(
        id=row["id"],
        subject=row["subject"],
        text_version=row["text_version"],
        confirmed_at=from_iso(row["confirmed_at"]),
        revoked_at=from_iso(row["revoked_at"]),
    )


def _references(conn: sqlite3.Connection, cast_id: str) -> list[str]:
    rows = conn.execute("SELECT sha256 FROM cast_references WHERE cast_id = ? ORDER BY position", (cast_id,)).fetchall()
    return [row["sha256"] for row in rows]


def _shots(conn: sqlite3.Connection, cast_id: str) -> int:
    row = conn.execute(
        "SELECT COUNT(*) FROM assets WHERE EXISTS "
        "(SELECT 1 FROM json_each(assets.provenance, '$.cast') WHERE json_extract(json_each.value, '$.id') = ?)",
        (cast_id,),
    ).fetchone()
    return int(row[0])


def _summary(conn: sqlite3.Connection, row: sqlite3.Row) -> CastSummary:
    consent = conn.execute("SELECT * FROM cast_consents WHERE id = ?", (row["consent_id"],)).fetchone() if row["consent_id"] else None
    return CastSummary(
        id=row["id"],
        kind=CastKind(row["kind"]),
        name=row["name"],
        description=row["description"],
        data_class=DataClass(row["data_class"]),
        references=_references(conn, row["id"]),
        consent=_consent(consent),
        version=row["version"],
        shots=_shots(conn, row["id"]),
        loras=loras(conn, row["id"]),
        created_at=from_iso(row["created_at"]),
        updated_at=from_iso(row["updated_at"]),
    )


def _row(conn: sqlite3.Connection, cast_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM cast_entries WHERE id = ?", (cast_id,)).fetchone()
    if row is None:
        raise NotFound(f"Cast entry {cast_id} does not exist; GET /cast lists the entries.")
    return row


def list_entries(conn: sqlite3.Connection) -> list[CastSummary]:
    rows = conn.execute("SELECT * FROM cast_entries ORDER BY name COLLATE NOCASE, id").fetchall()
    return [_summary(conn, row) for row in rows]


def get(conn: sqlite3.Connection, cast_id: str) -> CastSummary:
    return _summary(conn, _row(conn, cast_id))


def _check_name(conn: sqlite3.Connection, name: str, cast_id: str | None = None) -> str:
    name = name.strip()
    if not name:
        raise Invalid("Give the cast entry a name.")
    row = conn.execute("SELECT id FROM cast_entries WHERE name = ? COLLATE NOCASE", (name,)).fetchone()
    if row is not None and row["id"] != cast_id:
        raise Conflict(f"A cast entry named {name} exists already; choose another name.", code="cast_exists")
    return name


def _set_references(conn: sqlite3.Connection, cast_id: str, references: Sequence[str], data_class: DataClass) -> None:
    """Store the entry's reference images in order and tighten each one's data class to the entry's."""
    for sha256 in references:
        row = conn.execute("SELECT media_type, data_class FROM assets WHERE sha256 = ?", (sha256,)).fetchone()
        if row is None:
            raise Invalid(f"Reference image {sha256} does not exist; upload it first.")
        if not row["media_type"].startswith("image/"):
            raise Invalid(f"Asset {sha256} is no image ({row['media_type']}); a cast entry takes reference images only.")
        if row["data_class"] == DataClass.BIOMETRIC.value and data_class != DataClass.BIOMETRIC:
            # A biometric image (a real person's likeness, e.g. a shot made with a person's entry) stays on this PC: an entry
            # of another kind would carry it into jobs that may route to remote hosts, and would skip the consent record.
            raise Invalid(
                f"Reference image {sha256} is biometric (a real person's likeness); only a person's entry, with their consent, may use it."
            )
        tighter = strictest([DataClass(row["data_class"]), data_class])
        conn.execute("UPDATE assets SET data_class = ? WHERE sha256 = ?", (tighter.value, sha256))
    conn.execute("DELETE FROM cast_references WHERE cast_id = ?", (cast_id,))
    conn.executemany(
        "INSERT INTO cast_references (cast_id, position, sha256) VALUES (?, ?, ?)",
        [(cast_id, position, sha256) for position, sha256 in enumerate(references)],
    )


def create(conn: sqlite3.Connection, spec: CastCreate, now: datetime) -> CastSummary:
    """A new entry; a `person` needs the consent of the current text version and is always biometric."""
    name = _check_name(conn, spec.name)
    person = spec.kind == CastKind.PERSON
    consent_id = None
    if person:
        if spec.consent is None:
            raise Invalid("A real person's entry needs their consent: confirm the consent text (GET /cast/consent) and name them.")
        if spec.consent.text_version != CONSENT_TEXT_VERSION:
            raise Invalid(
                f"The consent text changed (version {CONSENT_TEXT_VERSION}, confirmed {spec.consent.text_version}); "
                "read the current text and confirm it again."
            )
        if spec.data_class not in (None, DataClass.BIOMETRIC):
            raise Invalid("A real person's entry is always biometric; send no other data class.")
        data_class = DataClass.BIOMETRIC
    else:
        if spec.consent is not None:
            raise Invalid(f"Only a real person's entry takes a consent record; a {spec.kind} needs none.")
        data_class = spec.data_class or DataClass.PRIVATE
    cast_id = uuid4().hex
    if person:
        assert spec.consent is not None
        consent_id = uuid4().hex
        conn.execute(
            "INSERT INTO cast_consents (id, cast_id, subject, text_version, confirmed_at) VALUES (?, ?, ?, ?, ?)",
            (consent_id, cast_id, spec.consent.subject.strip(), spec.consent.text_version, to_iso(now)),
        )
    description = (spec.description or "").strip() or None
    conn.execute(
        "INSERT INTO cast_entries (id, kind, name, description, data_class, consent_id, version, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)",
        (cast_id, spec.kind.value, name, description, data_class.value, consent_id, to_iso(now), to_iso(now)),
    )
    _set_references(conn, cast_id, spec.references, data_class)
    return get(conn, cast_id)


def update(conn: sqlite3.Connection, cast_id: str, patch: CastPatch, now: datetime) -> CastSummary:
    """Change name, description, reference images or data class; a change counts the version up."""
    row = _row(conn, cast_id)
    fields = patch.model_fields_set
    changes: dict[str, object] = {}
    if "name" in fields and patch.name is not None:
        name = _check_name(conn, patch.name, cast_id)
        if name != row["name"]:
            changes["name"] = name
    if "description" in fields:
        description = (patch.description or "").strip() or None
        if description != row["description"]:
            changes["description"] = description
    data_class = DataClass(row["data_class"])
    if "data_class" in fields and patch.data_class is not None and patch.data_class != data_class:
        if row["kind"] == CastKind.PERSON.value:
            raise Invalid("A real person's entry is always biometric.")
        data_class = patch.data_class
        changes["data_class"] = data_class.value
    references = _references(conn, cast_id)
    new_references = patch.references if "references" in fields and patch.references is not None else references
    if new_references != references or "data_class" in changes:
        _set_references(conn, cast_id, new_references, data_class)
    if new_references != references:
        changes["references"] = True
    if changes:
        conn.execute(
            "UPDATE cast_entries SET name = ?, description = ?, data_class = ?, version = version + 1, updated_at = ? WHERE id = ?",
            (
                changes.get("name", row["name"]),
                changes["description"] if "description" in changes else row["description"],
                data_class.value,
                to_iso(now),
                cast_id,
            ),
        )
    return get(conn, cast_id)


def delete(conn: sqlite3.Connection, cast_id: str, now: datetime) -> None:
    """Delete the entry and its reference list; its consent record stays, revoked. Its images stay in the Library."""
    row = _row(conn, cast_id)
    conn.execute("DELETE FROM cast_entries WHERE id = ?", (cast_id,))
    if row["consent_id"]:
        conn.execute("UPDATE cast_consents SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL", (to_iso(now), row["consent_id"]))


def resolve(conn: sqlite3.Connection, cast_ids: Sequence[str]) -> list[ProvenanceCast]:
    """The named entries as they are now, in the request's order, as `prompt`-only; `snapshot` sets the conditioning."""
    entries = []
    for cast_id in cast_ids:
        row = conn.execute("SELECT * FROM cast_entries WHERE id = ?", (cast_id,)).fetchone()
        if row is None:
            raise Invalid(f"Cast entry {cast_id} does not exist; GET /cast lists the entries.", code="unknown_cast")
        entries.append(
            ProvenanceCast(
                id=row["id"],
                name=row["name"],
                kind=CastKind(row["kind"]),
                version=row["version"],
                description=row["description"],
                references=_references(conn, row["id"]),
                consent_id=row["consent_id"],
                conditioning="prompt",
            )
        )
    return entries


def data_classes(conn: sqlite3.Connection, cast_ids: Sequence[str]) -> list[DataClass]:
    classes = []
    for cast_id in cast_ids:
        row = conn.execute("SELECT data_class FROM cast_entries WHERE id = ?", (cast_id,)).fetchone()
        if row is None:
            raise Invalid(f"Cast entry {cast_id} does not exist; GET /cast lists the entries.", code="unknown_cast")
        classes.append(DataClass(row["data_class"]))
    return classes


def reference_hashes(entries: Sequence[ProvenanceCast], limit: int | None = None) -> list[str]:
    """The reference images of the entries, each once, in order: the first image of each entry first, then the second of
    each, and so on, so a model that takes fewer images than they have gets every entry's cover."""
    seen: dict[str, None] = {}
    depth = max((len(entry.references) for entry in entries), default=0)
    for position in range(depth):
        for entry in entries:
            if position < len(entry.references):
                seen.setdefault(entry.references[position], None)
    hashes = list(seen)
    return hashes if limit is None else hashes[:limit]


def snapshot(entries: Sequence[ProvenanceCast], reference_images: int) -> list[ProvenanceCast]:
    """The entries as a job on a model taking `reference_images` images records them."""
    conditioning = "reference_images" if reference_images > 0 else "prompt"
    return [entry.model_copy(update={"conditioning": conditioning}) for entry in entries]


def dump(entries: Sequence[ProvenanceCast]) -> str | None:
    return json.dumps([entry.model_dump(mode="json") for entry in entries]) if entries else None


def load(text: str | None) -> list[ProvenanceCast]:
    return [ProvenanceCast.model_validate(item) for item in json.loads(text)] if text else []


def compose_prompt(prompt: str, entries: Sequence[ProvenanceCast]) -> str:
    """The prompt with one line per entry that has a description: `<name>: <description>`."""
    lines = [f"{entry.name}: {entry.description}" for entry in entries if entry.description]
    return "\n\n".join([prompt, "\n".join(lines)]) if lines else prompt


# --------------------------------------------------------------------------- trained LoRAs (#15)


def _lora(row: sqlite3.Row) -> CastLora:
    return CastLora(
        id=row["id"],
        family=row["family"],
        model_id=row["model_id"],
        sha256=row["sha256"],
        size_bytes=row["size_bytes"],
        steps=row["steps"],
        rank=row["rank"],
        images=row["images"],
        cast_version=row["cast_version"],
        weight=row["weight"],
        job_id=row["job_id"],
        created_at=from_iso(row["created_at"]),
    )


def loras(conn: sqlite3.Connection, cast_id: str) -> list[CastLora]:
    """The entry's trained LoRAs, newest first."""
    rows = conn.execute("SELECT * FROM cast_loras WHERE cast_id = ? ORDER BY created_at DESC, id", (cast_id,)).fetchall()
    return [_lora(row) for row in rows]


def lora_families(conn: sqlite3.Connection, cast_ids: Sequence[str]) -> frozenset[str]:
    """The families the named entries have a trained LoRA for."""
    if not cast_ids:
        return frozenset()
    rows = conn.execute(
        "SELECT DISTINCT family FROM cast_loras WHERE cast_id IN (SELECT value FROM json_each(?))", (json.dumps(list(cast_ids)),)
    ).fetchall()
    return frozenset(row["family"] for row in rows)


def lora_row(conn: sqlite3.Connection, cast_id: str, sha256: str) -> sqlite3.Row | None:
    """The newest row of the entry with this file, if it still exists."""
    return conn.execute(
        "SELECT * FROM cast_loras WHERE cast_id = ? AND sha256 = ? ORDER BY created_at DESC LIMIT 1", (cast_id, sha256)
    ).fetchone()


def attach_loras(conn: sqlite3.Connection, entries: Sequence[ProvenanceCast], family: str) -> list[ProvenanceCast]:
    """The entries with the newest trained LoRA of `family` each has, as the job applies them."""
    attached = []
    for entry in entries:
        row = conn.execute(
            "SELECT sha256 FROM cast_loras WHERE cast_id = ? AND family = ? ORDER BY created_at DESC, id LIMIT 1", (entry.id, family)
        ).fetchone()
        attached.append(entry.model_copy(update={"lora": row["sha256"] if row is not None else None}))
    return attached


def lora_paths(conn: sqlite3.Connection, cast_id: str) -> list[str]:
    return [row["path"] for row in conn.execute("SELECT path FROM cast_loras WHERE cast_id = ?", (cast_id,))]


def delete_lora(conn: sqlite3.Connection, cast_id: str, lora_id: str) -> str:
    """Delete one trained LoRA's row; returns its store path, whose file the caller removes after the commit."""
    _row(conn, cast_id)
    row = conn.execute("SELECT path FROM cast_loras WHERE id = ? AND cast_id = ?", (lora_id, cast_id)).fetchone()
    if row is None:
        raise NotFound(f"Cast entry {cast_id} has no trained LoRA {lora_id}.")
    conn.execute("DELETE FROM cast_loras WHERE id = ?", (lora_id,))
    return row["path"]
