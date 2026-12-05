"""The pixel size of an image or clip, read from its file header, so provenance records what an engine made rather than
what the job asked for (an engine may follow the input image's aspect ratio, as Wan2GP does for image edits).

Pure Python and header-only: PNG (IHDR), JPEG (the first SOF marker), WebP (VP8, VP8L, VP8X) and MP4/QuickTime (the
first track header, `tkhd`, with a non-zero size). Anything else, or a file it cannot parse, gives None; it never
raises and never decodes pixels.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import BinaryIO

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# JPEG start-of-frame markers carry the frame size; C4 (huffman tables), C8 (reserved) and CC (arithmetic coding) do not.
JPEG_SOF = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
MP4_CONTAINERS = frozenset({b"moov", b"trak"})
MAX_BOXES = 10_000  # a guard against a malformed file that loops


def media_resolution(path: Path, media_type: str) -> str | None:
    """`WIDTHxHEIGHT` of the image or clip at `path`, or None when its size cannot be read from the header."""
    kind = media_type.split(";")[0].strip().lower()
    try:
        with path.open("rb") as handle:
            if kind == "image/png":
                size = _png(handle)
            elif kind == "image/jpeg":
                size = _jpeg(handle)
            elif kind == "image/webp":
                size = _webp(handle)
            elif kind in {"video/mp4", "video/quicktime"}:
                size = _mp4(handle)
            else:
                size = None
    except (OSError, struct.error, ValueError):
        return None
    if size is None or size[0] <= 0 or size[1] <= 0:
        return None
    return f"{size[0]}x{size[1]}"


def _png(handle: BinaryIO) -> tuple[int, int] | None:
    head = handle.read(24)
    if len(head) < 24 or not head.startswith(PNG_SIGNATURE) or head[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", head[16:24])
    return width, height


def _jpeg(handle: BinaryIO) -> tuple[int, int] | None:
    if handle.read(2) != b"\xff\xd8":
        return None
    while True:
        byte = handle.read(1)
        if not byte:
            return None
        if byte != b"\xff":
            continue
        marker = handle.read(1)
        while marker == b"\xff":  # fill bytes
            marker = handle.read(1)
        if not marker:
            return None
        code = marker[0]
        if code in {0xD8, 0x01} or 0xD0 <= code <= 0xD7:  # markers without a length
            continue
        length_bytes = handle.read(2)
        if len(length_bytes) < 2:
            return None
        (length,) = struct.unpack(">H", length_bytes)
        if code in JPEG_SOF:
            frame = handle.read(5)
            if len(frame) < 5:
                return None
            height, width = struct.unpack(">HH", frame[1:5])
            return width, height
        handle.seek(length - 2, 1)


def _webp(handle: BinaryIO) -> tuple[int, int] | None:
    head = handle.read(30)
    if len(head) < 30 or head[:4] != b"RIFF" or head[8:12] != b"WEBP":
        return None
    chunk = head[12:16]
    if chunk == b"VP8X":
        width = 1 + int.from_bytes(head[24:27], "little")
        height = 1 + int.from_bytes(head[27:30], "little")
        return width, height
    if chunk == b"VP8L":
        bits = int.from_bytes(head[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8 ":
        width, height = struct.unpack("<HH", head[26:30])
        return width & 0x3FFF, height & 0x3FFF
    return None


def _mp4(handle: BinaryIO) -> tuple[int, int] | None:
    handle.seek(0, 2)
    return _mp4_boxes(handle, 0, handle.tell(), [0])


def _mp4_boxes(handle: BinaryIO, start: int, end: int, seen: list[int]) -> tuple[int, int] | None:
    position = start
    while position + 8 <= end:
        seen[0] += 1
        if seen[0] > MAX_BOXES:
            return None
        handle.seek(position)
        size, kind = struct.unpack(">I4s", handle.read(8))
        header = 8
        if size == 1:
            (size,) = struct.unpack(">Q", handle.read(8))
            header = 16
        elif size == 0:
            size = end - position
        if size < header or position + size > end:
            return None
        if kind in MP4_CONTAINERS:
            found = _mp4_boxes(handle, position + header, position + size, seen)
            if found is not None:
                return found
        elif kind == b"tkhd":
            found = _tkhd(handle, position + header)
            if found is not None:
                return found
        position += size
    return None


def _tkhd(handle: BinaryIO, start: int) -> tuple[int, int] | None:
    """A track header's size: 16.16 fixed-point width and height at its end. An audio track's are zero: skipped."""
    handle.seek(start)
    version = handle.read(1)
    if not version:
        return None
    # After version and flags (4): times, track id, reserved and duration (20 bytes in version 0, 32 in version 1),
    # then reserved (8), layer, alternate group, volume, reserved (8) and the matrix (36).
    offset = 4 + (32 if version[0] == 1 else 20) + 8 + 8 + 36
    handle.seek(start + offset)
    data = handle.read(8)
    if len(data) < 8:
        return None
    width, height = struct.unpack(">II", data)
    width, height = width >> 16, height >> 16
    return (width, height) if width and height else None
