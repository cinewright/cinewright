"""The pixel size of images and clips read from their headers, for the provenance record (`ProvenanceAsset.resolution`)."""

from __future__ import annotations

import io
import struct
from pathlib import Path

import pytest
from PIL import Image

from cinewright.core.mediasize import media_resolution


def image_bytes(fmt: str, size: tuple[int, int], **options) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (40, 80, 120)).save(buffer, format=fmt, **options)
    return buffer.getvalue()


def box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def tkhd(width: int, height: int, version: int = 0) -> bytes:
    times = bytes(32 if version == 1 else 20)
    middle = bytes(8) + bytes(8) + bytes(36)  # reserved, layer/group/volume/reserved, matrix
    return box(b"tkhd", bytes([version, 0, 0, 7]) + times + middle + struct.pack(">II", width << 16, height << 16))


def mp4(*tracks: bytes) -> bytes:
    """An MP4 with a header and one `trak` per track header: enough structure for the reader, no media data."""
    return box(b"ftyp", b"isom" + bytes(4)) + box(b"moov", box(b"mvhd", bytes(100)) + b"".join(box(b"trak", t) for t in tracks))


@pytest.mark.parametrize(
    ("data", "media_type", "expected"),
    [
        (image_bytes("PNG", (1344, 784)), "image/png", "1344x784"),
        (image_bytes("JPEG", (1344, 784)), "image/jpeg", "1344x784"),
        (image_bytes("JPEG", (640, 360), progressive=True), "image/jpeg", "640x360"),
        (image_bytes("WEBP", (321, 123)), "image/webp", "321x123"),
        (image_bytes("WEBP", (321, 123), lossless=True), "image/webp", "321x123"),
        (mp4(tkhd(1280, 704)), "video/mp4", "1280x704"),
        (mp4(tkhd(0, 0), tkhd(2560, 1408, version=1)), "video/mp4", "2560x1408"),  # an audio track first
    ],
)
def test_the_size_comes_from_the_header(tmp_path: Path, data: bytes, media_type: str, expected: str):
    path = tmp_path / "asset"
    path.write_bytes(data)
    assert media_resolution(path, media_type) == expected


@pytest.mark.parametrize(
    ("data", "media_type"),
    [
        (b"\x00\x00\x00\x18ftypmp42" + bytes(32), "video/mp4"),  # a header without a track
        (b"not an image", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"ID3", "audio/mpeg"),
        (struct.pack(">I4s", 4, b"moov"), "video/mp4"),  # a box shorter than its header
    ],
)
def test_an_unreadable_size_is_none(tmp_path: Path, data: bytes, media_type: str):
    path = tmp_path / "asset"
    path.write_bytes(data)
    assert media_resolution(path, media_type) is None
