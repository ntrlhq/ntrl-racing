"""Ego frame decode is bounded in size and concurrency."""

from __future__ import annotations

import asyncio
import base64
import struct
import time
import zlib
from io import BytesIO

import pytest
from PIL import Image, ImageFile

from canopy.perceive import frames
from canopy.perceive.frames import (
    EgoFrameBusy,
    EgoFrameTooLarge,
    decode_ego_frame,
    decode_ego_frame_async,
)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def _single_color_png_b64(w: int, h: int) -> str:
    """Valid 1-bit grayscale PNG built row by row — never materialised in RAM."""
    comp = zlib.compressobj(9)
    row = b"\x00" + b"\x00" * ((w + 7) // 8)
    idat = b"".join(comp.compress(row) for _ in range(h)) + comp.flush()
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 1, 0, 0, 0, 0))
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def _jpeg_b64(w: int, h: int) -> str:
    buf = BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(buf, "JPEG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.mark.parametrize(
    ("side", "expected"),
    [
        # Past Pillow's own bomb limit — rejected at open either way.
        (20000, (EgoFrameTooLarge, Image.DecompressionBombError)),
        # Just under Pillow's limit (~500 MB as RGB) — only our cap stops it.
        (13000, EgoFrameTooLarge),
    ],
)
@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
def test_huge_png_rejected_before_decode(
    monkeypatch: pytest.MonkeyPatch, side: int, expected: type | tuple[type, ...]
) -> None:
    b64 = _single_color_png_b64(side, side)
    assert len(b64) < 4 * 1024 * 1024  # fits in one websocket message

    def _no_decode(self: ImageFile.ImageFile) -> None:
        raise AssertionError("pixel data decoded for an oversized frame")

    monkeypatch.setattr(ImageFile.ImageFile, "load", _no_decode)
    t0 = time.perf_counter()
    with pytest.raises(expected):
        decode_ego_frame(b64)
    assert time.perf_counter() - t0 < 0.5


def test_dimension_cap_applies_to_either_axis() -> None:
    cap = frames.MAX_EGO_FRAME_DIM
    with pytest.raises(EgoFrameTooLarge):
        decode_ego_frame(_jpeg_b64(cap + 1, 8))
    with pytest.raises(EgoFrameTooLarge):
        decode_ego_frame(_jpeg_b64(8, cap + 1))


def test_large_jpeg_downscaled_to_max_w() -> None:
    img = decode_ego_frame(_jpeg_b64(1600, 1200), max_w=160)
    assert img.shape == (120, 160, 3)


def test_non_camera_formats_rejected() -> None:
    buf = BytesIO()
    Image.new("RGB", (16, 16)).save(buf, "GIF")
    with pytest.raises(Exception):
        decode_ego_frame(base64.b64encode(buf.getvalue()).decode())


@pytest.mark.asyncio
async def test_async_decode_drops_when_slots_full() -> None:
    held = 0
    try:
        while frames._decode_slots.acquire(blocking=False):
            held += 1
        assert held == frames.MAX_CONCURRENT_DECODES
        with pytest.raises(EgoFrameBusy):
            await decode_ego_frame_async(_jpeg_b64(16, 16))
    finally:
        for _ in range(held):
            frames._decode_slots.release()
    img = await decode_ego_frame_async(_jpeg_b64(16, 16))
    assert img.shape == (16, 16, 3)


@pytest.mark.asyncio
async def test_async_decode_releases_slot_on_error_and_cancel() -> None:
    for _ in range(frames.MAX_CONCURRENT_DECODES + 1):
        with pytest.raises(Exception):
            await decode_ego_frame_async("not-a-jpeg")
    tasks = [
        asyncio.create_task(decode_ego_frame_async(_jpeg_b64(64, 64)))
        for _ in range(frames.MAX_CONCURRENT_DECODES)
    ]
    await asyncio.sleep(0)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            img = await decode_ego_frame_async(_jpeg_b64(16, 16))
            break
        except EgoFrameBusy:
            await asyncio.sleep(0.01)
    else:
        pytest.fail("decode slots leaked")
    assert img.shape == (16, 16, 3)
