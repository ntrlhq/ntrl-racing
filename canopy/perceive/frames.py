"""Client-rendered camera frames → observation images."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

# The HUD ego canvas is a few hundred px wide; anything past this is not a
# camera frame, and decoding it at full size could exhaust memory.
MAX_EGO_FRAME_DIM = 2048
MAX_CONCURRENT_DECODES = 2
_EGO_FORMATS = ("JPEG", "PNG")

_decode_slots = threading.BoundedSemaphore(MAX_CONCURRENT_DECODES)


class EgoFrameTooLarge(ValueError):
    """Frame header declares dimensions beyond MAX_EGO_FRAME_DIM."""


class EgoFrameBusy(RuntimeError):
    """Every decode slot is in use — the caller should drop this frame."""


def decode_ego_frame(jpeg_b64: str, max_w: int = 320) -> Any:
    """Base64 JPEG → small HxWx3 uint8 array for CV input, or None.

    Raises on malformed or oversized input so callers can drop the frame and
    mark the feed stale instead of holding a half-decoded image. Dimensions
    are checked from the header before any pixel data is decoded.
    """
    import base64
    from io import BytesIO

    import numpy as np
    from PIL import Image

    raw = base64.b64decode(jpeg_b64)
    img = Image.open(BytesIO(raw), formats=_EGO_FORMATS)
    w, h = img.size
    if w > MAX_EGO_FRAME_DIM or h > MAX_EGO_FRAME_DIM:
        raise EgoFrameTooLarge(f"ego frame {w}x{h} exceeds {MAX_EGO_FRAME_DIM}px")
    # Tiny input for CV — full HUD canvas stays client-side
    max_w = max(64, int(max_w))
    if w > max_w and img.format == "JPEG":
        # Let libjpeg downscale during decode instead of after.
        img.draft("RGB", (max_w, max(1, int(h * max_w / float(w)))))
    img = img.convert("RGB")
    if img.width > max_w:
        ratio = max_w / float(img.width)
        img = img.resize((max_w, max(1, int(img.height * ratio))), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _decode_in_slot(jpeg_b64: str, max_w: int) -> Any:
    try:
        return decode_ego_frame(jpeg_b64, max_w)
    finally:
        _decode_slots.release()


async def decode_ego_frame_async(jpeg_b64: str, max_w: int = 320) -> Any:
    """decode_ego_frame on a worker thread, bounded across all callers.

    Raises EgoFrameBusy instead of queueing when MAX_CONCURRENT_DECODES are
    already in flight, so a flood of frames can't pile up decode threads.
    """
    if not _decode_slots.acquire(blocking=False):
        raise EgoFrameBusy("ego frame decode already in flight")
    loop = asyncio.get_running_loop()
    try:
        fut = loop.run_in_executor(None, _decode_in_slot, jpeg_b64, max_w)
    except BaseException:
        _decode_slots.release()
        raise
    # Shielded so a cancelled caller can't cancel the job before it starts
    # and leak its slot — the worker always releases it.
    return await asyncio.shield(fut)
