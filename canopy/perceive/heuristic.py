"""Heuristic ego-camera perception — works without ONNX models.

Estimates ahead/left/right ranges from RGB by finding hazard-colored blobs
(red NPCs, saturated obstacles) and mapping image-row → approximate meters.
Lane/road context from dark asphalt in the path corridor.
"""

from __future__ import annotations

import asyncio

import numpy as np

from canopy.types import Detection, Observation, Obstacle, WorldModel

# Bottom fraction treated as hood / dash (ignore small blobs)
HOOD_START = 0.82
# Perspective: bottom of usable frame ≈ near, top of ROI ≈ far
RANGE_NEAR_M = 0.6
RANGE_FAR_M = 18.0
ROI_TOP = 0.28
MIN_BLOB_FRAC = 0.004  # of corridor pixels
MIN_ROW_HITS = 2  # a band row needs this many hazard pixels to count


def _row_to_range(y_norm: float) -> float:
    """Lower in frame (higher y_norm) → closer."""
    usable = max(1e-3, HOOD_START - ROI_TOP)
    t = (HOOD_START - float(np.clip(y_norm, ROI_TOP, HOOD_START))) / usable
    t = float(np.clip(t, 0.0, 1.0))
    # Quadratic so mid-frame isn't unrealistically close
    return RANGE_NEAR_M + (RANGE_FAR_M - RANGE_NEAR_M) * (t**1.35)


def _soft_marker_mask(rgb: np.ndarray) -> np.ndarray:
    """Warm orange cones / barrels — Instinct soft bypass, not hard stop."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    return (r > 120) & (g > 60) & (g < 180) & (b < 100) & (r > b + 40) & (g > b + 25)


def _hard_hazard_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean HxW — vehicles / buildings that should stop Instinct.

    Warm orange cones/barrels go to soft_range_* instead.
    """
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    warm_cone = _soft_marker_mask(rgb)
    redish = (r > 90) & (r > g * 1.15) & (r > b * 1.15) & (~warm_cone)
    grey_block = (
        (np.abs(r - g) < 18)
        & (np.abs(g - b) < 18)
        & (r > 55)
        & (r < 110)
    )
    return redish | grey_block


def _road_frac(rgb: np.ndarray) -> float:
    """Fraction of mid-corridor that looks like asphalt."""
    h, w, _ = rgb.shape
    y0, y1 = int(h * 0.4), int(h * HOOD_START)
    x0, x1 = int(w * 0.3), int(w * 0.7)
    patch = rgb[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    r = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    b = patch[:, :, 2].astype(np.float32)
    dark = (r < 70) & (g < 80) & (b < 80) & (np.abs(r - g) < 20)
    return float(dark.mean())


def _corridor_range(mask: np.ndarray, x0: float, x1: float) -> tuple[float | None, Detection | None]:
    h, w = mask.shape
    c0, c1 = int(w * x0), int(w * x1)
    if c1 <= c0:
        return None, None
    band = mask[:, c0:c1]
    y0 = int(h * ROI_TOP)
    y1 = int(h * HOOD_START)
    band = band[y0:y1]
    if band.size == 0:
        return None, None
    # Closest obstacle = lowest row (largest y) with enough hits
    rows = band.shape[0]
    cols = band.shape[1]
    closest_local = None
    for i in range(rows - 1, -1, -1):
        if int(band[i].sum()) >= MIN_ROW_HITS:
            closest_local = i
            break
    if closest_local is None:
        # any substantial mass?
        if band.mean() < MIN_BLOB_FRAC:
            return None, None
        ys = np.where(band.any(axis=1))[0]
        if len(ys) == 0:
            return None, None
        closest_local = int(ys[-1])

    y_norm = (y0 + closest_local) / max(h - 1, 1)
    rng = _row_to_range(y_norm)
    # Rough bbox for telemetry
    xs = np.where(band[max(0, closest_local - 2) : closest_local + 1].any(axis=0))[0]
    if len(xs) == 0:
        xs = np.array([0, cols - 1])
    det = Detection(
        class_name="hazard_blob",
        confidence=0.65,
        x1=(c0 + int(xs.min())) / w,
        y1=max(0.0, y_norm - 0.08),
        x2=(c0 + int(xs.max())) / w,
        y2=min(1.0, y_norm + 0.02),
        hazard=True,
    )
    return rng, det


class HeuristicPerception:
    """CV blob ranges from ego RGB — optional when lidar is not enough."""

    async def init(self, config: dict) -> None:
        self._config = config
        self._max_range = float(config.get("max_range_m", RANGE_FAR_M))

    async def destroy(self) -> None:
        return None

    def process_sync(self, obs: Observation) -> WorldModel:
        img = obs.image
        if (
            img is None
            or not isinstance(img, np.ndarray)
            or img.ndim != 3
            or img.shape[2] < 3
        ):
            return WorldModel(source="heuristic", confidence=0.0, context="offroad")

        rgb = img[:, :, :3]
        if rgb.dtype != np.uint8:
            rgb = rgb.astype(np.float32)
            if rgb.size and float(np.max(rgb)) <= 1.0:
                rgb = rgb * 255.0
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        mask = _hard_hazard_mask(rgb)
        ahead, d_a = _corridor_range(mask, 0.28, 0.72)
        left, d_l = _corridor_range(mask, 0.02, 0.32)
        right, d_r = _corridor_range(mask, 0.68, 0.98)

        soft_mask = _soft_marker_mask(rgb)
        soft_a, d_sa = _corridor_range(soft_mask, 0.28, 0.72)
        soft_l, d_sl = _corridor_range(soft_mask, 0.02, 0.32)
        soft_r, d_sr = _corridor_range(soft_mask, 0.68, 0.98)

        dets = [d for d in (d_a, d_l, d_r, d_sa, d_sl, d_sr) if d is not None]
        for d in (d_sa, d_sl, d_sr):
            if d is not None:
                d.class_name = "soft_marker"
                d.hazard = False
        obstacles: list[Obstacle] = []
        for d in dets:
            # Approximate ego-frame point: x forward from range, y from box center
            cy = 0.5 * (d.y1 + d.y2)
            cx = 0.5 * (d.x1 + d.x2)
            rng = _row_to_range(cy)
            lateral = (0.5 - cx) * 4.0  # rough meters left
            kind = "cone" if d.class_name == "soft_marker" else "hazard"
            obstacles.append(
                Obstacle(type="circle", center=(rng, lateral), radius=0.35 if kind == "cone" else 0.6, kind=kind)
            )

        road = _road_frac(rgb)
        context = "onroad" if road > 0.12 else "offroad"
        conf = 0.55 if dets else (0.4 if road > 0.12 else 0.2)

        def _resolve(v: float | None) -> float | None:
            if v is not None:
                return min(v, self._max_range)
            # Clear asphalt corridor with no blob → far; otherwise unknown (keep GT)
            if road > 0.12:
                return self._max_range
            return None

        def _resolve_soft(v: float | None) -> float | None:
            if v is not None:
                return min(v, self._max_range)
            return None

        return WorldModel(
            obstacles=obstacles,
            detections=dets,
            range_ahead=_resolve(ahead),
            range_left=_resolve(left),
            range_right=_resolve(right),
            soft_range_ahead=_resolve_soft(soft_a),
            soft_range_left=_resolve_soft(soft_l),
            soft_range_right=_resolve_soft(soft_r),
            context=context,  # type: ignore[arg-type]
            source="heuristic",
            confidence=conf,
        )

    async def process(self, obs: Observation) -> WorldModel:
        # Mask/numpy work is blocking CPU — keep it off the event loop.
        return await asyncio.to_thread(self.process_sync, obs)
