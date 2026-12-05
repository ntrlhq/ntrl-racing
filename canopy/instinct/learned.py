"""Learned Instinct — ONNX/Torch behavior-cloned brain (Stage 2–3)."""

from __future__ import annotations

import asyncio
import logging
import math
from pathlib import Path

import numpy as np

from canopy.control.pure_pursuit import SPACING_CRAWL_M, SPACING_MAINTAIN_M
from canopy.types import (
    FollowPathMission,
    InstinctInput,
    InstinctOutput,
    Observation,
    PathDot,
    Pose,
    SummonMission,
)

_log = logging.getLogger(__name__)

DRIVE_LABELS = ("stop", "crawl", "maintain", "accelerate")
IMG_H, IMG_W = 64, 64
N_DOTS = 10
# State vector: vx, omega, hard ranges (ahead/left/right), soft ranges
# (ahead/left/right), and ego-frame goal (fwd/left) — normalized. Lets
# checkpoints train headless (no camera) on lidar + odometry + route carrot.
STATE_DIM = 10
DOT_DIM = 2  # x, y per dot
RANGE_NORM_M = 20.0
HARD_NOTICE_M = 4.0
SOFT_NOTICE_M = 4.0
BYPASS_LATERAL_M = 2.2
GOAL_CLIP_M = 20.0
GOAL_NORM_M = 12.0
NAV_LATERAL = 0.6  # how hard to pull y toward the Canopy guide
NAV_AHEAD = 0.3
SOFT_NAV_CLEAR_M = 8.0  # skip guide blend when soft markers are this close


def should_blend_guide(obs: Observation) -> bool:
    """Do not pull toward the orange corridor when soft markers are nearby."""
    if obs.soft_range_ahead is not None and obs.soft_range_ahead < SOFT_NAV_CLEAR_M:
        return False
    for r in (obs.soft_range_left, obs.soft_range_right):
        if r is not None and r < SOFT_NAV_CLEAR_M:
            return False
    return True


def apply_soft_nav(path: list[PathDot], guide: list[PathDot]) -> list[PathDot]:
    """Pull Instinct's path toward a suggested corridor. Does not replace it."""
    if not path or len(guide) < 3:
        return path
    n_g = len(guide)
    out: list[PathDot] = []
    for i, d in enumerate(path):
        g = guide[min(i, n_g - 1)]
        x = (1.0 - NAV_AHEAD) * d.x + NAV_AHEAD * g.x
        y = (1.0 - NAV_LATERAL) * d.y + NAV_LATERAL * g.y
        out.append(
            PathDot(x=max(0.05, float(x)), y=float(y), theta=d.theta, t=d.t)
        )
    return out


def _straight(n: int = N_DOTS, spacing: float = SPACING_MAINTAIN_M) -> list[PathDot]:
    return [PathDot(x=spacing * (i + 1), y=0.0, t=0.1 * (i + 1)) for i in range(n)]


def _swerve_path(n: int, spacing: float, y_end: float) -> list[PathDot]:
    """Forward dots that ramp sideways so pursuit can turn before the prop."""
    return [
        PathDot(
            x=spacing * (i + 1),
            y=y_end * ((i + 1) / n),
            t=0.1 * (i + 1),
        )
        for i in range(n)
    ]


def _static_dim(nodes: list, index: int, fallback: int) -> int:
    """Trailing static dimension of an ONNX node, or fallback when dynamic."""
    if len(nodes) <= index:
        return fallback
    shape = getattr(nodes[index], "shape", None) or []
    if not shape:
        return fallback
    last = shape[-1]
    return last if isinstance(last, int) else fallback


def mission_goal(mission: object) -> Pose | None:
    if isinstance(mission, SummonMission):
        return mission.goal
    if isinstance(mission, FollowPathMission) and mission.waypoints:
        return mission.waypoints[-1]
    return None


def ego_goal(pose: Pose, goal: Pose | None) -> tuple[float, float]:
    """Goal in ego frame: +x forward, +y left. No goal → 12 m ahead."""
    if goal is None:
        return GOAL_NORM_M, 0.0
    dx = goal.x - pose.x
    dy = goal.y - pose.y
    c = math.cos(pose.theta)
    s = math.sin(pose.theta)
    fwd = c * dx + s * dy
    left = -s * dx + c * dy
    fwd = max(-GOAL_CLIP_M, min(GOAL_CLIP_M, fwd))
    left = max(-GOAL_CLIP_M, min(GOAL_CLIP_M, left))
    return float(fwd), float(left)


def _norm_range(r: float | None) -> float:
    """None (unknown) → 1.0 (max range); else clip to [0, RANGE_NORM_M] and scale."""
    if r is None:
        return 1.0
    return max(0.0, min(RANGE_NORM_M, float(r))) / RANGE_NORM_M


def _guide_target(guide: list[PathDot] | None) -> tuple[float, float] | None:
    """Ego-frame lookahead target from the racing-line / corridor guide."""
    if not guide:
        return None
    g = guide[-1]
    fwd = max(-GOAL_CLIP_M, min(GOAL_CLIP_M, float(g.x)))
    left = max(-GOAL_CLIP_M, min(GOAL_CLIP_M, float(g.y)))
    return fwd, left


def state_features(
    obs: Observation,
    pose: Pose | None = None,
    goal: Pose | None = None,
    guide: list[PathDot] | None = None,
) -> list[float]:
    """Normalized state vector: vx, omega, hard/soft ranges, ego-frame goal/guide."""
    vx = float(obs.odometry.vx) if obs.odometry is not None else 0.0
    omega = float(obs.odometry.omega) if obs.odometry is not None else 0.0
    g_target = _guide_target(guide)
    use_goal = pose is not None and goal is not None and (
        g_target is None or math.hypot(goal.x - pose.x, goal.y - pose.y) <= 5.0
    )
    if use_goal:
        gfwd, gleft = ego_goal(pose, goal)
    elif g_target is not None:
        gfwd, gleft = g_target
    else:
        gfwd, gleft = GOAL_NORM_M, 0.0
    return [
        max(-2.0, min(2.0, vx / 4.0)),
        max(-2.0, min(2.0, omega / 2.0)),
        _norm_range(obs.obstacle_range_ahead),
        _norm_range(obs.obstacle_range_left),
        _norm_range(obs.obstacle_range_right),
        _norm_range(obs.soft_range_ahead),
        _norm_range(obs.soft_range_left),
        _norm_range(obs.soft_range_right),
        gfwd / GOAL_NORM_M,
        gleft / GOAL_NORM_M,
    ][:STATE_DIM]


def _path_mean_x(path: list[PathDot]) -> float:
    if not path:
        return 0.0
    return float(sum(d.x for d in path) / len(path))


def forwardize_path(path: list[PathDot]) -> list[PathDot]:
    """Replace a behind-ego plan with a forward crawl swerve that keeps the
    path's lateral intent. Learned Instinct does not reverse."""
    if not path:
        return _straight(spacing=SPACING_CRAWL_M)
    n_back = sum(1 for d in path if d.x < 0)
    if n_back == 0:
        return path
    side = float(np.clip(sum(d.y for d in path) / len(path), -1.2, 1.2))
    return _swerve_path(N_DOTS, SPACING_CRAWL_M, side)


def preprocess_image(image: np.ndarray | None) -> np.ndarray:
    """RGB image HxWx3 → float32 1x3x64x64 in [0,1].

    Accepts uint8, float arrays in [0,1] or [0,255], RGBA, and grayscale
    (broadcast to 3 channels); anything else yields zeros.
    """
    out = np.zeros((1, 3, IMG_H, IMG_W), dtype=np.float32)
    if image is None or not isinstance(image, np.ndarray):
        return out
    try:
        from PIL import Image

        arr = image
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
            return out
        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32)
            if float(np.nanmax(arr)) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
        chw = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        out[0] = chw
    except Exception:
        pass
    return out


class LearnedInstinct:
    """InstinctProvider backed by ONNX (or untrained crawl stub)."""

    def __init__(self) -> None:
        self._session = None
        self._input_img = "image"
        self._input_state = "state"
        self._model_path: Path | None = None
        self._ready = False
        self._active_action = None
        self._state_dim = STATE_DIM
        self._dot_dim = DOT_DIM
        self._bypass_side = 0.0
        self._lanes: list = []
        self._wrong_way = False
        self._infer_warned = False
        self._action_warned = False

    @property
    def wants_reverse(self) -> bool:
        return False

    @property
    def wants_uturn(self) -> bool:
        return False

    @property
    def on_wrong_way(self) -> bool:
        return False

    def set_lanes(self, lanes: list) -> None:
        self._lanes = list(lanes)

    async def init(self, config: dict) -> None:
        self._config = config
        model = config.get("model") or config.get("onnx") or "models/instinct_v0.onnx"
        path = Path(model)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        self._model_path = path
        if path.is_file():
            try:
                import onnxruntime as ort  # type: ignore

                self._session = ort.InferenceSession(
                    str(path),
                    providers=["CPUExecutionProvider"],
                )
                inputs = self._session.get_inputs()
                self._input_img = inputs[0].name
                # Single-input models have no state tensor
                self._input_state = inputs[1].name if len(inputs) > 1 else None
                self._state_dim = _static_dim(inputs, 1, STATE_DIM)
                path_width = _static_dim(self._session.get_outputs(), 0, N_DOTS * DOT_DIM)
                self._dot_dim = DOT_DIM if path_width >= N_DOTS * DOT_DIM else 2
                self._ready = True
            except Exception:
                _log.warning("Instinct ONNX init failed for %s; stub fallback", path, exc_info=True)
                self._session = None
                self._ready = False

    async def destroy(self) -> None:
        self._session = None

    def reset_episode(self) -> None:
        """Clear per-episode control state on respawn / new goal."""
        self._active_action = None
        self._bypass_side = 0.0
        self._wrong_way = False

    def _guide_path(self, guide: list[PathDot]) -> list[PathDot]:
        path = forwardize_path(list(guide)[:N_DOTS])
        if len(path) < 5:
            path = apply_soft_nav(_straight(spacing=SPACING_MAINTAIN_M), guide)
        return path

    def _fallback_output(self, input: InstinctInput, *, drive: str = "crawl", confidence: float = 0.2) -> InstinctOutput:
        if input.guide:
            return InstinctOutput(
                path=self._guide_path(input.guide),
                drive="maintain",
                confidence=0.55,
                context="offroad",
            )
        return InstinctOutput(
            path=_straight(spacing=SPACING_CRAWL_M),
            drive=drive,  # type: ignore[arg-type]
            confidence=confidence,
            context="offroad",
        )

    def _pick_side(
        self,
        left: float | None,
        right: float | None,
        *,
        prefer_left: float = 0.0,
    ) -> float:
        left_v = left if left is not None else 0.0
        right_v = right if right is not None else 0.0
        if self._bypass_side > 0 and left_v >= right_v:
            return BYPASS_LATERAL_M
        if self._bypass_side < 0 and right_v >= left_v:
            return -BYPASS_LATERAL_M
        # Goal side unless that gap is clearly tighter than the long way.
        if abs(prefer_left) > 0.6:
            want_left = prefer_left > 0.0
            want = left_v if want_left else right_v
            other = right_v if want_left else left_v
            if want >= 0.85 or want + 0.35 >= other:
                return BYPASS_LATERAL_M if want_left else -BYPASS_LATERAL_M
        return BYPASS_LATERAL_M if left_v >= right_v else -BYPASS_LATERAL_M

    def _handle_hard_obstacle(self, inn: InstinctInput) -> InstinctOutput | None:
        """Swerve around a tree/rock. Never reverse."""
        obs = inn.observation
        ahead = obs.obstacle_range_ahead
        min_r = max(float(inn.embodiment_limits.min_turn_radius), 0.5)
        notice = max(1.8, min(HARD_NOTICE_M, 1.3 * min_r)) if self._ready else HARD_NOTICE_M
        if ahead is None or ahead >= notice:
            return None

        _fwd, prefer = ego_goal(inn.pose, mission_goal(inn.mission))
        if inn.guide:
            prefer = float(sum(d.y for d in inn.guide[:5]) / max(1, min(5, len(inn.guide))))
        side = self._pick_side(
            obs.obstacle_range_left,
            obs.obstacle_range_right,
            prefer_left=prefer,
        )
        self._bypass_side = side
        spacing = SPACING_CRAWL_M if ahead < 1.5 else SPACING_MAINTAIN_M
        return InstinctOutput(
            path=_swerve_path(N_DOTS, spacing, side),
            drive="crawl" if ahead < 1.5 else "maintain",
            confidence=0.88,
            context="offroad",
        )

    def _handle_soft_obstacle(self, inn: InstinctInput) -> InstinctOutput | None:
        """Steer around bushes/cones. Never reverse for soft-only."""
        obs = inn.observation
        soft = obs.soft_range_ahead
        min_r = max(float(inn.embodiment_limits.min_turn_radius), 0.5)
        notice = max(1.0, min(SOFT_NOTICE_M, 1.0 * min_r)) if self._ready else SOFT_NOTICE_M
        if soft is None or soft >= notice:
            return None

        def _score(soft_r: float | None, hard_r: float | None) -> float:
            vals = [v for v in (soft_r, hard_r) if v is not None]
            return min(vals) if vals else 0.0

        left_s = _score(obs.soft_range_left, obs.obstacle_range_left)
        right_s = _score(obs.soft_range_right, obs.obstacle_range_right)
        _fwd, prefer = ego_goal(inn.pose, mission_goal(inn.mission))
        if inn.guide:
            prefer = float(sum(d.y for d in inn.guide[:5]) / max(1, min(5, len(inn.guide))))
        side = self._pick_side(left_s, right_s, prefer_left=prefer)
        self._bypass_side = side
        spacing = SPACING_CRAWL_M if soft < 1.5 else SPACING_MAINTAIN_M
        return InstinctOutput(
            path=_swerve_path(N_DOTS, spacing, side * 0.85),
            drive="crawl",
            confidence=0.82,
            context="offroad",
        )

    async def infer(self, input: InstinctInput) -> InstinctOutput:
        action = getattr(input.mission, "action", None)
        if action is not None and not self._action_warned:
            self._action_warned = True
            _log.warning(
                "LearnedInstinct ignores drive action %r (HUD actions are placeholder-only)",
                action,
            )
        handled = self._handle_hard_obstacle(input)
        if handled is not None:
            return handled
        soft = self._handle_soft_obstacle(input)
        if soft is not None:
            return soft

        if not self._ready or self._session is None:
            return self._fallback_output(input)

        # ONNX run + image preprocess are blocking CPU work — off the event
        # loop so fleet ticks and WS traffic don't stall behind inference.
        # InferenceSession.run is thread-safe; one session is shared fleet-wide.
        return await asyncio.to_thread(self._infer_model, input)

    def _infer_model(self, input: InstinctInput) -> InstinctOutput:
        """Synchronous model path — preprocess + ONNX + decode. Runs on a
        worker thread; touches only locals and read-only session state."""
        img = preprocess_image(input.observation.image)
        feats = state_features(
            input.observation,
            pose=input.pose,
            goal=mission_goal(input.mission),
            guide=input.guide,
        )
        # Checkpoints with a different state width get truncated / zero-padded
        feats = (feats + [0.0] * self._state_dim)[: self._state_dim]
        state = np.asarray([feats], dtype=np.float32)

        feed = {self._input_img: img}
        if self._input_state is not None:
            feed[self._input_state] = state
        try:
            outs = self._session.run(None, feed)
        except Exception:
            if not self._infer_warned:
                self._infer_warned = True
                _log.warning("Instinct ONNX inference failed; stub fallback", exc_info=True)
            return self._fallback_output(input)

        if len(outs) < 2:
            return self._fallback_output(input)
        path_flat = np.asarray(outs[0]).reshape(-1)
        drive_logits = np.asarray(outs[1]).reshape(-1)
        if not np.isfinite(path_flat).all() or not np.isfinite(drive_logits).all():
            return self._fallback_output(input)
        stride = self._dot_dim if path_flat.size >= N_DOTS * self._dot_dim else 2
        if path_flat.size < N_DOTS * stride:
            return self._fallback_output(input)
        path: list[PathDot] = []
        for i in range(N_DOTS):
            path.append(
                PathDot(
                    x=float(path_flat[stride * i]),
                    y=float(path_flat[stride * i + 1]),
                    t=0.1 * (i + 1),
                )
            )
        # Sanity: if model collapses, fall back
        if not any(abs(d.x) > 1e-3 or abs(d.y) > 1e-3 for d in path):
            return self._fallback_output(input)
        path = forwardize_path(path)
        if self._state_dim < STATE_DIM and input.guide and should_blend_guide(input.observation):
            path = apply_soft_nav(path, input.guide)

        di = int(np.argmax(drive_logits)) if drive_logits.size else 1
        di = max(0, min(len(DRIVE_LABELS) - 1, di))
        drive = DRIVE_LABELS[di]
        # Softmax confidence (not sigmoid of max logit — that saturates at 0.95)
        if drive_logits.size:
            e = np.exp(drive_logits - float(np.max(drive_logits)))
            probs = e / max(float(e.sum()), 1e-9)
            conf = float(probs[di])
        else:
            conf = 0.5
        conf = max(0.35, min(0.95, conf))

        # v0: never latch STOP. Idle demo frames taught "vx=0 → stop forever".
        # Hard stops stay with Canopy (estop / Stop button).
        if drive == "stop":
            drive = "crawl"
            conf = min(conf, 0.7)

        return InstinctOutput(path=path, drive=drive, confidence=conf, context="offroad")  # type: ignore[arg-type]
