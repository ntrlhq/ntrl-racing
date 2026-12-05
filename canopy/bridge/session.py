"""Live NTRL Racing session driven by the ego sim WebSocket commands."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from canopy.bridge.protocol import scene_sync_payload, state_payload
from canopy.control.pure_pursuit import PurePursuitController
from canopy.embodiment.sim import SimEmbodiment
from canopy.instinct.factory import create_instinct
from canopy.instinct.learned import LearnedInstinct, ego_goal
from canopy.instinct.teacher import teacher_path_from_teleop
from canopy.log.demo import InstinctDemoLogger
from canopy.perceive import apply_world_to_observation, create_perception
from canopy.perceive.frames import EgoFrameBusy, decode_ego_frame_async
from canopy.perceive.stub import StubWorldModel
from canopy.runtime.config import load_yaml
from canopy.safety.policy import SafetyPolicy
from canopy.sense.camera import render_ego_camera
from canopy.sense.lidar import scan_forward
from canopy.telemetry import EgoSample, TelemetryFrame, TelemetryLog
from canopy.types import (
    ActuatorCommand,
    DriveAction,
    DriveMode,
    EmbodimentLimits,
    IdleMission,
    InstinctInput,
    InstinctOutput,
    Observation,
    PathDot,
    Pose,
    RoamMission,
    SummonMission,
    WorldModel,
)
from sim.lap import LapTracker
from sim.scene_loader import (
    NpcState,
    PedestrianState,
    SceneWorld,
    npc_obstacles,
    parse_scene,
    pedestrian_obstacles,
    seed_npc_rng,
    step_npcs,
    step_pedestrians,
)
from sim.trackgen import TRACK_KINDS, generate_track_doc
from canopy.train.auto_eval import (
    AutoTrainState,
    EpisodeScore,
    PilotCurriculumState,
    buffer_sample_from_instinct,
    sample_summon_goal,
)
from sim.world import Obstacle, SimWorld, world_from_config

REPO_ROOT = Path(__file__).resolve().parents[2]
PLATFORM_CONFIGS = {
    "ugv": REPO_ROOT / "configs" / "racing.yaml",
}
DEFAULT_CONFIG = PLATFORM_CONFIGS["ugv"]
SUMMON_ARRIVE_M = 1.2
MAX_UGVS = 6
UGV_PALETTE = (
    "#ffd23f",  # P1 ego — gold
    "#38bdf8",  # P2 — sky cyan
    "#fb7185",  # P3 — coral rose
    "#a78bfa",  # P4 — violet
    "#34d399",  # P5 — emerald
    "#fb923c",  # P6 — tangerine
)


@dataclass
class RivalUGV:
    """An autonomous rival UGV sharing the same track & LearnedInstinct ONNX."""

    id: str
    color: str
    world: SimWorld
    embodiment: SimEmbodiment
    controller: PurePursuitController
    safety: SafetyPolicy
    lap_tracker: LapTracker | None = None
    laps_done: int = 0
    last_lap: float | None = None
    best_lap: float | None = None
    last_instinct: InstinctOutput | None = None
    next_instinct_t: float = 0.0
    _last_full_obs: Any = None
    next_range_t: float = 0.0


@dataclass
class LiveSession:
    platform: str = "ugv"
    config: dict = field(default_factory=dict)
    world: SimWorld | None = None
    embodiment: SimEmbodiment | None = None
    instinct: Any = None
    safety: SafetyPolicy | None = None
    controller: PurePursuitController | None = None
    limits: EmbodimentLimits | None = None
    scene: SceneWorld | None = None
    npcs: list[NpcState] = field(default_factory=list)
    pedestrians: list[PedestrianState] = field(default_factory=list)
    telemetry: TelemetryLog = field(default_factory=TelemetryLog)
    events: list[dict[str, str]] = field(default_factory=list)
    mode: DriveMode = "idle"
    driving: bool = False
    instinct_ticks: int = 0
    last_inference_t: float | None = None
    pending_action: DriveAction | None = None
    summon_waypoints: list[Pose] = field(default_factory=list)
    arrived: bool = False
    last_instinct: InstinctOutput | None = None
    sim_t: float = 0.0
    dt: float = 0.02
    sim_speed_factor: float = 1.0
    sim_speed_ratio: float = 0.0
    _speed_budget: float = 0.0
    _speed_generation: int = 0
    _speed_wall_seconds: float = 0.0
    _speed_sim_seconds: float = 0.0
    instinct_period: float = 0.1
    next_instinct_t: float = 0.0
    reverse_active: bool = False
    # Pilot teleop: throttle/steer in [-1, 1]
    teleop_throttle: float = 0.0
    teleop_steer: float = 0.0
    last_cmd: ActuatorCommand = field(default_factory=ActuatorCommand)
    last_observation_ranges: dict[str, float | None] = field(default_factory=dict)
    next_range_t: float = 0.0
    _last_full_obs: Any = None
    has_ego_frame: bool = False
    last_ego_image: Any = None  # optional HxWx3 uint8 when JPEG decode works
    last_ego_frame_t: float = -1e9  # sim_t of last successfully decoded frame
    perception: Any = None
    last_world: WorldModel = field(default_factory=WorldModel)
    last_world_t: float = -1e9  # sim_t when last_world was produced
    _perc_warned: bool = field(default=False, repr=False)
    # estop flag file — polled like the headless loop does
    estop_path: Path = field(default_factory=lambda: REPO_ROOT / ".canopy_estop")
    next_estop_check_t: float = 0.0
    prefer_vision: bool = True
    perception_period: float = 0.2  # 5 Hz — do not run CV every control tick
    next_perception_t: float = 0.0
    ego_decode_max_w: int = 160
    demo_logger: InstinctDemoLogger | None = None
    auto_demo_logger: InstinctDemoLogger | None = None
    demo_period: float = 0.2
    next_demo_t: float = 0.0
    instinct_force: str = "instinct"
    instinct_sense: str = "camera"
    auto_train: AutoTrainState = field(default_factory=AutoTrainState)
    pilot_curriculum: PilotCurriculumState = field(default_factory=PilotCurriculumState)
    _auto_rng: Any = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _retrain_task: asyncio.Task | None = field(default=None, repr=False)
    _perc_task: asyncio.Task | None = field(default=None, repr=False)
    pending_scene_sync: dict[str, Any] | None = None
    last_scene_sync: dict[str, Any] | None = None
    guide_path: list[dict[str, float]] = field(default_factory=list)
    _guide_from: tuple[float, float] | None = None
    next_guide_t: float = 0.0
    # Racing: lap scoring when the installed scene carries a `lap` block
    lap_tracker: LapTracker | None = None
    ego_laps_done: int = 0
    last_lap: float | None = None
    best_lap: float | None = None
    # Multi-UGV racing fleet (1 = ego only, up to MAX_UGVS)
    ugv_count: int = 1
    rivals: list[RivalUGV] = field(default_factory=list)

    @property
    def summon_goal(self) -> Pose | None:
        return self.summon_waypoints[0] if self.summon_waypoints else None

    @summon_goal.setter
    def summon_goal(self, value: Pose | None) -> None:
        if value is None:
            self.summon_waypoints = []
        else:
            self.summon_waypoints = [value]

    async def _load_profile(self) -> None:
        self.config = load_yaml(PLATFORM_CONFIGS[self.platform])
        self.dt = 1.0 / float(self.config.get("runtime", {}).get("control_hz", 30))
        self.instinct_period = 1.0 / float(self.config.get("instinct", {}).get("rate_hz", 10))
        self.instinct = create_instinct(self.config.get("instinct", {}))
        await self.instinct.init(self.config.get("instinct", {}))
        perc_cfg = self.config.get("perception", {})
        self.prefer_vision = bool(perc_cfg.get("use_for_instinct", True))
        self.perception_period = 1.0 / max(0.5, float(perc_cfg.get("rate_hz", 5)))
        self.ego_decode_max_w = int(perc_cfg.get("ego_decode_max_w", 160))
        self.next_perception_t = 0.0
        self.perception = create_perception(perc_cfg)
        await self.perception.init(perc_cfg)

        log_cfg = self.config.get("log", {})
        if self.demo_logger is not None:
            self.demo_logger.close()
            self.demo_logger = None
        if bool(log_cfg.get("instinct_demo", False)):
            tmpl = str(log_cfg.get("instinct_demo_path", "logs/instinct_demo_{timestamp}.jsonl"))
            if not Path(tmpl).is_absolute():
                tmpl = str(REPO_ROOT / tmpl)
            self.demo_logger = InstinctDemoLogger(tmpl)
            self.demo_period = 1.0 / max(0.5, float(log_cfg.get("instinct_demo_hz", 5)))
            self.next_demo_t = 0.0
        self.safety = SafetyPolicy(self.config.get("safety", {}))
        self.controller = PurePursuitController(
            {
                **self.config.get("control", {}),
                "speeds": {
                    key: value * self.config.get("control", {}).get("speed_scale", 1.0)
                    for key, value in self.config.get("control", {}).get("speeds", {}).items()
                },
                "max_speed": self.config["max_speed"],
                "wheelbase": self.config["wheelbase"],
                "min_turn_radius": self.config.get("min_turn_radius", 3.0),
            }
        )
        self.limits = EmbodimentLimits(
            max_speed=float(self.config["max_speed"]),
            max_accel=float(self.config["max_accel"]),
            wheelbase=float(self.config["wheelbase"]),
            min_turn_radius=float(self.config["min_turn_radius"]),
        )

    async def start(self, scene_name: str = "procedural") -> None:
        await self._load_profile()
        await self.load_scene_name(scene_name)

    async def load_scene_name(self, name: str) -> None:
        """Load `scenes/{name}.json`, else fall back to procedural."""
        name = (name or "procedural").strip()
        scene: SceneWorld | None = None
        if name not in ("", "procedural", "wilds", "generated"):
            safe = Path(name).name  # name selects a file, never a path
            for cand in (
                REPO_ROOT / "scenes" / f"{safe}.json",
            ):
                if cand.is_file():
                    try:
                        scene = parse_scene(
                            json.loads(cand.read_text(encoding="utf-8"))
                        )
                    except (
                        OSError,
                        json.JSONDecodeError,
                        KeyError,
                        TypeError,
                        ValueError,
                    ) as exc:
                        self._emit_event("error", f"scene {safe!r} failed: {exc}")
                        scene = None
                    break
        if scene is None:
            self.generate_and_install(pending=False)
            return
        self.apply_scene(scene)

    def _install_scene(
        self,
        scene: SceneWorld,
        *,
        reset_time: bool = False,
    ) -> None:
        """Swap the physics world without cancelling auto-train / curriculum."""
        self.scene = scene
        seed_npc_rng(scene.worldgen_seed)
        self.npcs = list(scene.npcs)
        self.pedestrians = list(getattr(scene, "pedestrians", []) or [])
        raw_lap = (scene.raw or {}).get("lap")
        self.lap_tracker = LapTracker.from_dict(raw_lap) if isinstance(raw_lap, dict) else None
        self.ego_laps_done = 0
        self.last_lap = None
        self.best_lap = None
        self.world = world_from_config(
            self.config,
            size=scene.size,
            obstacles=list(scene.obstacles),
            pose=scene.ego_spawn,
            dynamic_obstacles=[
                *npc_obstacles(self.npcs),
                *pedestrian_obstacles(self.pedestrians),
            ],
        )
        self.embodiment = SimEmbodiment(world=self.world)
        self.embodiment._dt = self.dt
        self.instinct.set_lanes(scene.lanes)
        self.arrived = False
        self.telemetry.clear()
        self.next_instinct_t = 0.0
        self.last_instinct = None
        self._last_full_obs = None
        self.next_range_t = 0.0
        # Stale perception/camera from the previous world must not leak in
        self.last_world = WorldModel()
        self.last_world_t = -1e9
        self.last_ego_image = None
        self.has_ego_frame = False
        self.guide_path = []
        self._guide_from = None
        self.next_guide_t = 0.0
        if reset_time:
            self.sim_t = 0.0
        self._spawn_rivals()

    def set_ugv_count(self, count: int) -> int:
        """Set total number of autonomous UGVs on track (1..MAX_UGVS) and grid-spawn them."""
        self.ugv_count = max(1, min(MAX_UGVS, int(count)))
        if self.scene is not None:
            self._spawn_rivals()
        return self.ugv_count

    def _grid_pose(self, slot: int) -> Pose:
        """Staggered F1 starting grid pose behind start/finish for rival slot >= 1."""
        assert self.scene is not None
        if self.lap_tracker is not None and len(self.lap_tracker._pts) >= 4:
            pts = self.lap_tracker._pts
            n = len(pts)
            # Walk backward along closed centerline from start/finish (index 0)
            target_back = 3.4 * slot
            acc = 0.0
            idx = 0
            for _ in range(n):
                prev_i = (idx - 1) % n
                seg = math.hypot(pts[idx][0] - pts[prev_i][0], pts[idx][1] - pts[prev_i][1])
                if acc + seg >= target_back:
                    frac = (target_back - acc) / max(seg, 1e-6)
                    bx = pts[idx][0] + frac * (pts[prev_i][0] - pts[idx][0])
                    by = pts[idx][1] + frac * (pts[prev_i][1] - pts[idx][1])
                    tx = pts[idx][0] - pts[prev_i][0]
                    ty = pts[idx][1] - pts[prev_i][1]
                    th = math.atan2(ty, tx)
                    break
                acc += seg
                idx = prev_i
            else:
                bx, by = pts[0]
                th = self.scene.ego_spawn.theta
            # Alternate left/right of centerline so cars launch side-by-side cleanly
            lat_mag = min(0.95, max(0.0, self.lap_tracker.half_width - 1.25))
            lat = lat_mag if (slot % 2 == 1) else -lat_mag
            nx, ny = -math.sin(th), math.cos(th)
            cx, cy = bx + nx * lat, by + ny * lat
            # Fall back to centerline if lateral offset is too close to an edge obstacle
            for ob in self.scene.obstacles:
                if math.hypot(cx - ob.center[0], cy - ob.center[1]) < ob.radius + 0.65:
                    cx, cy = bx, by
                    break
            return Pose(cx, cy, th)

        # Non-circuit work site: staggered formation behind ego spawn
        sp = self.scene.ego_spawn
        row = (slot + 1) // 2
        side = 1.0 if (slot % 2 == 1) else -1.0
        c, s = math.cos(sp.theta), math.sin(sp.theta)
        dx = -2.4 * row
        dy = 1.8 * side
        w, h = self.scene.size
        gx = max(2.0, min(w - 2.0, sp.x + c * dx - s * dy))
        gy = max(2.0, min(h - 2.0, sp.y + s * dx + c * dy))
        return Pose(gx, gy, sp.theta)

    def _spawn_rivals(self) -> None:
        self.rivals = []
        if self.scene is None or self.ugv_count <= 1:
            return
        raw_lap = (self.scene.raw or {}).get("lap")
        base_dyn = [
            *npc_obstacles(self.npcs),
            *pedestrian_obstacles(self.pedestrians),
        ]
        for slot in range(1, self.ugv_count):
            pose = self._grid_pose(slot)
            w = world_from_config(
                self.config,
                size=self.scene.size,
                obstacles=list(self.scene.obstacles),
                pose=pose,
                dynamic_obstacles=list(base_dyn),
            )
            emb = SimEmbodiment(world=w)
            emb._dt = self.dt
            ctrl = PurePursuitController(
                {
                    **self.config.get("control", {}),
                    "speeds": {
                        key: value * self.config.get("control", {}).get("speed_scale", 1.0)
                        for key, value in self.config.get("control", {}).get("speeds", {}).items()
                    },
                    "max_speed": self.config["max_speed"],
                    "wheelbase": self.config["wheelbase"],
                    "min_turn_radius": self.config.get("min_turn_radius", 3.0),
                }
            )
            saf = SafetyPolicy(self.config.get("safety", {}))
            lt = LapTracker.from_dict(raw_lap) if isinstance(raw_lap, dict) else None
            if lt is not None:
                lt.update(pose.x, pose.y, self.sim_t)
            color = UGV_PALETTE[slot % len(UGV_PALETTE)]
            self.rivals.append(
                RivalUGV(
                    id=f"ugv_{slot + 1}",
                    color=color,
                    world=w,
                    embodiment=emb,
                    controller=ctrl,
                    safety=saf,
                    lap_tracker=lt,
                    next_instinct_t=self.sim_t + 0.02 * slot,
                )
            )

    def apply_scene(self, scene: SceneWorld) -> None:
        if self.auto_train.active:
            self.stop_auto_train()
        if self.pilot_curriculum.active:
            self.stop_pilot_curriculum()
        self._install_scene(scene, reset_time=True)
        self._store_scene_sync(scene, pending=False)
        # Full load: goal comes from the document.
        self._apply_summon_from_scene(scene, clear_if_missing=True)

    def apply_scene_dict(self, data: dict[str, Any]) -> None:
        scene = parse_scene(data)
        if self.scene is not None:
            if scene.heightmap is None:
                scene.heightmap = self.scene.heightmap
            if scene.environment is None:
                scene.environment = self.scene.environment
            if scene.worldgen_seed is None:
                scene.worldgen_seed = self.scene.worldgen_seed
        if scene.heightmap or scene.environment:
            from sim.worldgen import embed_terrain

            scene.raw = embed_terrain(
                scene.raw or data,
                heightmap=scene.heightmap,
                environment=scene.environment,
                seed=scene.worldgen_seed,
            )
        if self.auto_train.active:
            self.stop_auto_train()
        if self.pilot_curriculum.active:
            self.stop_pilot_curriculum()
        self._install_scene(scene, reset_time=True)
        self._store_scene_sync(scene, pending=False)
        # Local JSON edits clone the SceneDoc; restore a document goal if
        # present but do not wipe a click-placed summon marker.
        self._apply_summon_from_scene(scene, clear_if_missing=False)

    def _apply_summon_from_scene(self, scene: SceneWorld, *, clear_if_missing: bool) -> None:
        raw = scene.raw or {}
        raw_goals = raw.get("summon_goals")
        if isinstance(raw_goals, list):
            wps: list[Pose] = []
            for g in raw_goals:
                if not isinstance(g, dict) or "x" not in g or "y" not in g:
                    continue
                try:
                    wp = Pose(
                        x=float(g["x"]),
                        y=float(g["y"]),
                        theta=float(g.get("theta", 0.0)),
                    )
                except (TypeError, ValueError):
                    continue
                if not (
                    math.isfinite(wp.x)
                    and math.isfinite(wp.y)
                    and math.isfinite(wp.theta)
                ):
                    continue
                wps.append(wp)
            if wps:
                self.summon_waypoints = wps
                return
        raw_goal = raw.get("summon_goal")
        if isinstance(raw_goal, dict) and "x" in raw_goal and "y" in raw_goal:
            try:
                goal = Pose(
                    x=float(raw_goal["x"]),
                    y=float(raw_goal["y"]),
                    theta=float(raw_goal.get("theta", 0.0)),
                )
            except (TypeError, ValueError):
                goal = None
            if goal is not None and math.isfinite(goal.x) and math.isfinite(goal.y):
                self.summon_goal = goal
                return
        if clear_if_missing:
            self.summon_goal = None

    def _store_scene_sync(self, scene: SceneWorld, *, pending: bool) -> None:
        if not scene.heightmap and not scene.raw:
            self.last_scene_sync = None
            self.pending_scene_sync = None
            return
        from sim.worldgen import embed_terrain

        raw = embed_terrain(
            scene.raw or {},
            heightmap=scene.heightmap,
            environment=scene.environment,
            seed=scene.worldgen_seed,
        )
        scene.raw = raw
        payload = scene_sync_payload(
            scene=raw,
            heightmap=scene.heightmap,
            environment=scene.environment,
            seed=scene.worldgen_seed,
        )
        self.last_scene_sync = payload
        self.pending_scene_sync = payload if pending else None

    def generate_and_install(
        self,
        seed: int | None = None,
        *,
        size: tuple[float, float] | None = None,
        pending: bool = True,
    ) -> dict[str, Any]:
        """Procedural off-road world. Does not cancel auto-train.

        ``pending=True`` queues a ``scene_sync`` for the broadcast loop (auto-train
        episode swaps). Direct ``generate_world`` WebSocket handlers send the
        payload themselves and should pass ``pending=False`` so the client does
        not apply the same world twice.
        """
        from sim.worldgen import generate_world

        if seed is None:
            import random

            rng = self._auto_rng or random.Random()
            seed = int(rng.randrange(1, 2_147_483_646))
        gw = generate_world(int(seed), size=size) if size else generate_world(int(seed))
        scene = parse_scene(gw.scene)
        scene.heightmap = scene.heightmap or gw.heightmap.to_dict()
        scene.environment = scene.environment or gw.environment.to_dict()
        scene.worldgen_seed = scene.worldgen_seed if scene.worldgen_seed is not None else gw.seed
        scene.raw = gw.scene
        self._install_scene(scene, reset_time=False)
        self._store_scene_sync(scene, pending=pending)
        self._apply_summon_from_scene(scene, clear_if_missing=True)
        assert self.last_scene_sync is not None
        return self.last_scene_sync

    def generate_track(
        self,
        seed: int | None = None,
        kind: str = "oval",
        *,
        pending: bool = True,
    ) -> dict[str, Any]:
        """Install a seeded racing circuit (sim/trackgen.py) as the live scene."""
        if kind not in TRACK_KINDS:
            raise ValueError(f"unknown track kind {kind!r}; choose from {TRACK_KINDS}")
        if seed is None:
            import random

            rng = self._auto_rng or random.Random()
            seed = int(rng.randrange(1, 2_147_483_646))
        doc = generate_track_doc(int(seed), kind)
        scene = parse_scene(doc)
        self._install_scene(scene, reset_time=False)
        self._store_scene_sync(scene, pending=pending)
        if scene.raw and scene.raw.get("lap"):
            # Racing: no summon point at all — roam with the racing line as the
            # only guidance. (Headless eval scenarios keep the far carrot.)
            self.summon_waypoints = []
            if self.mode in ("idle", "roam", "summon"):
                self.mode = "roam"
        else:
            self._apply_summon_from_scene(scene, clear_if_missing=True)
            if self.mode in ("idle", "roam"):
                self.mode = "summon"
        assert self.last_scene_sync is not None
        return self.last_scene_sync

    def pop_scene_sync(self) -> dict[str, Any] | None:
        msg = self.pending_scene_sync
        self.pending_scene_sync = None
        return msg

    def scene_sync_payload(self) -> dict[str, Any] | None:
        return self.last_scene_sync

    def _emit_event(self, name: str, detail: str) -> None:
        self.events.append({"name": name, "detail": detail})
        if len(self.events) > 64:
            del self.events[:-64]

    def pop_events(self) -> list[dict[str, str]]:
        events = list(self.events)
        self.events.clear()
        return events

    def set_mode(self, mode: DriveMode) -> None:
        if self.auto_train.active and mode != "summon":
            self.stop_auto_train()
        if self.pilot_curriculum.active and mode != "pilot":
            self.stop_pilot_curriculum()
        self.mode = mode
        self.arrived = False
        # Keep curriculum goal while piloting; clear otherwise (unless summon)
        if mode != "summon" and not self.pilot_curriculum.active:
            self.summon_goal = None
        if mode == "pilot":
            self.teleop_throttle = 0.0
            self.teleop_steer = 0.0

    async def set_platform(self, platform: str, *, rebuild_world: bool = True) -> None:
        if platform not in PLATFORM_CONFIGS:
            return
        if self.auto_train.active:
            self.stop_auto_train()
        if self.pilot_curriculum.active:
            self.stop_pilot_curriculum()
        self.platform = platform
        await self._load_profile()
        if rebuild_world:
            if self.scene is not None:
                self._install_scene(self.scene)
            else:
                self.generate_and_install()
        self.driving = False
        self.arrived = False
        self._emit_event("platform", platform)

    def set_driving(self, driving: bool) -> None:
        self.driving = driving

    def set_teleop(self, throttle: float, steer: float) -> None:
        throttle = max(-1.0, min(1.0, float(throttle)))
        steer = max(-1.0, min(1.0, float(steer)))
        # Zero input just releases the sticks (HUD Stop sends it after "stop");
        # only a nonzero command should grab control and enter pilot mode.
        if self.mode != "pilot" and (throttle != 0.0 or steer != 0.0):
            self.set_mode("pilot")  # also cancels auto-train (pilot ≠ summon)
        self.teleop_throttle = throttle
        self.teleop_steer = steer

    def request_stop(self) -> None:
        """UI Stop — halt motion and cancel any orphaned auto-train / curriculum."""
        if self.auto_train.active:
            self.stop_auto_train()
        if self.pilot_curriculum.active:
            self.stop_pilot_curriculum()
        self.driving = False
        # Summon keeps its waypoints so Start resumes the trip; other modes
        # hold a sticky stop so a later Start doesn't dart off on an old path.
        if self.mode not in ("pilot", "summon"):
            self.queue_action("stop_hold")
        self.teleop_throttle = 0.0
        self.teleop_steer = 0.0

    async def set_ego_frame(self, jpeg_b64: str, agent_id: str | None = None) -> None:
        """Client camera JPEG (base64) → Observation.image.

        Called outside the session lock: JPEG decode runs on a thread so
        high-rate camera frames can't stall ticks. Frames that arrive while
        decodes are already in flight are dropped; the last frame stands.
        """
        _ = agent_id  # single-vehicle sessions: no per-agent routing
        if not jpeg_b64:
            self.last_ego_image = None
            self.has_ego_frame = False
            return
        try:
            img = await decode_ego_frame_async(jpeg_b64, self.ego_decode_max_w)
        except EgoFrameBusy:
            return
        except Exception:
            img = None
        self.last_ego_image = img
        self.last_ego_frame_t = self.sim_t
        self.has_ego_frame = img is not None

    def set_summon_goal(self, x: float, y: float, *, append: bool = False) -> None:
        """User-placed Summon goal — enters Summon and cancels training."""
        if self.auto_train.active:
            # set_mode intentionally keeps auto-train for episode calls, so a
            # user goal has to stop it — otherwise it would hijack the episode.
            self.stop_auto_train()
        # set_mode clears waypoints; only needed when actually leaving a mode
        if self.mode != "summon":
            self.set_mode("summon")
        self._set_summon_goal(x, y, append=append)

    def _set_summon_goal(self, x: float, y: float, *, append: bool = False) -> None:
        """Place waypoints without mode/training side-effects (auto-train drives this)."""
        pose = Pose(x=x, y=y, theta=0.0)
        if append and self.summon_waypoints:
            last = self.summon_waypoints[-1]
            if math.hypot(pose.x - last.x, pose.y - last.y) < SUMMON_ARRIVE_M:
                return
            self.summon_waypoints.append(pose)
        else:
            self.summon_waypoints = [pose]
        self.arrived = False
        self._guide_from = None
        self.next_guide_t = 0.0

    def _place_curriculum_goal(self, x: float, y: float) -> None:
        """Show a Summon-style goal while staying in Pilot."""
        self.summon_goal = Pose(x=x, y=y, theta=0.0)
        self.arrived = False
        self._guide_from = None
        self.next_guide_t = 0.0

    def start_pilot_curriculum(
        self,
        *,
        episodes: int = 10,
        max_episode_sec: float = 40.0,
        procedural: bool = True,
    ) -> None:
        """Human Pilot drives sampled Summon goals — same distribution as auto-train."""
        import random

        if self.auto_train.active:
            self.stop_auto_train()
        cfg = self.config.get("auto_train", {})
        if procedural and "seed" not in cfg:
            self._auto_rng = random.Random()
        else:
            self._auto_rng = random.Random(int(cfg.get("seed", 0)) + 17)
        # Ensure pilot demos are recorded
        if self.demo_logger is None:
            tmpl = str(
                self.config.get("log", {}).get(
                    "instinct_demo_path", "logs/instinct_demo_{timestamp}.jsonl"
                )
            )
            if not Path(tmpl).is_absolute():
                tmpl = str(REPO_ROOT / tmpl)
            self.demo_logger = InstinctDemoLogger(tmpl)
            self.demo_period = 1.0 / max(
                0.5, float(self.config.get("log", {}).get("instinct_demo_hz", 5))
            )
        self.pilot_curriculum = PilotCurriculumState(
            active=True,
            episodes_total=max(1, int(episodes if episodes else cfg.get("episodes", 10))),
            episode_index=0,
            max_episode_sec=float(max_episode_sec or cfg.get("max_episode_sec", 40)),
            procedural=bool(procedural),
            status="starting",
        )
        self.mode = "pilot"
        self.teleop_throttle = 0.0
        self.teleop_steer = 0.0
        self.driving = True
        self._begin_pilot_curriculum_episode()

    def stop_pilot_curriculum(self) -> None:
        pc = self.pilot_curriculum
        pc.active = False
        pc.status = (
            f"stopped · {pc.successes}/{pc.successes + pc.failures} ok · "
            f"demo samples {self.demo_logger.samples if self.demo_logger else 0}"
        )
        self.summon_goal = None
        self.driving = False
        self.teleop_throttle = 0.0
        self.teleop_steer = 0.0
        if self.world is not None:
            self.world.collided = False

    def _begin_pilot_curriculum_episode(self) -> None:
        assert self.world and self.scene
        pc = self.pilot_curriculum
        if pc.episode_index >= pc.episodes_total:
            self._finish_pilot_curriculum()
            return
        if pc.procedural:
            import random

            rng = self._auto_rng or random.Random()
            seed = int(rng.randrange(1, 2_147_483_646))
            self.generate_and_install(seed)
            pc.last_seed = seed
        self.spawn_ego(curriculum_handoff=True)
        # spawn cleared pose; place goal after
        ego = self.world.pose
        goal = self._pick_summon_goal(ego)
        self._place_curriculum_goal(goal.x, goal.y)
        self.mode = "pilot"
        self.driving = True
        self.arrived = False
        pc.episode_t0 = self.sim_t
        pc.samples_episode = 0
        pc.status = (
            f"pilot goal {pc.episode_index + 1}/{pc.episodes_total} — drive there"
            + (f" seed={pc.last_seed}" if pc.last_seed is not None else "")
        )
        self.next_demo_t = self.sim_t
        self.last_instinct = None
        self.next_instinct_t = 0.0

    def _finish_pilot_curriculum_episode(self, *, success: bool, why: str) -> None:
        pc = self.pilot_curriculum
        if success:
            pc.successes += 1
            pc.status = f"pilot goal {pc.episode_index + 1}/{pc.episodes_total} OK"
        else:
            pc.failures += 1
            pc.status = f"pilot goal {pc.episode_index + 1}/{pc.episodes_total} {why}"
        pc.episode_index += 1
        # Keep teleop live between episodes so held W/A/D survive respawn
        # (client only resends on change — zeroing here stuck throttle at 0).
        if pc.episode_index >= pc.episodes_total:
            self._finish_pilot_curriculum()
        else:
            self._begin_pilot_curriculum_episode()

    def _finish_pilot_curriculum(self) -> None:
        pc = self.pilot_curriculum
        pc.active = False
        demos = self.demo_logger.samples if self.demo_logger else 0
        pc.status = (
            f"done · {pc.successes}/{pc.successes + pc.failures} ok · {demos} demo samples"
        )
        self.summon_goal = None
        self.driving = False
        self.teleop_throttle = 0.0
        self.teleop_steer = 0.0
        if self.world is not None:
            self.world.collided = False

    def set_instinct_source(self, source: str) -> str:
        """Old HUD Auto/Camera toggle. Auto overlay is gone; Instinct is always the model."""
        self.instinct_force = "instinct"
        return self.instinct_force

    def set_instinct_sense(self, sense: str) -> str:
        """Instinct always sees ego RGB. Forward lidar is a range helper, not a sense switch."""
        _ = sense
        self.instinct_sense = "camera"
        return self.instinct_sense

    async def _run_perception(self, obs: Observation) -> None:
        if self.perception is None:
            return
        try:
            world = await self.perception.process(obs)
        except Exception:
            if not self._perc_warned:
                self._perc_warned = True
                import logging

                logging.getLogger(__name__).warning(
                    "perception provider failed", exc_info=True
                )
            return
        self.last_world = world
        self.last_world_t = self.sim_t

    def start_auto_train(
        self,
        *,
        episodes: int = 10,
        max_episode_sec: float = 40.0,
        save_successes: bool = True,
        retrain_after: bool = False,
        force_source: str = "instinct",  # ignored; old HUD Auto teacher
        procedural: bool = True,
    ) -> None:
        """Begin Summon auto-eval. Instinct drives; its path is the BC label."""
        _ = force_source
        import random

        if self.pilot_curriculum.active:
            self.stop_pilot_curriculum()
        cfg = self.config.get("auto_train", {})
        if procedural and "seed" not in cfg:
            self._auto_rng = random.Random()
        else:
            self._auto_rng = random.Random(int(cfg.get("seed", 0)))
        self.auto_train = AutoTrainState(
            active=True,
            episodes_total=max(1, int(episodes if episodes else cfg.get("episodes", 10))),
            episode_index=0,
            max_episode_sec=float(max_episode_sec or cfg.get("max_episode_sec", 40)),
            save_successes=bool(
                save_successes if save_successes is not None else cfg.get("save_successes", True)
            ),
            retrain_after=bool(
                retrain_after if retrain_after is not None else cfg.get("retrain_after", False)
            ),
            force_source="instinct",
            procedural=bool(procedural),
            status="starting",
        )
        # Dedicated auto-train demo file (successes only)
        if self.auto_train.save_successes:
            if self.auto_demo_logger is not None:
                self.auto_demo_logger.close()
            tmpl = str(
                self.config.get("log", {}).get(
                    "instinct_demo_path", "logs/instinct_demo_{timestamp}.jsonl"
                )
            ).replace("instinct_demo_", "instinct_auto_")
            if not Path(tmpl).is_absolute():
                tmpl = str(REPO_ROOT / tmpl)
            self.auto_demo_logger = InstinctDemoLogger(tmpl)
            self.demo_period = 1.0 / max(
                0.5, float(self.config.get("log", {}).get("instinct_demo_hz", 5))
            )
        self._begin_auto_episode()

    def stop_auto_train(self) -> None:
        at = self.auto_train
        at.active = False
        at.status = (
            f"stopped · {at.successes}/{at.successes + at.failures} ok · "
            f"{at.saved_samples} samples"
        )
        at.buffer.clear()
        self.driving = False

    def _pick_summon_goal(self, ego: Pose) -> Pose:
        assert self.scene
        raw_goal = (self.scene.raw or {}).get("summon_goal")
        if isinstance(raw_goal, dict) and "x" in raw_goal and "y" in raw_goal:
            return Pose(
                x=float(raw_goal["x"]),
                y=float(raw_goal["y"]),
                theta=float(raw_goal.get("theta", 0.0)),
            )
        name = self.scene.name
        if name.startswith("wilds_"):
            name = None
        return sample_summon_goal(
            self.scene.lanes,
            ego,
            rng=self._auto_rng,
            scene_name=name,
            obstacles=self.scene.obstacles,
            world_size=self.scene.size,
        )

    def _begin_auto_episode(self) -> None:
        assert self.world and self.scene
        at = self.auto_train
        if at.episode_index >= at.episodes_total:
            self._finish_auto_train()
            return
        if at.procedural:
            import random

            rng = self._auto_rng or random.Random()
            seed = int(rng.randrange(1, 2_147_483_646))
            self.generate_and_install(seed)
            at.last_seed = seed
        self.spawn_ego()
        ego = self.world.pose
        goal = self._pick_summon_goal(ego)
        self.set_mode("summon")
        self._set_summon_goal(goal.x, goal.y)
        self.driving = True
        self.arrived = False
        at.episode_t0 = self.sim_t
        at.episode_collided = False
        at.soft_near_hits = 0
        at.path_len_m = 0.0
        at.last_pose = Pose(x=ego.x, y=ego.y, theta=ego.theta)
        at.buffer.clear()
        seed_bit = f" seed={at.last_seed}" if at.last_seed is not None else ""
        at.status = f"episode {at.episode_index + 1}/{at.episodes_total}{seed_bit}"
        self.next_demo_t = self.sim_t
        self.last_instinct = None
        self.next_instinct_t = 0.0

    def _finish_auto_episode(self, *, timed_out: bool) -> None:
        at = self.auto_train
        assert self.world
        score = EpisodeScore(
            arrived=self.arrived and not at.episode_collided,
            collided=at.episode_collided,
            timed_out=timed_out and not self.arrived,
            duration_sec=max(0.0, self.sim_t - at.episode_t0),
            path_len_m=at.path_len_m,
            soft_near_hits=at.soft_near_hits,
            samples_buffered=len(at.buffer),
        )
        # Require a real success
        if at.episode_collided:
            score.arrived = False
        at.last_score = score
        if score.success:
            at.successes += 1
            if at.save_successes and self.auto_demo_logger is not None:
                for row in at.buffer:
                    if not row.get("teacher_path") or len(row["teacher_path"]) < 5:
                        continue
                    xs = [p["x"] for p in row["teacher_path"]]
                    if sum(xs) / max(len(xs), 1) < 0.0:
                        continue
                    self.auto_demo_logger.write_row(row)
                    at.saved_samples += 1
            at.status = (
                f"episode {at.episode_index + 1}/{at.episodes_total} OK "
                f"(r={score.reward:.2f})"
            )
        else:
            at.failures += 1
            why = "crash" if score.collided else ("timeout" if score.timed_out else "fail")
            at.status = f"episode {at.episode_index + 1}/{at.episodes_total} {why}"
        at.buffer.clear()
        at.episode_index += 1
        self.driving = False
        if at.episode_index >= at.episodes_total:
            self._finish_auto_train()
        else:
            self._begin_auto_episode()

    def _finish_auto_train(self) -> None:
        at = self.auto_train
        at.active = False
        at.status = (
            f"done · {at.successes}/{at.successes + at.failures} ok · "
            f"{at.saved_samples} samples saved"
        )
        self.driving = False
        if at.retrain_after and at.saved_samples >= 20:
            at.retrain_message = "retraining…"
            at.status += " · retraining…"
            self._schedule_auto_retrain()

    def _schedule_auto_retrain(self) -> None:
        """Kick off fine-tune off the event loop so ticks keep running."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.auto_train.retrain_message = self._run_auto_retrain_blocking()
            if self.auto_train.retrain_message:
                self.auto_train.status = (
                    f"done · {self.auto_train.successes}/"
                    f"{self.auto_train.successes + self.auto_train.failures} ok · "
                    f"{self.auto_train.saved_samples} samples saved · "
                    f"{self.auto_train.retrain_message}"
                )
            return
        if self._retrain_task is not None and not self._retrain_task.done():
            return
        self._retrain_task = loop.create_task(self._run_auto_retrain_async())

    async def _run_auto_retrain_async(self) -> None:
        # Capture the run's state first — a new auto-train swaps
        # self.auto_train and must not get this run's result stamped on it.
        at = self.auto_train
        msg = await asyncio.to_thread(self._run_auto_retrain_blocking)
        if at is not self.auto_train:
            return
        at.retrain_message = msg
        base = (
            f"done · {at.successes}/{at.successes + at.failures} ok · "
            f"{at.saved_samples} samples saved"
        )
        at.status = f"{base} · {msg}" if msg else base

    def _run_auto_retrain_blocking(self) -> str:
        """Fine-tune Instinct on demo JSONL (pilot + auto). Restart to load weights."""
        import subprocess
        import sys

        script = REPO_ROOT / "scripts" / "train_instinct.py"
        if not script.is_file():
            return "retrain skipped (no script)"
        out = REPO_ROOT / "models" / "instinct_v0.onnx"
        cmd = [
            sys.executable,
            str(script),
            "--data",
            str(REPO_ROOT / "logs" / "instinct_demo_*.jsonl"),
            str(REPO_ROOT / "logs" / "instinct_auto_*.jsonl"),
            "--out",
            str(out),
            "--epochs",
            "25",
            "--batch",
            "32",
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=600,
            )
            if proc.returncode != 0:
                return f"retrain failed: {(proc.stderr or proc.stdout)[-200:]}"
            return "retrained — restart the bridge to load"
        except Exception as exc:
            return f"retrain error: {exc}"

    def queue_action(self, action: DriveAction) -> None:
        # set_mode cancels auto-train / curriculum and clears summon
        self.set_mode("roam")
        self.pending_action = action
        if action == "resume":
            self.reverse_active = False
        elif action == "reverse":
            self.reverse_active = True  # telemetry only; motion from path dots
        else:
            self.reverse_active = False

    def spawn_ego(self, *, curriculum_handoff: bool = False) -> None:
        if self.scene and self.world:
            self.world.set_pose(self.scene.ego_spawn)
            self.arrived = False
            if not curriculum_handoff:
                self.summon_goal = None
            reset_episode = getattr(self.instinct, "reset_episode", None)
            if callable(reset_episode):
                reset_episode()
            self.last_instinct = None
            self.reverse_active = False
            self._last_full_obs = None
            self.next_range_t = 0.0
            # UI reset mid-curriculum → new goal from spawn
            if self.pilot_curriculum.active and not curriculum_handoff:
                ego = self.world.pose
                goal = self._pick_summon_goal(ego)
                self._place_curriculum_goal(goal.x, goal.y)
                self.pilot_curriculum.episode_t0 = self.sim_t
                self.pilot_curriculum.status = (
                    f"pilot goal {self.pilot_curriculum.episode_index + 1}/"
                    f"{self.pilot_curriculum.episodes_total} — drive there"
                )

    def set_sim_speed(self, factor: Any) -> None:
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or (isinstance(factor, float) and not math.isfinite(factor)):
            raise ValueError("factor must be a finite number")
        factor = float(max(1, min(20, factor)))
        if factor != self.sim_speed_factor:
            self.sim_speed_factor = factor
            self.sim_speed_ratio = 0.0
            self._speed_budget = self._speed_wall_seconds = self._speed_sim_seconds = 0.0
            self._speed_generation += 1

    def record_sim_speed(self, wall_seconds: float, sim_seconds: float) -> None:
        self._speed_wall_seconds += wall_seconds
        self._speed_sim_seconds += sim_seconds
        if self._speed_wall_seconds >= 0.5:
            self.sim_speed_ratio = self._speed_sim_seconds / self._speed_wall_seconds
            self._speed_wall_seconds = self._speed_sim_seconds = 0.0

    async def tick_wall(self) -> tuple[dict[str, Any], float]:
        self._speed_budget += self.sim_speed_factor
        steps = int(self._speed_budget)
        self._speed_budget -= steps
        generation = self._speed_generation
        advanced = 0.0
        for _ in range(steps):
            state = await self.tick()
            advanced += self.dt
            await asyncio.sleep(0)
            if generation != self._speed_generation:
                break
        return state, advanced

    async def tick(self) -> dict[str, Any]:
        async with self._lock:
            state = await self._tick_unlocked()
            state["sim_speed"] = {"factor": self.sim_speed_factor, "ratio": self.sim_speed_ratio}
            return state

    async def _tick_unlocked(self) -> dict[str, Any]:
        assert self.world and self.embodiment and self.safety and self.controller and self.limits

        # estop flag — same kill path the headless loop polls
        if self.sim_t >= self.next_estop_check_t:
            self.next_estop_check_t = self.sim_t + 0.25
            estop = self.estop_path.exists()
            self.safety.set_software_estop(estop)
            if estop:
                self.request_stop()

        step_npcs(self.npcs, self.dt, lanes=self.scene.lanes if self.scene else [])
        walk = self.scene.walkways if self.scene else []
        step_pedestrians(self.pedestrians, self.dt, walkways=walk)
        base_dyn = [
            *npc_obstacles(self.npcs),
            *pedestrian_obstacles(self.pedestrians),
        ]
        rival_obs = [
            Obstacle(type="circle", center=(r.world.pose.x, r.world.pose.y), radius=0.42, kind="npc")
            for r in self.rivals
        ]
        self.world.dynamic_obstacles = [*base_dyn, *rival_obs]

        pose = self.embodiment.read_pose()
        if self.lap_tracker is not None:
            # Lap scoring reads the pose only; roll seamlessly into the next lap on completion
            if self.lap_tracker.update(pose.x, pose.y, self.sim_t):
                self.ego_laps_done += 1
                lap_t = self.lap_tracker.lap_t
                if lap_t is not None:
                    self.last_lap = lap_t
                    if self.best_lap is None or lap_t < self.best_lap:
                        self.best_lap = lap_t
                    self._emit_event("lap", f"UGV1 {lap_t:.2f}s")
                raw_lap = (self.scene.raw or {}).get("lap") if self.scene else None
                if isinstance(raw_lap, dict):
                    self.lap_tracker = LapTracker.from_dict(raw_lap)
                    self.lap_tracker.update(pose.x, pose.y, self.sim_t)
        reuse = self._last_full_obs if self._last_full_obs is not None and self.sim_t < self.next_range_t else None
        observation = self.embodiment.build_observation(self.sim_t, reuse=reuse)
        if reuse is None:
            self._last_full_obs = observation
            self.next_range_t = self.sim_t + self.instinct_period
        # Drop frozen ego frames — a stopped client must not feed stale video
        if (
            self.last_ego_image is not None
            and self.sim_t - self.last_ego_frame_t < 2.0
        ):
            observation.image = self.last_ego_image
        elif self.scene is not None and (
            self.last_instinct is None or self.sim_t >= self.next_instinct_t
        ):
            # Headless / pre-stream fallback: render real top-down ego camera server-side
            observation.image = render_ego_camera(
                pose,
                centerline=self.lap_tracker._pts if self.lap_tracker is not None else None,
                half_width=self.lap_tracker.half_width if self.lap_tracker is not None else 3.2,
                obstacles=self.world.obstacles,
                other_ugvs=[r.world.pose for r in self.rivals],
            )

        hm = self.scene.heightmap if self.scene else None
        lidar = scan_forward(pose, self.world.all_obstacles(), heightmap=hm)
        observation.obstacle_range_ahead = lidar.hard_ahead
        observation.obstacle_range_left = lidar.hard_left
        observation.obstacle_range_right = lidar.hard_right
        if lidar.soft_ahead is not None:
            observation.soft_range_ahead = lidar.soft_ahead
        if lidar.soft_left is not None:
            observation.soft_range_left = lidar.soft_left
        if lidar.soft_right is not None:
            observation.soft_range_right = lidar.soft_right

        run_perc = (
            self.perception is not None
            and not isinstance(self.perception, StubWorldModel)
            and observation.image is not None
            and self.sim_t >= self.next_perception_t
            and (self._perc_task is None or self._perc_task.done())
        )
        if run_perc:
            img = observation.image
            snap = replace(observation, image=None if img is None else img.copy())
            self._perc_task = asyncio.create_task(self._run_perception(snap))
            self.next_perception_t = self.sim_t + self.perception_period

        world_fresh = self.sim_t - self.last_world_t < max(
            1.0, self.perception_period * 4.0
        )
        if (
            self.prefer_vision
            and observation.image is not None
            and self.last_world.source != "stub"
            and world_fresh
        ):
            observation = apply_world_to_observation(
                observation,
                self.last_world,
                prefer_vision=True,
            )

        self.last_observation_ranges = {
            "ahead": observation.obstacle_range_ahead,
            "left": observation.obstacle_range_left,
            "right": observation.obstacle_range_right,
            "soft_ahead": observation.soft_range_ahead,
            "soft_left": observation.soft_range_left,
            "soft_right": observation.soft_range_right,
        }

        # Always refresh Instinct when driving (including pilot) so the thinking HUD stays live
        if self.driving and (self.last_instinct is None or self.sim_t >= self.next_instinct_t):
            if self.lap_tracker is not None:
                # On a circuit: roam, guided only by the racing line — no summon goal
                mission: Any = RoamMission(action=self.pending_action)
                self.pending_action = None
            elif self.mode == "summon" and self.summon_goal is not None:
                mission = SummonMission(goal=self.summon_goal, arrive_radius=SUMMON_ARRIVE_M)
            elif self.mode == "pilot" and self.pilot_curriculum.active and self.summon_goal is not None:
                # Ghost Summon path while you drive the curriculum goal
                mission = SummonMission(goal=self.summon_goal, arrive_radius=SUMMON_ARRIVE_M)
            elif self.mode == "roam":
                mission = RoamMission(action=self.pending_action)
                self.pending_action = None
            elif self.mode == "pilot":
                mission = RoamMission(action=None)
            else:
                mission = IdleMission()
            if self.lap_tracker is not None or (self.mode == "summon" and self.summon_waypoints):
                guide = self._ego_guide(pose)
            else:
                guide = []
            inn = InstinctInput(
                observation=observation,
                pose=pose,
                mission=mission,
                embodiment_limits=self.limits,
                previous_output=self.last_instinct,
                guide=guide,
            )
            self.last_instinct = await self.instinct.infer(inn)
            self.instinct_ticks += 1
            self.last_inference_t = self.sim_t
            self.next_instinct_t = self.sim_t + self.instinct_period

        if not self.driving:
            cmd = ActuatorCommand()
            self.embodiment.apply(cmd)
            self.last_cmd = cmd
            self.sim_t += self.dt
            return self._state(pose)

        if self.mode == "pilot":
            max_v = float(self.config["max_speed"])
            min_r = max(float(self.config.get("min_turn_radius", 3.0)), 0.5)
            max_kappa = 1.0 / min_r
            soften = float(self.config.get("control", {}).get("teleop_steer_speed_soften", 0.55))
            # Less yaw authority at high throttle so it doesn't spin at 4 m/s
            speed_scale = max(0.35, 1.0 - soften * abs(self.teleop_throttle))
            kappa = self.teleop_steer * max_kappa * speed_scale
            cmd = ActuatorCommand(
                target_velocity=self.teleop_throttle * max_v,
                target_curvature=kappa,
            )
            cmd.target_velocity = max(-max_v, min(max_v, cmd.target_velocity))
            cmd = self.safety.filter(cmd)
            # Curriculum arrival / fail while you still control the car
            if self.pilot_curriculum.active and self.summon_goal is not None:
                dist = math.hypot(self.summon_goal.x - pose.x, self.summon_goal.y - pose.y)
                if dist <= self.pilot_curriculum.arrive_radius:
                    self.arrived = True
        else:
            if self.mode == "summon" and self.summon_waypoints and self.lap_tracker is None:
                g = self.summon_waypoints[0]
                dist = math.hypot(g.x - pose.x, g.y - pose.y)
                if dist <= SUMMON_ARRIVE_M:
                    if len(self.summon_waypoints) > 1:
                        self.summon_waypoints.pop(0)
                        self.arrived = False
                        self._guide_from = None
                        self.next_guide_t = 0.0
                    else:
                        self.arrived = True
            cmd = self.controller.track(pose, self.last_instinct)
            cmd = self.safety.filter(cmd)

        self.embodiment.apply(cmd)
        self.last_cmd = cmd
        if self.rivals:
            await self._tick_rivals(base_dyn, pose)

        # Stage 1: log pilot teacher samples for Instinct BC
        if (
            self.demo_logger is not None
            and self.mode == "pilot"
            and self.driving
            and self.sim_t >= self.next_demo_t
        ):
            # During curriculum, skip idle frames (reset pauses)
            if self.pilot_curriculum.active and abs(self.teleop_throttle) < 0.05:
                self.next_demo_t = self.sim_t + self.demo_period
            else:
                path, drive, tv, tk = teacher_path_from_teleop(
                    throttle=self.teleop_throttle,
                    steer=self.teleop_steer,
                    max_speed=float(self.config["max_speed"]),
                    min_turn_radius=float(self.config.get("min_turn_radius", 3.0)),
                    teleop_steer_speed_soften=float(
                        self.config.get("control", {}).get("teleop_steer_speed_soften", 0.55)
                    ),
                )
                vx, omega = self.world.velocity
                extra: dict[str, Any] = {}
                if self.pilot_curriculum.active:
                    extra["source"] = "pilot_curriculum"
                    extra["episode"] = self.pilot_curriculum.episode_index
                    self.pilot_curriculum.samples_episode += 1
                if self.summon_goal is not None:
                    extra["summon_goal"] = asdict(self.summon_goal)
                    fwd, left = ego_goal(self.embodiment.read_pose(), self.summon_goal)
                    extra["goal_ego"] = {"fwd": fwd, "left": left}
                self.demo_logger.record(
                    t=self.sim_t,
                    pose=self.embodiment.read_pose(),
                    throttle=self.teleop_throttle,
                    steer=self.teleop_steer,
                    target_velocity=tv,
                    target_curvature=tk,
                    teacher_path=path,
                    teacher_drive=drive,
                    image=self.last_ego_image,
                    vx=vx,
                    omega=omega,
                    ranges={
                        "ahead": self.last_observation_ranges.get("ahead"),
                        "left": self.last_observation_ranges.get("left"),
                        "right": self.last_observation_ranges.get("right"),
                        "soft_ahead": self.last_observation_ranges.get("soft_ahead"),
                    },
                    extra=extra or None,
                )
                self.next_demo_t = self.sim_t + self.demo_period

        # Auto-train: score episode + buffer Instinct proposals
        if self.auto_train.active and self.driving and self.mode == "summon":
            self._auto_train_tick(observation)

        # Pilot curriculum: arrive / crash / timeout → next goal
        if self.pilot_curriculum.active and self.mode == "pilot":
            self._pilot_curriculum_tick()

        self.sim_t += self.dt
        return self._state(self.embodiment.read_pose())

    async def close(self) -> None:
        """Cancel background tasks and close loggers — called on app shutdown."""
        for task in (self._perc_task, self._retrain_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
        if self.demo_logger is not None:
            self.demo_logger.close()
            self.demo_logger = None
        if self.auto_demo_logger is not None:
            self.auto_demo_logger.close()
            self.auto_demo_logger = None
        if self.perception is not None:
            try:
                await self.perception.destroy()
            except Exception:
                pass

    def _pilot_curriculum_tick(self) -> None:
        pc = self.pilot_curriculum
        assert self.world
        if self.world.collided:
            self._finish_pilot_curriculum_episode(success=False, why="crash")
            return
        if self.arrived:
            self._finish_pilot_curriculum_episode(success=True, why="ok")
            return
        if self.sim_t - pc.episode_t0 >= pc.max_episode_sec:
            self._finish_pilot_curriculum_episode(success=False, why="timeout")
            return

    def _auto_train_tick(self, observation: Any) -> None:
        at = self.auto_train
        assert self.world and self.embodiment
        if self.world.collided:
            at.episode_collided = True
        pose = self.embodiment.read_pose()
        if at.last_pose is not None:
            at.path_len_m += math.hypot(pose.x - at.last_pose.x, pose.y - at.last_pose.y)
        at.last_pose = Pose(x=pose.x, y=pose.y, theta=pose.theta)
        soft = observation.soft_range_ahead
        if soft is not None and soft < 0.6 and abs(self.last_cmd.target_velocity) > 0.2:
            at.soft_near_hits += 1

        # Buffer Instinct at demo rate (on-policy labels).
        teacher_out = self.last_instinct
        if (
            teacher_out is not None
            and self.sim_t >= self.next_demo_t
            and at.save_successes
            and self.last_ego_image is not None
            and str(teacher_out.drive) != "stop"
        ):
            vx, omega = self.world.velocity
            at.buffer.append(
                buffer_sample_from_instinct(
                    t=self.sim_t,
                    pose=pose,
                    instinct_path=list(teacher_out.path),
                    instinct_drive=str(teacher_out.drive),
                    cmd_v=self.last_cmd.target_velocity,
                    cmd_k=self.last_cmd.target_curvature,
                    vx=vx,
                    omega=omega,
                    image=self.last_ego_image,
                    episode=at.episode_index,
                    teacher="instinct",
                    summon_goal=self.summon_goal,
                    ranges={
                        "ahead": observation.obstacle_range_ahead,
                        "left": observation.obstacle_range_left,
                        "right": observation.obstacle_range_right,
                        "soft_ahead": observation.soft_range_ahead,
                    },
                )
            )
            self.next_demo_t = self.sim_t + self.demo_period
        elif self.sim_t >= self.next_demo_t and at.save_successes:
            # Advance demo clock even when skipping (no cam / stop) so we don't burst later
            self.next_demo_t = self.sim_t + self.demo_period

        elapsed = self.sim_t - at.episode_t0
        if at.episode_collided:
            self._finish_auto_episode(timed_out=False)
            return
        if self.arrived:
            self._finish_auto_episode(timed_out=False)
            return
        if elapsed >= at.max_episode_sec:
            self._finish_auto_episode(timed_out=True)
            return

    def _thinking(self) -> dict[str, Any]:
        out = self.last_instinct
        path = out.path if out else []
        mean_x = sum(d.x for d in path) / len(path) if path else 0.0
        reversing = bool(path) and (mean_x < 0 or sum(1 for d in path if d.x < 0) > len(path) / 2)
        ranges = self.last_observation_ranges
        summary_parts: list[str] = []
        if self.auto_train.active or self.auto_train.status not in ("idle", ""):
            at = self.auto_train
            summary_parts.append(f"Auto-train: {at.status}")
            if at.active:
                summary_parts.append("teacher=instinct")
            if at.last_score is not None and not at.active:
                summary_parts.append(
                    f"{at.successes} ok / {at.failures} fail · {at.saved_samples} demos"
                )
        if self.pilot_curriculum.active or self.pilot_curriculum.status not in ("idle", ""):
            pc = self.pilot_curriculum
            summary_parts.append(f"Pilot curriculum: {pc.status}")
            if pc.active and self.summon_goal is not None:
                summary_parts.append("drive to the marker")
        if self.mode == "pilot":
            if self.pilot_curriculum.active:
                summary_parts.append("You drive — demos log to Instinct BC")
            else:
                summary_parts.append("You are piloting — Instinct still proposes (ghost dots)")
            if self.demo_logger is not None:
                summary_parts.append(f"Demo log {self.demo_logger.samples} samples")
        if self.mode == "summon" and self.summon_waypoints:
            n = len(self.summon_waypoints)
            summary_parts.append(f"Summon {n} waypoint{'s' if n != 1 else ''} left")
        if self.guide_path:
            summary_parts.append("soft-nav")
        if out is None:
            summary_parts.append("No Instinct output yet")
        else:
            if reversing:
                summary_parts.append("Reverse path (dots behind ego)")
            if out.drive == "stop":
                summary_parts.append("Drive intent: STOP")
            else:
                summary_parts.append(f"Drive intent: {out.drive}")
            if getattr(self.instinct, "wants_reverse", False):
                summary_parts.append("Auto-reverse active")
            if getattr(self.instinct, "wants_uturn", False):
                summary_parts.append("U-turn")
            if getattr(self.instinct, "on_wrong_way", False):
                summary_parts.append("Wrong-way / wrong side — illegal, correcting")
            perc = (
                "lidar"
                if self.last_world.source in ("stub", "")
                else f"lidar+{self.last_world.source}"
            )
            summary_parts.append(f"Perception={perc}")
            bypass = getattr(self.instinct, "_bypass_side", 0.0)
            if bypass:
                side = "left" if bypass > 0 else "right"
                summary_parts.append(f"Bypassing {side}")
            ahead = ranges.get("ahead")
            if ahead is not None and ahead < 1.5:
                summary_parts.append(f"Hard ahead ~{ahead:.1f}m")
            soft_a = ranges.get("soft_ahead")
            if soft_a is not None and soft_a < 3.0:
                summary_parts.append(f"Soft marker ~{soft_a:.1f}m (Instinct bypass)")
            provider = type(self.instinct).__name__
            if provider == "LearnedInstinct":
                ready = getattr(self.instinct, "_ready", False)
                summary_parts.append(
                    f"Instinct=learned/camera" + ("" if ready else " (untrained stub)")
                )
            else:
                summary_parts.append(f"Instinct={provider}")
        return {
            "summary": " · ".join(summary_parts) if summary_parts else "Holding",
            "drive": out.drive if out else "stop",
            "confidence": out.confidence if out else 0.0,
            "context": out.context if out else "offroad",
            "path_len": len(path),
            "reversing": reversing,
            "wants_reverse": bool(getattr(self.instinct, "wants_reverse", False)),
            "wrong_way": bool(getattr(self.instinct, "on_wrong_way", False)),
            "bypass_side": getattr(self.instinct, "_bypass_side", 0.0),
            "action": getattr(self.instinct, "_active_action", None),
            "ranges": {
                "ahead": ranges.get("ahead"),
                "left": ranges.get("left"),
                "right": ranges.get("right"),
            },
            "has_ego_frame": self.has_ego_frame,
            "control_source": "pilot" if self.mode == "pilot" else "instinct",
            "perception": {
                "source": (
                    "lidar"
                    if self.last_world.source in ("stub", "")
                    else f"lidar+{self.last_world.source}"
                ),
                "confidence": self.last_world.confidence,
                "context": self.last_world.context,
            },
            "demo_samples": self.demo_logger.samples if self.demo_logger else 0,
            "instinct_provider": type(self.instinct).__name__,
            "instinct_force": "instinct",
            "instinct_sense": self.instinct_sense,
            "instinct_source": "learned",
            "auto_train": {
                "active": self.auto_train.active,
                "status": self.auto_train.status,
                "episode": self.auto_train.episode_index,
                "episodes_total": self.auto_train.episodes_total,
                "successes": self.auto_train.successes,
                "failures": self.auto_train.failures,
                "saved_samples": self.auto_train.saved_samples,
                "force_source": self.auto_train.force_source,
                "seed": self.auto_train.last_seed,
            },
            "pilot_curriculum": {
                "active": self.pilot_curriculum.active,
                "status": self.pilot_curriculum.status,
                "episode": self.pilot_curriculum.episode_index,
                "episodes_total": self.pilot_curriculum.episodes_total,
                "successes": self.pilot_curriculum.successes,
                "failures": self.pilot_curriculum.failures,
                "seed": self.pilot_curriculum.last_seed,
            },
        }

    def _refresh_guide_path(self, pose: Pose) -> None:
        """Guide for the HUD + Instinct soft-nav.

        On a circuit (lap block present) the guide is the general racing line:
        centerline points ahead of the rover. No rolling close goal — the model
        picks its own line, braking and apex. Off-track, it's the ground route
        around hard cover to the summon waypoints.
        """
        if self.world is None:
            self.guide_path = []
            self._guide_from = None
            return
        if self.lap_tracker is not None:
            if self.sim_t < self.next_guide_t and self.guide_path:
                return
            pts = self.lap_tracker.line_ahead(40)
            self.guide_path = [{"x": float(x), "y": float(y)} for x, y in pts]
            self._guide_from = (pose.x, pose.y)
            self.next_guide_t = self.sim_t + 0.35
            return
        remaining = self.summon_waypoints
        if not remaining:
            self.guide_path = []
            self._guide_from = None
            return
        head = remaining[0]
        if (
            self.guide_path
            and self._guide_from is not None
            and self.sim_t < self.next_guide_t
            and math.hypot(pose.x - self._guide_from[0], pose.y - self._guide_from[1]) < 1.6
        ):
            return
        chain = [(pose.x, pose.y), *[(w.x, w.y) for w in remaining]]
        from sim.worldgen import shortest_path

        pts = []
        for a, b in zip(chain, chain[1:]):
            leg = shortest_path(
                a,
                b,
                self.world.all_obstacles(),
                self.world.size,
                rover_radius=0.28,
            )
            if not leg:
                leg = [a, b]
            if pts:
                pts.extend(leg[1:])
            else:
                pts.extend(leg)
        if not pts:
            pts = [(pose.x, pose.y), (head.x, head.y)]
        self.guide_path = [{"x": float(x), "y": float(y)} for x, y in pts]
        self._guide_from = (pose.x, pose.y)
        self.next_guide_t = self.sim_t + 0.35

    async def _tick_rivals(self, base_dyn: list[Obstacle], ego_pose: Pose) -> None:
        """Advance every rival UGV using real ego camera + lidar + shared Instinct."""
        assert self.scene is not None and self.limits is not None
        hm = self.scene.heightmap
        raw_lap = (self.scene.raw or {}).get("lap")
        is_learned = isinstance(self.instinct, LearnedInstinct)
        for r in self.rivals:
            others = [ego_pose] + [o.world.pose for o in self.rivals if o is not r]
            r.world.dynamic_obstacles = [
                *base_dyn,
                *[
                    Obstacle(type="circle", center=(op.x, op.y), radius=0.42, kind="npc")
                    for op in others
                ],
            ]
            rpose = r.embodiment.read_pose()
            if r.lap_tracker is not None:
                if r.lap_tracker.update(rpose.x, rpose.y, self.sim_t):
                    r.laps_done += 1
                    lt = r.lap_tracker.lap_t
                    if lt is not None:
                        r.last_lap = lt
                        if r.best_lap is None or lt < r.best_lap:
                            r.best_lap = lt
                        self._emit_event("lap", f"{r.id.upper()} {lt:.2f}s")
                    if isinstance(raw_lap, dict):
                        r.lap_tracker = LapTracker.from_dict(raw_lap)
                        r.lap_tracker.update(rpose.x, rpose.y, self.sim_t)

            if r.last_instinct is None or self.sim_t >= r.next_instinct_t:
                reuse = r._last_full_obs if r._last_full_obs is not None and self.sim_t < r.next_range_t else None
                robs = r.embodiment.build_observation(self.sim_t, reuse=reuse)
                if reuse is None:
                    r._last_full_obs = robs
                    r.next_range_t = self.sim_t + self.instinct_period
                lidar = scan_forward(rpose, r.world.all_obstacles(), heightmap=hm)
                robs.obstacle_range_ahead = lidar.hard_ahead
                robs.obstacle_range_left = lidar.hard_left
                robs.obstacle_range_right = lidar.hard_right
                if lidar.soft_ahead is not None:
                    robs.soft_range_ahead = lidar.soft_ahead
                if lidar.soft_left is not None:
                    robs.soft_range_left = lidar.soft_left
                if lidar.soft_right is not None:
                    robs.soft_range_right = lidar.soft_right
                robs.image = render_ego_camera(
                    rpose,
                    centerline=r.lap_tracker._pts if r.lap_tracker is not None else None,
                    half_width=r.lap_tracker.half_width if r.lap_tracker is not None else 3.2,
                    obstacles=r.world.obstacles,
                    other_ugvs=others,
                )
                if r.lap_tracker is not None:
                    rmission: Any = RoamMission()
                    if is_learned:
                        hint_m = r.lap_tracker.carrot_m if r.lap_tracker.carrot_m > 0.0 else 12.0
                        cx, cy, _ = r.lap_tracker.carrot(hint_m)
                        gfwd, gleft = ego_goal(rpose, Pose(cx, cy, 0.0))
                        rguide = [PathDot(x=gfwd, y=gleft, t=1.0)]
                    else:
                        from canopy.instinct.summon_route import world_polyline_to_dots

                        rguide = world_polyline_to_dots(
                            rpose, r.lap_tracker.line_ahead(rpose.x, rpose.y, 40.0)
                        )
                elif self.summon_goal is not None:
                    rmission = SummonMission(goal=self.summon_goal, arrive_radius=SUMMON_ARRIVE_M)
                    rguide = []
                else:
                    rmission = RoamMission()
                    rguide = []
                rinn = InstinctInput(
                    observation=robs,
                    pose=rpose,
                    mission=rmission,
                    embodiment_limits=self.limits,
                    previous_output=r.last_instinct,
                    guide=rguide,
                )
                r.last_instinct = await self.instinct.infer(rinn)
                r.next_instinct_t = self.sim_t + self.instinct_period

            rcmd = r.controller.track(rpose, r.last_instinct)
            rcmd = r.safety.filter(rcmd)
            r.embodiment.apply(rcmd)

    def _ego_guide(self, pose: Pose) -> list:
        """Direction hint for Instinct:
        - LearnedInstinct on a circuit: ONLY the far ~25m compass direction (no close centerline rail!).
        - Heuristic PlaceholderInstinct / Summon work-site: full corridor polyline dots.
        """
        self._refresh_guide_path(pose)
        if self.lap_tracker is not None and isinstance(self.instinct, LearnedInstinct):
            hint_m = self.lap_tracker.carrot_m if self.lap_tracker.carrot_m > 0.0 else 12.0
            cx, cy, _ = self.lap_tracker.carrot(hint_m)
            gfwd, gleft = ego_goal(pose, Pose(cx, cy, 0.0))
            return [PathDot(x=gfwd, y=gleft, t=1.0)]
        from canopy.instinct.summon_route import world_polyline_to_dots

        pts = [(float(p["x"]), float(p["y"])) for p in self.guide_path]
        if len(pts) < 2:
            return []
        return world_polyline_to_dots(pose, pts)

    def _state(self, pose: Pose) -> dict[str, Any]:
        assert self.world
        self._refresh_guide_path(pose)
        vx, omega = self.world.velocity
        dots = []
        if self.last_instinct:
            dots = [{"x": d.x, "y": d.y} for d in self.last_instinct.path]
        npcs = [
            {
                "id": n.id,
                "pose": {"x": n.pose.x, "y": n.pose.y, "theta": n.pose.theta},
                "parked": n.parked,
            }
            for n in self.npcs
        ]
        peds = [
            {
                "id": p.id,
                "pose": {"x": p.pose.x, "y": p.pose.y, "theta": p.pose.theta},
            }
            for p in self.pedestrians
        ]
        events = list(self.events)
        goal = None
        waypoints: list[dict[str, float]] = []
        if self.lap_tracker is not None:
            goal = None  # no summon marker on circuits
            waypoints = []
        elif self.summon_waypoints:
            waypoints = [
                {"x": w.x, "y": w.y, "theta": w.theta} for w in self.summon_waypoints
            ]
            g0 = self.summon_waypoints[0]
            goal = {"x": g0.x, "y": g0.y, "theta": g0.theta}
        self._record_telemetry(pose)
        lap = None
        if self.lap_tracker is not None:
            lap = {
                "lap_t": self.lap_tracker.lap_t if self.lap_tracker.lap_t is not None else self.last_lap,
                "best": self.best_lap,
                "laps": self.ego_laps_done,
                "progress": self.lap_tracker.progress,
                "max_lateral": self.lap_tracker.max_lateral,
                "off_track_sec": self.lap_tracker.off_track_sec,
            }
        ugvs: list[dict[str, Any]] = [
            {
                "id": "ugv_1",
                "color": UGV_PALETTE[0],
                "is_ego": True,
                "x": pose.x,
                "y": pose.y,
                "theta": pose.theta,
                "vx": vx,
                "omega": omega,
                "laps": self.ego_laps_done,
                "progress": self.lap_tracker.progress if self.lap_tracker is not None else 0.0,
                "lap_t": (self.lap_tracker.lap_t if self.lap_tracker and self.lap_tracker.lap_t is not None else self.last_lap),
                "best": self.best_lap,
                "collided": self.world.collided,
                "path": dots,
            }
        ]
        for r in self.rivals:
            rp = r.world.pose
            rvx, romega = r.world.velocity
            rdots = [{"x": d.x, "y": d.y} for d in r.last_instinct.path] if r.last_instinct else []
            ugvs.append(
                {
                    "id": r.id,
                    "color": r.color,
                    "is_ego": False,
                    "x": rp.x,
                    "y": rp.y,
                    "theta": rp.theta,
                    "vx": rvx,
                    "omega": romega,
                    "laps": r.laps_done,
                    "progress": r.lap_tracker.progress if r.lap_tracker is not None else 0.0,
                    "lap_t": (r.lap_tracker.lap_t if r.lap_tracker and r.lap_tracker.lap_t is not None else r.last_lap),
                    "best": r.best_lap,
                    "collided": r.world.collided,
                    "path": rdots,
                }
            )
        return state_payload(
            t=self.sim_t,
            driving=self.driving,
            mode=self.mode,
            ego={
                "x": pose.x,
                "y": pose.y,
                "theta": pose.theta,
                "vx": vx,
                "omega": omega,
            },
            npcs=npcs,
            pedestrians=peds,
            path_dots=dots,
            drive=self.last_instinct.drive if self.last_instinct else "stop",
            confidence=self.last_instinct.confidence if self.last_instinct else 0.0,
            action=getattr(self.instinct, "_active_action", None),
            summon_goal=goal,
            summon_waypoints=waypoints,
            arrived=self.arrived,
            control_source="pilot" if self.mode == "pilot" else "instinct",
            cmd={
                "target_velocity": self.last_cmd.target_velocity,
                "target_curvature": self.last_cmd.target_curvature,
            },
            thinking=self._thinking(),
            guide_path=self.guide_path,
            events=events,
            platform=self.platform,
            lap=lap,
            ugv_count=self.ugv_count,
            ugvs=ugvs,
        )

    def _record_telemetry(self, pose: Pose) -> TelemetryFrame:
        """One immutable frame per tick — the after-action record. The wire
        payload is unchanged; replay data lives server-side."""
        vx, omega = self.world.velocity
        frame = TelemetryFrame(
            t=self.sim_t,
            platform=self.platform,
            mode=self.mode,
            driving=self.driving,
            arrived=self.arrived,
            ego=EgoSample(
                x=pose.x,
                y=pose.y,
                theta=pose.theta,
                vx=vx,
                omega=omega,
            ),
        )
        self.telemetry.append(frame)
        return frame
