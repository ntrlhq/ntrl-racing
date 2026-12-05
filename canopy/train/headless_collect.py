"""Headless on-policy demo collection for Instinct BC (real vision + lidar + far hint).

Runs full episodes against generated circuits / wilds without the bridge:
- Renders the exact 64x64 ego-centric top-down camera (matching ``web/app.js``)
  so the CNN genuinely learns to see track asphalt, curbs, cones, barriers,
  trees, and rival UGVs.
- Gives the student ONLY a far direction hint (~20-25 m ahead along the loop,
  not a close centerline rail) + real lidar + ego camera.
- Uses an out-in-out minimum-curvature apex teacher (privileged at collection
  time only) with lookahead braking and rival-UGV overtaking.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Sequence

from canopy.control.pure_pursuit import (
    PurePursuitController,
    SPACING_ACCEL_M,
    SPACING_CRAWL_M,
    SPACING_MAINTAIN_M,
)
from canopy.embodiment.sim import SimEmbodiment
from canopy.instinct.factory import create_instinct
from canopy.instinct.learned import _guide_target, ego_goal, mission_goal
from canopy.log.demo import InstinctDemoLogger
from canopy.runtime.config import load_yaml
from canopy.safety.policy import SafetyPolicy
from canopy.sense.camera import compute_racing_line, render_ego_camera
from canopy.sense.lidar import scan_forward
from canopy.train.auto_eval import buffer_sample_from_instinct
from canopy.types import (
    EmbodimentLimits,
    InstinctInput,
    InstinctOutput,
    Obstacle,
    PathDot,
    Pose,
    SummonMission,
)
from sim.lap import LapTracker
from sim.scene_loader import parse_scene
from sim.trackgen import generate_track_doc
from sim.world import SimWorld
from sim.worldgen import generate_world

REPO_ROOT = Path(__file__).resolve().parents[2]


def _world_from_track(seed: int, kind: str, config: dict) -> tuple[SimWorld, list, Pose, Pose]:
    doc = generate_track_doc(seed, kind)
    scene = parse_scene(doc)
    world = SimWorld.from_config(
        {
            "world": {
                "size": list(scene.size),
                "obstacles": [
                    (
                        {"type": "circle", "center": list(o.center), "radius": o.radius, "kind": o.kind}
                        if o.type == "circle"
                        else {"type": "box", "center": list(o.center), "size": list(o.size), "kind": o.kind}
                    )
                    for o in scene.obstacles
                ],
            },
            "spawn": {"x": scene.ego_spawn.x, "y": scene.ego_spawn.y, "theta": scene.ego_spawn.theta},
            "rover_radius": config.get("rover_radius", 0.15),
            "max_speed": config["max_speed"],
            "min_speed": config.get("min_speed", 0.0),
            "max_turn_rate": config.get("max_turn_rate", 0.0),
            "max_accel": config.get("max_accel", 0.0),
            "max_decel": config.get("max_decel", 0.0),
            "wheelbase": config["wheelbase"],
        }
    )
    goal = doc.get("summon_goal") or {}
    return world, scene.lanes, scene.ego_spawn, Pose(
        x=float(goal.get("x", 0.0)), y=float(goal.get("y", 0.0)), theta=float(goal.get("theta", 0.0))
    )


def _world_from_wild(seed: int, config: dict) -> tuple[SimWorld, list, Pose, Pose]:
    gw = generate_world(seed)
    scene = parse_scene(gw.scene)
    world = SimWorld.from_config(
        {
            "world": {
                "size": list(scene.size),
                "obstacles": [
                    (
                        {"type": "circle", "center": list(o.center), "radius": o.radius, "kind": o.kind}
                        if o.type == "circle"
                        else {"type": "box", "center": list(o.center), "size": list(o.size), "kind": o.kind}
                    )
                    for o in scene.obstacles
                ],
            },
            "spawn": {"x": scene.ego_spawn.x, "y": scene.ego_spawn.y, "theta": scene.ego_spawn.theta},
            "rover_radius": config.get("rover_radius", 0.15),
            "max_speed": config["max_speed"],
            "min_speed": config.get("min_speed", 0.0),
            "max_turn_rate": config.get("max_turn_rate", 0.0),
            "max_accel": config.get("max_accel", 0.0),
            "max_decel": config.get("max_decel", 0.0),
            "wheelbase": config["wheelbase"],
        }
    )
    goal = gw.goal or (scene.raw or {}).get("summon_goal") or {"x": scene.ego_spawn.x + 10, "y": scene.ego_spawn.y}
    return world, scene.lanes, scene.ego_spawn, Pose(
        x=float(goal[0] if isinstance(goal, (list, tuple)) else goal.get("x", 0.0)),
        y=float(goal[1] if isinstance(goal, (list, tuple)) else goal.get("y", 0.0)),
        theta=float(
            goal[2]
            if isinstance(goal, (list, tuple)) and len(goal) > 2
            else goal.get("theta", 0.0) if isinstance(goal, dict) else 0.0
        ),
    )


class _DummyRival:
    """Simple track-following rival UGV spawned during collection so the vision
    model learns to spot and overtake other UGVs in camera + lidar."""

    def __init__(self, pts: Sequence[tuple[float, float]], start_idx: int, lateral: float, speed: float) -> None:
        self.pts = pts
        self.n = len(pts)
        self.s = float(start_idx % max(1, self.n))
        self.lateral = lateral
        self.speed = speed
        self.seg_len = max(
            0.2,
            sum(
                math.hypot(pts[(i + 1) % self.n][0] - pts[i][0], pts[(i + 1) % self.n][1] - pts[i][1])
                for i in range(self.n)
            )
            / max(1, self.n),
        )

    def step(self, dt: float) -> Pose:
        self.s = (self.s + (self.speed * dt) / self.seg_len) % self.n
        return self.pose()

    def pose(self) -> Pose:
        i = int(self.s) % self.n
        j = (i + 1) % self.n
        f = self.s - math.floor(self.s)
        ax, ay = self.pts[i]
        bx, by = self.pts[j]
        th = math.atan2(by - ay, bx - ax)
        nx, ny = -math.sin(th), math.cos(th)
        return Pose(
            x=ax + f * (bx - ax) + self.lateral * nx,
            y=ay + f * (by - ay) + self.lateral * ny,
            theta=th,
        )


async def run_episode(
    config: dict,
    world: SimWorld,
    lanes: list,
    goal: Pose,
    *,
    instinct: Any,
    expert: Any | None = None,
    logger: InstinctDemoLogger | None,
    max_episode_sec: float,
    demo_hz: float = 10.0,
    lap_tracker: LapTracker | None = None,
    use_lidar: bool = False,
    n_rivals: int = 0,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """One episode; returns outcome metrics. Buffers on-policy rows if logger given.

    When ``expert`` is provided (DAgger mode), ``instinct`` drives the rover to
    visit on-policy states while ``expert`` supplies the teacher labels.
    """
    dt = 1.0 / float(config.get("runtime", {}).get("control_hz", 30))
    instinct_period = 1.0 / float(config.get("instinct", {}).get("rate_hz", 10))
    controller = PurePursuitController(
        {
            **config.get("control", {}),
            "max_speed": config["max_speed"],
            "wheelbase": config["wheelbase"],
            "min_turn_radius": config.get("min_turn_radius", 0.0),
        }
    )
    safety = SafetyPolicy(config.get("safety", {}))
    embodiment = SimEmbodiment(world=world)
    await embodiment.init({"dt": dt})
    if hasattr(instinct, "reset_episode"):
        instinct.reset_episode()
    instinct.set_lanes(lanes)
    if expert is not None:
        if hasattr(expert, "reset_episode"):
            expert.reset_episode()
        expert.set_lanes(lanes)

    racing_line: list[tuple[float, float]] | None = None
    rivals: list[_DummyRival] = []
    if lap_tracker is not None:
        racing_line = compute_racing_line(
            lap_tracker._pts,
            max_offset_m=min(1.15, max(0.6, lap_tracker.half_width - 2.0)),
        )
        if hasattr(instinct, "set_racing_line"):
            instinct.set_racing_line(racing_line)
        if expert is not None and hasattr(expert, "set_racing_line"):
            expert.set_racing_line(racing_line)
        if n_rivals > 0:
            rr = rng or random.Random(0)
            n_pts = len(lap_tracker._pts)
            for k in range(n_rivals):
                offset_i = (k + 1) * max(5, n_pts // (n_rivals + 2))
                rivals.append(
                    _DummyRival(
                        lap_tracker._pts,
                        start_idx=offset_i,
                        lateral=rr.uniform(-1.3, 1.3),
                        speed=rr.uniform(2.5, 4.5),
                    )
                )
    else:
        if hasattr(instinct, "set_racing_line"):
            instinct.set_racing_line(None)
        if expert is not None and hasattr(expert, "set_racing_line"):
            expert.set_racing_line(None)

    limits = EmbodimentLimits(
        max_speed=float(config["max_speed"]),
        max_accel=float(config["max_accel"]),
        wheelbase=float(config["wheelbase"]),
        min_turn_radius=float(config.get("min_turn_radius", 0.0)),
    )
    mission = SummonMission(goal=goal, arrive_radius=2.0)

    sim_t = 0.0
    next_instinct_t = 0.0
    next_demo_t = 0.0
    last_instinct = None
    last_cam = None
    collided = False
    arrived = False
    path_len = 0.0
    last_xy = (world.pose.x, world.pose.y)
    samples = 0
    while sim_t < max_episode_sec:
        pose = embodiment.read_pose()
        rival_poses = [rv.step(dt) for rv in rivals]
        if rival_poses:
            world.dynamic_obstacles = [
                Obstacle(type="circle", center=(rp.x, rp.y), radius=0.42, kind="npc")
                for rp in rival_poses
            ]
        if lap_tracker is not None:
            if lap_tracker.update(pose.x, pose.y, sim_t):
                arrived = True
                break
            if lap_tracker.carrot_m > 0.0:
                # Student sees ONLY the far direction hint (~25 m ahead), NOT a close rail
                gx, gy, gth = lap_tracker.carrot(lap_tracker.carrot_m)
                mission.goal = Pose(x=gx, y=gy, theta=gth)
        obs = embodiment.build_observation(sim_t)
        if use_lidar:
            lidar = scan_forward(pose, world.all_obstacles())
            obs.obstacle_range_ahead = lidar.hard_ahead
            obs.obstacle_range_left = lidar.hard_left
            obs.obstacle_range_right = lidar.hard_right
            if lidar.soft_ahead is not None:
                obs.soft_range_ahead = lidar.soft_ahead
            if lidar.soft_left is not None:
                obs.soft_range_left = lidar.soft_left
            if lidar.soft_right is not None:
                obs.soft_range_right = lidar.soft_right

        need_infer = last_instinct is None or sim_t >= next_instinct_t
        need_demo = logger is not None and sim_t >= next_demo_t
        if need_infer or need_demo:
            last_cam = render_ego_camera(
                pose,
                centerline=lap_tracker._pts if lap_tracker is not None else None,
                half_width=lap_tracker.half_width if lap_tracker is not None else 3.2,
                obstacles=world.obstacles,
                other_ugvs=rival_poses,
                size=64,
            )
            obs.image = last_cam

        if need_infer:
            last_input = InstinctInput(
                observation=obs,
                pose=pose,
                mission=mission,
                embodiment_limits=limits,
                previous_output=last_instinct,
            )
            last_instinct = await instinct.infer(last_input)
            next_instinct_t = sim_t + instinct_period

        cmd = controller.track(pose, last_instinct)
        cmd = safety.filter(cmd)
        embodiment.apply(cmd)
        path_len += math.hypot(world.pose.x - last_xy[0], world.pose.y - last_xy[1])
        last_xy = (world.pose.x, world.pose.y)
        if world.collided:
            collided = True
        if lap_tracker is None and math.hypot(goal.x - pose.x, goal.y - pose.y) <= mission.arrive_radius:
            arrived = True
        if need_demo and last_instinct is not None:
            if expert is not None:
                label_out = await expert.infer(
                    InstinctInput(
                        observation=obs,
                        pose=pose,
                        mission=mission,
                        embodiment_limits=limits,
                        previous_output=None,
                    )
                )
            else:
                label_out = last_instinct
            if str(label_out.drive) != "stop":
                vx, omega = world.velocity
                row = buffer_sample_from_instinct(
                    t=sim_t,
                    pose=pose,
                    instinct_path=list(label_out.path),
                    instinct_drive=str(label_out.drive),
                    cmd_v=cmd.target_velocity,
                    cmd_k=cmd.target_curvature,
                    vx=vx,
                    omega=omega,
                    image=last_cam,
                    episode=0,
                    teacher="expert" if expert is not None else "instinct",
                    summon_goal=mission.goal,
                    ranges={
                        "ahead": obs.obstacle_range_ahead,
                        "left": obs.obstacle_range_left,
                        "right": obs.obstacle_range_right,
                        "soft_ahead": obs.soft_range_ahead,
                        "soft_left": obs.soft_range_left,
                        "soft_right": obs.soft_range_right,
                    },
                )
                logger.write_row(row)
                samples += 1
            next_demo_t = sim_t + 1.0 / demo_hz
        if collided or arrived:
            break
        sim_t += dt
    return {
        "arrived": arrived,
        "collided": collided,
        "duration_sec": sim_t,
        "path_len_m": path_len,
        "samples": samples,
        "progress": lap_tracker.progress if lap_tracker is not None else None,
    }


def _perturb_track_spawn(world: SimWorld, doc: dict, rng: random.Random) -> None:
    """Jitter spawn along the track centerline + lateral/heading offsets so extra
    episodes cover off-centerline recovery states instead of duplicating episode 0."""
    pts = doc["lap"]["centerline"]
    n = len(pts)
    if n < 3:
        return
    orig = Pose(world.pose.x, world.pose.y, world.pose.theta)
    for _ in range(25):
        i = rng.randrange(n)
        ax, ay = float(pts[i][0]), float(pts[i][1])
        bx, by = float(pts[(i + 1) % n][0]), float(pts[(i + 1) % n][1])
        th = math.atan2(by - ay, bx - ax)
        nx, ny = -math.sin(th), math.cos(th)
        lat = rng.uniform(-2.0, 2.0)
        dth = rng.uniform(-0.65, 0.65)
        world.pose = Pose(x=ax + lat * nx, y=ay + lat * ny, theta=th + dth)
        if world.distance_to_nearest_obstacle() > 0.6:
            return
    world.pose = orig


class RacingTeacher:
    """Out-in-out apex racing & obstacle-avoidance expert for vision BC / DAgger.

    During training collection on circuits, follows the precomputed minimum-
    curvature out-in-out racing line with lookahead corner braking and dynamic
    obstacle / rival overtaking — while the student only observes the 64x64 ego
    camera + lidar + 25 m far compass hint.
    """

    wants_reverse = False
    wants_uturn = False
    on_wrong_way = False

    def __init__(self) -> None:
        self._racing_line: list[tuple[float, float]] | None = None
        self._line_idx: int | None = None
        self._seg_lens: list[float] = []

    async def init(self, config: dict) -> None:
        return None

    async def destroy(self) -> None:
        return None

    def set_lanes(self, lanes: list) -> None:
        return None

    def set_racing_line(self, pts: Sequence[tuple[float, float]] | None) -> None:
        if pts and len(pts) >= 5:
            self._racing_line = [(float(p[0]), float(p[1])) for p in pts]
            n = len(self._racing_line)
            self._seg_lens = [
                math.hypot(
                    self._racing_line[(i + 1) % n][0] - self._racing_line[i][0],
                    self._racing_line[(i + 1) % n][1] - self._racing_line[i][1],
                )
                for i in range(n)
            ]
        else:
            self._racing_line = None
            self._seg_lens = []
        self._line_idx = None

    def reset_episode(self) -> None:
        self._line_idx = None

    def _racing_target_and_upcoming_curv(self, pose: Pose) -> tuple[float, float, float]:
        """Return (ego_fwd, ego_left, max_upcoming_curv) along the out-in-out line."""
        pts = self._racing_line
        assert pts is not None
        n = len(pts)
        # Nearest point (local forward search when tracking, global on first tick)
        if self._line_idx is None:
            best_i = min(range(n), key=lambda i: (pts[i][0] - pose.x) ** 2 + (pts[i][1] - pose.y) ** 2)
        else:
            best_i = self._line_idx
            best_d2 = float("inf")
            for delta in range(-4, 24):
                i = (self._line_idx + delta) % n
                d2 = (pts[i][0] - pose.x) ** 2 + (pts[i][1] - pose.y) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_i = i
        self._line_idx = best_i

        # Walk ~4.0 m ahead along the out-in-out racing line for pure-pursuit target
        arc = 0.0
        tgt_i = best_i
        while arc < 4.0 and (tgt_i - best_i) % n < n - 2:
            arc += self._seg_lens[tgt_i]
            tgt_i = (tgt_i + 1) % n
        tx, ty = pts[tgt_i]
        gfwd, gleft = ego_goal(pose, Pose(tx, ty, 0.0))

        # Inspect upcoming curvature 3..11 m ahead for early braking into hairpins
        max_k_ahead = 0.0
        arc = 0.0
        k_i = best_i
        steps = 0
        while arc < 11.0 and steps < n - 3:
            if arc >= 2.5:
                p0 = pts[(k_i - 1) % n]
                p1 = pts[k_i]
                p2 = pts[(k_i + 1) % n]
                v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
                v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
                l1 = math.hypot(v1x, v1y)
                l2 = math.hypot(v2x, v2y)
                if l1 > 1e-4 and l2 > 1e-4:
                    cross = abs(v1x * v2y - v1y * v2x)
                    dot = v1x * v2x + v1y * v2y
                    ang = math.atan2(cross, dot)
                    curv = ang / max(0.5 * (l1 + l2), 0.2)
                    if curv > max_k_ahead:
                        max_k_ahead = curv
            arc += self._seg_lens[k_i]
            k_i = (k_i + 1) % n
            steps += 1
        return gfwd, gleft, max_k_ahead

    async def infer(self, inn: InstinctInput) -> InstinctOutput:
        obs = inn.observation
        on_track = self._racing_line is not None
        upcoming_k = 0.0
        if on_track:
            gfwd, gleft, upcoming_k = self._racing_target_and_upcoming_curv(inn.pose)
        else:
            goal = mission_goal(inn.mission)
            gt = _guide_target(inn.guide)
            use_goal = goal is not None and (
                gt is None or math.hypot(goal.x - inn.pose.x, goal.y - inn.pose.y) <= 5.0
            )
            if use_goal:
                gfwd, gleft = ego_goal(inn.pose, goal)
            elif gt is not None:
                gfwd, gleft = gt
            else:
                gfwd, gleft = 12.0, 0.0

        min_r = max(float(inn.embodiment_limits.min_turn_radius), 0.5)
        max_k = 1.0 / min_r

        ha = obs.obstacle_range_ahead if obs.obstacle_range_ahead is not None else 10.0
        hl = obs.obstacle_range_left if obs.obstacle_range_left is not None else 10.0
        hr = obs.obstacle_range_right if obs.obstacle_range_right is not None else 10.0
        sa = obs.soft_range_ahead if obs.soft_range_ahead is not None else 10.0
        sl = obs.soft_range_left if obs.soft_range_left is not None else 10.0
        sr = obs.soft_range_right if obs.soft_range_right is not None else 10.0

        d2 = gfwd * gfwd + gleft * gleft
        if gfwd > 0.3 and d2 > 1e-4:
            k = 2.0 * gleft / d2
        else:
            want_left = gleft >= 0.0
            if want_left and hl < 2.2 and hr > hl + 0.6:
                want_left = False
            elif not want_left and hr < 2.2 and hl > hr + 0.6:
                want_left = True
            k = max_k if want_left else -max_k

        # Wall repulsion when very close to edge barriers
        if hl < 1.35 and hr > hl + 0.3:
            k -= 0.30 * (1.35 - hl)
        elif hr < 1.35 and hl > hr + 0.3:
            k += 0.30 * (1.35 - hr)

        # Forward obstacle & rival-UGV overtaking
        ha_thresh = 3.6 if on_track else max(4.5, 2.2 * min_r)
        sa_thresh = 2.0 if on_track else max(3.2, 1.5 * min_r)
        if ha < ha_thresh:
            ls = min(hl, sl)
            rs = min(hr, sr)
            side = 1.0 if (hl > hr + 0.35 or (abs(hl - hr) <= 0.35 and ls >= rs)) else -1.0
            urg = min(1.0, (ha_thresh - ha) / max(ha_thresh - 0.8, 1.0))
            k = (1.0 - urg) * k + urg * side * max_k
        elif sa < sa_thresh:
            ls = min(sl, hl)
            rs = min(sr, hr)
            side = 1.0 if ls >= rs else -1.0
            urg = 0.75 * (sa_thresh - sa) / sa_thresh
            k = (1.0 - urg) * k + urg * side * (0.85 * max_k)

        k = max(-max_k, min(max_k, k))

        # Lookahead speed control: brake before tight upcoming hairpins, flat out on exit!
        eff_k = max(abs(k), 0.60 * upcoming_k)
        if ha < (1.5 if on_track else 2.6) or sa < (0.8 if on_track else 1.6) or gfwd < 0.0:
            drive, sp = "crawl", SPACING_CRAWL_M
        elif eff_k > 0.44 or ha < (2.4 if on_track else 4.2) or sa < (1.3 if on_track else 2.5):
            drive, sp = "maintain", SPACING_MAINTAIN_M
        elif eff_k > 0.24 or ha < (3.4 if on_track else 5.2):
            drive, sp = "maintain", 0.34
        else:
            t = max(0.0, min(1.0, (0.24 - eff_k) / 0.14))
            sp = 0.34 + t * (SPACING_ACCEL_M - 0.34)
            drive = "accelerate"

        dots: list[PathDot] = []
        for i in range(10):
            s = sp * (i + 1)
            if abs(k) < 1e-4:
                x, y = s, 0.0
            else:
                th = max(-1.2, min(1.2, s * k))
                r = 1.0 / k
                x = r * math.sin(th)
                y = r * (1.0 - math.cos(th))
            dots.append(PathDot(x=x, y=y, t=0.1 * (i + 1)))
        return InstinctOutput(path=dots, drive=drive, confidence=0.95, context="offroad")  # type: ignore[arg-type]


def _make_brain(cfg: dict, provider: str | None) -> Any:
    if provider == "racer":
        return RacingTeacher()
    return create_instinct(cfg)


async def collect(
    config_path: str = "configs/racing.yaml",
    *,
    out_path: str,
    tracks: list[tuple[int, str]] | None = None,
    wilds: int = 0,
    episodes_per_track: int = 1,
    max_episode_sec: float = 60.0,
    demo_hz: float = 10.0,
    provider: str | None = None,
    model: str | None = None,
    expert_provider: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Collect on-policy demos into a JSONL file. Returns aggregate metrics."""
    config = load_yaml(REPO_ROOT / config_path if not Path(config_path).is_absolute() else config_path)
    instinct_cfg = dict(config.get("instinct", {}))
    if provider:
        instinct_cfg["provider"] = provider
    if model:
        instinct_cfg["provider"] = "learned"
        instinct_cfg["model"] = model
    instinct = _make_brain(instinct_cfg, None if model else provider)
    await instinct.init(instinct_cfg)

    expert = None
    if expert_provider:
        expert_cfg = {**config.get("instinct", {}), "provider": expert_provider}
        expert = _make_brain(expert_cfg, expert_provider)
        await expert.init(expert_cfg)

    rng = random.Random(seed)
    jobs: list[tuple[str, Any]] = []
    for seed_t, kind in tracks or []:
        for ep_i in range(episodes_per_track):
            jobs.append((f"track_{kind}_{seed_t}", ("track", seed_t, kind, ep_i)))
    for i in range(wilds):
        jobs.append((f"wild_{i}", ("wild", rng.randrange(1, 2_147_483_646), None, 0)))

    out = Path(out_path)
    if not out.is_absolute():
        out = REPO_ROOT / out
    logger = InstinctDemoLogger(str(out))
    results = []
    try:
        for idx, (name, job) in enumerate(jobs):
            tracker = None
            n_rivals = 0
            if job[0] == "track":
                doc = generate_track_doc(job[1], job[2])
                world, lanes, spawn, goal = _world_from_track(job[1], job[2], config)
                if job[3] > 0:
                    _perturb_track_spawn(world, doc, rng)
                tracker = LapTracker.from_dict(doc["lap"])
                # Mix solo + multi-UGV traffic episodes so vision learns overtaking
                if idx % 3 == 2:
                    n_rivals = rng.randint(1, 3)
            else:
                world, lanes, spawn, goal = _world_from_wild(job[1], config)
            r = await run_episode(
                config,
                world,
                lanes,
                goal,
                instinct=instinct,
                expert=expert,
                logger=logger,
                max_episode_sec=max_episode_sec,
                demo_hz=demo_hz,
                lap_tracker=tracker,
                use_lidar=(idx % 2 == 1),
                n_rivals=n_rivals,
                rng=rng,
            )
            r["job"] = name
            results.append(r)
    finally:
        logger.close()
        await instinct.destroy()
        if expert is not None:
            await expert.destroy()
    return {
        "out": str(out),
        "samples": logger.samples,
        "episodes": results,
        "arrived": sum(1 for r in results if r["arrived"]),
        "collided": sum(1 for r in results if r["collided"]),
    }
