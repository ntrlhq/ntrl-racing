"""Headless on-policy demo collection for Instinct BC.

Runs full episodes against generated tracks / wilds without the bridge or a
camera: the current Instinct (or the placeholder rules brain) drives, and its
path dots become the teacher labels. Rows carry the lidar range bundle, so
checkpoints can train on state+ranges alone (no ego camera needed).
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

from canopy.control.pure_pursuit import (
    PurePursuitController,
    SPACING_ACCEL_M,
    SPACING_CRAWL_M,
    SPACING_MAINTAIN_M,
)
from canopy.embodiment.sim import SimEmbodiment
from canopy.instinct.factory import create_instinct
from canopy.instinct.learned import _guide_target, ego_goal, mission_goal
from canopy.instinct.summon_route import world_polyline_to_dots
from canopy.log.demo import InstinctDemoLogger
from canopy.runtime.config import load_yaml
from canopy.safety.policy import SafetyPolicy
from canopy.sense.lidar import scan_forward
from canopy.train.auto_eval import buffer_sample_from_instinct
from canopy.types import InstinctInput, InstinctOutput, PathDot, Pose, SummonMission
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
        theta=float(goal[2] if isinstance(goal, (list, tuple)) and len(goal) > 2 else goal.get("theta", 0.0) if isinstance(goal, dict) else 0.0),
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
    from canopy.types import EmbodimentLimits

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
    last_input = None
    collided = False
    arrived = False
    path_len = 0.0
    last_xy = (world.pose.x, world.pose.y)
    samples = 0
    while sim_t < max_episode_sec:
        pose = embodiment.read_pose()
        if lap_tracker is not None:
            # Track episodes end on a real lap, with the same rolling goal as the benchmark
            if lap_tracker.update(pose.x, pose.y, sim_t):
                arrived = True
                break
            if lap_tracker.carrot_m > 0.0:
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
        guide: list[PathDot] = []
        if lap_tracker is not None:
            pts = lap_tracker.line_ahead(40)
            if len(pts) >= 2:
                guide = world_polyline_to_dots(pose, pts)
        if last_instinct is None or sim_t >= next_instinct_t:
            last_input = InstinctInput(
                observation=obs,
                pose=pose,
                mission=mission,
                embodiment_limits=limits,
                previous_output=last_instinct,
                guide=guide,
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
        if logger is not None and last_instinct is not None and sim_t >= next_demo_t:
            if expert is not None:
                label_out = await expert.infer(
                    InstinctInput(
                        observation=obs,
                        pose=pose,
                        mission=mission,
                        embodiment_limits=limits,
                        previous_output=None,
                        guide=guide,
                    )
                )
            else:
                label_out = last_instinct
            if str(label_out.drive) != "stop":
                vx, omega = world.velocity
                # Store the exact ego lookahead target (guide[-1] on circuits, mission.goal
                # on work sites) in world coordinates so row_to_tensors matches state_features
                row_goal = mission.goal
                gt = _guide_target(guide)
                if gt is not None and (
                    lap_tracker is not None
                    or math.hypot(mission.goal.x - pose.x, mission.goal.y - pose.y) > 5.0
                ):
                    c = math.cos(pose.theta)
                    s = math.sin(pose.theta)
                    row_goal = Pose(
                        x=pose.x + c * gt[0] - s * gt[1],
                        y=pose.y + s * gt[0] + c * gt[1],
                        theta=pose.theta,
                    )
                row = buffer_sample_from_instinct(
                    t=sim_t,
                    pose=pose,
                    instinct_path=list(label_out.path),
                    instinct_drive=str(label_out.drive),
                    cmd_v=cmd.target_velocity,
                    cmd_k=cmd.target_curvature,
                    vx=vx,
                    omega=omega,
                    image=None,
                    episode=0,
                    teacher="expert" if expert is not None else "instinct",
                    summon_goal=row_goal,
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
        lat = rng.uniform(-1.8, 1.8)
        dth = rng.uniform(-0.6, 0.6)
        world.pose = Pose(x=ax + lat * nx, y=ay + lat * ny, theta=th + dth)
        if world.distance_to_nearest_obstacle() > 0.6:
            return
    world.pose = orig


class RacingTeacher:
    """Stateless pure-pursuit + obstacle-avoidance racing expert for BC / DAgger.

    Computes smooth, forward-only circular arcs from the same ego-frame carrot
    and lidar ranges that LearnedInstinct observes, so every training sample is
    physically feasible and learnable without privileged lane graphs.
    """

    wants_reverse = False
    wants_uturn = False
    on_wrong_way = False

    async def init(self, config: dict) -> None:
        return None

    async def destroy(self) -> None:
        return None

    def set_lanes(self, lanes: list) -> None:
        return None

    def reset_episode(self) -> None:
        return None

    async def infer(self, inn: InstinctInput) -> InstinctOutput:
        obs = inn.observation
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
            # Goal is behind ego — turn toward the clearer flank if the goal side is blocked
            want_left = gleft >= 0.0
            if want_left and hl < 2.2 and hr > hl + 0.6:
                want_left = False
            elif not want_left and hr < 2.2 and hl > hr + 0.6:
                want_left = True
            k = max_k if want_left else -max_k

        # Gentle wall repulsion when close to edge barriers
        if hl < 1.4 and hr > hl + 0.3:
            k -= 0.28 * (1.4 - hl)
        elif hr < 1.4 and hl > hr + 0.3:
            k += 0.28 * (1.4 - hr)

        # Forward obstacle avoidance scaled to vehicle turn radius (tight on racing,
        # early on wide-turning work-site UGV)
        on_track = gt is not None
        ha_thresh = 3.2 if on_track else max(4.5, 2.2 * min_r)
        sa_thresh = 2.0 if on_track else max(3.2, 1.5 * min_r)
        if ha < ha_thresh:
            ls = min(hl, sl)
            rs = min(hr, sr)
            side = 1.0 if (hl > hr + 0.4 or (abs(hl - hr) <= 0.4 and ls >= rs)) else -1.0
            urg = min(1.0, (ha_thresh - ha) / max(ha_thresh - 0.8, 1.0))
            k = (1.0 - urg) * k + urg * side * max_k
        elif sa < sa_thresh:
            ls = min(sl, hl)
            rs = min(sr, hr)
            side = 1.0 if ls >= rs else -1.0
            urg = 0.75 * (sa_thresh - sa) / sa_thresh
            k = (1.0 - urg) * k + urg * side * (0.85 * max_k)

        k = max(-max_k, min(max_k, k))

        if ha < (1.4 if on_track else 2.6) or sa < (0.8 if on_track else 1.6) or gfwd < 0.0:
            drive, sp = "crawl", SPACING_CRAWL_M
        elif abs(k) > 0.45 or ha < (2.4 if on_track else 4.2) or sa < (1.4 if on_track else 2.5) or gfwd < 1.4:
            drive, sp = "maintain", SPACING_MAINTAIN_M
        elif abs(k) > 0.24 or ha < (3.4 if on_track else 5.2):
            drive, sp = "maintain", 0.33
        else:
            t = max(0.0, min(1.0, (0.24 - abs(k)) / 0.14))
            sp = 0.33 + t * (SPACING_ACCEL_M - 0.33)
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
            if job[0] == "track":
                doc = generate_track_doc(job[1], job[2])
                world, lanes, spawn, goal = _world_from_track(job[1], job[2], config)
                if job[3] > 0:
                    _perturb_track_spawn(world, doc, rng)
                tracker = LapTracker.from_dict(doc["lap"])
            else:
                world, lanes, spawn, goal = _world_from_wild(job[1], config)
            # Mix 50% scan_forward lidar (LiveSession) and 50% corridor range_bundle
            # (headless eval) so trained checkpoints excel under both sensors
            r = await run_episode(
                config, world, lanes, goal,
                instinct=instinct, expert=expert, logger=logger,
                max_episode_sec=max_episode_sec, demo_hz=demo_hz,
                lap_tracker=tracker,
                use_lidar=(idx % 2 == 1),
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
