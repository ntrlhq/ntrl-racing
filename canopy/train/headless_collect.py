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

from canopy.control.pure_pursuit import PurePursuitController
from canopy.embodiment.sim import SimEmbodiment
from canopy.instinct.factory import create_instinct
from canopy.log.demo import InstinctDemoLogger
from canopy.runtime.config import load_yaml
from canopy.safety.policy import SafetyPolicy
from canopy.train.auto_eval import buffer_sample_from_instinct
from canopy.types import InstinctInput, Pose, SummonMission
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
    logger: InstinctDemoLogger | None,
    max_episode_sec: float,
    demo_hz: float = 10.0,
    lap_tracker: LapTracker | None = None,
) -> dict[str, Any]:
    """One episode; returns outcome metrics. Buffers on-policy rows if logger given."""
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
    instinct.set_lanes(lanes)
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
    collided = False
    arrived = False
    path_len = 0.0
    last_pose = world.pose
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
        if last_instinct is None or sim_t >= next_instinct_t:
            last_instinct = await instinct.infer(
                InstinctInput(
                    observation=obs,
                    pose=pose,
                    mission=mission,
                    embodiment_limits=limits,
                    previous_output=last_instinct,
                )
            )
            next_instinct_t = sim_t + instinct_period
        cmd = controller.track(pose, last_instinct)
        cmd = safety.filter(cmd)
        embodiment.apply(cmd)
        path_len += math.hypot(pose.x - last_pose.x, pose.y - last_pose.y)
        last_pose = world.pose
        if world.collided:
            collided = True
        if lap_tracker is None and math.hypot(goal.x - pose.x, goal.y - pose.y) <= mission.arrive_radius:
            arrived = True
        if (
            logger is not None
            and last_instinct is not None
            and sim_t >= next_demo_t
            and str(last_instinct.drive) != "stop"
        ):
            vx, omega = world.velocity
            row = buffer_sample_from_instinct(
                t=sim_t,
                pose=pose,
                instinct_path=list(last_instinct.path),
                instinct_drive=str(last_instinct.drive),
                cmd_v=cmd.target_velocity,
                cmd_k=cmd.target_curvature,
                vx=vx,
                omega=omega,
                image=None,
                episode=0,
                teacher="instinct",
                summon_goal=mission.goal,
                ranges={
                    "ahead": obs.obstacle_range_ahead,
                    "left": obs.obstacle_range_left,
                    "right": obs.obstacle_range_right,
                    "soft_ahead": obs.soft_range_ahead,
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
    instinct = create_instinct(instinct_cfg)
    await instinct.init(instinct_cfg)

    rng = random.Random(seed)
    jobs: list[tuple[str, Any]] = []
    for seed_t, kind in tracks or []:
        for _ in range(episodes_per_track):
            jobs.append((f"track_{kind}_{seed_t}", ("track", seed_t, kind)))
    for i in range(wilds):
        jobs.append((f"wild_{i}", ("wild", rng.randrange(1, 2_147_483_646), None)))

    out = Path(out_path)
    if not out.is_absolute():
        out = REPO_ROOT / out
    logger = InstinctDemoLogger(str(out))
    results = []
    try:
        for name, job in jobs:
            tracker = None
            if job[0] == "track":
                world, lanes, spawn, goal = _world_from_track(job[1], job[2], config)
                tracker = LapTracker.from_dict(generate_track_doc(job[1], job[2])["lap"])
            else:
                world, lanes, spawn, goal = _world_from_wild(job[1], config)
            r = await run_episode(
                config, world, lanes, goal,
                instinct=instinct, logger=logger,
                max_episode_sec=max_episode_sec, demo_hz=demo_hz,
                lap_tracker=tracker,
            )
            r["job"] = name
            results.append(r)
    finally:
        logger.close()
        await instinct.destroy()
    return {
        "out": str(out),
        "samples": logger.samples,
        "episodes": results,
        "arrived": sum(1 for r in results if r["arrived"]),
        "collided": sum(1 for r in results if r["collided"]),
    }
