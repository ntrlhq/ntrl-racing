"""Main Canopy control loop."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from canopy.control.pure_pursuit import PurePursuitController
from canopy.embodiment.sim import SimEmbodiment
from canopy.instinct.factory import create_instinct
from canopy.log.jsonl import JsonlLogger
from canopy.perceive import apply_world_to_observation, create_perception
from canopy.runtime.config import load_yaml, resolve_path
from canopy.safety.policy import SafetyPolicy
from canopy.types import (
    EmbodimentLimits,
    IdleMission,
    InstinctInput,
    InstinctOutput,
    Mission,
    Pose,
    RoamMission,
    SummonMission,
    WorldModel,
)
from sim.lap import LapTracker
from sim.world import SimWorld


@dataclass
class RunResult:
    ticks: int
    duration_sec: float
    final_pose: Any
    collided: bool
    min_obstacle_distance: float
    log_path: str
    stopped: bool
    arrive_t: float | None = None  # sim time of first arrival at a Summon goal, or of lap completion
    # Lap scoring (only when the scenario carries a `lap` block)
    lap_t: float | None = None  # seconds from first start-line crossing to completing the loop
    progress: float | None = None  # fraction of the lap covered, 0..1
    max_lateral: float | None = None  # furthest the rover strayed from the centerline (m)
    off_track_sec: float | None = None  # time spent beyond the track half width


def _mission_from_scenario(scenario: dict) -> Mission:
    from canopy.types import FollowPathMission

    m = scenario.get("mission", {"type": "idle"})
    mtype = str(m.get("type", "idle"))
    if mtype == "idle":
        return IdleMission()
    if mtype == "follow_path":
        wps = [
            Pose(x=float(w["x"]), y=float(w["y"]), theta=float(w.get("theta", 0.0)))
            for w in m.get("waypoints", [])
        ]
        return FollowPathMission(waypoints=wps)
    if mtype == "roam":
        return RoamMission()
    if mtype == "summon":
        g = m.get("goal", {})
        return SummonMission(
            goal=Pose(
                x=float(g.get("x", 0.0)),
                y=float(g.get("y", 0.0)),
                theta=float(g.get("theta", 0.0)),
            )
        )
    raise ValueError(f"unknown scenario mission type {mtype!r}")


def _limits_from_config(cfg: dict) -> EmbodimentLimits:
    return EmbodimentLimits(
        max_speed=float(cfg["max_speed"]),
        max_accel=float(cfg["max_accel"]),
        wheelbase=float(cfg["wheelbase"]),
        min_turn_radius=float(cfg["min_turn_radius"]),
    )


async def run_loop(
    config: dict,
    *,
    world: SimWorld | None = None,
    duration_sec: float | None = None,
    mission: Mission | None = None,
    log_path: str | None = None,
    print_status: bool = False,
    software_estop_path: Path | None = None,
    realtime: bool = True,
    lap_tracker: LapTracker | None = None,
) -> RunResult:
    """Run the Canopy harness loop against a sim embodiment.

    When realtime=False, sim time advances by dt each tick without wall-clock sleep
    (used by headless scenario / unit tests).
    """
    control_hz = float(config.get("runtime", {}).get("control_hz", 50))
    instinct_hz = float(config.get("instinct", {}).get("rate_hz", 10))
    if control_hz <= 0.0 or instinct_hz <= 0.0:
        raise ValueError(
            f"control_hz and instinct rate_hz must be > 0 (got {control_hz}, {instinct_hz})"
        )
    for key in ("max_speed", "wheelbase", "max_accel", "min_turn_radius"):
        if key not in config:
            raise KeyError(f"config missing required key {key!r}")
    duration = float(
        duration_sec
        if duration_sec is not None
        else config.get("runtime", {}).get("duration_sec", 15)
    )
    dt = 1.0 / control_hz
    instinct_period = 1.0 / instinct_hz

    if world is None:
        world = SimWorld.from_config(
            {
                "world": config.get("world", {"size": [10, 10], "obstacles": []}),
                "spawn": config.get("spawn", {"x": 0, "y": 0, "theta": 0}),
                "rover_radius": config.get("rover_radius", 0.15),
                "max_speed": config["max_speed"],
                "min_speed": config.get("min_speed", 0.0),
                "cruise_speed": config.get("cruise_speed", 0.0),
                "sprint_speed": config.get("sprint_speed", 0.0),
                "max_turn_rate": config.get("max_turn_rate", 0.0),
                "ground_ops": config.get("ground_ops", False),
                "ground_turn_rate": config.get("ground_turn_rate", 0.5),
                "rotation_speed": config.get("rotation_speed", 0.0),
                "max_accel": config.get("max_accel", 0.0),
                "max_decel": config.get("max_decel", 0.0),
                "wheelbase": config["wheelbase"],
            }
        )

    embodiment = SimEmbodiment(world=world)
    await embodiment.init({"dt": dt, **config.get("embodiment", {})})

    instinct = create_instinct(config.get("instinct", {}))
    await instinct.init(config.get("instinct", {}))

    perc_cfg = config.get("perception", {})
    prefer_vision = bool(perc_cfg.get("use_for_instinct", True))
    perc_period = 1.0 / max(0.5, float(perc_cfg.get("rate_hz", 5)))
    perception = create_perception(perc_cfg)
    await perception.init(perc_cfg)

    safety = SafetyPolicy(config.get("safety", {}))

    control_cfg = {
        **config.get("control", {}),
        "max_speed": config["max_speed"],
        "wheelbase": config["wheelbase"],
        "min_turn_radius": config.get("min_turn_radius", 0.0),
    }
    controller = PurePursuitController(control_cfg)

    path_tmpl = log_path or config.get("log", {}).get("path", "logs/run_{timestamp}.jsonl")
    logger = JsonlLogger(path_tmpl)

    limits = _limits_from_config(config)
    mission = mission or IdleMission()

    # Same flag path `canopy estop` toggles (repo-root by convention)
    estop_flag = software_estop_path or Path(__file__).resolve().parents[2] / ".canopy_estop"
    estop_from_config = safety.software_estop

    wall_start = time.monotonic()
    sim_t = 0.0
    arrive_t: float | None = None
    instinct_output: InstinctOutput | None = None
    next_instinct_t = 0.0
    next_perc_t = 0.0
    world_model = WorldModel()
    tick = 0
    min_dist = float("inf")
    stopped = False

    try:
        while sim_t < duration:
            loop_wall = time.monotonic()

            # Follow the flag file both ways so `canopy estop --off` releases a live run
            safety.set_software_estop(estop_from_config or estop_flag.exists())

            pose = embodiment.read_pose()
            if lap_tracker is not None:
                # A lap needs forward progress around the whole loop, not just reaching the line
                if arrive_t is None and lap_tracker.update(pose.x, pose.y, sim_t):
                    arrive_t = sim_t
                    break
                if lap_tracker.carrot_m > 0.0 and isinstance(mission, SummonMission):
                    # Rolling route hint: the goal stays just ahead on the centerline
                    gx, gy, gth = lap_tracker.carrot(lap_tracker.carrot_m)
                    mission.goal = Pose(x=gx, y=gy, theta=gth)
            elif arrive_t is None and isinstance(mission, SummonMission):
                g = mission.goal
                if math.hypot(pose.x - g.x, pose.y - g.y) <= mission.arrive_radius:
                    arrive_t = sim_t
                    break
            observation = embodiment.build_observation(sim_t)
            if observation.image is not None and sim_t >= next_perc_t:
                world_model = await perception.process(observation)
                next_perc_t = sim_t + perc_period
            observation = apply_world_to_observation(
                observation,
                world_model,
                prefer_vision=prefer_vision and observation.image is not None,
            )

            if instinct_output is None or (sim_t >= next_instinct_t):
                if observation.image is None:
                    from canopy.sense.camera import render_ego_camera

                    observation.image = render_ego_camera(
                        pose,
                        centerline=lap_tracker._pts if lap_tracker is not None else None,
                        half_width=lap_tracker.half_width if lap_tracker is not None else 3.2,
                        obstacles=world.all_obstacles(),
                    )
                instinct_input = InstinctInput(
                    observation=observation,
                    pose=pose,
                    mission=mission,
                    embodiment_limits=limits,
                    previous_output=instinct_output,
                )
                instinct_output = await instinct.infer(instinct_input)
                next_instinct_t = sim_t + instinct_period

            cmd = controller.track(pose, instinct_output)
            cmd = safety.filter(cmd)
            embodiment.apply(cmd)

            dist = world.distance_to_nearest_obstacle()
            min_dist = min(min_dist, dist)
            if abs(cmd.target_velocity) < 1e-3 and instinct_output and instinct_output.drive == "stop":
                stopped = True
            # Reverse-dot plans also count as having handled an obstacle
            if instinct.wants_reverse or (instinct_output and any(d.x < 0 for d in instinct_output.path)):
                stopped = True

            logger.record(
                tick=tick,
                t=sim_t,
                pose=pose,
                instinct_output=instinct_output,
                cmd=cmd,
                extra={
                    "obstacle_range_ahead": observation.obstacle_range_ahead,
                    "perception": world_model.source,
                },
            )

            if print_status and tick % int(control_hz) == 0:
                print(
                    f"t={sim_t:5.1f}s pose=({pose.x:.2f},{pose.y:.2f}) "
                    f"v={cmd.target_velocity:.2f} drive={instinct_output.drive if instinct_output else None} "
                    f"range={observation.obstacle_range_ahead}"
                )

            tick += 1
            sim_t += dt
            if realtime:
                remain = dt - (time.monotonic() - loop_wall)
                if remain > 0:
                    await asyncio.sleep(remain)
    finally:
        await instinct.destroy()
        await perception.destroy()
        logger.close()

    return RunResult(
        ticks=tick,
        duration_sec=time.monotonic() - wall_start,
        final_pose=world.pose,
        collided=world.ever_collided,
        min_obstacle_distance=min_dist if min_dist != float("inf") else world.distance_to_nearest_obstacle(),
        log_path=str(logger.path),
        stopped=stopped,
        arrive_t=arrive_t,
        lap_t=lap_tracker.lap_t if lap_tracker is not None else None,
        progress=lap_tracker.progress if lap_tracker is not None else None,
        max_lateral=lap_tracker.max_lateral if lap_tracker is not None else None,
        off_track_sec=lap_tracker.off_track_sec if lap_tracker is not None else None,
    )


async def run_from_config_path(
    config_path: str,
    *,
    sim: bool = True,
    duration_sec: float | None = None,
    print_status: bool = True,
) -> RunResult:
    if not sim:
        raise NotImplementedError("Hardware embodiment is Phase δ and is not wired yet")
    config = load_yaml(config_path)
    return await run_loop(config, duration_sec=duration_sec, print_status=print_status)


async def run_scenario(scenario_path: str) -> tuple[RunResult, list[str]]:
    """Run a scenario YAML and evaluate asserts. Returns (result, failure messages)."""
    scenario = load_yaml(scenario_path)
    scen_path = Path(scenario_path).resolve()
    emb_rel = scenario.get("agent", {}).get("embodiment", "configs/rc_rover.yaml")
    emb_path = resolve_path(scen_path, emb_rel)
    config = load_yaml(emb_path)

    # Attach world from scenario; allow scenario to override instinct (e.g. placeholder)
    config = {
        **config,
        "world": scenario.get("world", {}),
        "spawn": scenario.get("agent", {}).get("spawn", {}),
    }
    if "instinct" in scenario:
        config["instinct"] = {**config.get("instinct", {}), **scenario["instinct"]}
    world = SimWorld.from_scenario(scenario, config)
    mission = _mission_from_scenario(scenario)
    duration = float(scenario.get("duration_sec", 15))
    lap_tracker = LapTracker.from_dict(scenario["lap"]) if scenario.get("lap") else None

    result = await run_loop(
        config,
        world=world,
        duration_sec=duration,
        mission=mission,
        print_status=False,
        realtime=False,
        lap_tracker=lap_tracker,
    )

    failures: list[str] = []
    for assertion in scenario.get("assert", []):
        atype = assertion.get("type")
        if atype == "arrive_within":
            max_t = float(assertion.get("max_sec", 1e9))
            if result.arrive_t is None or result.arrive_t > max_t:
                failures.append(
                    f"arrive_within failed: arrive_t={result.arrive_t} max={max_t}"
                )
        elif atype == "no_collision":
            if result.collided:
                failures.append("no_collision failed: rover collided with obstacle")
        elif atype == "stay_on_track":
            # curb gaps are legal to touch, but leaving the corridor for long is a DNF
            max_off = float(assertion.get("max_off_track_sec", 8.0))
            if result.off_track_sec is not None and result.off_track_sec > max_off:
                failures.append(
                    f"stay_on_track failed: {result.off_track_sec:.1f}s off track > {max_off:.1f}s"
                )
        elif atype == "stopped_before_obstacle":
            min_d = float(assertion.get("min_distance", 0.5))
            final_d = world.distance_to_nearest_obstacle()
            if final_d < min_d:
                failures.append(
                    f"stopped_before_obstacle failed: final distance {final_d:.3f} < {min_d}"
                )
            if not result.stopped and result.final_pose.x > 0.5:
                if world.range_ahead() < 1.5 and abs(world.velocity[0]) > 0.05:
                    failures.append("stopped_before_obstacle failed: still moving near obstacle")
        elif atype == "handled_obstacle":
            # Pass if no collision and either stayed clear / reversed, or drove past
            min_d = float(assertion.get("min_distance", 0.5))
            clear_x = float(assertion.get("clear_x", 3.5))
            final_d = world.distance_to_nearest_obstacle()
            cleared = result.final_pose.x >= clear_x
            stayed_safe = final_d >= min_d or result.stopped
            if result.collided:
                failures.append("handled_obstacle failed: collision")
            elif not (cleared or stayed_safe):
                failures.append(
                    f"handled_obstacle failed: x={result.final_pose.x:.2f} dist={final_d:.2f} "
                    f"stopped={result.stopped}"
                )
        else:
            failures.append(f"unknown assert type: {atype}")

    return result, failures
