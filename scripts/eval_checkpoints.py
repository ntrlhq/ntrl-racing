#!/usr/bin/env python3
"""Evaluate Instinct checkpoints headless on a scenario (default: the race loop).

Usage:
  python scripts/eval_checkpoints.py --checkpoint models/racing_v1.onnx
  python scripts/eval_checkpoints.py --all                  # every models/*.onnx
  python scripts/eval_checkpoints.py --provider placeholder # rules baseline

Prints one row per checkpoint: final distance to the goal, collisions,
min obstacle distance and sim duration. Benchmark mode scores real laps
(forward progress around the whole circuit; see sim/lap.py). Exit code 0 always — this is a
measurement tool, not a gate.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canopy.runtime.config import load_yaml
from canopy.runtime.loop import run_scenario
from sim.trackgen import generate_track_scenario, generate_wild_scenario, load_benchmark

DEFAULT_SCENARIO = ROOT / "sim" / "scenarios" / "race_loop.yaml"
DEFAULT_BENCHMARK = ROOT / "benchmarks" / "tracks.yaml"


async def _eval_one(scenario_path: Path, instinct_override: dict) -> dict:
    scenario = load_yaml(scenario_path)
    if instinct_override:
        scenario["instinct"] = {**scenario.get("instinct", {}), **instinct_override}
    return await _run_scenario_dict(scenario)


async def _run_scenario_dict(scenario: dict) -> dict:
    """Run an in-memory scenario through run_scenario (written to a temp file)."""
    import yaml

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, dir=ROOT) as fh:
        yaml.safe_dump(scenario, fh)
        tmp = Path(fh.name)
    try:
        result, failures = await run_scenario(str(tmp))
    finally:
        tmp.unlink(missing_ok=True)
    emb = load_yaml(ROOT / scenario.get("agent", {}).get("embodiment", "configs/rc_rover.yaml"))
    control_hz = float(emb.get("runtime", {}).get("control_hz", 30))
    goal = (scenario.get("mission", {}).get("goal") or {})
    gx, gy = float(goal.get("x", 0.0)), float(goal.get("y", 0.0))
    final = result.final_pose
    return {
        "collided": result.collided,
        "min_dist": result.min_obstacle_distance,
        "dist_goal": math.hypot(gx - final.x, gy - final.y),
        "arrive_t": result.arrive_t,
        "lap_t": result.lap_t,
        "progress": result.progress,
        "max_lateral": result.max_lateral,
        "off_track_sec": result.off_track_sec,
        "sim_sec": result.ticks / control_hz,
        "ticks": result.ticks,
        "failures": failures,
    }


async def _eval_benchmark(benchmark_path: Path, jobs: list[tuple[str, dict]], duration: float) -> int:
    tracks = load_benchmark(benchmark_path)
    print(f"benchmark: {benchmark_path.relative_to(ROOT) if benchmark_path.is_relative_to(ROOT) else benchmark_path} ({len(tracks)} tracks)")
    for name, override in jobs:
        laps: list[float] = []
        progress: list[float] = []
        collisions = 0
        min_dists: list[float] = []
        per_track: list[str] = []
        for t in tracks:
            if t.get("type") == "work":
                scenario = generate_wild_scenario(t["seed"], duration_sec=duration)
            else:
                scenario = generate_track_scenario(t["seed"], t["kind"], duration_sec=duration)
            if override:
                scenario["instinct"] = {**scenario.get("instinct", {}), **override}
            r = await _run_scenario_dict(scenario)
            # tracks score by completed lap; work sites by arrival at the goal
            done_t = r.get("lap_t") if t.get("type") != "work" else r.get("arrive_t")
            finished = done_t is not None and not r["collided"]
            if finished:
                laps.append(done_t)
            if r["collided"]:
                collisions += 1
            progress.append(float(r["progress"] or 0.0) if t.get("type") != "work" else (1.0 if finished else 0.0))
            min_dists.append(r["min_dist"])
            if finished:
                unit = "goal" if t.get("type") == "work" else "lap"
                per_track.append(f"{t['name']}={unit} {done_t:.1f}s")
            else:
                tag = "CRASH" if r["collided"] else "DNF"
                per_track.append(f"{t['name']}={tag} {100 * progress[-1]:.0f}%")
        mean_lap = f"{sum(laps) / len(laps):>6.1f}s" if laps else "     -"
        print(
            f"{name:<28} finished={len(laps)}/{len(tracks)}  collisions={collisions}  "
            f"progress={100 * sum(progress) / len(progress):>3.0f}%  "
            f"mean_lap={mean_lap}  min_clear={min(min_dists):.2f}m"
        )
        print(f"    {' '.join(per_track)}")
    return 0


async def main_async(args: argparse.Namespace) -> int:
    jobs: list[tuple[str, dict]] = []
    if args.provider:
        jobs.append((f"provider:{args.provider}", {"provider": args.provider}))
    for ckpt in args.checkpoint or []:
        p = Path(ckpt)
        if not p.is_absolute():
            p = ROOT / p
        jobs.append((p.name, {"provider": "learned", "model": str(p)}))
    if args.all:
        for p in sorted(glob.glob(str(ROOT / "models" / "*.onnx"))):
            jobs.append((Path(p).name, {"provider": "learned", "model": p}))
    if not jobs:
        print("nothing to evaluate: pass --checkpoint, --all or --provider", file=sys.stderr)
        return 2

    if args.benchmark:
        bpath = Path(args.benchmark)
        if not bpath.is_absolute():
            bpath = ROOT / bpath
        return await _eval_benchmark(bpath, jobs, args.duration)

    scenario = Path(args.scenario)
    if not scenario.is_absolute():
        scenario = ROOT / scenario

    print(f"scenario: {scenario.relative_to(ROOT) if scenario.is_relative_to(ROOT) else scenario}")
    print(f"{'checkpoint':<28} {'collided':<9} {'min_dist':>8} {'dist_goal':>9} {'sim_s':>6}  asserts")
    for name, override in jobs:
        r = await _eval_one(scenario, override)
        print(
            f"{name:<28} {str(r['collided']):<9} {r['min_dist']:>8.2f} "
            f"{r['dist_goal']:>9.2f} {r['sim_sec']:>6.1f}  "
            f"{'; '.join(r['failures']) if r['failures'] else 'PASS'}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Instinct checkpoints headless")
    ap.add_argument("--checkpoint", nargs="+", default=None, help="ONNX path(s)")
    ap.add_argument("--all", action="store_true", help="evaluate every models/*.onnx")
    ap.add_argument("--provider", default=None, help="evaluate a built-in provider (e.g. placeholder)")
    ap.add_argument("--scenario", default=str(DEFAULT_SCENARIO), help="scenario YAML")
    ap.add_argument("--benchmark", default=None, help="benchmark manifest YAML (e.g. benchmarks/tracks.yaml); scores every track per checkpoint")
    ap.add_argument("--duration", type=float, default=120.0, help="per-track sim seconds in benchmark mode")
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
