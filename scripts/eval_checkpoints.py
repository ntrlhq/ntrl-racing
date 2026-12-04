#!/usr/bin/env python3
"""Evaluate Instinct checkpoints headless on a scenario (default: the race loop).

Usage:
  python scripts/eval_checkpoints.py --checkpoint models/racing_v1.onnx
  python scripts/eval_checkpoints.py --all                  # every models/*.onnx
  python scripts/eval_checkpoints.py --provider placeholder # rules baseline

Prints one row per checkpoint: final distance to the goal, collisions,
min obstacle distance and sim duration. Exit code 0 always — this is a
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

DEFAULT_SCENARIO = ROOT / "sim" / "scenarios" / "race_loop.yaml"


def _goal_of(scenario: dict) -> tuple[float, float] | None:
    m = scenario.get("mission", {})
    if m.get("type") == "follow_path" and m.get("waypoints"):
        w = m["waypoints"][-1]
        return float(w["x"]), float(w["y"])
    if m.get("type") == "summon":
        g = m.get("goal", {})
        return float(g.get("x", 0.0)), float(g.get("y", 0.0))
    return None


async def _eval_one(scenario_path: Path, instinct_override: dict) -> dict:
    scenario = load_yaml(scenario_path)
    if instinct_override:
        scenario["instinct"] = {**scenario.get("instinct", {}), **instinct_override}
    with tempfile.NamedTemporaryFile(
        "w", suffix=".yaml", delete=False, dir=ROOT
    ) as fh:
        import yaml

        yaml.safe_dump(scenario, fh)
        tmp = Path(fh.name)
    try:
        result, failures = await run_scenario(str(tmp))
    finally:
        tmp.unlink(missing_ok=True)
    goal = _goal_of(scenario)
    final = result.final_pose
    dist_goal = (
        math.hypot(goal[0] - final.x, goal[1] - final.y) if goal else float("nan")
    )
    emb = load_yaml(ROOT / scenario.get("agent", {}).get("embodiment", "configs/rc_rover.yaml"))
    control_hz = float(emb.get("runtime", {}).get("control_hz", 30))
    return {
        "collided": result.collided,
        "min_dist": result.min_obstacle_distance,
        "dist_goal": dist_goal,
        "sim_sec": result.ticks / control_hz,
        "ticks": result.ticks,
        "failures": failures,
    }


async def main_async(args: argparse.Namespace) -> int:
    scenario = Path(args.scenario)
    if not scenario.is_absolute():
        scenario = ROOT / scenario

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
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
