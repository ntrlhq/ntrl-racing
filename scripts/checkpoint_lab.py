#!/usr/bin/env python3
"""Checkpoint lab — the agent loop that trains, benchmarks and promotes
Instinct checkpoints for UGV racing.

Each `round`:
  1. collect on-policy demos with the current champion on benchmark tracks
     (+ optional wilds)  → logs/lab/round<N>_*.jsonl
  2. fine-tune the champion .pt on all lab data + pilot demos
     → models/racing_r<N>.onnx / .pt
  3. benchmark the new checkpoint over benchmarks/tracks.yaml
  4. append to benchmarks/leaderboard.json; promote to champion if it beats
     the incumbent (more laps finished, fewer collisions, lower mean lap)
  5. print a JSON report — an agent reads it and picks the next round's knobs
     (episodes / epochs / lr / data mix) from the failure pattern

Usage:
  python scripts/checkpoint_lab.py round --episodes 2 --tracks 8 --epochs 15
  python scripts/checkpoint_lab.py report
  python scripts/checkpoint_lab.py report --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canopy.train.headless_collect import collect
from sim.trackgen import generate_track_scenario, load_benchmark
from scripts.eval_checkpoints import _run_scenario_dict
from scripts.train_instinct import train

BENCH_DIR = ROOT / "benchmarks"
LEADERBOARD = BENCH_DIR / "leaderboard.json"
CHAMPION = BENCH_DIR / "champion.json"
DEFAULT_BENCHMARK = BENCH_DIR / "tracks.yaml"
DEFAULT_CONFIG = "configs/racing.yaml"
DEFAULT_MODEL = "models/instinct_v0.onnx"
DEFAULT_PT = "models/instinct_v0.pt"


def _load_json(path: Path, default):
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            pass
    return default


def get_champion() -> dict:
    champ = _load_json(CHAMPION, None)
    if champ:
        return champ
    return {"model": DEFAULT_MODEL, "pt": DEFAULT_PT, "metrics": None, "round": 0}


def _rank_key(m: dict) -> tuple:
    """More laps, fewer collisions, more progress on unfinished tracks, faster laps.

    mean_lap is None when nothing finished; progress then separates the runs.
    Older leaderboard entries without a progress field rank as 0.
    """
    mean_lap = m.get("mean_lap")
    return (
        m["finished"],
        -m["collisions"],
        m.get("mean_progress") or 0.0,
        -(mean_lap if mean_lap is not None else float("inf")),
    )


def metrics_better(a: dict, b: dict | None) -> bool:
    """Lexicographic on _rank_key (strictly better)."""
    if b is None:
        return True
    return _rank_key(a) > _rank_key(b)


async def eval_model(model: str, benchmark_path: Path, tracks: int, duration: float) -> dict:
    all_tracks = load_benchmark(benchmark_path)[:tracks]
    laps: list[float] = []
    progresses: list[float] = []
    collisions = 0
    min_clear = float("inf")
    per_track: dict[str, Any] = {}
    for t in all_tracks:
        scenario = generate_track_scenario(t["seed"], t["kind"], duration_sec=duration)
        scenario["instinct"] = {"provider": "learned", "model": str(model)}
        r = await _run_scenario_dict(scenario)
        off_s = float(r["off_track_sec"] or 0.0)
        finished = r["lap_t"] is not None and not r["collided"] and off_s <= 8.0
        if finished:
            laps.append(r["lap_t"])
        if r["collided"]:
            collisions += 1
        min_clear = min(min_clear, r["min_dist"])
        progresses.append(float(r["progress"] or 0.0))
        per_track[t["name"]] = {
            "lap": r["lap_t"] if finished else None,
            "collided": r["collided"],
            "progress": round(float(r["progress"] or 0.0), 3),
            "off_track_sec": round(off_s, 2),
        }
    return {
        "tracks": len(all_tracks),
        "finished": len(laps),
        "collisions": collisions,
        "mean_lap": (sum(laps) / len(laps)) if laps else None,
        "mean_progress": round(sum(progresses) / len(progresses), 4) if progresses else 0.0,
        "min_clear": None if min_clear == float("inf") else min_clear,
        "per_track": per_track,
    }


async def run_round(args: argparse.Namespace) -> dict:
    benchmark_path = Path(args.benchmark)
    if not benchmark_path.is_absolute():
        benchmark_path = ROOT / benchmark_path
    tracks = load_benchmark(benchmark_path)[: args.tracks]

    leaderboard = _load_json(LEADERBOARD, [])
    rnd = args.round if args.round is not None else (leaderboard[-1]["round"] + 1 if leaderboard else 1)
    champ = get_champion()

    # 1. collect on-policy demos with the champion (DAgger: champion drives,
    # racing expert labels recovery actions) or bootstrap with placeholder/racer.
    # --random-tracks adds never-seen circuits (fresh seeds, kind=random) so
    # training generalizes past the fixed benchmark set.
    import random as _random

    rrng = _random.Random(args.seed + rnd)
    collect_tracks = [(t["seed"], t["kind"]) for t in tracks]
    for _ in range(args.random_tracks):
        collect_tracks.append((rrng.randrange(1, 2_147_483_646), "random"))
    data_path = f"logs/lab/round{rnd}_tracks.jsonl"
    col = await collect(
        args.config,
        out_path=data_path,
        tracks=collect_tracks,
        wilds=args.wilds,
        episodes_per_track=args.episodes,
        max_episode_sec=args.episode_sec,
        demo_hz=args.demo_hz,
        model=champ["model"] if args.teacher == "champion" else None,
        provider=None if args.teacher == "champion" else args.teacher,
        expert_provider="racer" if args.teacher == "champion" else None,
        seed=args.seed + rnd,
    )

    # 2. fine-tune (DAgger aggregation: include prior rounds from this leaderboard)
    out_model = ROOT / "models" / f"racing_r{rnd}.onnx"
    prior_paths = []
    min_prior = int(getattr(args, "min_prior_round", 0) or 0)
    if not getattr(args, "fresh_data", False):
        prior_paths = [
            str(ROOT / f"logs/lab/round{e['round']}_tracks.jsonl")
            for e in leaderboard
            if int(e["round"]) >= min_prior
            and (ROOT / f"logs/lab/round{e['round']}_tracks.jsonl").is_file()
        ]
    data_globs = [
        *prior_paths,
        str(ROOT / data_path),
        str(ROOT / "logs" / "instinct_demo_*.jsonl"),
        str(ROOT / "logs" / "instinct_auto_*.jsonl"),
    ]
    ok = train(
        data_globs,
        str(out_model),
        init=champ.get("pt") if args.finetune else None,
        epochs=args.epochs,
        batch=args.batch,
        lr=args.lr,
        seed=args.seed + rnd,
        verbose=not args.quiet,
    )
    if not ok:
        return {"round": rnd, "status": "train_failed", "data": data_path}

    # 3. benchmark candidate
    cand_metrics = await eval_model(out_model, benchmark_path, args.tracks, args.duration)

    # 4. leaderboard + promotion
    entry = {
        "round": rnd,
        "model": str(out_model.relative_to(ROOT)),
        "pt": str(out_model.with_suffix(".pt").relative_to(ROOT)),
        "params": {
            "episodes": args.episodes, "wilds": args.wilds, "epochs": args.epochs,
            "batch": args.batch, "lr": args.lr, "episode_sec": args.episode_sec,
            "teacher": args.teacher, "finetune": args.finetune,
        },
        "data_samples": col["samples"],
        "collect": {"arrived": col["arrived"], "collided": col["collided"]},
        "metrics": cand_metrics,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    leaderboard.append(entry)
    LEADERBOARD.parent.mkdir(parents=True, exist_ok=True)
    LEADERBOARD.write_text(json.dumps(leaderboard, indent=2) + "\n")

    promoted = False
    if metrics_better(cand_metrics, champ.get("metrics")):
        CHAMPION.write_text(json.dumps({**entry, "model": entry["model"], "pt": entry["pt"]}, indent=2) + "\n")
        promoted = True

    report = {
        "round": rnd,
        "status": "ok",
        "model": entry["model"],
        "promoted": promoted,
        "champion": get_champion()["model"],
        "metrics": cand_metrics,
        "data_samples": col["samples"],
        "collect": entry["collect"],
        "params": entry["params"],
        # hints an agent can act on next round
        "suggest": _suggest(cand_metrics, entry["collect"], args),
    }
    print(json.dumps(report, indent=2))
    return report


def _suggest(metrics: dict, collect: dict, args: argparse.Namespace) -> dict:
    s: dict[str, Any] = {}
    if metrics["finished"] < metrics["tracks"]:
        s["more_episodes"] = True
        s["raise_episode_sec"] = args.episode_sec * 1.5
    if metrics["collisions"] > 0:
        s["add_wilds"] = args.wilds + 2
        s["note"] = "collisions — mix in more diverse wilds and consider lower lr"
    dnf = [n for n, v in metrics["per_track"].items() if v["lap"] is None and not v["collided"]]
    if dnf:
        s["dnf_tracks"] = dnf
        s["slow_or_lost"] = {n: metrics["per_track"][n].get("progress") for n in dnf}
    if metrics["finished"] == metrics["tracks"] and metrics["collisions"] == 0:
        s["next"] = "raise epochs or lower lr to chase faster laps; try teacher=champion fine-tune"
    return s


def show_report(as_json: bool) -> None:
    leaderboard = _load_json(LEADERBOARD, [])
    champ = get_champion()
    if as_json:
        print(json.dumps({"champion": champ, "leaderboard": leaderboard}, indent=2))
        return
    print(f"champion: {champ['model']} (round {champ.get('round', 0)})")
    print(f"{'round':>5} {'model':<28} {'laps':>6} {'crash':>6} {'prog':>5} {'mean_lap':>9}  params")
    for e in leaderboard:
        m = e["metrics"]
        lap = f"{m['mean_lap']:.1f}s" if m["mean_lap"] is not None else "-"
        prog = f"{100 * (m.get('mean_progress') or 0.0):.0f}%"
        print(
            f"{e['round']:>5} {Path(e['model']).name:<28} "
            f"{m['finished']:>3}/{m['tracks']:<2} {m['collisions']:>6} "
            f"{prog:>5} {lap:>9}  "
            f"epochs={e['params']['epochs']} lr={e['params']['lr']} eps={e['params']['episodes']}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Checkpoint lab: train → benchmark → promote")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("round", help="run one training round")
    r.add_argument("--round", type=int, default=None, help="round number (default: last+1)")
    r.add_argument("--config", default=DEFAULT_CONFIG)
    r.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    r.add_argument("--tracks", type=int, default=8, help="benchmark tracks to use (prefix of manifest)")
    r.add_argument("--episodes", type=int, default=1, help="episodes per track for data collection")
    r.add_argument("--wilds", type=int, default=0, help="extra wilds episodes per round")
    r.add_argument("--random-tracks", type=int, default=0, help="extra collection episodes on never-seen random circuits")
    r.add_argument("--episode_sec", type=float, default=60.0)
    r.add_argument("--demo_hz", type=float, default=10.0)
    r.add_argument("--duration", type=float, default=120.0, help="per-track eval sim seconds")
    r.add_argument("--epochs", type=int, default=15)
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--lr", type=float, default=5e-4)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--teacher", default="champion", choices=["champion", "placeholder", "racer"], help="which brain generates the demos")
    r.add_argument("--finetune", action="store_true", default=True)
    r.add_argument("--no-finetune", dest="finetune", action="store_false")
    r.add_argument("--fresh-data", action="store_true", default=False, help="train only on this round's freshly collected dataset")
    r.add_argument("--min-prior-round", type=int, default=0, help="only aggregate prior round JSONLs with round >= N")
    r.add_argument("--quiet", action="store_true")
    p = sub.add_parser("report", help="print the leaderboard")
    p.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if args.cmd == "report":
        show_report(args.json)
        return 0
    asyncio.run(run_round(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
