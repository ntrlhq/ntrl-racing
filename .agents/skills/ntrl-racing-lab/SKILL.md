---
name: ntrl-racing-lab
description: Load when asked to train, evaluate, or improve Instinct checkpoints for UGV racing in ntrl-racing (checkpoint lab rounds, leaderboard, benchmarks). Use it before running scripts/checkpoint_lab.py or scripts/eval_checkpoints.py by hand.
---

# NTRL Racing — Instinct checkpoint lab

Agents improve learned Instinct checkpoints (`models/racing_r<N>.onnx`) by
running **lab rounds**: collect on-policy demos with the current champion on
the benchmark circuits, fine-tune, benchmark, and let the lab promote the
champion automatically. This skill is the operating procedure.

## Setup (once per environment)

```bash
cd /Users/ember/ntrl-racing   # repo root
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,train,perception]"   # torch+onnx for training, onnxruntime for real eval
```

Note: on Python 3.15 there is no onnxruntime wheel — eval then runs the stub
fallback and leaderboard numbers won't reflect the real net. Use Python ≤3.13
for meaningful eval.

## Run one round

```bash
.venv/bin/python scripts/checkpoint_lab.py round --episodes 2 --epochs 15 --lr 5e-4
```

What it does: collect demos with the champion on the first `--tracks` entries
of `benchmarks/tracks.yaml` (+ `--wilds` wilds maps) → fine-tune
`benchmarks/champion.json`'s `.pt` on lab data + `logs/instinct_demo_*.jsonl`
→ export `models/racing_r<N>.onnx` → benchmark it → append
`benchmarks/leaderboard.json` → promote if better → print a **JSON report**.

Promotion is lexicographic and automatic: more laps finished, then fewer
collisions, then lower mean lap. Never hand-edit `leaderboard.json` or
`champion.json`.

## Read the results and pick the next round's knobs

```bash
.venv/bin/python scripts/checkpoint_lab.py report          # human table
.venv/bin/python scripts/checkpoint_lab.py report --json   # for agents
```

The round report's `suggest` block is the starting point:

- `dnf_tracks` / `more_episodes` → raise `--episodes`, `--episode_sec`, `--tracks`,
  and add `--random-tracks N` so training sees never-seen circuits, not just the
  fixed eval set
- work-site (general UGV) eval: `eval_checkpoints.py --benchmark benchmarks/worksites.yaml`
- `collisions > 0` → add `--wilds`, consider lower `--lr`
- all laps clean → chase speed: more `--epochs`, lower `--lr`, keep
  `--teacher champion` (default) for DAgger-style on-policy data
- `--teacher placeholder` only for bootstrapping from scratch

A lap requires full progress around the loop (`sim/lap.py` LapTracker), not
just crossing the start line.

## Multiple agents

Run rounds from separate sessions (one `start_session` per round, or a loop);
each round auto-increments from the leaderboard, so concurrent rounds may
collide on the round number — serialize via the leaderboard file or assign
explicit `--round N`. Commit the resulting `models/racing_r<N>.onnx/.pt` and
leaderboard updates; don't commit `logs/`.

## Evaluate without training

```bash
.venv/bin/python scripts/eval_checkpoints.py --benchmark benchmarks/tracks.yaml --all
.venv/bin/python scripts/eval_checkpoints.py --checkpoint models/racing_r3.onnx
.venv/bin/python scripts/eval_checkpoints.py --provider placeholder   # rules baseline
```

## Guardrails

- UGV-only fork: no aircraft/UAV/interceptor code — do not reintroduce it.
- Don't change the `InstinctOutput` schema (`canopy/types.py`) without docs + tests.
- Instinct owns driving; the only kills are HUD Stop and `canopy estop`.
- Before finishing any code change: `.venv/bin/python -m pytest -q` must pass.
- The racing sim UI is in-repo: `web/` served by the bridge at `/ui/`
  (`ntrl-racing test` opens it). Drive with Pilot mode (WASD) to collect
  demos; `generate_track` loads benchmark circuits with lap scoring.
