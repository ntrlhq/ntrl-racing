# NTRL Racing

**Instinct builds the brain; the harness makes ground robots actually autonomous.**

NTRL Racing is a UGV-only fork of Canopy: an autonomy **harness** for ground
vehicles — sensors in → run Instinct → track path dots → drive actuators → log.
Same loop in sim now; real hardware is a later phase and is not started.

Instinct is the autonomous **brain**: 5–15 path dots in ego-frame meters plus a
drive intent. `LearnedInstinct` (an ONNX checkpoint under `models/`) is the
current provider. Do not change `InstinctOutput` without docs and tests.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  HARNESS                                                │
│                                                         │
│  Sensors ──▶ observe()                                  │
│       │                                                 │
│       ▼                                                 │
│  Perception.process(obs) ──▶ WorldModel                 │
│       │                                                 │
│       ▼                                                 │
│  InstinctProvider.infer(InstinctInput) ──▶ InstinctOutput│
│       │                      (5–15 dots + drive intent)  │
│       ▼                                                 │
│  Controller.track(dots) ──▶ ActuatorCommand               │
│       │                                                 │
│       ▼                                                 │
│  Safety.filter(cmd) ──▶ embodiment.apply(cmd)            │
│       │                                                 │
│       └──▶ log.record()                                 │
└─────────────────────────────────────────────────────────┘
         ▲                              │
         │                              ▼
    Sim adapter                   Real hardware (later)
```

**Principles**

- Same package for sim and real — only `EmbodimentPort` changes.
- Instinct owns driving. HUD Stop and the `estop` flag are the only kills. No confidence / watchdog / bumper veto.
- Perception (forward lidar, optional heuristic) still fills ranges; Instinct does not have to use them.
- UGVs only: differential-drive ground kinematics, 2D planar worlds.

## Racing instinct checkpoints

The point of this fork: train and compare learned Instinct checkpoints for
UGV racing / general off-road driving.

```bash
# 1. Collect pilot demos (Pilot mode in the ego sim, or auto-train on generated maps)
canopy test                       # drive around → logs/instinct_demo_*.jsonl

# 2. Train a checkpoint
pip install -e ".[train]"
python scripts/train_instinct.py \
  --data logs/instinct_demo_*.jsonl \
  --out models/racing_v1.onnx

# 3. Evaluate checkpoints headless — race loop by default, table per checkpoint
python scripts/eval_checkpoints.py --all                 # every models/*.onnx
python scripts/eval_checkpoints.py --checkpoint models/racing_v1.onnx
python scripts/eval_checkpoints.py --provider placeholder  # rules baseline

# Racing benchmark: seeded circuits (oval/kidney/figure8/slalom) from benchmarks/tracks.yaml
# Scores every checkpoint over all tracks: laps finished, collisions, mean progress, mean lap time
python scripts/eval_checkpoints.py --benchmark benchmarks/tracks.yaml --all

# Or a single scenario run (CI gate)
canopy test --headless --scenario sim/scenarios/stop_before_obstacle.yaml
```

## Benchmark tracks

`sim/trackgen.py` generates closed circuits deterministically per `(kind, seed)`
(string-seeded, so identical across processes): gate cones flank the racing
line (soft), barrier curbs sit at the edges (hard), and road segments give
lane-following a lane graph. Kinds: `oval`, `kidney`, `figure8`, `slalom`, and
`random` — an unseen circuit every seed (closed Catmull-Rom through jittered
control points: straights, sweepers, hairpins, esses). `benchmarks/tracks.yaml`
pins 8 fixed tracks for eval; use `random` + fresh seeds for training data so
the model never overfits the eval set (`checkpoint_lab.py round --random-tracks N`).

A run finishes on a full loop (`sim/lap.py` LapTracker — arc-length progress, not
just crossing the line); that time is the lap. The only guidance is the general
racing line (centerline points ahead, drawn orange, fed to Instinct as soft-nav)
plus a far-ahead direction goal 25 m up the line — no close summon point, so the
model picks its own line, braking and apex.

## Work sites (general UGV, not racing)

`benchmarks/worksites.yaml` pins seeded procedural wilds (off-road, obstacles,
NPC traffic) with a summon work goal, scored by arrival:
`eval_checkpoints.py --benchmark benchmarks/worksites.yaml --all`. The sim UI
has a **Work site** button for these.

**A lap is a real lap.** The rover spawns a few metres behind the start/finish
line; `sim/lap.py` measures forward progress along the centerline and the lap
completes only after the full loop is driven and the line is crossed again.
Lap time runs from the first line crossing. Runs that don't finish are scored
by progress (fraction of the loop covered), so "got halfway" beats "never moved".
Reversing lowers progress. The scorer also records the furthest lateral
deviation and time spent beyond the track half width (`off_track_sec`);
scenario asserts include `stay_on_track` (DNF past 8 s off the corridor), so a
model that leaves the track is penalized, not just slow.
`benchmarks/tracks.yaml` seeds are public practice tracks; keep a separate
held-out set for ranking entrants.

There is no summon point on tracks anymore: the session runs in `roam` mode
guided only by the racing line (`session._ego_guide`). `InstinctOutput` is
unchanged.

## Sensors

- **Lidar is real**: `canopy/sense/lidar.py` raycasts obstacles/heightmap each
  tick into hard/soft ranges (ahead/left/right) on every `Observation`.
- **Ego camera is optional**: any client may stream JPEGs as
  `{type: "ego_frame", jpeg_b64}` over `/ws`; they land on
  `Observation.image` for LearnedInstinct and in demo recordings. The web UI
  (`web/app.js`) renders a 160x120 top-down crop around the car and streams it
  at 5 Hz itself, so the learned model gets a real camera input out of the box.

## Checkpoint lab (agent training loop)

`scripts/checkpoint_lab.py` is the closed loop an AI agent drives to make
racing checkpoints better round over round:

```bash
# one round: collect on-policy demos with the champion on the benchmark
# tracks → fine-tune champion .pt → benchmark the new ONNX → leaderboard
# → promote to champion if better → print a JSON report with suggestions
python scripts/checkpoint_lab.py round --episodes 2 --epochs 15 --lr 5e-4

python scripts/checkpoint_lab.py report          # leaderboard table
python scripts/checkpoint_lab.py report --json   # machine-readable
```

State lives in `benchmarks/leaderboard.json` (every round's metrics + params)
and `benchmarks/champion.json` (current best checkpoint). Each round prints a
JSON report including a `suggest` block (more episodes, raise episode time,
which tracks DNF'd) so an agent — or you — can pick the next round's knobs.
Collection is fully headless (`canopy/train/headless_collect.py`): the state
vector carries odometry + lidar ranges, so checkpoints train without a camera.
Run rounds in a loop (or from separate agent sessions) and watch `report` —
promotion is lexicographic: more laps finished, fewer collisions, more
progress on unfinished tracks, lower mean lap time.

Point `configs/rc_rover.yaml` at a checkpoint with `instinct.model`.

## Collect Instinct demos

Pilot teleops; the harness writes labeled samples for behavior cloning:

```bash
# instinct_demo: true in configs/rc_rover.yaml (default on)
canopy test
# Pilot mode → drive around → samples append to logs/instinct_demo_*.jsonl
```

Each line: ego JPEG (base64), pose/odom, teleop, `teacher_path` (10 ego dots), `teacher_drive`.

## Perception

Ego camera → Instinct RGB. Forward lidar → hard/soft ranges. No YOLO.

| Provider | When |
|----------|------|
| `stub` | Default — lidar stamps ranges; camera is Instinct-only |
| `heuristic` | Optional RGB blob ranges (cones / blobs) fused with lidar |
| `auto` | Same as `stub` |

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## CLI

```bash
# Bridge for the ego sim — Instinct drives a random generated wilds map
canopy test

# Headless scenario (CI)
canopy test --headless --scenario sim/scenarios/stop_before_obstacle.yaml

# Interactive print loop (no UI)
canopy run --config configs/rc_rover.yaml --sim

# Software estop flag file
canopy estop --on
canopy estop --off
```

Hardware (`canopy run` without `--sim`) is not wired yet. It exits until that phase.

### Racing sim (in-repo)

The racing simulator lives in `web/` and is served by the bridge itself at
`/ui/` — no external repo, no build step. `ntrl-racing test` prints and opens
the URL (token in the query string; the bridge only answers loopback/`--host`
Host headers and `/ws` requires the token; set `CANOPY_ALLOWED_HOSTS` /
`CANOPY_WS_ORIGINS` when serving to another host).

The UI renders generated circuits top-down (asphalt ribbon from the lap
centerline, curbs, cones, trees, start/finish line), the ego car, Instinct's
path dots and the guide corridor, with a HUD for speed / lap / best lap /
progress. Sidebar: track kind (oval/kidney/figure8/slalom) + seed, the 8
benchmark tracks, Start/Stop, Roam/Pilot/Summon, auto-train, pilot
curriculum, sim speed. Send `{"type":"generate_track","kind":"oval","seed":11}`
over `/ws` to load a circuit; scenes with a `lap` block get lap scoring
(`sim/lap.py`) streamed in every `state` message under `lap`.

**Generate** builds a seeded off-road map (hills, trees, bushes, rocks, time of day). `canopy test` starts on one of these. Auto-train and **Pilot curriculum** each use a new world per episode so Instinct sees diverse ego-camera data (you drive the curriculum; Instinct drives auto-train). During curriculum an orange ground path is drawn for the human only; it is hidden from Instinct's ego camera. Physics is 2D; the rover and camera drape onto the heightmap. Spawn→goal is **8–35 m** on the default 80 m map, and a rover-width path must exist around trees and rocks (bushes are soft and do not block). On a custom map whose usable span is under 8 m, goal distance scales to 25–80% of that span instead of failing generation. Save/load keeps the heightmap, lighting, and seed on the scene document.

Path dots encode speed: **farther apart → faster**, **closer together → slower** (including maintain).

## Tests

```bash
.venv/bin/python -m pytest -q
# or
canopy test --headless
```

## Docs

See `canopy/types.py` for the `InstinctOutput` contract.
