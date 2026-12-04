# Agent rules

1. **Instinct** = brain (`LearnedInstinct` ONNX). **Harness** = loop (sensors, controller, log, sim adapter). Instinct owns driving — HUD Stop and the `estop` flag are the only kills; do not add driving vetoes.
2. This fork is **UGV-only** (ground robots, differential drive, 2D sim). No aircraft / UAV / interceptor work — do not reintroduce it.
3. Current phase is learned Instinct in sim, with a focus on **racing checkpoints** (train + eval of ONNX Instincts for fast UGV driving).
4. Do not change the `InstinctOutput` schema (`canopy/types.py`) without updating docs and tests.
5. Before finishing: run `.venv/bin/python -m pytest -q`. The sim frontend lives in ntrlhq/canopy-command (`/ego.html`), not here.
