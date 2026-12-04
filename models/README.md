# Instinct models

| File | Role |
|------|------|
| `instinct_v0.onnx` | First heartbeat — BC from pilot demos (tiny CNN) |
| `racing_*.onnx` | Racing checkpoints — name new ones `racing_<tag>.onnx`; `scripts/eval_checkpoints.py --all` scores them all on `sim/scenarios/race_loop.yaml` |

Train / retrain Instinct:

```bash
pip install -e ".[train]"
python scripts/train_instinct.py \
  --data logs/instinct_demo_*.jsonl \
  --out models/instinct_v0.onnx
```

Switch in `configs/rc_rover.yaml`:

```yaml
instinct:
  provider: learned   # or placeholder
  model: models/instinct_v0.onnx
```
