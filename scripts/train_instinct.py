#!/usr/bin/env python3
"""Train Instinct v0 from pilot demo JSONL (behavior cloning).

Usage:
  pip install -e ".[train]"
  python scripts/train_instinct.py --data logs/instinct_demo_*.jsonl --out models/instinct_v0.onnx
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import random
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canopy.instinct.learned import (
    DOT_DIM,
    DRIVE_LABELS,
    GOAL_NORM_M,
    IMG_H,
    IMG_W,
    N_DOTS,
    RANGE_NORM_M,
    STATE_DIM,
    ego_goal,
    preprocess_image,
)
from canopy.instinct.net import InstinctNet, export_onnx
from canopy.types import Pose


def _load_rows(patterns: list[str]) -> tuple[list[dict], int]:
    """Parse JSONL files; one corrupt line doesn't kill the whole log."""
    rows: list[dict] = []
    bad = 0
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        bad += 1
    return rows, bad


def _decode_image(row: dict) -> np.ndarray | None:
    b64 = row.get("jpeg_b64")
    if not b64:
        return None
    try:
        from PIL import Image

        raw = base64.b64decode(b64)
        img = Image.open(BytesIO(raw)).convert("RGB")
        return np.asarray(img, dtype=np.uint8)
    except Exception:
        return None


def _norm_range(v: Any) -> float:
    if v is None:
        return 1.0
    try:
        return max(0.0, min(RANGE_NORM_M, float(v))) / RANGE_NORM_M
    except (TypeError, ValueError):
        return 1.0


def row_to_tensors(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    img = _decode_image(row)
    # Camera-less rows (headless collection) train on a zero image — the
    # state vector (odometry + ranges) still carries the signal.
    image_t = preprocess_image(img) if img is not None else np.zeros((1, 3, IMG_H, IMG_W), dtype=np.float32)
    odom = row.get("odometry") or {}
    ranges = row.get("ranges") or {}
    vx = float(odom.get("vx", 0.0))
    omega = float(odom.get("omega", 0.0))
    pose_d = row.get("pose") or {}
    goal_d = row.get("summon_goal")
    if (
        isinstance(goal_d, dict)
        and "x" in goal_d
        and "y" in goal_d
        and isinstance(pose_d, dict)
        and "x" in pose_d
        and "y" in pose_d
    ):
        pose = Pose(
            x=float(pose_d["x"]),
            y=float(pose_d["y"]),
            theta=float(pose_d.get("theta", 0.0)),
        )
        goal = Pose(
            x=float(goal_d["x"]),
            y=float(goal_d["y"]),
            theta=float(goal_d.get("theta", 0.0)),
        )
        gfwd, gleft = ego_goal(pose, goal)
    else:
        gfwd, gleft = GOAL_NORM_M, 0.0
    state = np.asarray(
        [[
            max(-2.0, min(2.0, vx / 4.0)),
            max(-2.0, min(2.0, omega / 2.0)),
            _norm_range(ranges.get("ahead")),
            _norm_range(ranges.get("left")),
            _norm_range(ranges.get("right")),
            _norm_range(ranges.get("soft_ahead")),
            _norm_range(ranges.get("soft_left")),
            _norm_range(ranges.get("soft_right")),
            gfwd / GOAL_NORM_M,
            gleft / GOAL_NORM_M,
        ]],
        dtype=np.float32,
    )
    tpath = row.get("teacher_path") or []
    if len(tpath) < N_DOTS:
        return None
    flat = []
    for i in range(N_DOTS):
        flat.append(float(tpath[i]["x"]))
        flat.append(float(tpath[i]["y"]))
    path = np.asarray(flat, dtype=np.float32)
    drive = str(row.get("teacher_drive", "maintain"))
    if drive not in DRIVE_LABELS:
        drive = "maintain"
    di = DRIVE_LABELS.index(drive)
    return image_t[0], state[0], path, di


def train(
    data_patterns: list[str],
    out: str,
    *,
    init: str | None = None,
    epochs: int = 40,
    batch: int = 32,
    lr: float = 1e-3,
    seed: int = 0,
    verbose: bool = True,
) -> bool:
    """Train Instinct BC → ONNX (+ .pt next to it). Returns success.

    ``init`` fine-tunes from an existing .pt checkpoint instead of scratch.
    """
    try:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        print("Install train extras: pip install -e \".[train]\"", file=sys.stderr)
        return False

    random.seed(seed)
    torch.manual_seed(seed)

    rows, bad_lines = _load_rows(data_patterns)
    samples = []
    skipped_stop = 0
    skipped_reverse = 0
    skipped_bad = 0
    for row in rows:
        try:
            item = row_to_tensors(row)
        except Exception:
            skipped_bad += 1
            continue
        if item is None:
            continue
        # Drop idle STOP frames — they teach a deadly latch: vx=0 → stop forever
        if item[3] == DRIVE_LABELS.index("stop"):
            skipped_stop += 1
            continue
        # Drop reverse teacher paths and extreme off-track outliers
        path_xyz = item[2].reshape(N_DOTS, DOT_DIM)
        if float(path_xyz[:, 0].mean()) < 0.0 or float(np.abs(path_xyz).max()) > 6.0:
            skipped_reverse += 1
            continue
        samples.append(item)
    if len(samples) < 10:
        print(f"Need ≥10 usable samples, got {len(samples)} from {len(rows)} rows", file=sys.stderr)
        return False

    images = torch.from_numpy(np.stack([s[0] for s in samples]))
    states = torch.from_numpy(np.stack([s[1] for s in samples]))
    paths = torch.from_numpy(np.stack([s[2] for s in samples]))
    drives = torch.tensor([s[3] for s in samples], dtype=torch.long)

    n = len(samples)
    n_val = max(1, n // 10)
    perm = torch.randperm(n)
    train_idx, val_idx = perm[n_val:], perm[:n_val]

    def subset(idx: torch.Tensor) -> TensorDataset:
        return TensorDataset(images[idx], states[idx], paths[idx], drives[idx])

    train_loader = DataLoader(subset(train_idx), batch_size=batch, shuffle=True)
    val_loader = DataLoader(subset(val_idx), batch_size=batch)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = InstinctNet().to(device)
    if init:
        init_path = Path(init)
        if not init_path.is_absolute():
            init_path = ROOT / init_path
        blob = torch.load(init_path, map_location=device, weights_only=True)
        state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        # Legacy checkpoints may have a different state width — keep only the
        # tensors whose shapes still match (the head input layer re-inits).
        current = model.state_dict()
        filtered = {
            k: v for k, v in state.items()
            if k in current and current[k].shape == v.shape
        }
        skipped = sorted(set(state) - set(filtered))
        model.load_state_dict(filtered, strict=False)
        if verbose:
            note = f" (partial: re-init {skipped})" if skipped else ""
            print(f"fine-tuning from {init_path}{note}")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs), eta_min=lr * 0.05
    )

    # Class weights from remaining labels (stop already dropped)
    counts = torch.bincount(drives, minlength=len(DRIVE_LABELS)).float().clamp(min=1.0)
    class_w = (counts.sum() / (len(DRIVE_LABELS) * counts)).to(device)

    if verbose:
        print(
            f"samples={n} skipped_stop={skipped_stop} skipped_reverse={skipped_reverse} "
            f"bad_rows={skipped_bad + bad_lines} "
            f"train={len(train_idx)} val={len(val_idx)} img={IMG_H}x{IMG_W} "
            f"state={STATE_DIM} dot={DOT_DIM}"
        )

    best_val = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for img, st, yp, yd in train_loader:
            img, st, yp, yd = img.to(device), st.to(device), yp.to(device), yd.to(device)
            st_aug = st.clone()
            yp_aug = yp.clone()
            img_aug = img
            # Exact left-right mirror augmentation (eliminates turn-direction bias)
            if st_aug.size(1) >= 10:
                flip = torch.rand(st_aug.size(0), device=device) < 0.5
                if flip.any():
                    img_aug = img.clone()
                    img_aug[flip] = torch.flip(img_aug[flip], dims=[-1])
                    st_aug[flip, 1] = -st_aug[flip, 1]  # omega
                    hl, hr = st_aug[flip, 3].clone(), st_aug[flip, 4].clone()
                    st_aug[flip, 3], st_aug[flip, 4] = hr, hl
                    sl, sr = st_aug[flip, 6].clone(), st_aug[flip, 7].clone()
                    st_aug[flip, 6], st_aug[flip, 7] = sr, sl
                    st_aug[flip, 9] = -st_aug[flip, 9]  # goal_left
                    yp_aug[flip, 1::2] = -yp_aug[flip, 1::2]
            # Break BC inertia / causal confusion: prevent copying previous
            # (vx, omega) directly into speed & curvature instead of reading ranges + goal
            if st_aug.size(1) >= 2:
                rand_odom = torch.rand(st_aug.size(0), device=device) < 0.5
                if rand_odom.any():
                    n_r = int(rand_odom.sum())
                    st_aug[rand_odom, 0] = torch.empty(n_r, device=device).uniform_(0.0, 1.8)
                    st_aug[rand_odom, 1] = torch.empty(n_r, device=device).uniform_(-1.0, 1.0)
            # Headless rows without a camera have all-zero images; real-camera rows
            # get slight brightness/contrast/noise jitter so PIL and browser Canvas
            # frames match seamlessly.
            zero_img = img_aug.abs().amax(dim=(1, 2, 3)) < 1e-6
            real_img = ~zero_img
            if real_img.any():
                if img_aug is img:
                    img_aug = img.clone()
                n_r = int(real_img.sum())
                gain = torch.empty((n_r, 3, 1, 1), device=device).uniform_(0.90, 1.10)
                bias = torch.empty((n_r, 3, 1, 1), device=device).uniform_(-0.04, 0.04)
                jitter = torch.empty((n_r, 3, IMG_H, IMG_W), device=device).uniform_(-0.02, 0.02)
                img_aug[real_img] = (img_aug[real_img] * gain + bias + jitter).clamp(0.0, 1.0)
            synth_mask = zero_img & (torch.rand(img_aug.size(0), device=device) < 0.5)
            if synth_mask.any():
                if img_aug is img:
                    img_aug = img.clone()
                n_s = int(synth_mask.sum())
                base_col = torch.rand((n_s, 3, 1, 1), device=device) * 0.7
                noise = torch.rand((n_s, 3, IMG_H, IMG_W), device=device) * 0.4
                img_aug[synth_mask] = (base_col + noise).clamp(0.0, 1.0)
            pred_p, pred_d = model(img_aug, st_aug)
            loss = 5.0 * F.mse_loss(pred_p, yp_aug) + 0.35 * F.cross_entropy(pred_d, yd, weight=class_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * img.size(0)
        tr_loss /= max(len(train_idx), 1)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for img, st, yp, yd in val_loader:
                img, st, yp, yd = img.to(device), st.to(device), yp.to(device), yd.to(device)
                pred_p, pred_d = model(img, st)
                loss = 5.0 * F.mse_loss(pred_p, yp) + 0.35 * F.cross_entropy(pred_d, yd, weight=class_w)
                va_loss += float(loss.item()) * img.size(0)
        va_loss /= max(len(val_idx), 1)
        sched.step()
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(f"epoch {epoch:3d}  train={tr_loss:.4f}  val={va_loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to("cpu")

    out_path = Path(out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pt_path = out_path.with_suffix(".pt")
    torch.save({"model": model.state_dict(), "drive_labels": DRIVE_LABELS}, pt_path)
    export_onnx(model, str(out_path))
    if verbose:
        print(f"wrote {pt_path}")
        print(f"wrote {out_path}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Instinct BC → ONNX")
    ap.add_argument("--data", nargs="+", required=True, help="JSONL glob(s)")
    ap.add_argument("--out", default="models/instinct_v0.onnx")
    ap.add_argument("--init", default=None, help="optional .pt checkpoint to fine-tune from")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ok = train(
        args.data,
        args.out,
        init=args.init,
        epochs=args.epochs,
        batch=args.batch,
        lr=args.lr,
        seed=args.seed,
    )
    if ok and not args.out:
        print("Set instinct.provider: learned and instinct.model to this onnx, then restart.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
