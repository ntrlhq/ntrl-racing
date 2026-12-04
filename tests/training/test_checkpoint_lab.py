"""Headless collection + checkpoint lab loop tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from canopy.train.headless_collect import collect


def test_collect_writes_ranged_rows(tmp_path: Path) -> None:
    out = tmp_path / "lab.jsonl"
    r = asyncio.run(
        collect(
            "configs/rc_rover.yaml",
            out_path=str(out),
            tracks=[(11, "oval")],
            episodes_per_track=1,
            max_episode_sec=5.0,
            demo_hz=20.0,
            provider="placeholder",
            seed=1,
        )
    )
    assert r["samples"] > 0
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert len(rows) == r["samples"]
    row = rows[0]
    assert "ranges" in row and "ahead" in row["ranges"]
    assert len(row["teacher_path"]) >= 5
    assert row["odometry"]["vx"] is not None
    assert "arrived" in r and "collided" in r


def test_lab_round_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One tiny round: collect → train (torch) → eval → leaderboard entry."""
    torch = pytest.importorskip("torch")
    import scripts.checkpoint_lab as lab

    monkeypatch.setattr(lab, "LEADERBOARD", tmp_path / "leaderboard.json")
    monkeypatch.setattr(lab, "CHAMPION", tmp_path / "champion.json")
    # point the default champion at a fresh scratch model so we don't touch models/
    scratch_pt = tmp_path / "init.pt"
    from canopy.instinct.net import InstinctNet

    torch.save({"model": InstinctNet().state_dict(), "drive_labels": lab.DEFAULT_MODEL and ("stop", "crawl", "maintain", "accelerate")}, scratch_pt)
    monkeypatch.setattr(lab, "DEFAULT_PT", str(scratch_pt))
    monkeypatch.setattr(lab, "DEFAULT_MODEL", str(scratch_pt.with_suffix(".onnx")))
    # keep outputs in tmp
    monkeypatch.setattr(lab, "ROOT", lab.ROOT)  # models still land in repo; acceptable for test? no — redirect:
    monkeypatch.setattr(lab, "BENCH_DIR", tmp_path)

    class Args:
        round = 1
        config = "configs/rc_rover.yaml"
        benchmark = "benchmarks/tracks.yaml"
        tracks = 2
        episodes = 1
        wilds = 0
        episode_sec = 5.0
        demo_hz = 20.0
        duration = 8.0
        epochs = 1
        batch = 8
        lr = 1e-3
        seed = 0
        teacher = "placeholder"
        finetune = True
        quiet = True

    # redirect model output into tmp as well
    orig_train = lab.train

    def train_to_tmp(data, out, **kw):
        return orig_train(data, str(tmp_path / Path(out).name), **kw)

    monkeypatch.setattr(lab, "train", train_to_tmp)
    # collect writes under ROOT/logs — redirect via out_path absolute
    report = asyncio.run(lab.run_round(Args()))
    assert report["status"] == "ok"
    assert report["metrics"]["tracks"] == 2
    lb = json.loads((tmp_path / "leaderboard.json").read_text())
    assert len(lb) == 1 and lb[0]["round"] == 1
