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
        random_tracks = 0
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


def test_state_features_and_row_to_tensors_encode_goal_and_soft_ranges() -> None:
    from canopy.instinct.learned import GOAL_NORM_M, RANGE_NORM_M, STATE_DIM, state_features
    from canopy.types import Observation, Odometry, Pose
    from scripts.train_instinct import row_to_tensors

    obs = Observation(
        timestamp=0.0,
        odometry=Odometry(vx=4.0, omega=1.0),
        obstacle_range_ahead=10.0,
        obstacle_range_left=4.0,
        obstacle_range_right=8.0,
        soft_range_ahead=6.0,
        soft_range_left=2.0,
        soft_range_right=12.0,
    )
    pose = Pose(x=1.0, y=2.0, theta=0.0)
    goal = Pose(x=7.0, y=5.0, theta=0.0)  # +6 fwd, +3 left in ego frame
    feats = state_features(obs, pose=pose, goal=goal)
    assert len(feats) == STATE_DIM == 10
    assert feats[0] == pytest.approx(1.0)
    assert feats[1] == pytest.approx(0.5)
    assert feats[2] == pytest.approx(10.0 / RANGE_NORM_M)
    assert feats[6] == pytest.approx(2.0 / RANGE_NORM_M)
    assert feats[7] == pytest.approx(12.0 / RANGE_NORM_M)
    assert feats[8] == pytest.approx(6.0 / GOAL_NORM_M)
    assert feats[9] == pytest.approx(3.0 / GOAL_NORM_M)

    row = {
        "pose": {"x": 1.0, "y": 2.0, "theta": 0.0},
        "summon_goal": {"x": 7.0, "y": 5.0, "theta": 0.0},
        "odometry": {"vx": 4.0, "omega": 1.0},
        "ranges": {
            "ahead": 10.0,
            "left": 4.0,
            "right": 8.0,
            "soft_ahead": 6.0,
            "soft_left": 2.0,
            "soft_right": 12.0,
        },
        "teacher_path": [{"x": 0.25 * (i + 1), "y": 0.0, "t": 0.1 * (i + 1)} for i in range(10)],
        "teacher_drive": "maintain",
    }
    tensors = row_to_tensors(row)
    assert tensors is not None
    _, state_t, _, _ = tensors
    assert list(state_t) == pytest.approx(feats, abs=1e-5)

    # Roam mode on circuits: goal is None, guide supplies the ego-frame lookahead
    from canopy.types import PathDot

    guide = [PathDot(x=0.25 * (i + 1), y=0.1 * (i + 1), t=0.1 * (i + 1)) for i in range(10)]
    g_feats = state_features(obs, pose=pose, goal=None, guide=guide)
    assert g_feats[8] == pytest.approx(2.5 / GOAL_NORM_M)
    assert g_feats[9] == pytest.approx(1.0 / GOAL_NORM_M)


def test_collect_dagger_racer_expert_writes_soft_ranges(tmp_path: Path) -> None:
    out = tmp_path / "dagger.jsonl"
    r = asyncio.run(
        collect(
            "configs/racing.yaml",
            out_path=str(out),
            tracks=[(11, "oval")],
            episodes_per_track=2,
            max_episode_sec=4.0,
            demo_hz=10.0,
            provider="racer",
            expert_provider="racer",
            seed=7,
        )
    )
    assert r["samples"] > 0
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert rows[0]["teacher"] == "expert"
    assert "soft_left" in rows[0]["ranges"] and "soft_right" in rows[0]["ranges"]
    assert all(d["x"] > 0 for d in rows[0]["teacher_path"])

