"""Checkpoint eval script runs a scenario per checkpoint and reports metrics."""

from __future__ import annotations

import asyncio
from pathlib import Path

from scripts.eval_checkpoints import _eval_one
from tests.support import REPO_ROOT


def test_eval_placeholder_on_race_loop() -> None:
    scenario = REPO_ROOT / "sim" / "scenarios" / "race_loop.yaml"
    r = asyncio.run(_eval_one(scenario, {"provider": "placeholder"}))
    assert r["ticks"] > 0
    assert isinstance(r["min_dist"], float)
    assert r["dist_goal"] >= 0.0
    assert isinstance(r["collided"], bool)
