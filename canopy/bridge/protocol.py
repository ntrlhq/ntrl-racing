"""WebSocket message helpers for the Canopy bridge."""

from __future__ import annotations

from typing import Any


def state_payload(
    *,
    t: float,
    driving: bool,
    mode: str,
    ego: dict[str, float],
    npcs: list[dict[str, Any]],
    path_dots: list[dict[str, float]],
    drive: str,
    confidence: float,
    action: str | None,
    summon_goal: dict[str, float] | None,
    arrived: bool,
    control_source: str = "instinct",
    cmd: dict[str, float] | None = None,
    thinking: dict[str, Any] | None = None,
    pedestrians: list[dict[str, Any]] | None = None,
    guide_path: list[dict[str, float]] | None = None,
    summon_waypoints: list[dict[str, float]] | None = None,
    events: list[dict[str, str]] | None = None,
    platform: str = "ugv",
    lap: dict[str, Any] | None = None,
    ugv_count: int = 1,
    ugvs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "type": "state",
        "t": t,
        "driving": driving,
        "mode": mode,
        "ego": ego,
        "npcs": npcs,
        "pedestrians": pedestrians or [],
        "events": events or [],
        "platform": platform,
        "path_dots": path_dots,
        "guide_path": guide_path or [],
        "drive": drive,
        "confidence": confidence,
        "action": action,
        "summon_goal": summon_goal,
        "summon_waypoints": summon_waypoints or [],
        "arrived": arrived,
        "control_source": control_source,
        "cmd": cmd or {"target_velocity": 0.0, "target_curvature": 0.0},
        "thinking": thinking or {},
        "lap": lap,
        "ugv_count": int(ugv_count),
        "ugvs": ugvs or [],
    }


def scene_sync_payload(
    *,
    scene: dict[str, Any],
    heightmap: dict[str, Any] | None,
    environment: dict[str, Any] | None,
    seed: int | None,
) -> dict[str, Any]:
    return {
        "type": "scene_sync",
        "scene": scene,
        "heightmap": heightmap,
        "environment": environment,
        "seed": seed,
    }
