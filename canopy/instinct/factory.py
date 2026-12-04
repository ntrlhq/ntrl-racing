"""Create InstinctProvider from config."""

from __future__ import annotations

from typing import Any

from canopy.instinct.learned import LearnedInstinct
from canopy.instinct.placeholder import PlaceholderInstinct


def create_instinct(config: dict[str, Any] | None = None) -> LearnedInstinct | PlaceholderInstinct:
    cfg = config or {}
    name = str(cfg.get("provider", "placeholder")).lower()
    if name in ("learned", "hybrid", "instinct", "bc", "onnx", "learned_only", "bc_only"):
        return LearnedInstinct()
    if name in ("placeholder", "rules", "rule", "stub"):
        return PlaceholderInstinct()
    raise ValueError(f"unknown instinct provider {name!r}")
