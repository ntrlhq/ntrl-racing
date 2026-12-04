"""YAML config / scenario loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {p}")
    return data


def resolve_path(base: Path, maybe_relative: str) -> Path:
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    # Try relative to CWD, then relative to base's parent (repo root if base is configs/)
    if p.exists():
        return p.resolve()
    cand = (base.parent / p).resolve()
    if cand.exists():
        return cand
    # Walk up from base looking for file
    for parent in base.parents:  # base.parents already includes base.parent
        cand = (parent / p).resolve()
        if cand.exists():
            return cand
    return (Path.cwd() / p).resolve()
