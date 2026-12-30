"""Configuration loader for NaijaLM YAML configs and environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        candidate = CONFIGS_DIR / cfg_path
        if candidate.exists():
            cfg_path = candidate
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {cfg_path}, got {type(data).__name__}")
    return data


def env_or_default(key: str, default: str = "") -> str:
    """Return environment variable value or default when unset/empty."""
    val = os.getenv(key)
    return val if val not in (None, "") else default
