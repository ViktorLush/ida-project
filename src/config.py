"""Project paths and experiment settings.

Settings live in `configs/experiment.yaml` so teammates share one seed, one
target definition and one set of paths. Paths are relative to the project root.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.yaml"


@lru_cache(maxsize=2)
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the common experiment settings or the specified YAML."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return data


def clear_config_cache() -> None:
    """Drop the loaded config. Used by tests after writing a temporary file."""
    load_config.cache_clear()
