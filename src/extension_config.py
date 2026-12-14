"""Paths and separately versioned settings for the exploratory extension."""
from functools import lru_cache
import os
import yaml
from src.config import PROJECT_ROOT

EXTENSION_CONFIG = PROJECT_ROOT / "configs/extensions.yaml"
PROFILE = os.environ.get("IDA_EXTENSION_PROFILE", "")
if PROFILE not in {"", "coke"}:
    raise ValueError(f"Unknown extension profile: {PROFILE}")
TABLES = PROJECT_ROOT / "outputs/tables/extensions"
MODELS = PROJECT_ROOT / "outputs/models/extensions"
FIGURES = PROJECT_ROOT / "outputs/figures/extensions"
if PROFILE:
    TABLES, MODELS, FIGURES = (path / PROFILE for path in (TABLES, MODELS, FIGURES))


@lru_cache(maxsize=1)
def extension_config():
    """Keep the original single-target config and original output files intact."""
    with EXTENSION_CONFIG.open() as stream:
        config = yaml.safe_load(stream)
    if PROFILE:
        with (PROJECT_ROOT / "configs" / f"{PROFILE}.yaml").open() as stream:
            for key, value in yaml.safe_load(stream).items():
                if isinstance(value, dict):
                    config[key].update(value)
                else:
                    config[key] = value
    return config


def ensure_directories():
    """Create only paths actually used by extension computations."""
    for path in [TABLES, MODELS, FIGURES]:
        path.mkdir(parents=True, exist_ok=True)
