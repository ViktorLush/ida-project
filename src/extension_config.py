"""Paths and separately versioned settings for the exploratory extension."""
from functools import lru_cache
import yaml
from src.config import PROJECT_ROOT

EXTENSION_CONFIG = PROJECT_ROOT / "configs/extensions.yaml"
TABLES = PROJECT_ROOT / "outputs/tables/extensions"
MODELS = PROJECT_ROOT / "outputs/models/extensions"
FIGURES = PROJECT_ROOT / "outputs/figures/extensions"


@lru_cache(maxsize=1)
def extension_config():
    """Keep the original single-target config and original output files intact."""
    with EXTENSION_CONFIG.open() as stream:
        config = yaml.safe_load(stream)
    return config


def ensure_directories():
    """Create only paths actually used by extension computations."""
    for path in [TABLES, MODELS, FIGURES]:
        path.mkdir(parents=True, exist_ok=True)
