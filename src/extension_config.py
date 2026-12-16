"""Coke experiment settings and local evidence paths."""
from src.config import PROJECT_ROOT, load_config

COKE_CONFIG = PROJECT_ROOT / "configs/coke.yaml"
TABLES = PROJECT_ROOT / "outputs/tables/extensions/coke"
MODELS = PROJECT_ROOT / "outputs/models/extensions/coke"
FIGURES = PROJECT_ROOT / "outputs/figures/extensions/coke"


def extension_config():
    """Read the Coke settings that supplement the common protocol."""
    return load_config(COKE_CONFIG)


def ensure_directories():
    for path in (TABLES, MODELS, FIGURES):
        path.mkdir(parents=True, exist_ok=True)
