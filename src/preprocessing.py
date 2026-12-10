"""Shared target transformation.

Instructor yearly definition from configs/experiment.yaml:

Non-user (0): CL0, CL1, CL2 — no reported consumption within the last 12 months.
User (1): CL3, CL4, CL5, CL6 — reported consumption within the last 12 months.

This is not the original Fehrman paper binarization, which treated CL2 as User.
Feature encoding and scaling belong here later; they are not implemented yet.
"""

from __future__ import annotations

import pandas as pd

from src.config import load_config
from src.data import CONSUMPTION_LEVELS


def yearly_levels(config: dict | None = None) -> tuple[list[str], list[str]]:
    """Return (nonuser_levels, user_levels) from the shared experiment config."""
    target = (config or load_config())["target"]
    nonuser = list(target["nonuser_levels"])
    user = list(target["user_levels"])
    combined = nonuser + user
    if sorted(combined) != sorted(CONSUMPTION_LEVELS):
        raise ValueError(
            "Yearly levels must be a partition of CL0–CL6. "
            f"nonuser={nonuser}; user={user}"
        )
    if set(nonuser) & set(user):
        raise ValueError("User and non-user levels overlap")
    return nonuser, user


def yearly_user_flag(series: pd.Series, config: dict | None = None) -> pd.Series:
    """Return 1 for past-year users and 0 for non-users."""
    nonuser_levels, user_levels = yearly_levels(config)
    unknown = ~series.isin(nonuser_levels + user_levels)
    if bool(unknown.any()):
        bad = sorted(series[unknown].astype(str).unique())
        raise ValueError(f"Unexpected consumption codes: {bad}")
    return series.isin(user_levels).astype("int64")
