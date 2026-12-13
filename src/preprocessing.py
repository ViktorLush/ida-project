"""Shared target transformation.

Instructor yearly definition from configs/experiment.yaml:

Non-user (0): CL0, CL1, CL2 — no reported consumption within the last 12 months.
User (1): CL3, CL4, CL5, CL6 — reported consumption within the last 12 months.

This is not the original Fehrman paper binarization, which treated CL2 as User.
Feature encoding uses documented categories, never quantified category distances.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config
from src.data import (
    CONSUMPTION_LEVELS, DEMOGRAPHIC_CODE_MAPS, INPUT_COLS,
    NOMINAL_CATEGORICAL_COLS, ORDERED_CATEGORICAL_COLS, PSYCHOLOGICAL_COLS,
)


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
    if (target.get("definition") != "yearly" or nonuser != CONSUMPTION_LEVELS[:3]
            or user != CONSUMPTION_LEVELS[3:]):
        raise ValueError("Locked yearly definition requires CL0-CL2 vs CL3-CL6")
    return nonuser, user


def yearly_user_flag(series: pd.Series, config: dict | None = None) -> pd.Series:
    """Return 1 for past-year users and 0 for non-users."""
    nonuser_levels, user_levels = yearly_levels(config)
    unknown = ~series.isin(nonuser_levels + user_levels)
    if bool(unknown.any()):
        bad = sorted(series[unknown].astype(str).unique())
        raise ValueError(f"Unexpected consumption codes: {bad}")
    return series.isin(user_levels).astype("int64")


def documented_codes(column: str) -> list[float]:
    """Return source categories; insertion order is the documented ordinal order."""
    return [float(code) for code in DEMOGRAPHIC_CODE_MAPS[column]]


class OrderedThresholdEncoder(TransformerMixin, BaseEstimator):
    """Represent each ordered category by K-1 indicators of crossed boundaries.

    This preserves order without treating the source's unequal numeric gaps as
    distances. Linear coefficients can differ at each boundary. In distance-based
    models each crossed boundary contributes equally, an explicit rank assumption.
    Categories are fixed by source documentation, not learned on test rows.
    """

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.n_features_in_ = len(self.columns)
        self.transform(X)  # Reject undocumented codes before model fitting.
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        blocks = []
        for j, column in enumerate(self.columns):
            codes = np.asarray(documented_codes(column))
            if not np.isin(values[:, j], codes).all():
                raise ValueError(f"Unknown or missing {column} category")
            ranks = np.argmax(values[:, j, None] == codes, axis=1)
            blocks.append((ranks[:, None] >= np.arange(1, len(codes))).astype(float))
        return np.hstack(blocks)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([
            f"{col}_ge_{label}" for col in self.columns
            for label in list(DEMOGRAPHIC_CODE_MAPS[col].values())[1:]
        ], dtype=object)


def make_preprocessor(attributes=None) -> ColumnTransformer:
    """Build fold-fitted encoding and psychological scaling for original inputs.

    Fixed source categories retain valid levels absent from a training fold.
    Full one-hot columns avoid inventing a reference distance for nominal levels;
    regularisation handles redundancy. No imputation: verified data are complete.
    """
    attributes = list(INPUT_COLS if attributes is None else attributes)
    if not attributes or set(attributes) - set(INPUT_COLS):
        raise ValueError("Use one or more original input attributes only")
    ordered = [c for c in ORDERED_CATEGORICAL_COLS if c in attributes]
    nominal = [c for c in NOMINAL_CATEGORICAL_COLS if c in attributes]
    scores = [c for c in PSYCHOLOGICAL_COLS if c in attributes]
    transformers = []
    if ordered:
        transformers.append(("ordered", OrderedThresholdEncoder(ordered), ordered))
    if nominal:
        categories = [sorted(documented_codes(c)) for c in nominal]
        transformers.append(("nominal", OneHotEncoder(
            categories=categories, sparse_output=False, handle_unknown="error"
        ), nominal))
    if scores:
        transformers.append(("scores", StandardScaler(), scores))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def analysis_frame(frame: pd.DataFrame, exclude_semeron: bool | None = None):
    """Apply the declared cohort rule without changing or mutating raw data."""
    if exclude_semeron is None:
        exclude_semeron = load_config()["semeron"]["exclude_any_use"]
    if not isinstance(exclude_semeron, bool):
        raise ValueError("Semeron inclusion must be explicitly decided")
    return frame.loc[frame.Semer.eq("CL0")].copy() if exclude_semeron else frame.copy()
