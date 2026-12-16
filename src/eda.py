"""Descriptive rates and plots for the Coke cohort."""
from __future__ import annotations

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import DEMOGRAPHIC_COLS, DEMOGRAPHIC_CODE_MAPS, PSYCHOLOGICAL_COLS, decode_demographic
from src.evaluation import selected_target
from src.extension_config import TABLES
from src.preprocessing import yearly_user_flag


def category_rates(frame):
    """Return group counts, yearly rates and descriptive Wilson intervals."""
    rows = []
    target = selected_target()
    y = yearly_user_flag(frame[target])
    for column in DEMOGRAPHIC_COLS:
        labels = decode_demographic(frame[column], column)
        for label in DEMOGRAPHIC_CODE_MAPS[column].values():
            group = y[labels.eq(label)]
            n, k = len(group), int(group.sum())
            if n == 0:
                continue
            p = k / n
            z = 1.96
            center = (p + z*z/(2*n))/(1+z*z/n)
            half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
            rows.append(dict(target=target, attribute=column, category=label,
                             n=n, n_user=k, user_rate=p,
                             lower=center-half, upper=center+half))
    return pd.DataFrame(rows)


def run_eda(frame):
    """Save Coke group rates and Wilson intervals."""
    TABLES.mkdir(parents=True, exist_ok=True)
    rates = category_rates(frame)
    rates.to_csv(TABLES / "eda_category_rates.csv", index=False)
    return rates


def score_distribution_figure(frame):
    """Plot the original distributions of eligible psychological inputs."""
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for column, ax in zip(PSYCHOLOGICAL_COLS, axes.flat):
        ax.hist(frame[column], bins=20, color="#486581")
        ax.set(title=column, xlabel="Source quantified score", ylabel="Respondents")
    for ax in list(axes.flat)[len(PSYCHOLOGICAL_COLS):]:
        ax.axis("off")
    fig.tight_layout()
    return fig
