"""Descriptive tables and Matplotlib/Seaborn figures, with no fitted classifiers."""

from __future__ import annotations

import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import PROJECT_ROOT, load_config
from src.data import (DEMOGRAPHIC_COLS, DEMOGRAPHIC_CODE_MAPS,
                      PSYCHOLOGICAL_COLS, REAL_SUBSTANCE_COLS, decode_demographic)
from src.preprocessing import analysis_frame, yearly_user_flag

TABLES = PROJECT_ROOT / "outputs/tables"
FIGURES = PROJECT_ROOT / "outputs/figures"
COLORS = ["#486581", "#0b8d80"]


def save_figure(fig, name):
    """Save consistent publication figures directly from computation."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def candidate_category_rates(frame, candidates):
    """Return group counts, yearly rates and descriptive Wilson intervals."""
    rows = []
    for target in candidates:
        y = yearly_user_flag(frame[target])
        for column in DEMOGRAPHIC_COLS:
            labels = decode_demographic(frame[column], column)
            for label in DEMOGRAPHIC_CODE_MAPS[column].values():
                group = y[labels.eq(label)]
                n, k = len(group), int(group.sum())
                p = k / n
                z = 1.96
                center = (p + z*z/(2*n))/(1+z*z/n)
                half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
                rows.append(dict(target=target, attribute=column, category=label,
                                 n=n, n_user=k, user_rate=p,
                                 lower=center-half, upper=center+half))
    return pd.DataFrame(rows)


def run_eda(frame):
    """Write EDA for every input and both predeclared candidate substances."""
    frame = analysis_frame(frame)
    candidates = load_config()["target"]["candidates"]
    TABLES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.0, palette=COLORS)
    counts = pd.DataFrame([
        dict(substance=c, n_nonuser=int((yearly_user_flag(frame[c]) == 0).sum()),
             n_user=int(yearly_user_flag(frame[c]).sum()),
             user_rate=float(yearly_user_flag(frame[c]).mean()))
        for c in REAL_SUBSTANCE_COLS
    ]).sort_values("user_rate")
    counts.to_csv(TABLES / "eda_class_balance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(counts.substance, counts.user_rate*100, color=COLORS[1])
    ax.axvline(50, color=COLORS[0], linestyle="--")
    ax.set(xlabel="Reported past-year users (%)", xlim=(0, 100),
           title="Yearly class balance across real substances (n = 1,885)")
    save_figure(fig, "eda_class_balance")

    frame[PSYCHOLOGICAL_COLS].describe().T.to_csv(TABLES / "eda_score_summary.csv")
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for col, ax in zip(PSYCHOLOGICAL_COLS, axes.flat):
        ax.hist(frame[col], bins=20, color=COLORS[0])
        ax.set(title=col, xlabel="Source quantified score", ylabel="Respondents")
    for ax in list(axes.flat)[len(PSYCHOLOGICAL_COLS):]:
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, "eda_score_distributions")

    rates = candidate_category_rates(frame, candidates)
    rates.to_csv(TABLES / "eda_category_rates.csv", index=False)
    for column in DEMOGRAPHIC_COLS:
        subset = rates[rates.attribute.eq(column)]
        labels = list(DEMOGRAPHIC_CODE_MAPS[column].values())
        wrapped = [textwrap.fill(s, 30) for s in labels]
        fig, axes = plt.subplots(1, 2, figsize=(13, max(4, .57*len(labels))))
        group = subset[subset.target.eq(candidates[0])]
        axes[0].barh(np.arange(len(labels)), group.n, color=COLORS[0])
        axes[0].set_yticks(np.arange(len(labels)), wrapped)
        axes[0].set(xlabel="Respondents", title=f"{column}: input distribution")
        for j, target in enumerate(candidates):
            g = subset[subset.target.eq(target)]
            pos = np.arange(len(labels))+(j-.5)*.16
            axes[1].errorbar(g.user_rate, pos,
                            xerr=[g.user_rate-g.lower, g.upper-g.user_rate],
                            fmt="o", color=COLORS[j], label=target, capsize=3)
        axes[1].set_yticks(np.arange(len(labels)), wrapped)
        axes[1].set(xlabel="Past-year user proportion (Wilson 95% interval)",
                    xlim=(0,1), title="Candidate targets by category")
        axes[1].legend()
        for ax in axes:
            ax.invert_yaxis()
        fig.tight_layout()
        save_figure(fig, f"eda_{column.lower()}")

    effects = []
    for target in candidates:
        y = yearly_user_flag(frame[target])
        fig, axes = plt.subplots(3, 3, figsize=(12,9))
        for col, ax in zip(PSYCHOLOGICAL_COLS, axes.flat):
            a, b = frame.loc[y.eq(0),col], frame.loc[y.eq(1),col]
            pooled = np.sqrt(((len(a)-1)*a.var()+(len(b)-1)*b.var())/(len(a)+len(b)-2))
            effects.append(dict(target=target, attribute=col, nonuser_mean=a.mean(),
                                user_mean=b.mean(), standardized_mean_difference=(b.mean()-a.mean())/pooled))
            sns.boxplot(x=y.map({0:"Non-user",1:"User"}), y=frame[col], ax=ax,
                        color=COLORS[1], fliersize=1)
            ax.set(xlabel="", ylabel="Quantified score", title=col)
        for ax in list(axes.flat)[len(PSYCHOLOGICAL_COLS):]:
            ax.axis("off")
        fig.suptitle(f"{target}: score distributions by yearly class")
        fig.tight_layout()
        save_figure(fig, f"eda_{target.lower()}_scores")
    pd.DataFrame(effects).to_csv(TABLES / "eda_score_effects.csv", index=False)
    corr = frame[PSYCHOLOGICAL_COLS].corr()
    corr.to_csv(TABLES / "eda_score_correlations.csv")
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(corr, vmin=-1, vmax=1, center=0, cmap="vlag", annot=True,
                fmt=".2f", ax=ax)
    ax.set_title("Psychological score correlations")
    fig.tight_layout()
    save_figure(fig, "eda_score_correlations")
    return counts, rates, pd.DataFrame(effects)
