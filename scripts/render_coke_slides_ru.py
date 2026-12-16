#!/usr/bin/env python3
"""Russian labels for the Coke slide figures. English PDFs are left in place."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.coke_materials import read_table
from src.extension_analysis import COLORS, load_extension_evidence
from src.extension_config import TABLES
from src.latex_export import plt, save_vector

OUT = Path(__file__).resolve().parents[1] / "presentation/coke/figures_ru"
ATTR = {
    "Age": "Возраст",
    "Gender": "Пол",
    "Education": "Образование",
    "Country": "Страна",
    "Ethnicity": "Этничность",
    "Nscore": "Нейротизм",
    "Escore": "Экстраверсия",
    "Oscore": "Открытость",
    "Ascore": "Доброжелательность",
    "Cscore": "Добросовестность",
    "Impulsivity": "Импульсивность",
    "SS": "Поиск ощущений",
}
COUNTRY = {
    "UK": "Великобритания",
    "USA": "США",
    "Other": "Другие",
    "Canada": "Канада",
    "Australia": "Австралия",
    "Republic of Ireland": "Ирландия",
    "New Zealand": "Новая Зеландия",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
    })
    evidence = load_extension_evidence()
    rates = read_table("eda_category_rates")
    single = read_table("single_attribute_summary")
    summary = read_table("decision_summary")
    scores = pd.read_csv(TABLES / "Coke__logistic__all_scores.csv")
    cuts = pd.read_csv(TABLES / "Coke__logistic__threshold_folds.csv").threshold.to_numpy()
    leading = "svm"

    def axes(height=3.35):
        fig, ax = plt.subplots(figsize=(7.6, height))
        ax.grid(axis="y", color="#e3e7ea")
        return fig, ax

    fig, ax = axes()
    groups = rates.query('attribute == "Age"').reset_index(drop=True)
    ax.errorbar(
        groups.index, groups.user_rate,
        yerr=[groups.user_rate - groups.lower, groups.upper - groups.user_rate],
        color=COLORS["logistic"], fmt="o", capsize=4,
    )
    ax.set_xticks(groups.index, [f"{row.category}\n(n={row.n})" for row in groups.itertuples()])
    ax.set(ylabel="Доля употреблявших за год", xlabel="Возраст", ylim=(-0.015, 0.42))
    save_vector(fig, OUT / "age_rates.pdf")

    fig, ax = axes(3.55)
    groups = rates.query('attribute == "Country"').sort_values("n", ascending=False).reset_index(drop=True)
    ax.errorbar(
        groups.user_rate, groups.index,
        xerr=[groups.user_rate - groups.lower, groups.upper - groups.user_rate],
        color=COLORS["logistic"], fmt="o", capsize=4,
    )
    ax.set_yticks(
        groups.index,
        [f"{COUNTRY.get(row.category, row.category)} ({row.n})" for row in groups.itertuples()],
    )
    ax.invert_yaxis()
    ax.set(xlabel="Доля употреблявших за год (95% интервал Уилсона)", xlim=(0, 1))
    save_vector(fig, OUT / "country_rates.pdf")

    attrs = evidence["permutation_importance"].query("model == @leading").nlargest(6, "mean_drop").sort_values("mean_drop")
    fig, ax = axes()
    ax.barh(attrs.attribute.map(ATTR), attrs.mean_drop, xerr=attrs.fold_sd, color=COLORS[leading], capsize=3)
    ax.axvline(0, color="#738393", linewidth=1)
    ax.set(xlabel="Среднее падение BA на отложенных ответах")
    save_vector(fig, OUT / "importance.pdf")

    for model in ("logistic", "svm", "forest"):
        group = evidence["learning_curve_summary"].query("model == @model").sort_values("train_fraction")
        fig, ax = axes()
        ax.plot(group.mean_n_train, group.mean_train_balanced_accuracy, "s--", color="#61758a", label="Обучение")
        ax.plot(group.mean_n_train, group.mean_balanced_accuracy, "o-", color=COLORS[model], label="Отложенные")
        ax.fill_between(
            group.mean_n_train,
            group.mean_balanced_accuracy - group.sd_balanced_accuracy,
            group.mean_balanced_accuracy + group.sd_balanced_accuracy,
            color=COLORS[model], alpha=0.15,
        )
        ax.set(xlabel="Среднее число обучающих на внешнем фолде", ylabel="Сбалансированная точность", ylim=(0.45, 1.02))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
        save_vector(fig, OUT / f"learning_{model}.pdf")

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ordered = single.sort_values("mean_balanced_accuracy")
    ax.barh(
        ordered.attribute.map(ATTR), ordered.mean_balanced_accuracy - 0.5, left=0.5,
        xerr=ordered.sd_balanced_accuracy, capsize=2, color=COLORS["logistic"],
    )
    ax.axvline(0.5, color="#738393", linestyle="--")
    ax.set(xlabel="Средняя BA по внешним фолдам (усы — SD фолдов)")
    save_vector(fig, OUT / "single_attributes.pdf")

    def panel(ax, path, title):
        predictions = pd.read_csv(TABLES / path)
        y = predictions.y_true.to_numpy()
        pred = predictions.y_pred.to_numpy()
        matrix = np.zeros((2, 2), dtype=int)
        for i in (0, 1):
            for j in (0, 1):
                matrix[i, j] = int(np.sum((y == i) & (pred == j)))
        names = (("Верно", "Ложный"), ("Пропуск", "Верно"))
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(1.55, -0.55)
        ax.set_aspect("equal")
        for i in range(2):
            for j in range(2):
                color = "#d7f0ec" if i == j else "#f8e6dc"
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=color, edgecolor="white", lw=3))
                share = matrix[i, j] / matrix[i].sum()
                ax.text(j, i - 0.12, f"{matrix[i, j]}", ha="center", va="center", fontsize=13, color="#1f2933")
                ax.text(j, i + 0.24, f"{names[i][j]}\n{share:.1%} класса", ha="center", va="center", fontsize=8, color="#1f2933")
        ax.set_xticks([0, 1], ["Не употр.", "Употребл."])
        ax.set_yticks([0, 1], ["Не употр.", "Употребл."])
        ax.set_xlabel("Предсказание", labelpad=4)
        ax.set_ylabel("Факт", labelpad=4)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=11, pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)

    default_ba = summary.query('model == "svm" and rule == "default"').iloc[0].mean_balanced_accuracy
    balanced_ba = summary.query('model == "svm" and rule == "balanced"').iloc[0].mean_balanced_accuracy
    fig, axes_pair = plt.subplots(1, 2, figsize=(7.8, 3.85))
    panel(axes_pair[0], "Coke__svm__all_predictions.csv", f"RBF SVC, порог по умолчанию\nсредняя BA {default_ba:.4f}")
    panel(axes_pair[1], "Coke__svm__balanced_predictions.csv", f"RBF SVC, веса классов\nсредняя BA {balanced_ba:.4f}")
    fig.tight_layout()
    save_vector(fig, OUT / "confusion_operating_point.pdf")

    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    bins = np.linspace(0, 1, 21)
    ax.hist(scores.loc[scores.y_true == 0, "y_score"], bins=bins, density=True, color="#486581", alpha=0.45, label="Не употреблявшие")
    ax.hist(scores.loc[scores.y_true == 1, "y_score"], bins=bins, density=True, color="#a55b35", alpha=0.45, label="Употреблявшие")
    ax.axvline(0.5, color="#1f2933", linestyle="--", linewidth=1.2, label="Порог 0.5")
    for index, threshold in enumerate(cuts):
        ax.axvline(threshold, color="#087f75", linewidth=1.1, alpha=0.85, label="Пороги по обучению" if index == 0 else None)
    ax.set(xlabel="Вероятность класса «употреблявшие» на отложенных", ylabel="Плотность внутри класса", xlim=(0, 1))
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#e3e7ea")
    save_vector(fig, OUT / "logistic_scores.pdf")
    print(f"wrote {len(list(OUT.glob('*.pdf')))} figures to {OUT}")


if __name__ == "__main__":
    main()
