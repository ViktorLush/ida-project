"""Choose a classification cut from training scores only.

The predeclared families keep each estimator's default cut. A train-chosen cut
is the threshold that maximises the mean of the inner-fold balanced accuracies.
Ties resolve to the threshold closest to that default, then to the higher
threshold. Outer-test labels are not an argument of this choice.
"""
from __future__ import annotations

import numpy as np


def labels_at_threshold(scores, threshold) -> np.ndarray:
    """Label the positive class when the score is at least the threshold."""
    return (np.asarray(scores) >= threshold).astype(np.int64)


def estimator_scores(estimator, rows):
    """Return positive-class scores, the default cut, and the score name.

    Probability models use P(User). The RBF SVC uses its decision score because
    the saved models do not fit a probability calibration.
    """
    classifier = estimator.named_steps["classifier"]
    classes = [int(label) for label in classifier.classes_.tolist()]
    if classes != [0, 1]:
        raise ValueError(f"Expected classes [0, 1], found {classes}")
    if classifier.__class__.__name__ == "SVC":
        scores = np.asarray(estimator.decision_function(rows), dtype=float).ravel()
        return scores, 0.0, "decision_function"
    if not hasattr(estimator, "predict_proba"):
        raise TypeError(f"{classifier.__class__.__name__} does not provide probabilities")
    probabilities = np.asarray(estimator.predict_proba(rows), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError("Probability output must have one column per class")
    return probabilities[:, 1], 0.5, "predict_proba"


def select_ba_threshold(y, scores, default, fold_ids):
    """Pick one threshold by mean inner-fold balanced accuracy.

    Candidates are the observed scores, the default cut, and one cut above the
    largest score so that predicting every row as Non-user remains available.
    Balanced accuracy ties within 1e-12 use the cut nearest the default. A
    remaining tie uses the higher cut.
    """
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    fold_ids = np.asarray(fold_ids)
    if y.shape != scores.shape or y.shape != fold_ids.shape:
        raise ValueError("Labels, scores and fold ids must describe the same rows")
    if y.size == 0 or not np.isfinite(scores).all() or not np.isfinite(default):
        raise ValueError("Scores and the default threshold must be finite and non-empty")
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("Both classes are required")
    folds = np.unique(fold_ids)
    for fold in folds:
        present = set(np.unique(y[fold_ids == fold]).tolist())
        if present != {0, 1}:
            raise ValueError(f"Inner fold {fold} does not contain both classes")
    default = float(default)
    above = float(np.nextafter(float(np.max(scores)), np.inf))
    candidates = np.unique(np.concatenate([scores, [above, default]]))
    total = np.zeros(candidates.size, dtype=float)
    for fold in folds:
        mask = fold_ids == fold
        y_fold = y[mask]
        predicted = scores[mask, None] >= candidates[None, :]
        n_pos = int(np.sum(y_fold == 1))
        n_neg = int(np.sum(y_fold == 0))
        true_positive = predicted[y_fold == 1].sum(axis=0)
        true_negative = np.logical_not(predicted[y_fold == 0]).sum(axis=0)
        total += 0.5 * (true_positive / n_pos + true_negative / n_neg)
    balanced = total / len(folds)
    best = float(np.max(balanced))
    tied = np.flatnonzero(np.isclose(balanced, best, rtol=0.0, atol=1e-12))
    distances = np.abs(candidates[tied] - default)
    nearest = tied[distances == distances.min()]
    chosen = int(nearest[np.argmax(candidates[nearest])])
    return float(candidates[chosen]), float(balanced[chosen])
