"""Threshold selection uses training scores and the declared tie break."""
import unittest
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from src.decision_experiments import guard_destination
from src.operating_point import labels_at_threshold, select_ba_threshold


def brute_force_threshold(y, scores, default, fold_ids):
    """Independent statement of the train-only cut."""
    above = float(np.nextafter(float(np.max(scores)), np.inf))
    candidates = np.unique(np.concatenate([scores, [above, float(default)]]))
    best_ba = -1.0
    best = []
    for threshold in candidates:
        fold_scores = []
        for fold in np.unique(fold_ids):
            mask = fold_ids == fold
            predicted = labels_at_threshold(scores[mask], threshold)
            fold_scores.append(balanced_accuracy_score(y[mask], predicted))
        value = float(np.mean(fold_scores))
        if value > best_ba + 1e-12:
            best_ba = value
            best = [(float(threshold), value)]
        elif abs(value - best_ba) <= 1e-12:
            best.append((float(threshold), value))
    nearest = min(abs(threshold - default) for threshold, _ in best)
    tied = [item for item in best if abs(item[0] - default) == nearest]
    return max(tied)


class OperatingPointTests(unittest.TestCase):
    def test_boundary_score_is_predicted_positive(self):
        self.assertEqual(labels_at_threshold([0.2, 0.5, 0.8], 0.5).tolist(), [0, 1, 1])

    def test_low_scores_move_below_the_default_probability_cut(self):
        y = np.array([0, 0, 0, 0, 1, 1])
        scores = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.35])
        threshold, balanced = select_ba_threshold(y, scores, 0.5, np.zeros(len(y), dtype=int))
        self.assertEqual(threshold, 0.30)
        self.assertEqual(balanced, 1.0)
        self.assertLess(threshold, 0.5)

    def test_tie_keeps_the_cut_closer_to_the_default(self):
        y = np.array([0, 1, 0, 1])
        scores = np.array([0.2, 0.4, 0.6, 0.8])
        threshold, balanced = select_ba_threshold(y, scores, 0.5, np.zeros(len(y), dtype=int))
        self.assertEqual(threshold, 0.4)
        self.assertAlmostEqual(balanced, 0.75)

    def test_equidistant_tie_keeps_the_higher_cut(self):
        y = np.array([0, 1, 0, 1])
        scores = np.array([0.0, 0.25, 0.5, 0.75])
        folds = np.array([0, 0, 1, 1])
        threshold, balanced = select_ba_threshold(y, scores, 0.5, folds)
        self.assertEqual(threshold, 0.75)
        self.assertAlmostEqual(balanced, 0.75)

    def test_selection_matches_the_declared_rule_on_random_scores(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, size=48)
        y[:2] = [0, 1]
        scores = rng.normal(size=48)
        fold_ids = np.repeat(np.arange(3), 16)
        # Keep both classes inside each block of the fixed labels.
        for fold in range(3):
            block = slice(fold * 16, (fold + 1) * 16)
            y[block][:8] = 0
            y[block][8:] = 1
        chosen = select_ba_threshold(y, scores, 0.5, fold_ids)
        self.assertEqual(chosen, brute_force_threshold(y, scores, 0.5, fold_ids))

    def test_missing_class_or_nonfinite_score_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Both classes"):
            select_ba_threshold([0, 0], [0.1, 0.2], 0.5, [0, 0])
        with self.assertRaisesRegex(ValueError, "finite"):
            select_ba_threshold([0, 1], [0.1, np.nan], 0.5, [0, 0])


class FrozenDecisionTagsTests(unittest.TestCase):
    def test_decision_runner_accepts_only_new_rule_tags(self):
        for variant in ("threshold", "balanced", "balanced_threshold",
                        "transfer_UK_to_USA_threshold", "transfer_USA_to_UK_balanced"):
            guard_destination(f"Coke__svm__{variant}")
        for variant in ("all", "all_scores", "transfer_UK_to_USA", "transfer_UK_to_USA_raw_scores"):
            with self.assertRaisesRegex(ValueError, "frozen tag"):
                guard_destination(f"Coke__svm__{variant}")
