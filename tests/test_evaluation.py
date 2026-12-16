"""Nested split isolation, reproducibility and metric definition invariants."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from src.evaluation import evaluate_nested, nested_splits, score_predictions, selected_target

class EvaluationTests(unittest.TestCase):
    def test_outer_and_inner_are_disjoint_and_cover_all_rows(self):
        y=np.tile([0,1],50)
        membership=np.zeros(len(y),int)
        plan=nested_splits(y)
        for train,test,inside in plan:
            self.assertFalse(set(train)&set(test))
            self.assertEqual(len(train)+len(test),len(y))
            membership[test]+=1
            inner_membership=np.zeros(len(train),int)
            for a,b in inside:
                self.assertFalse(set(a)&set(b))
                self.assertFalse(set(train[a])&set(test))
                self.assertFalse(set(train[b])&set(test))
                inner_membership[b]+=1
            np.testing.assert_array_equal(inner_membership,1)
        np.testing.assert_array_equal(membership,1)
        for first,second in zip(plan,nested_splits(y)):
            np.testing.assert_array_equal(first[1],second[1])

    def test_majority_baseline_has_balanced_accuracy_one_half(self):
        scores=score_predictions([0,0,1,1,1],[1,1,1,1,1])
        self.assertEqual(scores['balanced_accuracy'],.5)
        self.assertEqual(scores['fp'],2)
        self.assertEqual(scores['fn'],0)
        self.assertEqual(scores['accuracy'],.6)


class CokeTargetTests(unittest.TestCase):
    def test_only_coke_is_selected(self):
        self.assertEqual(selected_target(), "Coke")
        with patch("src.evaluation.load_config", return_value={"target": {"selected": ["Semer"]}}):
            with self.assertRaisesRegex(ValueError, "only supported"):
                selected_target()

    def test_response_is_rejected_as_input_before_fitting(self):
        with self.assertRaisesRegex(ValueError, "predictor columns"):
            evaluate_nested(None, None, {}, ["Coke"], "invalid")

    def test_existing_primary_evidence_cannot_be_overwritten(self):
        with TemporaryDirectory() as work:
            directory = Path(work)
            frozen = directory / "Coke__svm__all_predictions.csv"
            frozen.write_text("frozen evidence\n")
            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                evaluate_nested(None, None, {}, ["Age"], "Coke__svm__all",
                                output_dir=directory, model_dir=directory)
            self.assertEqual(frozen.read_text(), "frozen evidence\n")
