"""Nested split isolation, reproducibility and metric definition invariants."""
import unittest
import numpy as np
from src.evaluation import nested_splits, score_predictions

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
