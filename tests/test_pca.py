"""Boundary cases that distinguish the project's dimension conventions."""
import unittest
import numpy as np
from src.pca import dimension_criteria

class DimensionTests(unittest.TestCase):
    def test_strict_kaiser_and_inclusive_condition_boundary(self):
        result, _ = dimension_criteria([5.,1.,.5,.05,0.])
        self.assertEqual(result['kaiser'],1)
        self.assertEqual(result['condition_covariance'],3)
        self.assertEqual(result['condition_singular_alternative'],4)
        self.assertEqual(result['positive_rank'],4)

    def test_broken_stick_stops_at_first_failure(self):
        result, expected = dimension_criteria([1.5,1.3,1.2])
        self.assertEqual(result['broken_stick'],0)
        self.assertGreater(result['broken_stick_total_crossings'],0)
        self.assertAlmostEqual(expected.sum(),1.)

    def test_invalid_spectrum_is_rejected(self):
        for values in [[0.,0.], [1.,2.], [1.,-1.], [np.nan]]:
            with self.assertRaises(ValueError):
                dimension_criteria(values)

    def test_course_broken_stick_keeps_equality(self):
        result,_=dimension_criteria([1.5,.5])
        self.assertEqual(result['broken_stick'],2)
