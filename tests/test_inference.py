"""Effect definitions and inferential coding invariants, independent of conclusions."""
import unittest
import numpy as np
from scipy.stats import mannwhitneyu
from src.inference import rank_biserial_from_counts, cramers_v, inference_design
from src.data import load_quantified, raw_quantified_path


class InferenceTests(unittest.TestCase):
    def test_rank_biserial_counts_equal_tie_aware_u(self):
        user=np.array([1,1,2,3]); nonuser=np.array([0,1,2])
        u=mannwhitneyu(user,nonuser).statistic
        expected=2*u/(len(user)*len(nonuser))-1
        actual=rank_biserial_from_counts([0,2,1,1],[1,1,1,0])
        self.assertAlmostEqual(float(actual),float(expected))

    def test_cramers_v_null_perfect_and_empty_bootstrap_rows(self):
        self.assertAlmostEqual(float(cramers_v([[5,5],[5,5]])),0.)
        self.assertAlmostEqual(float(cramers_v([[10,0],[0,10]])),1.)
        self.assertAlmostEqual(float(cramers_v([[10,0],[0,10],[0,0]])),1.)

    def test_grouped_inference_is_full_rank_and_covers_all_attributes(self):
        if not raw_quantified_path().exists():self.skipTest('Raw data unavailable')
        frame=load_quantified()
        design,blocks,scales=inference_design(frame)
        self.assertEqual(len(blocks),12)
        self.assertEqual(np.linalg.matrix_rank(design),design.shape[1])
        self.assertEqual(design.shape[1],18)
        self.assertEqual(len(scales),7)
