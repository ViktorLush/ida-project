"""Label-mapping checks for the instructor yearly definition."""

from __future__ import annotations

import unittest

import pandas as pd
import numpy as np
from copy import deepcopy

from src.config import load_config
from src.preprocessing import (
    yearly_levels, yearly_user_flag, make_preprocessor, OrderedThresholdEncoder,
    analysis_frame, documented_codes,
)


class YearlyTargetTests(unittest.TestCase):
    def test_levels_partition_cl0_to_cl6(self) -> None:
        nonuser, user = yearly_levels()
        self.assertEqual(nonuser, ["CL0", "CL1", "CL2"])
        self.assertEqual(user, ["CL3", "CL4", "CL5", "CL6"])

    def test_cl0_cl1_cl2_are_nonusers(self) -> None:
        series = pd.Series(["CL0", "CL1", "CL2"])
        pd.testing.assert_series_equal(
            yearly_user_flag(series),
            pd.Series([0, 0, 0], dtype="int64"),
        )

    def test_cl3_to_cl6_are_users(self) -> None:
        series = pd.Series(["CL3", "CL4", "CL5", "CL6"])
        pd.testing.assert_series_equal(
            yearly_user_flag(series),
            pd.Series([1, 1, 1, 1], dtype="int64"),
        )

    def test_unknown_code_raises(self) -> None:
        with self.assertRaises(ValueError):
            yearly_user_flag(pd.Series(["CL7"]))

    def test_published_alternative_split_is_rejected(self):
        config = deepcopy(load_config())
        config["target"]["nonuser_levels"] = ["CL0", "CL1"]
        config["target"]["user_levels"] = ["CL2", "CL3", "CL4", "CL5", "CL6"]
        with self.assertRaises(ValueError):
            yearly_levels(config)


class FeaturePreparationTests(unittest.TestCase):
    def test_ordered_boundaries_and_unknown_codes(self):
        X = pd.DataFrame({"Age": documented_codes("Age")})
        encoder = OrderedThresholdEncoder(["Age"])
        actual = encoder.fit_transform(X)
        np.testing.assert_array_equal(actual.sum(axis=1), np.arange(6))
        with self.assertRaises(ValueError):
            encoder.transform([[999]])

    def test_nominal_codes_do_not_become_distances(self):
        encoder = make_preprocessor(["Country"])
        codes = documented_codes("Country")
        result = encoder.fit_transform(pd.DataFrame({"Country": codes}))
        self.assertEqual(result.shape, (7, 7))
        np.testing.assert_array_equal(result.sum(axis=1), np.ones(7))

    def test_scaling_uses_training_rows(self):
        pre = make_preprocessor(["Nscore"])
        pre.fit(pd.DataFrame({"Nscore": [0., 2.]}))
        np.testing.assert_allclose(pre.transform(pd.DataFrame({"Nscore": [10.]})), [[9.]])

    def test_primary_cohort_and_sensitivity_do_not_mutate_input(self):
        frame = pd.DataFrame({"Semer": ["CL0", "CL2", "CL6"]})
        self.assertEqual(len(analysis_frame(frame, False)), 3)
        self.assertEqual(len(analysis_frame(frame, True)), 1)
        self.assertEqual(len(frame), 3)

    def test_identifier_and_responses_are_rejected(self):
        for column in ["ID", "Cannabis", "Semer"]:
            with self.assertRaises(ValueError):
                make_preprocessor([column])


if __name__ == "__main__":
    unittest.main()
