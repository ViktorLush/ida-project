"""Label-mapping checks for the instructor yearly definition."""

from __future__ import annotations

import unittest

import pandas as pd

from src.preprocessing import yearly_levels, yearly_user_flag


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


if __name__ == "__main__":
    unittest.main()
