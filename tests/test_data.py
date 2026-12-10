"""Schema, alias and quantified-code checks."""

from __future__ import annotations

import unittest

from src.config import PROJECT_ROOT
from src.data import (
    COLUMN_ALIASES,
    EXPECTED_COLUMNS,
    EXPECTED_N_COLS,
    EXPECTED_N_ROWS,
    canonicalize_columns,
    format_quantified_value,
    load_quantified,
)


class AliasTests(unittest.TestCase):
    def test_uci_impulsive_maps_to_impulsivity(self) -> None:
        self.assertEqual(COLUMN_ALIASES["Impulsive"], "Impulsivity")
        names = canonicalize_columns(["ID", "Impulsive", "SS"])
        self.assertEqual(names, ["ID", "Impulsivity", "SS"])

    def test_alias_collision_raises(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize_columns(["Impulsive", "Impulsivity"])


class QuantifiedCodeTests(unittest.TestCase):
    def test_five_decimal_format_matches_source_tables(self) -> None:
        self.assertEqual(format_quantified_value(-0.95197), "-0.95197")
        self.assertEqual(format_quantified_value(0.48246), "0.48246")


class LoadTests(unittest.TestCase):
    def test_quantified_file_matches_expected_shape_when_present(self) -> None:
        path = PROJECT_ROOT / "data" / "raw" / "Quantified.csv"
        if not path.exists():
            self.skipTest("Quantified.csv is not downloaded")
        frame = load_quantified()
        self.assertEqual(frame.shape, (EXPECTED_N_ROWS, EXPECTED_N_COLS))
        self.assertEqual(list(frame.columns), EXPECTED_COLUMNS)


if __name__ == "__main__":
    unittest.main()
