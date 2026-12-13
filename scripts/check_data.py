#!/usr/bin/env python3
"""Verify the downloaded dataset and compute preliminary yearly class counts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    CONSUMPTION_LEVELS,
    DEMOGRAPHIC_COLS,
    DOCUMENTED_CONSUMPTION_COUNTS,
    DOCUMENTED_DEMOGRAPHIC_COUNTS,
    EXPECTED_COLUMNS,
    EXPECTED_N_COLS,
    EXPECTED_N_ROWS,
    FICTITIOUS_SUBSTANCE_COL,
    ID_COL,
    INPUT_COLS,
    REAL_SUBSTANCE_COLS,
    SUBSTANCE_COLS,
    SUBSTANCE_LABELS,
    decode_demographic,
    load_original,
    load_quantified,
)
from src.preprocessing import yearly_user_flag

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables"
SUMMARY_PATH = OUTPUT_DIR / "data_checks.json"
COUNTS_PATH = OUTPUT_DIR / "yearly_user_counts.csv"


def _counts_match(observed: pd.Series, expected: dict[str, int]) -> bool:
    observed_dict = {str(key): int(value) for key, value in observed.items()}
    return observed_dict == {str(key): int(value) for key, value in expected.items()}


def run_checks() -> dict:
    frame = load_quantified()
    original = load_original()

    issues: list[str] = []
    notes: list[str] = []

    shape_ok = frame.shape == (EXPECTED_N_ROWS, EXPECTED_N_COLS)
    if not shape_ok:
        issues.append(
            f"Shape is {frame.shape}, expected ({EXPECTED_N_ROWS}, {EXPECTED_N_COLS})"
        )

    if list(frame.columns) != EXPECTED_COLUMNS:
        issues.append("Column order or names differ from the documented schema")

    missing = {col: int(frame[col].isna().sum()) for col in frame.columns}
    missing_total = int(sum(missing.values()))
    if missing_total:
        issues.append(f"Found {missing_total} missing values; documentation says none")

    duplicate_rows = int(frame.duplicated().sum())
    duplicate_ids = int(frame[ID_COL].duplicated().sum())
    duplicate_feature_rows = int(frame.drop(columns=[ID_COL]).duplicated().sum())
    duplicate_predictor_rows = int(frame[INPUT_COLS].duplicated().sum())
    if duplicate_rows:
        issues.append(f"Found {duplicate_rows} duplicate rows")
    if duplicate_ids:
        issues.append(f"Found {duplicate_ids} duplicate IDs")
    if duplicate_feature_rows:
        notes.append(
            f"Found {duplicate_feature_rows} duplicate feature records after dropping ID. "
            "This is not treated as an automatic exclusion."
        )

    id_min = int(frame[ID_COL].min())
    id_max = int(frame[ID_COL].max())
    missing_ids = [
        int(i)
        for i in range(id_min, id_max + 1)
        if i not in set(frame[ID_COL].astype(int))
    ]
    if missing_ids:
        notes.append(
            f"IDs range from {id_min} to {id_max} with {frame[ID_COL].nunique()} unique "
            f"values. Missing IDs in that range: {missing_ids}. The source ID is a "
            "record number, not a participant identifier."
        )
    semer_any_use = int((frame[FICTITIOUS_SUBSTANCE_COL] != "CL0").sum())
    notes.append(
        f"{semer_any_use} respondents report some Semeron use. See "
        "configs/experiment.yaml for primary inclusion and sensitivity rules."
    )

    if list(original.columns) != EXPECTED_COLUMNS:
        issues.append("Original.csv columns do not match Quantified.csv")
    if len(original) != len(frame):
        issues.append(
            f"Original.csv has {len(original)} rows, Quantified.csv has {len(frame)}"
        )
    if not original[ID_COL].astype(int).equals(frame[ID_COL].astype(int)):
        issues.append("Original.csv and Quantified.csv ID columns do not match")

    demographic_checks = {}
    for column in DEMOGRAPHIC_COLS:
        labels = decode_demographic(frame[column], column)
        counts = labels.value_counts().sort_index()
        documented = DOCUMENTED_DEMOGRAPHIC_COUNTS[column]
        ok = _counts_match(counts, documented)
        if not ok:
            issues.append(f"{column} category counts differ from DBDescription.pdf tables")
        demographic_checks[column] = {
            "n_unique": int(labels.nunique()),
            "matches_documentation": ok,
            "counts": {str(k): int(v) for k, v in counts.items()},
        }

    consumption_checks = {}
    for column in SUBSTANCE_COLS:
        unexpected = sorted(set(frame[column].unique()) - set(CONSUMPTION_LEVELS))
        if unexpected:
            issues.append(f"{column} has unexpected codes: {unexpected}")
        counts = frame[column].value_counts().reindex(CONSUMPTION_LEVELS, fill_value=0)
        documented = DOCUMENTED_CONSUMPTION_COUNTS[column]
        ok = _counts_match(counts, documented)
        if not ok:
            issues.append(f"{column} class counts differ from DBDescription.pdf tables")
        consumption_checks[column] = {
            "matches_documentation": ok,
            "counts": {level: int(counts[level]) for level in CONSUMPTION_LEVELS},
        }

    dtypes = {col: str(dtype) for col, dtype in frame.dtypes.items()}

    rows = []
    for column in REAL_SUBSTANCE_COLS:
        flag = yearly_user_flag(frame[column])
        n_user = int(flag.sum())
        n_nonuser = int(len(flag) - n_user)
        rows.append(
            {
                "substance": column,
                "label": SUBSTANCE_LABELS[column],
                "fictitious": False,
                "n_nonuser": n_nonuser,
                "n_user": n_user,
                "prop_nonuser": n_nonuser / len(flag),
                "prop_user": n_user / len(flag),
            }
        )
    semer_flag = yearly_user_flag(frame[FICTITIOUS_SUBSTANCE_COL])
    rows.append(
        {
            "substance": FICTITIOUS_SUBSTANCE_COL,
            "label": SUBSTANCE_LABELS[FICTITIOUS_SUBSTANCE_COL],
            "fictitious": True,
            "n_nonuser": int(len(semer_flag) - semer_flag.sum()),
            "n_user": int(semer_flag.sum()),
            "prop_nonuser": float(1 - semer_flag.mean()),
            "prop_user": float(semer_flag.mean()),
        }
    )
    counts_table = pd.DataFrame(rows)

    summary = {
        "n_rows": int(len(frame)),
        "n_cols": int(frame.shape[1]),
        "shape_ok": shape_ok,
        "columns": list(frame.columns),
        "dtypes": dtypes,
        "missing_total": missing_total,
        "missing_by_column": missing,
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
        "duplicate_feature_rows": duplicate_feature_rows,
        "duplicate_predictor_rows": duplicate_predictor_rows,
        "id_min": id_min,
        "id_max": id_max,
        "n_unique_ids": int(frame[ID_COL].nunique()),
        "input_columns": INPUT_COLS,
        "substance_columns": SUBSTANCE_COLS,
        "demographic_checks": demographic_checks,
        "consumption_checks": consumption_checks,
        "issues": issues,
        "notes": notes,
        "ok": not issues,
    }
    return {"summary": summary, "counts": counts_table}


def main() -> int:
    result = run_checks()
    summary = result["summary"]
    counts = result["counts"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    counts.to_csv(COUNTS_PATH, index=False, float_format="%.4f")

    print(f"shape: {summary['n_rows']} x {summary['n_cols']} (ok={summary['shape_ok']})")
    print("columns:")
    for col in summary["columns"]:
        print(f"  {col:12} {summary['dtypes'][col]}")
    print(f"missing values: {summary['missing_total']}")
    print(f"duplicate rows: {summary['duplicate_rows']}")
    print(f"duplicate IDs: {summary['duplicate_ids']}")
    print(f"duplicate feature records (excluding ID): {summary['duplicate_feature_rows']}")
    print(
        f"ID range: {summary['id_min']}..{summary['id_max']} "
        f"({summary['n_unique_ids']} unique)"
    )
    print()
    print("Yearly User/Non-user counts (CL0-CL2 vs CL3-CL6)")
    display = counts.copy()
    display["prop_nonuser"] = display["prop_nonuser"].map(lambda x: f"{100 * x:6.2f}%")
    display["prop_user"] = display["prop_user"].map(lambda x: f"{100 * x:6.2f}%")
    print(display.to_string(index=False))
    print()
    if summary["notes"]:
        print("Notes:")
        for note in summary["notes"]:
            print(f"  - {note}")
    if summary["issues"]:
        print("Issues:")
        for issue in summary["issues"]:
            print(f"  - {issue}")
        print(f"Wrote {SUMMARY_PATH.relative_to(PROJECT_ROOT)}")
        return 1
    print("All schema and documentation checks passed.")
    print(f"Wrote {SUMMARY_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {COUNTS_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
