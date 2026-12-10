"""Load the Drug Consumption files, with schema, aliases and validation.

Canonical column names follow Figshare `Quantified.csv`. UCI's `Impulsive`
header is mapped to `Impulsivity` here so callers share one schema.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, load_config

EXPECTED_N_ROWS = 1885
EXPECTED_N_COLS = 32

ID_COL = "ID"
# UCI header -> Figshare / project canonical name.
COLUMN_ALIASES = {"Impulsive": "Impulsivity"}

ORDERED_CATEGORICAL_COLS = ["Age", "Education"]
NOMINAL_CATEGORICAL_COLS = ["Gender", "Country", "Ethnicity"]
DEMOGRAPHIC_COLS = ["Age", "Gender", "Education", "Country", "Ethnicity"]
PSYCHOLOGICAL_COLS = [
    "Nscore",
    "Escore",
    "Oscore",
    "Ascore",
    "Cscore",
    "Impulsivity",
    "SS",
]
INPUT_COLS = [*DEMOGRAPHIC_COLS, *PSYCHOLOGICAL_COLS]
SUBSTANCE_COLS = [
    "Alcohol",
    "Amphet",
    "Amyl",
    "Benzos",
    "Caff",
    "Cannabis",
    "Choc",
    "Coke",
    "Crack",
    "Ecstasy",
    "Heroin",
    "Ketamine",
    "Legalh",
    "LSD",
    "Meth",
    "Mushrooms",
    "Nicotine",
    "Semer",
    "VSA",
]
REAL_SUBSTANCE_COLS = [col for col in SUBSTANCE_COLS if col != "Semer"]
FICTITIOUS_SUBSTANCE_COL = "Semer"
EXPECTED_COLUMNS = [ID_COL, *INPUT_COLS, *SUBSTANCE_COLS]

CONSUMPTION_LEVELS = ["CL0", "CL1", "CL2", "CL3", "CL4", "CL5", "CL6"]
CONSUMPTION_MEANINGS = {
    "CL0": "Never Used",
    "CL1": "Used over a Decade Ago",
    "CL2": "Used in Last Decade",
    "CL3": "Used in Last Year",
    "CL4": "Used in Last Month",
    "CL5": "Used in Last Week",
    "CL6": "Used in Last Day",
}

SUBSTANCE_LABELS = {
    "Alcohol": "Alcohol",
    "Amphet": "Amphetamines",
    "Amyl": "Amyl nitrite",
    "Benzos": "Benzodiazepines",
    "Caff": "Caffeine",
    "Cannabis": "Cannabis",
    "Choc": "Chocolate",
    "Coke": "Cocaine",
    "Crack": "Crack",
    "Ecstasy": "Ecstasy",
    "Heroin": "Heroin",
    "Ketamine": "Ketamine",
    "Legalh": "Legal highs",
    "LSD": "LSD",
    "Meth": "Methadone",
    "Mushrooms": "Magic mushrooms",
    "Nicotine": "Nicotine",
    "Semer": "Semeron (fictitious control)",
    "VSA": "Volatile substance abuse",
}

AGE_CODES = {
    "-0.95197": "18-24",
    "-0.07854": "25-34",
    "0.49788": "35-44",
    "1.09449": "45-54",
    "1.82213": "55-64",
    "2.59171": "65+",
}
GENDER_CODES = {
    "0.48246": "Female",
    "-0.48246": "Male",
}
EDUCATION_CODES = {
    "-2.43591": "Left school before 16 years",
    "-1.73790": "Left school at 16 years",
    "-1.43719": "Left school at 17 years",
    "-1.22751": "Left school at 18 years",
    "-0.61113": "Some college or university, no certificate or degree",
    "-0.05921": "Professional certificate/ diploma",
    "0.45468": "University degree",
    "1.16365": "Masters degree",
    "1.98437": "Doctorate degree",
}
COUNTRY_CODES = {
    "-0.09765": "Australia",
    "0.24923": "Canada",
    "-0.46841": "New Zealand",
    "-0.28519": "Other",
    "0.21128": "Republic of Ireland",
    "0.96082": "UK",
    "-0.57009": "USA",
}
ETHNICITY_CODES = {
    "-0.50212": "Asian",
    "-1.10702": "Black",
    "1.90725": "Mixed-Black/Asian",
    "0.12600": "Mixed-White/Asian",
    "-0.22166": "Mixed-White/Black",
    "0.11440": "Other",
    "-0.31685": "White",
}
DEMOGRAPHIC_CODE_MAPS = {
    "Age": AGE_CODES,
    "Gender": GENDER_CODES,
    "Education": EDUCATION_CODES,
    "Country": COUNTRY_CODES,
    "Ethnicity": ETHNICITY_CODES,
}

# Class counts from DBDescription.pdf. Used as a consistency check.
DOCUMENTED_CONSUMPTION_COUNTS = {
    "Alcohol": {"CL0": 34, "CL1": 34, "CL2": 68, "CL3": 198, "CL4": 287, "CL5": 759, "CL6": 505},
    "Amphet": {"CL0": 976, "CL1": 230, "CL2": 243, "CL3": 198, "CL4": 75, "CL5": 61, "CL6": 102},
    "Amyl": {"CL0": 1305, "CL1": 210, "CL2": 237, "CL3": 92, "CL4": 24, "CL5": 14, "CL6": 3},
    "Benzos": {"CL0": 1000, "CL1": 116, "CL2": 234, "CL3": 236, "CL4": 120, "CL5": 84, "CL6": 95},
    "Caff": {"CL0": 27, "CL1": 10, "CL2": 24, "CL3": 60, "CL4": 106, "CL5": 273, "CL6": 1385},
    "Cannabis": {"CL0": 413, "CL1": 207, "CL2": 266, "CL3": 211, "CL4": 140, "CL5": 185, "CL6": 463},
    "Choc": {"CL0": 32, "CL1": 3, "CL2": 10, "CL3": 54, "CL4": 296, "CL5": 683, "CL6": 807},
    "Coke": {"CL0": 1038, "CL1": 160, "CL2": 270, "CL3": 258, "CL4": 99, "CL5": 41, "CL6": 19},
    "Crack": {"CL0": 1627, "CL1": 67, "CL2": 112, "CL3": 59, "CL4": 9, "CL5": 9, "CL6": 2},
    "Ecstasy": {"CL0": 1021, "CL1": 113, "CL2": 234, "CL3": 277, "CL4": 156, "CL5": 63, "CL6": 21},
    "Heroin": {"CL0": 1605, "CL1": 68, "CL2": 94, "CL3": 65, "CL4": 24, "CL5": 16, "CL6": 13},
    "Ketamine": {"CL0": 1490, "CL1": 45, "CL2": 142, "CL3": 129, "CL4": 42, "CL5": 33, "CL6": 4},
    "Legalh": {"CL0": 1094, "CL1": 29, "CL2": 198, "CL3": 323, "CL4": 110, "CL5": 64, "CL6": 67},
    "LSD": {"CL0": 1069, "CL1": 259, "CL2": 177, "CL3": 214, "CL4": 97, "CL5": 56, "CL6": 13},
    "Meth": {"CL0": 1429, "CL1": 39, "CL2": 97, "CL3": 149, "CL4": 50, "CL5": 48, "CL6": 73},
    "Mushrooms": {"CL0": 982, "CL1": 209, "CL2": 260, "CL3": 275, "CL4": 115, "CL5": 40, "CL6": 4},
    "Nicotine": {"CL0": 428, "CL1": 193, "CL2": 204, "CL3": 185, "CL4": 108, "CL5": 157, "CL6": 610},
    "Semer": {"CL0": 1877, "CL1": 2, "CL2": 3, "CL3": 2, "CL4": 1, "CL5": 0, "CL6": 0},
    "VSA": {"CL0": 1455, "CL1": 200, "CL2": 135, "CL3": 61, "CL4": 13, "CL5": 14, "CL6": 7},
}

DOCUMENTED_DEMOGRAPHIC_COUNTS = {
    "Age": {"18-24": 643, "25-34": 481, "35-44": 356, "45-54": 294, "55-64": 93, "65+": 18},
    "Gender": {"Female": 942, "Male": 943},
    "Education": {
        "Left school before 16 years": 28,
        "Left school at 16 years": 99,
        "Left school at 17 years": 30,
        "Left school at 18 years": 100,
        "Some college or university, no certificate or degree": 506,
        "Professional certificate/ diploma": 270,
        "University degree": 480,
        "Masters degree": 283,
        "Doctorate degree": 89,
    },
    "Country": {
        "Australia": 54,
        "Canada": 87,
        "New Zealand": 5,
        "Other": 118,
        "Republic of Ireland": 20,
        "UK": 1044,
        "USA": 557,
    },
    "Ethnicity": {
        "Asian": 26,
        "Black": 33,
        "Mixed-Black/Asian": 3,
        "Mixed-White/Asian": 20,
        "Mixed-White/Black": 20,
        "Other": 63,
        "White": 1720,
    },
}


def format_quantified_value(value: float) -> str:
    """Format a quantified code the way the source tables do."""
    return f"{float(value):.5f}"


def canonicalize_columns(columns: list[str] | pd.Index) -> list[str]:
    """Apply documented source aliases without silently dropping unknown names."""
    canonical = []
    seen = set()
    for name in columns:
        mapped = COLUMN_ALIASES.get(name, name)
        if mapped in seen:
            raise ValueError(
                f"Column alias collision: both {name!r} and {mapped!r} are present"
            )
        seen.add(mapped)
        canonical.append(mapped)
    return canonical


def raw_quantified_path() -> Path:
    return PROJECT_ROOT / load_config()["paths"]["quantified"]


def raw_original_path() -> Path:
    return PROJECT_ROOT / load_config()["paths"]["original"]


def load_quantified(path: Path | None = None) -> pd.DataFrame:
    """Load Quantified.csv and keep the original file unchanged on disk.

    Demographic and personality columns remain numeric as stored. Age and
    Education are ordered categories; Gender, Country and Ethnicity are
    nominal. Psychological scores are quantified measurements.
    """
    csv_path = Path(path) if path is not None else raw_quantified_path()
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw file not found: {csv_path}\n"
            "Run `python scripts/download_data.py` from the project root."
        )
    frame = pd.read_csv(csv_path)
    frame.columns = canonicalize_columns(frame.columns)
    unexpected = [col for col in frame.columns if col not in EXPECTED_COLUMNS]
    missing = [col for col in EXPECTED_COLUMNS if col not in frame.columns]
    if missing or unexpected:
        raise ValueError(
            "Unexpected Quantified.csv schema. "
            f"missing={missing}; unexpected={unexpected}"
        )
    return frame.loc[:, EXPECTED_COLUMNS].copy()


def load_original(path: Path | None = None) -> pd.DataFrame:
    """Load Original.csv (nominal codes). Used only for mapping checks."""
    csv_path = Path(path) if path is not None else raw_original_path()
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw file not found: {csv_path}\n"
            "Run `python scripts/download_data.py` from the project root."
        )
    frame = pd.read_csv(csv_path)
    frame.columns = canonicalize_columns(frame.columns)
    missing = [col for col in EXPECTED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Unexpected Original.csv schema. missing={missing}")
    return frame.loc[:, EXPECTED_COLUMNS].copy()


def decode_demographic(series: pd.Series, column: str) -> pd.Series:
    """Map a quantified demographic column to documented category labels."""
    mapping = DEMOGRAPHIC_CODE_MAPS[column]
    labels = series.map(lambda value: mapping.get(format_quantified_value(value)))
    unknown = int(labels.isna().sum())
    if unknown:
        raise ValueError(f"{column} has {unknown} values not in the documented code table")
    return labels
