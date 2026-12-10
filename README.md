# IDA Final Project — Drug Consumption Classification

Team project for Introduction to Data Analysis. The question is whether demographic characteristics and personality traits can classify people as past-year users or non-users of a selected substance.

The target substance is **not chosen yet**. Cannabis and nicotine are candidates. Semeron is a fictitious control drug and will not be used as a prediction target. Do not train a seven-class classifier as the primary task.

Course requirements, stages and engineering rules are in `AGENTS.md`.

## Repository layout

```text
AGENTS.md                 Course requirements and working rules
README.md                 Setup, commands and verified findings
configs/experiment.yaml   Shared seed, paths and yearly target definition
data/raw/                 Unmodified original files (downloaded, not committed)
data/processed/           Derived tables written by later scripts
src/data.py               Loading, schema, aliases and validation
src/preprocessing.py      Yearly user / non-user transformation
src/config.py             Experiment settings
scripts/download_data.py  Retrieve Figshare files and verify checksums
scripts/check_data.py     Schema, missingness, duplicates and class counts
notebooks/                Later EDA and modelling notebooks
outputs/tables/           Check artefacts, including yearly_user_counts.csv
outputs/figures/          Later plots
tests/                    Checks for schema, aliases and label mapping
reports/                  Final PDF report materials
presentation/             Slide materials
```

Later stages add `src/eda.py`, `src/pca.py`, `src/evaluation.py`, `src/single_attribute.py`, `src/models.py`, `src/experiments.py`, `scripts/run_experiments.py` and notebooks `01`–`04`. Those files are not created empty.

## Setup

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If `uv` is available:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Retrieve the data

```bash
python scripts/download_data.py
```

This downloads `Quantified.csv`, `Original.csv` and `DBDescription.pdf` from the University of Leicester Figshare collection listed in `AGENTS.md`. Files are stored unchanged in `data/raw/` and checked against published MD5 checksums. See `data/README.md` for URLs, DOI and license.

## Run the initial checks

```bash
python scripts/check_data.py
python -m unittest discover -s tests
```

The check script loads the quantified file, checks dimensions, column names, dtypes, missing values and duplicate records, compares documented category counts, and writes a preliminary yearly User/Non-user table to `outputs/tables/yearly_user_counts.csv`.

## Working definitions

Yearly labels required by the instructor, stored in `configs/experiment.yaml`:

- Non-user (`0`): `CL0`, `CL1`, `CL2` — no reported consumption in the last 12 months
- User (`1`): `CL3`, `CL4`, `CL5`, `CL6` — reported consumption in the last 12 months

Recency codes: CL0 never, CL1 over ten years ago, CL2 within ten years but not the last year, CL3 last year, CL4 last month, CL5 last week, CL6 last day.

The original Fehrman documentation uses `CL0`–`CL1` vs `CL2`–`CL6`. That is **not** the instructor definition.

Canonical column names follow Figshare. UCI's `Impulsive` header is mapped to `Impulsivity` in `src/data.py`.

Age and Education are ordered categories. Gender, Country and Ethnicity are nominal. Psychological scores are quantified measurements. Numeric codes are not automatically distances.

`ID` is a record number, not a predictor.

## Notes from the initial checks

- `Quantified.csv` has 1,885 rows and 32 columns, no missing values, no duplicate IDs and no duplicate feature records after dropping `ID`.
- The impulsivity column is named `Impulsivity` in the Figshare file; UCI uses `Impulsive`.
- IDs run from 1 to 1888 with three unused numbers (294, 299, 742). Do not invent rows for those IDs.
- Eight respondents still report some use of Semeron. The collection notes already dropped 166 inattentive cases, including nine Semeron endorsers; whether the remaining eight should be excluded is not decided.
- The PDF narrative and the PDF code tables disagree by one count for a few education levels. The downloaded file matches the tables, not the narrative.
- Cannabis (53.0% users) and nicotine (56.2% users) are the most balanced yearly targets among the real substances. Alcohol, caffeine and chocolate are almost all users. This does not select the target.

## Current stage

Initial setup, data retrieval and schema checks are in place. No full EDA, PCA, model training, hyperparameter tuning, report writing or presentation work. No remote Git repository has been created.

## License of the data

The Figshare files are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are still kept out of git so the Figshare/UCI copies remain the source of truth and teammates retrieve the same checksummed files.
