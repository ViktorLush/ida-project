# IDA Final Project — Drug Consumption Classification

Team project for Introduction to Data Analysis. The fixed task is binary classification of past-year use of one specified substance from demographic characteristics and personality traits.

A participant who used that substance during the last year is a **user**. Every other participant is a **non-user**. The coding is User = CL3–CL6 and Non-user = CL0–CL2. The full definition, and the grading checklist for the report and the presentation, are in `AGENTS.md`.

The selected substance is **Cannabis**, chosen after Stage 3 EDA for its nearly balanced yearly classes (999 Users and 886 Non-users) and interpretable demographic/personality associations. The decision is recorded in `reports/stage_03_eda.md`. Semeron is a fictitious control drug and is not a prediction target.

## Repository layout

```text
AGENTS.md                 Course requirements and working rules
README.md                 Setup, commands and verified findings
configs/experiment.yaml   Shared seed, paths and yearly target definition
data/raw/                 Unmodified original files (downloaded, not committed)
data/processed/           Derived tables written by later scripts
src/data.py               Loading, schema, aliases and validation
src/preprocessing.py      Locked yearly label, cohort and fold-fitted encoding
src/config.py             Experiment settings
scripts/download_data.py  Retrieve Figshare files and verify checksums
scripts/check_data.py     Schema, missingness, duplicates and class counts
notebooks/                Executed EDA, PCA and modelling notebooks 01-04
outputs/tables/           Check artefacts, including yearly_user_counts.csv
outputs/figures/          Reproducible Matplotlib/Seaborn figures
tests/                    Schema, target, encoding, PCA and evaluation invariants
reports/                  Final PDF report materials
presentation/             Slide materials
```

Analysis is shared in `src/eda.py`, `src/pca.py`, `src/evaluation.py`, `src/single_attribute.py`, `src/models.py`, `src/experiments.py` and `src/error_analysis.py`. `src/reporting.py` supplies common numeric evidence to the report and presentation builders. Orchestration remains in `scripts/`.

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

`requirements.lock.txt` records all installed versions from the executed environment. Use `python -m pip install -r requirements.lock.txt` for that exact package set. Notebook execution uses a temporary kernel specification pointing to the current Python, without installing a global kernel.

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

Locked instructor definition, stored in `configs/experiment.yaml`: a user used the specified drug during the last year; everyone else is a non-user. The task is binary classification.

- Non-user (`0`): `CL0`, `CL1`, `CL2` — no reported consumption in the last 12 months
- User (`1`): `CL3`, `CL4`, `CL5`, `CL6` — reported consumption in the last 12 months

Recency codes: CL0 never, CL1 over ten years ago, CL2 within ten years but not the last year, CL3 last year, CL4 last month, CL5 last week, CL6 last day. CL3–CL6 are users. CL0–CL2 are non-users.

The Fehrman documentation uses a different split, `CL0`–`CL1` versus `CL2`–`CL6`. Use the yearly definition above.

Canonical column names follow Figshare. UCI's `Impulsive` header is mapped to `Impulsivity` in `src/data.py`.

Age and Education are ordered categories. Gender, Country and Ethnicity are nominal. Psychological scores are quantified measurements. Numeric codes are not automatically distances.

`ID` is a record number, not a predictor.

## Notes from the initial checks

- `Quantified.csv` has 1,885 rows and 32 columns, no missing values, no duplicate IDs and no duplicate feature records after dropping `ID`.
- The impulsivity column is named `Impulsivity` in the Figshare file; UCI uses `Impulsive`.
- IDs run from 1 to 1888 with three unused numbers (294, 299, 742). Do not invent rows for those IDs.
- Eight respondents still report some use of Semeron. The collection notes already dropped 166 inattentive cases, including nine Semeron endorsers.
- Stage 2 decision: retain those eight in the primary cohort because endorsement alone does not establish invalidity; predeclare an exclusion sensitivity check. There are also zero duplicate records across the twelve predictors alone.
- The PDF narrative and the PDF code tables disagree by one count for a few education levels. The downloaded file matches the tables, not the narrative.
- Cannabis (53.0% users) and nicotine (56.2% users) are the most balanced yearly targets among the real substances. Alcohol, caffeine and chocolate are almost all users. This does not select the target.

## Current stage

Stages 1-13 are complete, with decisions recorded in `reports/stage_01_problem.md` through `stage_12_presentation.md` and the final coverage/evidence in `reports/final_review.md`. All 20 tests pass, all four notebooks have executed in fresh kernels, and installed dependency checks pass. No remote repository or submission has been published.

```bash
python scripts/run_eda.py
python scripts/run_pca.py
python scripts/run_single_attribute.py
python scripts/run_experiments.py
python scripts/analyze_errors.py
python scripts/fit_recommended.py
python scripts/build_report.py
python scripts/build_presentation.py
python scripts/final_review.py
```

Run these commands in order after the initial data checks. For an independent top-to-bottom notebook rerun, use `python scripts/execute_notebooks.py` after setup/data retrieval. It reruns EDA, PCA, all one-attribute/full-model experiments, diagnostics and the research refit. Then rebuild both PDFs and run the final review to update outputs. Local Jupyter kernel sockets must be allowed by the execution environment.

EDA saves descriptive tables and figures in `outputs/`. Feature preprocessing uses ordered thresholds for Age/Education, nominal one-hot indicators, and training-fold scaling of psychological scores. Every comparable classifier uses five outer / three inner shuffled stratified folds, seeds 42/43, with balanced accuracy for selection and evaluation. Split IDs, inner-search traces, predictions, package versions, hashes and fitted fold pipelines are saved locally under ignored `outputs/` paths. The original source quantification is treated as the released measurement representation; our learned preprocessing and tuning stay inside training folds.

Verified results:

| Model | Mean outer balanced accuracy | Fold SD |
| --- | ---: | ---: |
| L2 logistic regression | 0.8157 | 0.0192 |
| Random forest | 0.8123 | 0.0125 |
| RBF SVC | 0.8090 | 0.0127 |
| Majority baseline | 0.5000 | 0.0000 |

Logistic regression is the recommended exploratory reference; the small lead does not establish superiority. Its held-out errors are 159 false users and 189 false non-users. Within-country balanced accuracy is weaker (UK 0.7204, USA 0.5840), limiting transfer claims. Excluding all eight Semeron endorsers gives 0.8153 mean balanced accuracy. The final full-cohort logistic refit selects alpha=10.0 and has no new independent test score. Country, SS and Age lead standalone comparisons; Country, Age, Oscore and SS lead held-out permutation. Interpret these as survey associations.

Descriptive PCA of 36 standardised encoded inputs gives Kaiser 15, leading Broken Stick 2, and condition-rule dimension 25. The conventions are verified against `../course-materials/slides/Lecture_4-3.pdf`, slide 36 of 74: normalised eigenvalues, condition `lambda_i >= lambda_1/10`, and Broken Stick stopping at the first fraction below expectation. The strict condition variant in `related/PS05_student.ipynb` also gives 25. No descriptive PCA is reused in classifier validation. The optional PCA classification comparison was omitted.

Deliverables:

- [Final report PDF](reports/ida_final_report.pdf), 18 pages including evidence appendices.
- [Presentation PDF](presentation/ida_presentation.pdf), 15 timed main slides and six Q&A backups.
- [Speaker notes](presentation/speaker_notes.md), with a proposed four-person split and source attribution.
- [Final review](reports/final_review.md), grading coverage, executed checks and remaining logistical questions.

The report and deck load the same result tables; edit the builder scripts and regenerate to revise them. Presentation date (December 14 or 17) and named presenter allocation remain unconfirmed. The report deadline is December 20, 2026 at 23:59 through Canvas.

## License of the data

The Figshare files are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are still kept out of git so the Figshare/UCI copies remain the source of truth and teammates retrieve the same checksummed files.
