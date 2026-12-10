# IDA Final Project — Drug Consumption Classification

## Project overview

This is a final project for the Introduction to Data Analysis (IDA) course, conducted by a team of four students.

The objective is to investigate whether demographic characteristics and personality traits can be used to classify individuals as users or non-users of a selected substance.

The project must include exploratory data analysis, dimensionality estimation, single-attribute classification, comparison of machine learning methods, and interpretation of the results.

## Dataset

Use the Drug Consumption (Quantified) dataset, collected through an online survey in 2011–2012.

Data sources:
- Instructor-provided source: https://figshare.le.ac.uk/collections/Drug_consumption_collected_online_in_2011-2012/4337687
- UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/373/drug-consumption-quantified
- UCI data archive: https://archive.ics.uci.edu/static/public/373/drug+consumption+quantified.zip

The expected original dataset contains 1,885 observations and 32 columns: one participant identifier, 12 input attributes, and 19 substance-related response variables (including a fictitious control substance).

Input attributes:
- Demographic: Age, Gender, Education, Country, Ethnicity.
- Psychological: Nscore, Escore, Oscore, Ascore, Cscore, Impulsive, SS.

The identifier is not a predictive feature. Other substance-use response columns are not input features for the primary task. Numeric codes representing categorical attributes must not automatically be treated as continuous measurements.

Substance response columns: Alcohol, Amphet, Amyl, Benzos, Caff, Cannabis, Choc, Coke, Crack, Ecstasy, Heroin, Ketamine, Legalh, LSD, Meth, Mushrooms, Nicotine, VSA, Semer (use exact source headers and document any aliases).

Age and Education are ordered categories; Gender, Country and Ethnicity are nominal categories. Psychological scores are quantified measurements. Document the encoding and scaling decisions; do not assume numerical category codes represent meaningful distances.

Verify the actual downloaded file and its schema against the source documentation before analysis.

### Existing repository state and initial checks (from README.md)

The README reports the following results of initial setup; treat these as documented findings, not newly executed checks. Re-run the checks when working with the data.

- Figshare files: `Quantified.csv`, `Original.csv`, `DBDescription.pdf`. Keep them unchanged in `data/raw/`; verify published MD5 checksums. Consult `data/README.md` for exact URLs, DOI and license. Figshare files are CC BY 4.0; retain attribution and keep raw data out of Git.
- `Quantified.csv`: 1,885 rows, 32 columns, no missing values and no duplicate IDs. This does not establish absence of duplicate feature records.
- Figshare names the impulsivity column `Impulsivity`; UCI uses `Impulsive`. Handle the alias centrally.
- IDs span 1–1888, with 294, 299 and 742 unused. Do not manufacture rows or use IDs as predictors.
- Eight respondents report some use of fictitious Semeron. Collection notes report removal of 166 inattentive cases, including nine Semeron endorsers. Exclusion of the remaining eight is undecided; document the decision and consider sensitivity analysis.
- The PDF narrative and code tables disagree by one count for a few education levels. The downloaded data match the tables according to the README.
- Preliminary yearly user proportions: Cannabis 53.0%, Nicotine 56.2%; Alcohol, caffeine and chocolate are almost all users. Cannabis and nicotine are the most balanced real-substance targets according to the README. These observations do not finalize the target.
- Initial setup and checks are documented; no full EDA, PCA, training, tuning, report or presentation work, and no remote Git repository, were reported at that stage.

### Existing commands

Python 3.12 is recommended. From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/check_data.py
```

The README also supports `uv venv --python 3.12` and `uv pip install -r requirements.txt`. The check script writes `outputs/tables/yearly_user_counts.csv`. Inspect existing scripts before modifying them; do not recreate working functionality.

## Problem definition

The instructor requires supervised binary classification on a yearly basis:

- Non-user (0): CL0, CL1, CL2 — no reported consumption within the last 12 months.
- User (1): CL3, CL4, CL5, CL6 — reported consumption within the last 12 months.

The target is reported past-year consumption, not future consumption, addiction, or a clinical diagnosis.

The specific substance and number of targets have not yet been selected. Cannabis and nicotine are candidates, not confirmed targets. Inspect class distributions and document the choice before proceeding with the main experiments. For multiple substances, define one binary target per substance and evaluate each consistently. Do not use the fictitious control substance as a substantive prediction target. Do not train a seven-class classifier as the primary task.

Original labels describe recency: CL0 never, CL1 over ten years ago, CL2 within ten years but not the last year, CL3 within the last year, CL4 within the last month, CL5 within the last week, CL6 within the last day. The original Fehrman documentation uses CL0–CL1 vs CL2–CL6; this is NOT the instructor's definition.

## Required project stages

1. Problem statement and motivation: explain the question, importance and possible research benefit.
2. Dataset description and preprocessing: verify schema, missingness and duplicates; justify exclusions, categorical encoding, scaling, target transformation and any feature engineering.
3. Exploratory data analysis (EDA): use Matplotlib and/or Seaborn to examine class balance, distributions, feature relationships and meaningful patterns; interpret findings and justify changes.
4. PCA and linear dimensionality estimation: report Kaiser rule, Broken Stick rule and condition number with constant 10. Document the input representation, scaling, eigenvalues, precise criterion conventions and resulting dimensions. Verify the condition-number convention against course materials when available.
5. Evaluation methodology: establish a common, justified cross-validation procedure and metrics before comparing classifiers; keep tuning and learned preprocessing inside training folds.
6. One-attribute classifiers: evaluate each original input attribute separately (all encoded columns belonging to that attribute together) under the same evaluation protocol; compare and interpret performance.
7. Machine learning models: compare at least three distinct classification methods, with an appropriate baseline where useful.
8. Hyperparameter tuning: justify search spaces and selection procedures, avoiding optimistic evaluation of tuned models.
9. Model comparison and error analysis: report comparable metrics, variability where appropriate, and useful error diagnostics; discuss findings.
10. Final recommendation: identify the preferred model and informative features, explain whether the task is solved, assess potential domain benefit and limitations without claiming causality.
11. Report: prepare a clear, coherent PDF covering all required analyses, methods and conclusions.
12. Presentation: prepare slides for the 15-minute group presentation and 5-minute Q&A.
13. Final review: check reproducibility, consistency of figures and results, citations, and compliance with requirements.

The PCA experiment comparing classification with and without dimensionality reduction is optional, not an instructor requirement. Model choices, metrics, evaluation protocol and final targets must be justified rather than assumed.

## Working principles

- Use Python and reproducible analysis; prefer pandas, NumPy, scikit-learn, Matplotlib and Seaborn.
- Keep original data unchanged and separate from processed data.
- Use consistent data definitions, evaluation splits and metrics across team members.
- Prevent data leakage: fit learned preprocessing, PCA and hyperparameter selection using training data within the evaluation procedure.
- Do not fabricate results or silently make consequential methodological decisions. Document assumptions, data exclusions and unresolved questions.
- Interpret associations carefully; survey-based classification does not establish causality or justify individual clinical or high-stakes decisions.
- Keep code, notebooks, figures and documentation organized and reproducible. Make it easy for four contributors to work independently and combine their results.

## Engineering standards

- Keep the implementation simple, clean, systematic and readable. Each file has one clear responsibility. Avoid unused modules, excessive abstractions, unnecessary dependencies, and duplicated logic.
- Use small, focused functions with descriptive names and short docstrings explaining what they do and why they are needed. Document inputs/outputs and assumptions where useful. Comments should explain non-obvious decisions.
- Keep reusable computation in `src/`, orchestration in `scripts/`, and exploration, plots and interpretation in notebooks. Notebooks should import shared functions and run top-to-bottom without hidden state.
- Centralize schema, aliases, label mapping, random seeds, split definitions and experimental configuration. Use relative or project-root-resolved paths; never hard-code a teammate's local paths.
- Record dependency versions, data provenance, preprocessing choices, seeds, hyperparameters and evaluation settings. Make commands reproducible from a clean environment.
- Use scikit-learn pipelines or equivalent leakage-safe procedures. Save tables and figures from code rather than hand-editing results. Use the same evaluation protocol for all comparable models.
- Add focused tests for critical transformations, label mapping, schema, PCA criteria and evaluation invariants as appropriate. Do not create empty placeholder modules or tests merely to match a tree.

## Repository structure

Preserve the existing README layout and working commands. The following is a target structure, not a requirement to create every file now. Inspect the actual repository and adapt incrementally; do not silently rename existing paths or duplicate `outputs/` with `results/`, or `reports/` with `report/`.

```text
project/
├── AGENTS.md
├── README.md
├── .gitignore
├── requirements.txt
├── configs/
│   └── experiment.yaml
├── data/
│   ├── README.md
│   ├── raw/
│   └── processed/
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── config.py
│   ├── eda.py
│   ├── pca.py
│   ├── evaluation.py
│   ├── single_attribute.py
│   ├── models.py
│   └── experiments.py
├── scripts/
│   ├── download_data.py
│   ├── check_data.py
│   └── run_experiments.py
├── notebooks/
│   ├── 01_data_and_eda.ipynb
│   ├── 02_pca.ipynb
│   ├── 03_single_attribute.ipynb
│   └── 04_model_comparison.ipynb
├── outputs/
│   ├── tables/
│   │   └── yearly_user_counts.csv
│   └── figures/
├── tests/
├── reports/
└── presentation/
```

Module responsibilities (use existing equivalent modules if present):

| Module | Responsibility |
|---|---|
| `data.py` | Loading, schema, source aliases and data validation |
| `preprocessing.py` | Shared target transformation and feature preprocessing |
| `config.py` | Experiment settings and reproducibility |
| `eda.py` | Descriptive statistics and EDA plots |
| `pca.py` | PCA and the three dimensionality criteria |
| `evaluation.py` | Shared splits, metrics and evaluation procedures |
| `single_attribute.py` | One-original-attribute experiments |
| `models.py` | Classifier definitions and tuning spaces |
| `experiments.py` | Experiment orchestration and comparison |

## Team workflow and agent behavior

- Four contributors share one schema, target definition and evaluation protocol. Each contributor owns their analysis, code, report section and presentation slides.
- Suggested division: (1) data and EDA; (2) PCA and report integration; (3) validation, one-attribute classifiers and one full model; (4) remaining models, comparison and conclusions. Presentation assembly can be assigned to contributor 1. This is a proposed allocation, not a confirmed team assignment.
- Read existing `AGENTS.md`, `README.md`, source files and outputs before making changes. Preserve working code and user changes; prefer focused edits over rewrites.
- Work on the requested stage only, document decisions and update README when commands or verified findings change. Report actual executed checks and blockers; never invent metrics or claim unrun experiments.
- Do not publish a remote repository without authorization. Keep data and generated files under appropriate Git ignore rules.

## Deliverables and deadlines

- Team presentation: December 14 or December 17, 2026 (assigned date to be confirmed).
- Presentation duration: 15 minutes, followed by 5 minutes of questions.
- Final report: PDF, submitted through Canvas by December 20, 2026, 23:59.
- Maintain reproducible code and notebooks as supporting project materials.
