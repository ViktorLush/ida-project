# IDA Final Project — Drug Consumption Classification

Team project for Introduction to Data Analysis. The fixed task is binary classification of past-year use of one specified substance from demographic characteristics and personality traits.

A participant who used that substance during the last year is a **user**. Every other participant is a **non-user**. The coding is User = CL3–CL6 and Non-user = CL0–CL2. The full definition, and the grading checklist for the report and the presentation, are in `AGENTS.md`.

The original target is **Cannabis**, chosen after Stage 3 EDA (999 Users and 886 Non-users). The verified extension also investigates **Nicotine** (1,060 / 825) and **Legalh** (564 / 1,321), second and third closest to a 50/50 yearly split. Each has a separate binary label under the same yearly definition. Semeron is a fictitious control and never a target. Original decisions/results remain preserved; new settings are in `configs/extensions.yaml`.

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
notebooks/                Original notebooks 01-04 and additional notebooks 05-09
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

Original stages 1-13 and all nine requested additional tasks are complete. Historical stage notes are retained; the extension protocol is in `reports/extension_protocol.md`, comparative findings in `reports/additional_results.md`, and current coverage/evidence in `reports/final_review.md`. All 28 tests pass. Original notebooks 01-04 retain their successful historical execution; new notebooks 05-09 have also executed in fresh kernels. No remote repository or submission has been published.

Original analysis commands, for baseline reproduction in a clean working copy before preparing the extension:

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

Run the original commands in order after initial data checks. `python scripts/execute_notebooks.py --group original` reruns original notebooks 01-04. Use a separate clean working copy for historical reproduction: rerunning them in the preserved extended working copy would rewrite historical output files. Local Jupyter kernel sockets must be allowed. When the checked-in LaTeX sources exist, the builders compile those consolidated materials without rerunning analysis. Legacy Python renderers remain available in the scripts for the original historical workflow.

EDA saves descriptive tables and figures in `outputs/`. Feature preprocessing uses ordered thresholds for Age/Education, nominal one-hot indicators, and training-fold scaling of psychological scores. Every comparable classifier uses five outer / three inner shuffled stratified folds, seeds 42/43, with balanced accuracy for selection and evaluation. Split IDs, inner-search traces, predictions, package versions, hashes and fitted fold pipelines are saved locally under ignored `outputs/` paths. The original source quantification is treated as the released measurement representation; our learned preprocessing and tuning stay inside training folds.

Verified original Cannabis results:

| Model | Mean outer balanced accuracy | Fold SD |
| --- | ---: | ---: |
| L2 logistic regression | 0.8157 | 0.0192 |
| Random forest | 0.8123 | 0.0125 |
| RBF SVC | 0.8090 | 0.0127 |
| Majority baseline | 0.5000 | 0.0000 |

Logistic regression is the original exploratory reference; the small lead does not establish superiority. Its held-out errors are 159 false users and 189 false non-users. Subgroup diagnostics from pooled out-of-fold predictions give BA 0.7204 for UK and 0.5840 for USA; these differ from the new country-only training experiments below. Excluding all eight Semeron endorsers gives 0.8153 mean balanced accuracy. The original full-cohort refit selects alpha=10.0 and has no new independent test score. Country, SS and Age lead standalone comparisons; Country, Age, Oscore and SS lead held-out permutation. Interpret these as survey associations.

Descriptive PCA of 36 standardised encoded inputs gives Kaiser 15, leading Broken Stick 2, and condition-rule dimension 25. The conventions are verified against `../course-materials/slides/Lecture_4-3.pdf`, slide 36 of 74: normalised eigenvalues, condition `lambda_i >= lambda_1/10`, and Broken Stick stopping at the first fraction below expectation. The strict condition variant in `related/PS05_student.ipynb` also gives 25. No descriptive PCA is reused in classifier validation. The original stage omitted classification with PCA; the extension now evaluates it with fold-fitted criteria.

## Additional experiments

After the original results exist:

```bash
python scripts/prepare_extensions.py
python scripts/run_extensions.py
python scripts/run_inference.py
python scripts/check_extensions.py
python scripts/summarize_extensions.py
python scripts/execute_notebooks.py --group extension
python scripts/export_latex.py
python scripts/build_latex.py --verify-packages
python scripts/final_review.py
```

`prepare_extensions.py` archives original materials and records their hashes once. `run_extensions.py` also invokes that safeguard and supports `--stage` for individual stages. It runs the documentation-level audit, multi-substance comparison, logistic feature ablations, all-family nested learning curves, logistic PCA comparisons, within/cross-country experiments, all-family Semeron sensitivity, held-out permutation and the raw-score geographic control. Completed fits are reused only when inputs, settings and fitting-code fingerprints agree. New evidence is written to `outputs/tables/extensions/`, `outputs/models/extensions/` and `outputs/figures/extensions/`; original outputs and `configs/experiment.yaml` remain unchanged.

All 107 distinct nested experiments, 18 primary geographic transfers and six logistic raw-score transfer controls were executed and verified before updating conclusions. Statistical inference is separate: 36 univariate and 36 grouped multivariable attribute tests share one 72-test Holm family, with a separate 51-coefficient Holm family. Pointwise effect/OR intervals assume independent observations and do not account for unknown recruitment clusters. Sparse full-category separation is diagnosed; its ordinary inference is withheld. The grouped 18-column inferential design is explicitly different from predictive encoding.

| Target | Observed leading family | Mean nested balanced accuracy | Fold SD |
| --- | --- | ---: | ---: |
| Cannabis | Logistic regression | 0.8157 | 0.0192 |
| Nicotine | RBF SVC | 0.7180 | 0.0348 |
| Legalh | Logistic regression | 0.7397 | 0.0203 |

The leads are exploratory, not independently validated winners. Logistic ablation favors combined attributes over demographic-only or psychological-only inputs. Reduced four-attribute selection is refitted inside training folds. Kaiser and condition-rule PCA have observed logistic means within 0.01 of the matched scaling control; this does not establish non-inferiority. Broken Stick retains two components and costs about 0.0195 Cannabis BA versus that control. Learning curves suggest greater forest variance and possible gains from more Nicotine data, without proving sample sufficiency.

Logistic UK-to-USA / USA-to-UK BA is 0.6896 / 0.5605 for Cannabis, 0.6051 / 0.5650 for Nicotine, and 0.6624 / 0.7081 for Legalh. Country is excluded and destination labels never tune a model. Raw psychological score controls give similar qualitative limits. These are exploratory same-survey geographic holdouts, not an independently recruited cohort. All nine Semeron exclusion comparisons change mean BA by less than 0.01. Age, Country and SS remain associated in every grouped multivariable model, but statistical significance and predictive contribution differ. No causal, clinical or future-use claim follows.

Deliverables:

- [Final report PDF](reports/ida_final_report.pdf), 38 pages including full evidence appendices; [editable LaTeX](reports/ida_final_report.tex) and [complete source ZIP](reports/ida_final_report_latex.zip).
- [Presentation PDF](presentation/ida_presentation.pdf), 16 main slides timed to 15 minutes plus 51 supplementary slides for Q&A; [editable Beamer source](presentation/ida_presentation.tex) and [complete source ZIP](presentation/ida_presentation_latex.zip).
- [Speaker notes](presentation/speaker_notes.md), with per-slide timing and source attribution.
- [Final review](reports/final_review.md), grading coverage, executed checks and remaining logistical questions.
- Original [report](reports/original_cannabis/ida_final_report.pdf), [slides](presentation/original_cannabis/ida_presentation.pdf) and review are preserved separately.

The report and deck use the same verified result tables. Both are now native LaTeX with bundled figures and table fragments; the white 16:9 Beamer deck uses one large chart per figure slide. No slide image is reused. The previous consolidated PDFs are retained in `reports/pre_latex/` and `presentation/pre_latex/`.

Install **Tectonic** or a TeX distribution providing **latexmk** separately from the Python requirements. To compile and package the current editable sources without running experiments:

```bash
python scripts/build_latex.py
# Release check: also compile each extracted ZIP independently.
python scripts/build_latex.py --verify-packages
```

The existing `build_report.py` and `build_presentation.py` commands also compile the current LaTeX. Each source ZIP includes every referenced figure/table and its own compilation instructions, and compiles without raw data or Python. `python scripts/export_latex.py` explicitly regenerates the report source, slide tables, figures, supplements and notes from saved verified evidence; it overwrites generated source but leaves the manually maintained main Beamer source intact. Edit `.tex` files directly for document revisions, then compile. These artifact steps fit no models. Both PDFs were rendered and visually reviewed; extracted ZIPs compile independently, with no overfull boxes or undefined references.

Presentation date (December 14 or 17) and named presenter allocation remain unconfirmed. The report deadline is December 20, 2026 at 23:59 through Canvas.

## Cocaine target

`Coke` is the documented cocaine column. With the yearly label, 417 of 1,885 respondents are Users (22.12%). Coke ranks eighth of 18 real targets by class balance. RBF SVC has the highest observed nested mean balanced accuracy (0.6103, fold SD 0.0127) and identifies 33.6% of Users in pooled held-out predictions. The analysis is exploratory and uses the same survey.

With the original checked data and result artifacts available, run:

```bash
python scripts/run_coke.py
python scripts/export_coke.py
python scripts/build_latex.py --profile coke --verify-packages
```

This profile shares the existing labels, model grids and cross-validation settings. Coke evidence is saved under `outputs/tables/extensions/coke/`. The [executed Coke notebook](notebooks/coke_analysis.ipynb) displays the saved evidence. The [report PDF](reports/coke/coke_report.pdf) and [report source ZIP](reports/coke/coke_report_latex.zip) contain the detailed results. The [presentation PDF](presentation/coke/coke_presentation.pdf), [Beamer source ZIP](presentation/coke/coke_presentation_latex.zip) and [speaker notes](presentation/coke/speaker_notes.md) support a 15-minute talk and five minutes of Q&A. See the [experiment and materials review](reports/coke/final_review.md).

## License of the data

The Figshare files are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are still kept out of git so the Figshare/UCI copies remain the source of truth and teammates retrieve the same checksummed files.
