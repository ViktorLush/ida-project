# IDA Final Project — Drug Consumption Classification

## Project overview

This is a final project for the Introduction to Data Analysis (IDA) course, conducted by a team of four students.

The fixed task is supervised binary classification of past-year drug use. Demographic characteristics and personality traits are the inputs. For one specified substance, each participant is either a user or a non-user, defined on a yearly basis as stated in the next section.

The report and the presentation are graded on the checklist in **Grading**. Planned analyses (exploratory data analysis, dimensionality estimation, single-attribute classification, and a comparison of machine learning methods) exist to support that checklist.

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

## Fixed task

The instructor's definition is locked. Do not replace it with another label scheme.

> A drug user is defined on a year basis. All participants that used the specified drug during the last year are users, and all other participants are non-users. Study binary classification User / Non-user.

Operational labels, stored in `configs/experiment.yaml`:

| Class | Code | Source levels | Meaning |
|---|---|---|---|
| User | 1 | CL3, CL4, CL5, CL6 | Reported use of the specified drug during the last year |
| Non-user | 0 | CL0, CL1, CL2 | No reported use of that drug during the last year |

Source recency codes: CL0 never, CL1 over ten years ago, CL2 within ten years but not the last year, CL3 within the last year, CL4 within the last month, CL5 within the last week, CL6 within the last day. CL3–CL6 all count as use during the last year. CL0–CL2 all count as non-use during the last year.

The target is reported consumption in the last 12 months. It is not future consumption, addiction, or a clinical diagnosis. The primary task is this binary label. A seven-class recency classifier is not the primary task. The Fehrman documentation split (CL0–CL1 versus CL2–CL6) is a different published definition and must not be used.

The substance is not chosen yet. Cannabis and nicotine are candidates, not confirmed targets. If several substances remain plausible after exploratory analysis, select the target then and explain the choice in a few sentences. For more than one substance, define one binary target per substance with the same yearly rule and evaluate each the same way. Semeron is a fictitious control substance and is not a prediction target.

Inputs are the demographic and psychological attributes listed above. `ID` is not a predictor. Other substance-response columns are not input features for the primary task.

## Grading

The instructor grades the report and the presentation. Every item below must appear in both, at the depth each format allows. Structure and clarity of the report and of the presentation are graded as well. Write each transformation, metric, and model choice with an explicit reason tied to this dataset or to the stated problem.

### 1. Problem statement

State the data-science problem, why it matters, and how a machine learning model could help (for example by reducing cost, improving quality, or supporting a research question).

The write-up must name the yearly User / Non-user task, the chosen substance once it is selected, and the inputs (demographics and personality traits). Claim only an association that classification can estimate. Do not claim that the model causes behaviour change, diagnoses a person, or is safe for an individual high-stakes decision.

### 2. Dataset preparation

Prepare the table and explain the reason for every change:

- Encode categorical variables. Age and Education are ordered. Gender, Country, and Ethnicity are nominal. Numeric category codes are not distances unless that choice is justified.
- Handle missing values. The quantified file has none in the initial checks; say so, and describe any later missingness the same way.
- Add new features only when there is a concrete reason they may help. If none are added, say why the original attributes are enough.
- Build the target with the yearly rule above: User = CL3–CL6, Non-user = CL0–CL2. Document the substance column, the class counts, and any row exclusions (including the undecided Semeron cases).

Keep raw files unchanged. Fit learned preprocessing inside training folds.

### 3. Exploratory analysis

Explore the data with Matplotlib and/or Seaborn. Look for patterns that can make the classification more accurate or that can guide model and hyperparameter choices. If a pattern implies another preprocessing step, do that step and explain why. If several substances are still possible targets, select after this analysis and explain the choice in a few sentences.

Plots and comments must cover class balance, the distributions of the inputs, and relationships that matter for User versus Non-user.

### 4. Validation, model, and hyperparameters

Before comparing models, fix one cross-validation procedure and one quality measure, and justify both from this data (class balance, what a false user or false non-user would mean, and the fact that this is one survey sample).

Choose a reasonable classifier, search for a good set of hyperparameters, and estimate prediction quality with that same cross-validation procedure. Keep hyperparameter selection and learned preprocessing inside the training side of each split. Report the chosen settings and the cross-validated estimate, not a score from data that was used to tune the model.

The project plan also compares at least three distinct classification methods, plus a simple baseline where it is useful, and evaluates each original input attribute on its own under the same protocol. Those comparisons use this same validation setup. Dimensionality estimation (Kaiser rule, Broken Stick rule, and condition number with constant 10) is part of the planned analysis; a separate experiment that classifies with and without PCA is optional.

### 5. Results and conclusion

Discuss what the experiments show, including useful findings and limits of the runs. Say whether the model addresses the problem stated at the start, where it could apply in a real setting, and what impact is plausible in this domain. Keep the impact statement tied to the measured quality and to the survey design. Do not turn an association into a causal or clinical claim.

### 6. Structure and clarity

The report (PDF) and the presentation (15 minutes plus 5 minutes of questions) are also graded on structure and clarity. Use one target definition, one validation procedure, and one set of numbers across the text, the slides, the tables, and the code.

## Required project stages

These stages produce the graded report and presentation. Stages 1–3 and 5–10 fill grading items 1–5. Stages 11–13 fill grading item 6. Stage 4 is planned dimensionality analysis inside that same report.

1. Problem statement and motivation: grading item 1. State the yearly User / Non-user question, why it matters, and how a model could help.
2. Dataset description and preprocessing: grading item 2. Verify schema, missingness and duplicates; justify exclusions, categorical encoding, scaling, the yearly target transformation and any feature engineering.
3. Exploratory data analysis (EDA): grading item 3. Use Matplotlib and/or Seaborn to examine class balance, distributions, feature relationships and meaningful patterns; interpret findings and justify any further preprocessing. Select the substance here if it is still open, with a short explanation.
4. PCA and linear dimensionality estimation: report Kaiser rule, Broken Stick rule and condition number with constant 10. Document the input representation, scaling, eigenvalues, precise criterion conventions and resulting dimensions. Verify the condition-number convention against course materials when available.
5. Evaluation methodology: grading item 4. Establish one justified cross-validation procedure and one quality measure before comparing classifiers; keep tuning and learned preprocessing inside training folds.
6. One-attribute classifiers: grading item 4. Evaluate each original input attribute separately (all encoded columns belonging to that attribute together) under that same protocol; compare and interpret performance.
7. Machine learning models: grading item 4. Compare at least three distinct classification methods, with an appropriate baseline where useful.
8. Hyperparameter tuning: grading item 4. Justify search spaces and selection procedures. Estimate quality with the cross-validation procedure, not on data used to tune the model.
9. Model comparison and error analysis: grading item 5. Report comparable metrics, variability where appropriate, and useful error diagnostics; discuss findings.
10. Final recommendation: grading item 5. Identify the preferred model and informative features, explain whether the stated problem is solved, and assess plausible domain impact without claiming causality.
11. Report: grading item 6. Prepare a clear, coherent PDF covering every grading item.
12. Presentation: grading item 6. Prepare slides for the 15-minute group presentation and 5-minute Q&A, using the same definitions and numbers as the report.
13. Final review: grading item 6. Check reproducibility, consistency of figures and results, citations, and coverage of the grading checklist.

The PCA experiment comparing classification with and without dimensionality reduction is optional. Model choices, the quality measure, the cross-validation procedure and the final substance must be justified in the report and the slides.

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

- Four contributors share one schema, the yearly User / Non-user definition, the grading checklist, and one evaluation protocol. Each contributor owns their analysis, code, report section and presentation slides.
- Suggested division: (1) data and EDA; (2) PCA and report integration; (3) validation, one-attribute classifiers and one full model; (4) remaining models, comparison and conclusions. Presentation assembly can be assigned to contributor 1. This is a proposed allocation, not a confirmed team assignment.
- Read existing `AGENTS.md`, `README.md`, source files and outputs before making changes. Preserve working code and user changes; prefer focused edits over rewrites.
- Work on the requested stage only, document decisions and update README when commands or verified findings change. Report actual executed checks and blockers; never invent metrics or claim unrun experiments.
- Do not publish a remote repository without authorization. Keep data and generated files under appropriate Git ignore rules.

## Deliverables and deadlines

- Team presentation: December 14 or December 17, 2026 (assigned date to be confirmed).
- Presentation duration: 15 minutes, followed by 5 minutes of questions.
- Final report: PDF, submitted through Canvas by December 20, 2026, 23:59.
- Maintain reproducible code and notebooks as supporting project materials.
