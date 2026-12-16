# IDA final project · Coke classification

`Coke` (cocaine) is the sole prediction target. Define User as CL3–CL6 and Non-user as CL0–CL2 in the 2011–2012 Drug Consumption survey. The task estimates associations with reported past-year use. Keep the target and evaluation consistent across the analysis, report and presentation.

## Data and validation

- Use the instructor-provided Figshare dataset listed in `data/README.md`. Preserve the source schema, retain attribution and keep the downloaded CSVs and documentation PDF out of Git. Schema and recency-code checks may inspect the original response columns for source integrity.
- Use Age, Gender, Education, Country, Ethnicity and the seven psychological scores as candidate predictors. Apply ordered thresholds to Age and Education and one-hot encoding to nominal inputs. Scale scores inside the training pipeline. Participant IDs and substance responses are outside the predictor set.
- Semeron (`Semer`) is a fictitious data-quality control. Keep the primary cohort intact and check sensitivity by excluding the eight respondents who reported any Semeron use.
- Use shuffled stratified 5-outer/3-inner nested cross-validation with seeds 42/43 and balanced accuracy. Fit transformations, feature selection, PCA and tuning within training. Geography checks fit in the source country and evaluate in the destination country.
- Use `configs/experiment.yaml` for the label, model grids and cross-validation. `configs/coke.yaml` supplies the Coke experiment settings. Keep paths relative and record actual executed checks.

## Analysis and grading

1. State the cocaine User / Non-user question, the eligible inputs and the motivation for survey research.
2. Audit the source data. Explain class counts, missingness, duplicate checks, transformations and exclusions.
3. Explore distributions and associations. Describe the scaling, eigenvalues and retained dimension under Kaiser, leading Broken Stick and Condition Number with constant 10 as defined on Lecture 4–3 slide 36.
4. Justify splits, balanced accuracy and model search spaces. Under the same protocol, compare one-attribute logistic classifiers, logistic regression, RBF SVC, random forest and a majority baseline. Report held-out errors, uncertainty and model comparison.
5. Document permutation importance, feature ablations, learning curves, fold-fitted PCA, geographic transfer, separate univariate and adjusted inference, and Semeron sensitivity. Keep predictive and inferential estimands clear. Interpret limitations of a single survey and restrict conclusions to associations.
6. Use consistent labels, settings and verified numbers in both graded documents. Cite methods and data sources. Reserve supplementary slides for questions.

## Working on the repository

Use the commands in `README.md`. Keep reusable analysis in `src/`, orchestration in `scripts/`, the supporting Coke notebook in `notebooks/` and focused tests in `tests/`. Keep tables, figures and fitted evidence reproducible. When changing the materials, verify the existing evidence before considering any new fits. Use actual measurements and report checks that ran.

The graded report is `reports/coke/coke_report.tex` compiled to PDF. The graded presentation is `presentation/coke/coke_presentation.tex` compiled to PDF. Include PDF figures and LaTeX table fragments. Build both with `python scripts/build_latex.py --profile coke`. The 15-minute talk is followed by five minutes of Q&A. Keep the README, workflow review, speaker notes and notebook as supporting materials. Submit the report PDF through Canvas by December 20, 2026 at 23:59. Publication or submission requires explicit authorization.
