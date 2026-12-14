# Cocaine presentation

The main talk is 15 minutes. Supplementary slides support five minutes of Q&A.

## Slide 1 — Past-year cocaine use

0.8 minutes

The year is relative to each 2011–2012 response. The instructor’s yearly definition applies to one binary Coke target. The study assesses reported consumption and possible research value.

Evidence — AGENTS.md, configs/experiment.yaml, DBDescription.pdf

## Slide 2 — Yearly class balance

0.8 minutes

Cocaine is the requested target. Rank uses distance of the yearly User fraction from 0.5. Eight Semeron endorsements remain in the main cohort and are examined separately.

Evidence — balance_ranking.csv, additional_audit.json

## Slide 3 — Input preparation

1.0 minutes

Thresholds retain order without assuming numerical category distances. One-hot preserves nominal categories and training scaling supports distance and penalty models. Source mappings and checksums were verified. No imputation or feature engineering was needed.

Evidence — value_audit.csv, additional_audit.json, src/preprocessing.py

## Slide 4 — Age and yearly cocaine use

0.8 minutes

Compare age groups together with their sizes and uncertainty. This exploratory view motivates testing Age. The report contains all demographic and psychological distributions. Recruitment was online and group percentages are not population estimates.

Evidence — eda_category_rates.csv

## Slide 5 — Nested evaluation

1.2 minutes

Equal class weighting prevents the 77.88% Non-user majority from dominating the measure. Same per-target splits apply to variants. Use default thresholds. The two errors are false reports of use and missed reports of use.

Evidence — configs/experiment.yaml, Coke__svm__all_splits.json

## Slide 6 — Classifier comparison

1.4 minutes

RBF SVC had the highest observed mean balanced accuracy (0.6103) and detected 33.6% of Users in pooled held-out predictions. L2 logistic shrinkage handles rare indicators. RBF SVC allows local nonlinear structure. The forest estimates interactions and uses finite depth and leaf-size options to control variance. The highest mean is a family choice made on observed outer results.

Evidence — multisubstance_summary.csv, configs/experiment.yaml

## Slide 7 — Predictive feature importance

1.0 minutes

Each original input is shuffled as a group across its encoded columns in held-out folds. This measures a contribution to one fitted family. The six largest mean drops are shown. Correlated inputs can share information. One-input classifiers in the supplement address a separate question.

Evidence — permutation_importance.csv, single_attribute_summary.csv

## Slide 8 — Feature groups

1.1 minutes

All 12 attributes has the highest observed logistic mean. Refitted ablations allow other attributes to compensate. Psychological-only and demographic-only models are separate runs with the same tests and tuning grid.

Evidence — ablation_summary.csv, reduced_selection_frequency.csv, paired_feature_comparisons.csv

## Slide 9 — Training sample size

1.0 minutes

Held-out RBF SVC BA rises from 0.5613 to 0.6103 across observed sizes. Retune at each size and keep outer tests fixed. The large train/test gap indicates variance or memorization. Additional data may help. The curves cannot establish sample sufficiency.

Evidence — learning_curve_summary.csv

## Slide 10 — Classification with PCA

1.2 minutes

Changes from the matched control are Kaiser -0.0218, Broken Stick -0.0309, Condition Number -0.0062. Only the condition criterion stays within the descriptive 0.01 tolerance. See course formulas in the appendix. Descriptive PCA dimensions are 15, 2 and 25. Paired intervals condition on fixed predictions and cannot establish non-inferiority.

Evidence — pca_classification_summary.csv, pca_fold_dimensions.csv, Lecture 4–3 slide 36

## Slide 11 — Geographic transfer

1.2 minutes

All three families are evaluated in each direction without Country. These are same-survey held-out domains. The intervals condition on fixed destination predictions. The within-country and raw-score transfer tables are in the appendix. Source size and support differ.

Evidence — transfer_summary.csv, raw_score_transfer_summary.csv, within_country_summary.csv

## Slide 12 — Association and predictive importance

1.2 minutes

Adjusted associations come from a separate 18-column grouped logistic fit using HC0 Wald tests. Rank-biserial or Cramer’s V and pointwise intervals describe univariate effects. The report gives all tests and adjusted odds ratios. The distinction between fixed-model permutation and conditional association explains why the lists differ.

Evidence — attribute_inference.csv, logistic_inference_coefficients.csv, permutation_importance.csv

## Slide 13 — Semeron sensitivity

0.8 minutes

The largest absolute mean BA change is 0.0136. The control captures possible overclaiming. Aggregate stability does not validate any record individually.

Evidence — sensitivity_summary.csv, additional_audit.json

## Slide 14 — Research conclusions

1.5 minutes

RBF SVC had the highest observed mean balanced accuracy (0.6103) and detected 33.6% of Users in pooled held-out predictions. Full-cohort refit settings are C=10.0, gamma=0.1. This refit quotes the earlier nested estimate. Errors, geographic transport and lack of an independent cohort limit application. The study does not demonstrate a clinical or causal effect.

Evidence — recommendations.json, multisubstance_summary.csv, transfer_summary.csv

## Slide 15 — Balanced accuracy

Q&A

The majority baseline has BA 0.5. Both recalls receive equal weight.

Evidence — src/evaluation.py

## Slide 16 — One original attribute at a time

Q&A

The models are logistic with the shared settings and splits. Each original input keeps all of its encoded columns.

Evidence — single_attribute_summary.csv

## Slide 17 — Country and yearly cocaine use

Q&A

Sample proportions and Wilson intervals describe the released cohort. Numbers in parentheses give group size.

Evidence — eda_category_rates.csv

## Slide 18 — Training sample size for Logistic

Q&A

Training and held-out means at each retuned training size. The shaded region is held-out fold SD.

Evidence — learning_curve_summary.csv

## Slide 19 — Training sample size for Random forest

Q&A

Training and held-out means at each retuned training size. The shaded region is held-out fold SD.

Evidence — learning_curve_summary.csv

## Slide 20 — PCA cutoffs

Q&A

The largest eigenvalue is lambda 1. The inclusive condition boundary follows lecture slide 36. Descriptive dimensions are 15, 2, 25.

Evidence — Lecture 4–3 slide 36, pca_eigenvalues.csv

## Slide 21 — Within-country nested evaluation

Q&A

Eligible groups have at least 50 respondents and at least 15 from each class. UK and USA use all three families. Other eligible groups use logistic.

Evidence — within_country_summary.csv

## Slide 22 — Geographic control with raw scores

Q&A

The two logistic runs use raw psychological score sums or counts so the source-supplied full-survey quantification is absent.

Evidence — raw_score_transfer_summary.csv

## Slide 23 — Statistical tests

Q&A

The report states bootstrap draw counts, grouping of rare categories and assumptions on observations. Coefficients and effects have pointwise intervals.

Evidence — attribute_inference.csv, logistic_inference_coefficients.csv

## Slide 24 — Model settings searched

Q&A

Alpha is inverse C. C controls SVC penalty and gamma controls kernel width. The grid preserves the established project protocol.

Evidence — configs/experiment.yaml, outer_fold_settings table in the report

## Slide 25 — Data and course sources

Q&A

Data source, methodology and evidence are reproducible through the repository commands.

Evidence — data/README.md, reports/coke/coke_report.tex
