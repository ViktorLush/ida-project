# Coke code and evidence audit

The audit used the released Coke data, saved predictions, split manifests, tuning traces and fitted pipelines. `check_data.py`, `check_coke.py`, and `check_coke.py --replay-cuts` passed. The test suite passed 38 tests. No outer model or baseline grid was refit. The replay rebuilt only the inner-fold scoring fits at saved settings in memory.

| Requested check | Result |
| --- | --- |
| 1. Protocol | Pass. All 13 full-cohort default and decision tags share exact `ID`, `y_true`, outer `fold` and inner memberships under 5/3 stratification with seeds 42/43. The 48 earlier nested experiments match regenerated plans for their own cohorts. Learning curves share the full-cohort outer tests, with documented training subsets. Within-country and Semeron-exclusion cohorts have their own stratification. |
| 2. Leakage | Pass for project-fitted steps. The saved fitted score means and scales match training rows. MI and classifier PCA reproduce from training. The descriptive covariance calculation is a separate path. Inner tuning and cut replay used training rows only. The released psychological quantification still has the full-survey provenance discussed in the report. |
| 3. Frozen baseline | Pass for saved artifacts. SHA-256 matched all 50 primary files and summaries captured before editing, including 46 shared with the earlier cleanup snapshot. The checker also hashes the 62 protected primary and default transfer files before and after verification. Two prospective write paths were hardened as described below. |
| 4. Metrics and quotations | Pass. Recomputed all fold and pooled fields from saved predictions. Mean BA uses five outer scores and SD uses sample SD across those folds. Recalls, precision, and confusion counts shown in the talk are pooled. Regenerating the report and its numerical fragments in scratch storage matched the checked-in source and tables byte for byte. |
| 5. Decision rules | Pass. Frozen and balanced fits reproduced `predict()` and held-out predictions at their estimator cuts. All 30 nested train-chosen cuts and all six source-only train-chosen transfer cuts replayed at the saved hyperparameters. Balanced-weight nested tuning traces used the original candidate grids and selected maximum mean inner BA. The combined rule has its own tag. Cut selection used nearest default, then higher as the tie break. The chosen model settings and the OOF cut both use the outer-training data, so inner scores are tuning diagnostics. |
| 6. Geography | Pass. Six default transfers, two raw-score controls and 12 decision transfers match the recorded destination IDs and labels. Country is absent from the source pipelines. Decision transfer manifests match the expected source-only folds, and destination BA and intervals recompute. Each destination is a single holdout from this survey. |
| 7. Predictors and labels | Pass. Coke only, CL3–CL6 User and CL0–CL2 Non-user, with 417 and 1,468 respondents. The predictors are the 12 eligible attributes, using ordered thresholds, one-hot indicators and training-fold score scaling. Semeron exclusion changes only the sensitivity cohort. |
| 8. Tests and checkers | Pass after extending coverage. The checker adds full fold identity, decision tags, metrics, tuning traces, paired contrasts, transfer replay checks and frozen file hashes. Tests assert that new rules cannot target a frozen tag and that the fitting path rejects existing `__all` artifacts. |
| 9. Bugs and corrections | The cut runner could regenerate an `__all_scores.csv` sidecar, and the general fitter could write a primary tag if a stale cache fell through. The cut runner now keeps scores under its decision prediction tag, and the general fitter rejects an existing primary tag. The new joblib audit initially assumed that the custom reduced preprocessor exposed `feature_names_in_`; it now checks that fit on its actual 12-column input. No baseline prediction, model, or metric changed. |

## Recomputed headline figures

| Rule | Mean outer BA | Fold SD | Pooled User recall | Pooled Non-user recall | Pooled User precision | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| RBF SVC, default | 0.6103 | 0.0127 | 33.6% | 88.5% | 45.3% | 1299 / 169 / 277 / 140 |
| RBF SVC, balanced weights | 0.7068 | 0.0207 | 77.0% | 64.4% | 38.0% | 945 / 523 / 96 / 321 |
| Logistic, balanced weights | 0.7048 | 0.0242 | 71.9% | 69.0% | 39.7% | 1013 / 455 / 117 / 300 |
| Logistic, train-chosen cut | 0.7042 | 0.0200 | 75.8% | 65.1% | 38.1% | 955 / 513 / 101 / 316 |

The closest logistic mean is **0.7048**. The report's **0.7042** refers to a different rule. Paired pooled BA differences against both rules match `decision_rule_contrasts.csv` and both intervals include zero. Default SVC UK-to-USA and USA-to-UK BA is **0.5466 / 0.5695**. Balanced-weight SVC yields **0.5939 / 0.6749** on those same destinations. All requested headline numbers have saved evidence.

Code touched by the audit: `scripts/check_coke.py`, `src/decision_audit.py`, `src/evaluation.py`, `src/decision_experiments.py`, `src/decision_transfer.py`, `src/coke_materials.py`, `tests/test_evaluation.py`, and `tests/test_operating_point.py`.
