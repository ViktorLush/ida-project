# Stage 8 - Hyperparameter search and quality estimation

Status: complete. All full-model nested searches finished without warnings or errors.

Command: `python scripts/run_experiments.py`. For each of five outer training
sets, GridSearchCV evaluates the declared candidates on three inner folds using
balanced accuracy, selects the maximum (ties follow the declared candidate
order), refits on the full outer training side and predicts its outer test once.
No fit uses an outer test row to estimate scales or choose settings. Grids were
fixed before full-model evaluation and will not be expanded after seeing scores.

Each family has separate *_folds.csv, *_tuning.csv and *_predictions.csv files.
The inner scores are search diagnostics. The generalisation estimates come only
from outer folds and are summarised in model_summary.csv. Fold pipelines are
saved in ignored outputs/models/ for held-out permutation diagnostics. The run
manifest stores the config, analysis-package versions and raw/source SHA-256
hashes. These generated files can all be reproduced locally and are not raw-data
edits or a newly published repository.

Selected hyperparameters can differ across folds; the final full-cohort settings
will be recorded separately in Stage 10 and will not receive a training score
presented as validation quality. Stage 9 compares the saved outer predictions
and examines useful errors. Exact results are appended after successful execution.

## Executed results

| Family | Mean outer balanced accuracy | Fold SD |
|---|---:|---:|
| logistic | 0.8157 | 0.0192 |
| forest | 0.8123 | 0.0125 |
| svm | 0.8090 | 0.0127 |
| baseline | 0.5000 | 0.0000 |

## Selected settings in each outer fold

| Family | Fold | Selected inner-search settings | Outer balanced accuracy |
|---|---:|---|---:|
| logistic | 1 | alpha=10.0 | 0.8275 |
| logistic | 2 | alpha=100.0 | 0.7858 |
| logistic | 3 | alpha=10.0 | 0.8143 |
| logistic | 4 | alpha=1.0 | 0.8143 |
| logistic | 5 | alpha=100.0 | 0.8366 |
| svm | 1 | C=0.1, gamma=scale | 0.8028 |
| svm | 2 | C=0.1, gamma=scale | 0.7905 |
| svm | 3 | C=1.0, gamma=0.03 | 0.8224 |
| svm | 4 | C=1.0, gamma=0.03 | 0.8115 |
| svm | 5 | C=1.0, gamma=0.03 | 0.8178 |
| forest | 1 | max_depth=None, max_features=0.5, min_samples_leaf=2 | 0.8207 |
| forest | 2 | max_depth=None, max_features=0.5, min_samples_leaf=10 | 0.7905 |
| forest | 3 | max_depth=None, max_features=0.5, min_samples_leaf=10 | 0.8140 |
| forest | 4 | max_depth=None, max_features=0.5, min_samples_leaf=2 | 0.8171 |
| forest | 5 | max_depth=None, max_features=0.5, min_samples_leaf=2 | 0.8193 |

These are outer held-out estimates of each tuned family. Inner selected scores remain diagnostic only. The leading mean is logistic regression, but the differences are small and no significance or population confidence interval is claimed. No search space changed after this run.
