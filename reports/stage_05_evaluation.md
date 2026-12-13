# Stage 5 - Evaluation methodology

Status: complete. Protocol fixed before fitting any classifier. All 19 tests
passed, including split coverage, nested isolation and the baseline metric.

## Population and estimand

Estimate classification of a held-out respondent from the same released survey
mixture, conditional on the exploratory Cannabis choice. There is one online
snowball survey and no reliable recruitment-cluster identifiers, longitudinal
ordering or external cohort. We cannot estimate performance on a later year,
another country mixture or the general population. ID is not a time variable.
No duplicate predictor profiles were found, so no known duplicate groups need
to be kept together. Unknown social recruitment dependence remains a limitation.

## One primary quality measure

Balanced accuracy = (User recall + Non-user recall)/2. Cannabis is nearly
balanced, but equal class weighting remains meaningful: a false user assigns
reported recent use to a Non-user and a false non-user misses reported recent
use. No domain evidence justifies asymmetric error costs for this research task.
An always-User baseline has balanced accuracy 0.5 even though raw accuracy is
53.0%. Use balanced accuracy for every inner search and model comparison.
Accuracy, precision, recalls, F1 and confusion counts are diagnostics only.
Keep each estimator's default threshold; no held-out threshold optimisation.

## One nested cross-validation protocol

Use five shuffled stratified outer folds with seed 42. Each row is held out
exactly once; outer tests contain 377 respondents and roughly 200 Users / 177
Non-users. Each outer training set contains 1,508 respondents. Within it, use
three shuffled stratified inner folds with seed 43 for grid search on balanced
accuracy. Refit the selected pipeline on that outer training set and evaluate
only its untouched outer test. This uses the small sample more efficiently than
a single arbitrary holdout while separating tuning from quality estimation.

All original-attribute and full-model comparisons use identical primary outer
memberships and the same inner memberships. src/evaluation.py creates the plan;
primary_splits.json persists every outer and inner membership by source ID.
Every learned psychological scale and every hyperparameter choice is inside the
inner-training pipeline. Fixed demographic category dictionaries come from source
documentation, not test frequencies. The source's supplied psychological score
quantification is treated as part of the released measurement representation;
its original full-collection quantification is not independently relearned here.
Our own learned preprocessing never uses outer test rows.

Report the arithmetic mean and sample SD of five outer balanced accuracies.
Fold SD describes split variability; overlapping training sets mean it is not
a population confidence interval or a significance test. Also report pooled
out-of-fold error counts. Hyperparameters can differ across folds; a final
full-cohort refit may choose different settings and has no new test score.
Model-family selection after comparing these estimates introduces further
selection optimism, so a small lead is not proof of superiority. EDA itself
used the full sample, and no external validation is claimed.

The Semeron sensitivity cohort repeats this same split algorithm, metric and
tuning protocol after removing eight rows. Its memberships necessarily differ
because its cohort differs. Compare it descriptively, not as a paired test.

## Method references

- Scikit-learn balanced accuracy definition:
  https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html
- Nested versus non-nested CV, and tuning optimism:
  https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html

No model results were consulted to define this protocol.
