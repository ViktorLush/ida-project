# Stage 7 - Model comparison design

Status: complete. Families and grids fixed before full-model evaluation. No
full-model scores have been consulted at this stage. All models use all twelve
original attributes, the same Stage 2 representation and the Stage 5 protocol.

| Family | Dataset-specific reason | Fixed settings | Inner search |
|---|---|---|---|
| Majority DummyClassifier | Establish value beyond predicting the 53% User majority | most_frequent; same folds | no tuning |
| L2 logistic regression | Additive, interpretable reference; shrink rare categories and correlated score effects | lbfgs, l1_ratio=0, max_iter=2000 | alpha = 100, 10, 1, 0.1 |
| RBF SVC | Smooth nonlinear boundaries and interactions may describe overlapping score distributions better than an additive boundary | RBF kernel, default threshold, no class weights | C = 0.1, 1, 10; gamma = scale, 0.03, 0.1 |
| Random forest | Threshold effects and interactions across demographics and personality need not be smooth or additive | 200 trees, seed 42, one worker | max_depth = 4 or unlimited; min_samples_leaf = 2 or 10; max_features = 0.5 or 1.0 |

The logistic grid is identical to Stage 6. In scikit-learn 1.10, alpha is the
regularisation strength and equals inverse C; use the documented current API.
Its 4 strengths cover a broad shrinkage range without an unpenalised fit to
redundant dummy columns. RBF C controls margin violations, while gamma controls
locality. The two fixed gamma values bracket useful smoother/finer scales for
the 36 encoded coordinates; `scale` computes its value from training data only.
Psychological scaling occurs in each training pipeline. The distance implicitly
counts each ordered category-boundary crossing equally and each nominal-category
change across two dummy coordinates, rather than using raw code gaps.

For the forest, shallow trees and larger leaves constrain variance in a sample
under 2,000, whereas unlimited depth and smaller leaves test more complex effects.
Feature subsampling decorrelates trees. A fixed 200-tree ensemble limits Monte
Carlo variability without treating tree count as another expensive search axis.
Psychological scaling is not needed by trees but keeps a common preprocessing
interface and does not change order-based splits. No extra data-derived
features, oversampling or class weights are justified by the primary 53/47 split.

Stage 8 will execute 4, 9 and 8 candidates per inner fold for logistic, SVC and
forest, respectively, and estimate each with outer tests. A small exhaustive grid
is transparent and computationally feasible here. Search spaces remain fixed
after seeing outer results. Record every fold's selected settings, not just a
single full-cohort setting. The optional PCA classification comparison is omitted
to keep the main research question and validation consistent.

API reference: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
