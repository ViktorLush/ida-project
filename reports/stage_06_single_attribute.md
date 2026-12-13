# Stage 6 - One-attribute classifiers

Status: complete. All twelve nested experiments executed successfully.

Use the same L2 logistic classifier for every original attribute, with a pipeline
that includes every encoded column belonging to that attribute. In particular,
Country is seven dummy columns together, not seven separate experiments. Age and
Education include all their threshold indicators. Each psychological score is
scaled within training folds. No other input accompanies the selected attribute.

Logistic regression makes these comparisons small and interpretable for 1,885
respondents. For a score it tests a linear log-odds association, so a weak result
does not exclude nonlinear or interaction information. For categorical inputs,
individual coefficients allow level-specific or boundary-specific associations.
This analysis measures standalone predictive information, not adjusted importance
or causal relevance. No subsequent model is restricted to the best single input.

Tune alpha over [100, 10, 1, 0.1], equivalent to inverse-C shrinkage strengths
in scikit-learn 1.10. The logarithmic range covers strong pooling through weak
shrinkage, useful for sparse category levels and correlated score effects. Use
L2 (l1_ratio=0), lbfgs, max_iter=2000, no class weights and default threshold.
The protocol is exactly Stage 5: identical 5 outer/3 inner stratified folds,
seeds 42/43, balanced accuracy for selection and evaluation. Inner tuning scores
are stored separately and never presented as generalisation quality.

Command: `python scripts/run_single_attribute.py`. Results, fold scores, selected
parameters, all inner search candidates and held-out predictions are saved under
outputs/tables/single_*.csv. The plot uses fold SD, not a confidence interval.

## Executed outer-fold results

| Original attribute | Mean balanced accuracy | Fold SD |
|---|---:|---:|
| Country | 0.7623 | 0.0391 |
| SS | 0.7090 | 0.0320 |
| Age | 0.6956 | 0.0291 |
| Education | 0.6737 | 0.0126 |
| Oscore | 0.6696 | 0.0156 |
| Gender | 0.6440 | 0.0324 |
| Cscore | 0.6227 | 0.0250 |
| Impulsivity | 0.6168 | 0.0219 |
| Ascore | 0.5444 | 0.0278 |
| Ethnicity | 0.5160 | 0.0137 |
| Nscore | 0.5109 | 0.0138 |
| Escore | 0.4919 | 0.0126 |

Country is strongest on its own (0.7623), followed by SS (0.7090) and Age (0.6956). This agrees with EDA, but country may encode recruitment composition rather than transferable behaviour. Escore, Nscore and Ethnicity are near the 0.5 baseline under this classifier. Overlap, limited sample sizes and a linear score boundary can explain weak performance. Standalone rankings do not measure additional information once other attributes are present. All 12 attributes remain in the full models. Each result uses the same primary fold memberships and has 1,885 held-out predictions.
