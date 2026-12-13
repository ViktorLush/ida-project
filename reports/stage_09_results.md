# Stage 9 - Comparison and error analysis

Status: complete. Commands: `python scripts/run_experiments.py`, followed by
`python scripts/analyze_errors.py`. All results below are computed, not assumed.

## Comparable quality

| Model | Mean outer balanced accuracy | Fold SD | Pooled accuracy |
|---|---:|---:|---:|
| Logistic regression | 0.8157 | 0.0192 | 0.8154 |
| Random forest | 0.8123 | 0.0125 | 0.8127 |
| RBF SVC | 0.8090 | 0.0127 | 0.8090 |
| Majority baseline | 0.5000 | 0.0000 | 0.5300 |

All three fitted families improve substantially over the majority baseline under
the same protocol. The logistic lead over forest is only 0.0034. Fold variability
and dependence do not support a superiority claim or a significance test. These
are internally validated family estimates after exploratory target selection;
choosing a family from them can add selection optimism.

## Held-out errors for the leading family

Logistic out-of-fold predictions give TN=727, FP=159, FN=189 and TP=810 across all
1,885 respondents. User recall is 0.8108, Non-user recall 0.8205, User precision
0.8359 and User F1 0.8232. The arithmetic mean outer balanced accuracy is the
primary reported estimate; pooled balanced accuracy is 0.815676 and differs
slightly because fold class counts differ. We do not retune thresholds on these
errors. About 18.5% of respondents receive the wrong reported-use class.

Country diagnostics reveal a limitation hidden by the aggregate score. In UK
respondents (n=1,044), User recall is 0.5277 and Non-user recall 0.9132, giving
within-group balanced accuracy 0.7204. In USA respondents (n=557), the recalls are
0.9652 and 0.2029, giving 0.5840. A model can exploit the large between-country
prevalence contrast while distinguishing classes less well within a country.
This diagnostic does not measure transfer to a held-out country. Other country
and ethnicity groups are too small for stable claims. Mixed-Black/Asian has
three Users and no Non-users, so its balanced accuracy is undefined, not 1.0.

Age diagnostics also vary: User recall is 0.9683 at 18-24 but 0.4267 at 45-54.
The 65+ group appears perfect but contains only one User and 17 Non-users, so
this is not evidence of reliable age-specific performance. Full counts and both
class supports for every demographic level are in subgroup_errors.csv.

## Informative original attributes

Permutation replaces one original input column on each outer test fold, allowing
the pipeline to regenerate all of its encoded columns together. It never fits to
held-out labels. Five repeats per fold use seed 42+fold; report the mean drop
in balanced accuracy and SD of the five fold means. The leading decreases are
Country 0.0574, Age 0.0378, Oscore 0.0335 and SS 0.0247. This conditional predictive
diagnostic differs from standalone performance: Impulsivity is useful alone but
has a near-zero or slightly negative permutation drop when other inputs remain,
consistent with overlapping SS information. Near-zero and negative small drops
can reflect noise or redundancy. They do not prove an attribute is irrelevant.
Permutation can create unusual combinations of correlated attributes, and all
importance statements remain model-dependent associations rather than causes.

## Predeclared Semeron sensitivity

Remove all eight non-CL0 Semeron endorsers and repeat logistic tuning with the
same five/three stratified protocol and seeds on the remaining 1,877 respondents
(991 Users, 886 Non-users). Mean outer balanced accuracy is 0.8153, fold SD
0.0178, compared with primary 0.8157. This run does not materially change the
aggregate conclusion. The smaller cohort has different fold memberships; this
is a descriptive robustness check, not a paired test or proof of valid responses.
The primary analysis retains all released respondents as declared in Stage 2.

## Saved evidence

model_summary.csv, each family's folds/tuning/predictions CSVs,
subgroup_errors.csv, permutation_repeats.csv, permutation_importance.csv,
sensitivity_summary.json, primary_splits.json and sensitivity_splits.json.
Figures include model_comparison.png, confusion_matrix.png and
permutation_importance.png. No causal, clinical or external-validation claim is
supported by these internal survey experiments.
