# Additional experiments - verified comparative analysis

All new analyses are exploratory. Internal outer-fold tests and source-only destination tests were held out from fitting, but no independently recruited cohort was acquired. Full-sample inference assumes independent survey observations and the specified model; it does not prove causation.

## Multi-substance results

Targets rank first/second/third by distance from a 50/50 yearly split: Cannabis, Nicotine, Legalh. Legalh is 29.9% Users, so third closest is still materially imbalanced. Original Cannabis predictions and all 179 historical artifacts were preserved or identically archived.

| Target | Family | Mean outer BA | Fold SD |
|---|---|---:|---:|
| Cannabis | logistic | 0.8157 | 0.0192 |
| Cannabis | svm | 0.8090 | 0.0127 |
| Cannabis | forest | 0.8123 | 0.0125 |
| Cannabis | baseline | 0.5000 | 0.0000 |
| Nicotine | logistic | 0.7070 | 0.0288 |
| Nicotine | svm | 0.7180 | 0.0348 |
| Nicotine | forest | 0.7135 | 0.0391 |
| Nicotine | baseline | 0.5000 | 0.0000 |
| Legalh | logistic | 0.7397 | 0.0203 |
| Legalh | svm | 0.7303 | 0.0165 |
| Legalh | forest | 0.7296 | 0.0276 |
| Legalh | baseline | 0.5000 | 0.0000 |

Cannabis is easiest under this questionnaire representation; Nicotine is hardest. The family differences are small relative to fold variability. Highest observed means are logistic for Cannabis and Legalh, and SVC for Nicotine. These are exploratory family choices, not independently validated winners.

## Feature groups and importance

| Logistic feature group | Cannabis | Nicotine | Legalh |
|---|---:|---:|---:|
| all | 0.8157 | 0.7070 | 0.7397 |
| no_country | 0.7954 | 0.7033 | 0.7247 |
| demographic | 0.7888 | 0.6906 | 0.7263 |
| psychological | 0.7492 | 0.6581 | 0.6302 |
| reduced | 0.7985 | 0.6974 | 0.7195 |

Combined inputs give the best observed logistic means. Demographics alone outperform psychological scores alone for every target. Removing Country costs about 0.0203 Cannabis, 0.0037 Nicotine and 0.0149 Legalh balanced accuracy after refitting. The four-feature training-selected subset loses 0.0172, 0.0096 and 0.0201, respectively. Country and Age matter especially for Cannabis/Legalh; Age, SS and education are useful for Nicotine. Ablation permits compensation by other inputs after refitting, whereas permutation perturbs a fixed model, so small ablation loss and larger permutation loss are compatible.

## Learning curves

All three families were retuned at five nested training fractions, reaching 1,508 training respondents per outer split. Test scores are not monotone. Logistic's full-size train/test gaps are about 0.0079, 0.0128 and 0.0084 for Cannabis, Nicotine and Legalh; forest gaps are about 0.1218, 0.0748 and 0.1002. This suggests greater remaining variance for forests. Nicotine SVC improves from 0.6842 at about 150 training rows to 0.7180 at 1,508 and may benefit from more data. Small late gains for Cannabis/Legalh do not prove that 1,885 observations suffice. Similar low train/test scores could reflect representation, bias or irreducible label noise; these curves cannot uniquely diagnose underfitting. They do not estimate benefits of additional countries or later-year cohorts.

## PCA classification

Kaiser retains 14-16 outer-fold components and condition c=10 retains 25-27, with observed logistic means within 0.01 of the matched all-column-scaled control for every target. Broken Stick keeps two: Cannabis loses 0.0195 versus matched control, Nicotine improves 0.0078, and Legalh loses 0.0095. Against the original no-PCA pipeline, Legalh's Broken Stick loss is 0.0110. This distinction matters because scaling binary indicators can change regularisation. The predeclared 0.01 tolerance is descriptive; pointwise fixed-OOF intervals do not establish non-inferiority or include retraining/domain uncertainty. Dimensions were refitted inside every inner/outer fit, not copied from descriptive PCA.

## Geography

| Target | Within UK logistic | Within USA logistic | UK to USA | USA to UK |
|---|---:|---:|---:|---:|
| Cannabis | 0.7204 | 0.5413 | 0.6896 | 0.5605 |
| Nicotine | 0.6654 | 0.5516 | 0.6051 | 0.5650 |
| Legalh | 0.6193 | 0.6878 | 0.6624 | 0.7081 |

Country is excluded in all domain models. Both transfer directions are weaker than pooled logistic validation for each target, but transfer is not uniformly worse than a within-country model: source training sizes and class support differ. The raw-score logistic transfer control gives similar conclusions, reducing concern that the supplied full-survey quantification alone explains the transfer limitation. Source-only project scaling/tuning does not turn these historical respondents into an independent external cohort. Small countries have large uncertainty or fail the prespecified class-support rule. Other is a mixed/unspecified category.

## Statistical association versus prediction

Univariate rank tests/Cramer's V describe unadjusted association. Separate grouped GLMs use HC0 covariance, pointwise OR intervals and joint attribute tests, with Holm correction jointly across all 72 primary tests. Age, Country and SS remain significant in every grouped multivariable model. Univariate Nscore/Impulsivity associations need not remain significant after adjustment and may add little held-out information. Statistical significance is neither necessary nor sufficient for practical predictive contribution. Country's Nicotine Wald association coexists with a small leave-Country-out loss.

The full 34-column design has pure-outcome sparse categories for Cannabis and Legalh; numerical convergence does not repair separation. Its ordinary inference is withheld. The separate 18-column grouped models are full-rank and finite. They test coarsened age/education/country/ethnicity contrasts, not every original within-group contrast. No regularised predictive coefficients are repurposed as classical inference. All intervals are pointwise and conditional on iid-style survey assumptions, not simultaneous or recruitment-cluster/population intervals.

## Quality audit and sensitivity

All documented values/counts and original-quantified mappings match. No supported logical rule establishes that a valid recency combination or a young doctorate respondent is impossible. Keep the eight Semeron flags visible and avoid automatic outlier deletion. Repeating exclusion for all nine target/family combinations changes mean BA by less than 0.01; memberships change, so this is not a paired significance test.

## Updated recommendations

- Cannabis: exploratory leading family logistic, nested BA 0.8157; full-cohort settings {'classifier__alpha': 10.0}. The refit has no new independent test score.
- Nicotine: exploratory leading family svm, nested BA 0.7180; full-cohort settings {'classifier__C': 1.0, 'classifier__gamma': 'scale'}. The refit has no new independent test score.
- Legalh: exploratory leading family logistic, nested BA 0.7397; full-cohort settings {'classifier__alpha': 1.0}. The refit has no new independent test score.

Retain a simple logistic reference and treat alternate families/PCA as exploratory options. The most urgent new evidence is an independently recruited, geographically relevant cohort; more rows from the same mixture alone cannot establish transfer. Preserve default thresholds for these comparisons. In particular Legalh's unequal prevalence and default threshold can leave User recall low even when balanced accuracy improves. Use these results for survey research and study design, with no causal, addiction, future-use, clinical or individual high-stakes claim.
