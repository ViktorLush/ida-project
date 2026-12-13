# Stage 10 - Recommendation and conclusion

Status: complete. Command: `python scripts/fit_recommended.py`.

Recommend L2 logistic regression as the reference model for this exploratory
survey problem. It has the highest observed mean outer balanced accuracy
(0.8157, fold SD 0.0192), a small 0.0034 lead over the forest, and a simpler
additive form. The small lead is not evidence that logistic regression is
universally superior. All three fitted families show useful information beyond
the 0.5000 balanced-accuracy majority baseline under the declared internal
protocol. No search space or threshold changed after error analysis.

The final research refit uses all 1,885 respondents, the original twelve inputs,
the fixed demographic encoding, and full-cohort fitted psychological scales.
Three-fold stratified selection with seed 43 chooses alpha=10.0 (equivalent
C=0.1 in the older API), L2 via l1_ratio=0, lbfgs, max_iter=2000 and the default
0.5 logistic probability threshold. Outer-fold alpha choices were 10, 100, 10,
1 and 100. They are expected to vary because training samples differ. The final
refit is saved locally in ignored outputs/models/recommended.joblib. It has no
new independent test score. recommendation.json links it to the Stage 8 family
estimate, not to training or full-cohort tuning performance.

Country, Age, openness (Oscore) and sensation seeking (SS) are the most informative
original attributes by held-out permutation in the chosen model. Country, SS
and Age also lead standalone comparisons. These findings support an association
between questionnaire attributes and reported past-year Cannabis use in this
sample. The model addresses the stated within-survey classification question
with substantial remaining error: 159 false users and 189 false non-users in
1,885 held-out predictions. Within-country diagnostics are materially weaker,
so aggregate accuracy would be a poor basis for individual decisions.

A plausible application is research into survey patterns and selection of
measurements for a future, independently validated study. This experiment does
not demonstrate behaviour change, savings, clinical diagnosis, future-use
prediction or safety for individual high-stakes action. Online snowball
recruitment, self-report, demographic/geographic imbalance, possible recruitment
dependence, source-supplied quantification, and data from 2011-2012 limit impact
and transfer. Ethnicity subgroups are particularly sparse. A new representative
cohort and a prespecified external test would be needed before broader claims.

Removing the eight Semeron endorsers yields almost the same aggregate estimate
(0.8153), which supports stability to this one cleaning decision without proving
that the sample or individual responses are reliable. The main cohort remains
unchanged. PCA heuristics describe the chosen representation only and were not
used to select features or tune classifiers. The exact course condition-number
convention is now verified against Lecture_4-3.pdf slide 36: retain eigenvalues
>= lambda_1/10, giving 25 dimensions. The strict notebook variant also gives 25.
