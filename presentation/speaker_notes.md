# Speaker notes — IDA final presentation

16 main slides total 15.0 minutes; supplementary slides are for the five-minute Q&A. All additional analyses are exploratory; no independent cohort is available. Source filenames below resolve to the repository evidence tables unless a different path is given. Presenter allocation and assigned date remain unconfirmed.

## Slide 1 - Past-year User / Non-user

Time: 0.8 min.

The fixed question concerns reported use during the last year. It does not concern future use, addiction or diagnosis. Demographics and personality traits could support survey research. Cannabis was selected after the original EDA; the extension adds the next two most balanced real substances. Legalh is the source legal-highs column. Semeron is never a target. All new investigations are exploratory.

Source: AGENTS.md; configs/experiment.yaml; configs/extensions.yaml

## Slide 2 - Source data and quality audit

Time: 0.7 min.

Source code tables, every psychological raw-to-quantified value and count, and all substance responses were checked. No missing values, duplicate IDs, feature records or invalid source values were found. The source had already removed 166 inattentive cases, including nine Semeron endorsers. The remaining eight are retained, then excluded in sensitivity runs. The education narrative differs from its code tables by one count at some levels; actual records match the tables. No further deterministic logical exclusion is supported by documented dates or constraints.

Source: additional_audit.json; value_audit.csv; documented_score_maps.json; DBDescription.pdf

## Slide 3 - Input representation

Time: 1.0 min.

Age and Education use ordered cumulative thresholds, preserving order without assuming source code distances. Gender, Country and Ethnicity are nominal one-hot groups. Seven source-quantified psychological scores are scaled using training-only means and SDs. ID and other substance responses are excluded. There is no missingness to impute and no engineered score with a concrete demonstrated need. The resulting 36 encoded columns remain grouped by original attribute. Historical full-survey quantification is a provenance limitation addressed by a raw-score geographic control.

Source: src/preprocessing.py; reports/stage_02_preprocessing.md

## Slide 4 - Yearly target balance

Time: 0.7 min.

Balance ranking is by absolute distance of the yearly User proportion from one half, excluding Semeron. Cannabis, Nicotine and Legalh rank first, second and third. Selection does not use predictive performance. The source is one online survey sample, so these proportions are not national prevalences.

Source: balance_ranking.csv

## Slide 5 - Age and yearly use

Time: 0.8 min.

These source-category rates are descriptive. Younger respondents have higher User rates for these three substances. Categories have unequal support and the oldest category is small. This motivates testing Age but does not permit a causal or population trend claim. Complete demographic and psychological distributions are in the appendix and report.

Source: eda_category_rates.csv; data_checks.json

## Slide 6 - Quality measure

Time: 0.9 min.

Both error types misrepresent self-reported use. With no justified asymmetric research costs, balanced accuracy weights both classes equally. It prevents the larger Non-user group for Legalh from determining quality. The majority baseline has balanced accuracy 0.5. The operating threshold stays at the estimator default; no held-out threshold tuning occurs.

Source: configs/experiment.yaml; extension_protocol.md

## Slide 7 - Nested evaluation

Time: 1.2 min.

Five shuffled stratified outer folds use seed 42. Each outer test has 377 respondents; each outer training set has 1,508. Within training, three shuffled stratified folds use seed 43 for selection. All learned transformations, reduced-feature selection and PCA are inside that selection. Comparable variants share held-out rows. The same procedure, metric and grids apply across targets and eligible cohorts; membership stratifies each target. Family choice on observed outer means remains exploratory. No independent cohort has been recruited.

Source: extension_protocol.md; saved split manifests

## Slide 8 - Classifier comparison

Time: 1.0 min.

The leading observed means are Cannabis logistic 0.8157, Nicotine SVC 0.7180, Legalh logistic 0.7397. Error bars are fold SD, not population confidence intervals. Logistic shrinkage stabilises correlated scores and rare categories. RBF SVC explores nonlinear local structure. Forest depth and leaf-size controls limit variance. The exact fixed grids and class recalls are in the appendix; small family leads do not prove superiority.

Source: multisubstance_summary.csv; configs/experiment.yaml

## Slide 9 - Original-attribute importance

Time: 0.9 min.

This is a common logistic reference across targets, not a mixture of preferred models. Each held-out permutation shuffles one original attribute and all its encoded columns together. Five repeats per fold are averaged. The full 108 target/family/attribute results appear in the report. Importance is conditional on the fitted classifier and correlated remaining inputs; it is not causal.

Source: permutation_importance.csv; permutation_repeats.csv

## Slide 10 - Feature ablation

Time: 1.0 min.

All rows are separately tuned logistic models under the same held-out memberships. Combining groups performs better than demographics-only or psychological-only. Removing Country costs around 0.0203 Cannabis, 0.0037 Nicotine, 0.0149 Legalh. The reduced set selects four original attributes by training-only mutual information within every fit; no full-sample importance ranking is reused. Fixed-OOF paired intervals in the report omit retraining and domain uncertainty.

Source: ablation_summary.csv; reduced_selection_frequency.csv; paired_feature_comparisons.csv

## Slide 11 - Learning curve: Nicotine, RBF SVC

Time: 1.1 min.

The held-out mean rises from 0.6842 at the smallest subset to 0.7180 at full size. Nested, class-stratified prefixes share fixed outer tests; every size is retuned within its training subset. Training is resubstitution and shading is held-out fold SD. All nine curves are supplied, with the other eight in the appendix. Larger forest gaps indicate overfitting tendency; small logistic gaps cannot separate underfitting from representation limits and self-report noise. More data may help, but no extrapolated gain or sufficient-sample claim is supported.

Source: learning_curve_summary.csv; saved nested training memberships

## Slide 12 - Classification with PCA

Time: 1.1 min.

These are logistic-only comparisons. Scaling all active encoded columns differs from the original pipeline, so scaled no-PCA is the matched control. Sample-SD scaling, constant-column removal, PCA axes and dimension selection are all fit inside training folds. Outer Kaiser dimensions are 14–16, Broken Stick 2, Condition Number 25–27. Moderate reductions change matched-control means by less than 0.01, descriptively; this is not formal non-inferiority. Broken Stick discards more information. Criteria formulas and original descriptive dimensions are in the appendix.

Source: pca_classification_summary.csv; pca_fold_dimensions.csv; Lecture_4-3.pdf slide 36

## Slide 13 - Geographic transfer

Time: 1.1 min.

Source-only logistic tuning and preprocessing exclude Country, which is constant within source. The whole destination country is then predicted. Both directions are below pooled logistic BA for every target. Intervals condition on destination predictions and omit refitting, recruitment and domain uncertainty. Country sample sizes and class support differ; comparisons with within-country CV are not a controlled estimate of only geography. Six raw-score controls show similar transfer limitations without destination-calibrated psychological quantification. These remain same-survey held-out domains, not an independent cohort.

Source: transfer_summary.csv; within_country_summary.csv; raw_score_transfer_summary.csv

## Slide 14 - Adjusted association: sensation seeking

Time: 1.0 min.

These are separate multivariable grouped-binomial logistic inference models, not the penalised predictive classifier. SS odds ratios per SD are about 1.798, 1.395 and 1.766 with pointwise HC0 intervals shown. Grouping fixed without outcomes gives 18 columns; full 34-column ordinary inference is withheld where separation occurs. Univariate ordered/score tests use tie-corrected two-sided Mann–Whitney; nominal tests use 19,999 fixed-margin draws. Joint Holm correction covers 72 attribute tests; 51 coefficient tests form a separate secondary family. Pointwise intervals are not simultaneous adjusted intervals. Statistical significance and predictive importance have different nulls and can disagree.

Source: attribute_inference.csv; logistic_inference_coefficients.csv; inference_diagnostics.json

## Slide 15 - Semeron sensitivity

Time: 0.7 min.

Primary analysis retains all released respondents. Exclusion removes eight, leaving 1,877. All nine target/family comparisons were rerun under the same protocol; absolute mean changes remain below one percentage point. Cohorts and folds change, so this is not a paired same-test estimate. Small changes neither validate every self-report nor resolve survey-selection bias.

Source: sensitivity_summary.csv; multisubstance_summary.csv

## Slide 16 - Research conclusions

Time: 1.0 min.

The research question is addressed with remaining classification error. Final refits preserve all original attributes and original representation: Cannabis logistic alpha 10, Nicotine SVC C 1 gamma scale, Legalh logistic alpha 1. Their reported quality is the earlier nested estimate, not the full-data training score. Combined inputs are useful; moderate PCA is a descriptive alternative requiring confirmation, not a newly validated optimal pipeline. Transfer is weaker and learning curves cannot prove sufficiency. Additional representative and independently recruited evidence is needed. Plausible use is survey research and measurement design, without claims of cost savings, causality or clinical deployment.

Source: recommendations.json; additional_results.md; extension_protocol.md

## Slide 17 - Classifier search: linear and kernel models

Time: Q&A supplement.

The four logistic and nine SVC settings are unchanged from the original plan. Stronger logistic shrinkage helps stabilise rare indicators and correlated measurements. SVC explores nonlinearity. No class weights or thresholds are tuned.

Source: configs/experiment.yaml; src/models.py

## Slide 18 - Classifier search: random forest

Time: Q&A supplement.

A fixed tree count controls compute. Depth and leaf-size choices restrict variance in a survey with 1,885 rows; feature fractions test decorrelation. All eight settings use the same nested protocol.

Source: configs/experiment.yaml; src/models.py

## Slide 19 - Cannabis: classification errors

Time: Q&A supplement.

Each row is a tuned-family outer estimate, including the majority baseline. A pooled mean and a mean of fold values are distinct estimands. These are exploratory family comparisons.

Source: multisubstance_summary.csv

## Slide 20 - Nicotine: classification errors

Time: Q&A supplement.

Each row is a tuned-family outer estimate, including the majority baseline. A pooled mean and a mean of fold values are distinct estimands. These are exploratory family comparisons.

Source: multisubstance_summary.csv

## Slide 21 - Legalh: classification errors

Time: Q&A supplement.

Each row is a tuned-family outer estimate, including the majority baseline. A pooled mean and a mean of fold values are distinct estimands. These are exploratory family comparisons.

Source: multisubstance_summary.csv

## Slide 22 - PCA: Kaiser and Broken Stick

Time: Q&A supplement.

PCA uses all sample-SD-standardised encoded inputs, with constant training columns removed. Broken Stick can retain zero; it is never forced to one. The course convention keeps equality at the Broken Stick boundary.

Source: Lecture_4-3.pdf slide 36; src/pca.py; src/extension_features.py

## Slide 23 - PCA: Condition Number

Time: Q&A supplement.

The condition rule was verified against lecture slide 36 of 74. Normalising all eigenvalues does not change the ratio. No original eigenvalue is exactly on the boundary, so strict and inclusive give the same descriptive count here. The descriptive full-data transform is never reused in classification.

Source: Lecture_4-3.pdf slide 36; PS05_student.ipynb; pca_eigenvalues.csv

## Slide 24 - Cannabis: outer PCA dimensions

Time: Q&A supplement.

Counts are refit on each outer training fold; inner fits may retain different counts. Fold numbers use the common per-target split manifest.

Source: pca_fold_dimensions.csv

## Slide 25 - Nicotine: outer PCA dimensions

Time: Q&A supplement.

Counts are refit on each outer training fold; inner fits may retain different counts. Fold numbers use the common per-target split manifest.

Source: pca_fold_dimensions.csv

## Slide 26 - Legalh: outer PCA dimensions

Time: Q&A supplement.

Counts are refit on each outer training fold; inner fits may retain different counts. Fold numbers use the common per-target split manifest.

Source: pca_fold_dimensions.csv

## Slide 27 - Cannabis: UK to USA

Time: Q&A supplement.

All three families are shown. Destination rows never enter preprocessing or selection. These conditional intervals omit retraining and domain uncertainty.

Source: transfer_summary.csv

## Slide 28 - Nicotine: UK to USA

Time: Q&A supplement.

All three families are shown. Destination rows never enter preprocessing or selection. These conditional intervals omit retraining and domain uncertainty.

Source: transfer_summary.csv

## Slide 29 - Legalh: UK to USA

Time: Q&A supplement.

All three families are shown. Destination rows never enter preprocessing or selection. These conditional intervals omit retraining and domain uncertainty.

Source: transfer_summary.csv

## Slide 30 - Cannabis: USA to UK

Time: Q&A supplement.

All three families are shown. Destination rows never enter preprocessing or selection. These conditional intervals omit retraining and domain uncertainty.

Source: transfer_summary.csv

## Slide 31 - Nicotine: USA to UK

Time: Q&A supplement.

All three families are shown. Destination rows never enter preprocessing or selection. These conditional intervals omit retraining and domain uncertainty.

Source: transfer_summary.csv

## Slide 32 - Legalh: USA to UK

Time: Q&A supplement.

All three families are shown. Destination rows never enter preprocessing or selection. These conditional intervals omit retraining and domain uncertainty.

Source: transfer_summary.csv

## Slide 33 - Cannabis: within-country models

Time: Q&A supplement.

The same five-outer/three-inner procedure is used within each country, excluding constant Country. UK and USA have 1,044 and 557 respondents. Different source sizes limit direct causal attribution of cross-country score differences. Other eligible countries have logistic results in the report.

Source: within_country_summary.csv; country_support.csv

## Slide 34 - Nicotine: within-country models

Time: Q&A supplement.

The same five-outer/three-inner procedure is used within each country, excluding constant Country. UK and USA have 1,044 and 557 respondents. Different source sizes limit direct causal attribution of cross-country score differences. Other eligible countries have logistic results in the report.

Source: within_country_summary.csv; country_support.csv

## Slide 35 - Legalh: within-country models

Time: Q&A supplement.

The same five-outer/three-inner procedure is used within each country, excluding constant Country. UK and USA have 1,044 and 557 respondents. Different source sizes limit direct causal attribution of cross-country score differences. Other eligible countries have logistic results in the report.

Source: within_country_summary.csv; country_support.csv

## Slide 36 - Raw psychological scores: geographic control

Time: Q&A supplement.

Six controls replace released quantified psychological scores with original raw sums/counts, interpreted numerically in this sensitivity. They do not replace the primary representation. Transfer limitations remain.

Source: raw_score_transfer_summary.csv; Original.csv

## Slide 37 - Separate statistical inference

Time: Q&A supplement.

Univariate Mann–Whitney is two-sided. Rank-biserial is positive for larger User scores. Nominal tests use plus-one p-values, avoiding sparse asymptotic chi-square assumptions. Intervals assume participant-style resampling; unknown recruitment dependence is not captured.

Source: attribute_inference.csv; extension_protocol.md

## Slide 38 - Multivariable inference representation

Time: Q&A supplement.

Grouped binomial logistic inference is a separate, unpenalised model with finite fits. Original coding raises separation concerns for Cannabis/Legalh, so conventional full-design odds ratios are not presented as valid inference. Group definitions are fixed without outcomes and fully specified in the report.

Source: inference_diagnostics.json; extension_protocol.md

## Slide 39 - Adjusted attribute tests (1/2)

Time: Q&A supplement.

HC0 block-Wald p-values after joint Holm correction across 72 attribute tests. These grouped adjusted tests differ from univariate raw-level tests. Statistical significance is not a predictive importance ranking.

Source: attribute_inference.csv

## Slide 40 - Adjusted attribute tests (2/2)

Time: Q&A supplement.

HC0 block-Wald p-values after joint Holm correction across 72 attribute tests. These grouped adjusted tests differ from univariate raw-level tests. Statistical significance is not a predictive importance ranking.

Source: attribute_inference.csv

## Slide 41 - Univariate sensation-seeking association

Time: Q&A supplement.

Positive rank-biserial values indicate larger SS among Users, with half credit for tied pairs. Confidence intervals are pointwise, while Holm decisions refer to the joint 72-test family.

Source: univariate_inference.csv

## Slide 42 - Semeron sensitivity: RBF SVC

Time: Q&A supplement.

The same protocol is repeated on a changed cohort of 1,877. These are not paired same-test contrasts. All absolute mean changes are below one percentage point.

Source: sensitivity_summary.csv; multisubstance_summary.csv

## Slide 43 - Semeron sensitivity: Random forest

Time: Q&A supplement.

The same protocol is repeated on a changed cohort of 1,877. These are not paired same-test contrasts. All absolute mean changes are below one percentage point.

Source: sensitivity_summary.csv; multisubstance_summary.csv

## Slide 44 - Cannabis: Logistic learning curve

Time: Q&A supplement.

Training is resubstitution; held-out mean and fold SD are shown. Training subsets are nested class-stratified prefixes with fixed outer tests. Every size is retuned; no extrapolation beyond observed sizes is supported.

Source: learning_curve_summary.csv

## Slide 45 - Cannabis: RBF SVC learning curve

Time: Q&A supplement.

Training is resubstitution; held-out mean and fold SD are shown. Training subsets are nested class-stratified prefixes with fixed outer tests. Every size is retuned; no extrapolation beyond observed sizes is supported.

Source: learning_curve_summary.csv

## Slide 46 - Cannabis: Random forest learning curve

Time: Q&A supplement.

Training is resubstitution; held-out mean and fold SD are shown. Training subsets are nested class-stratified prefixes with fixed outer tests. Every size is retuned; no extrapolation beyond observed sizes is supported.

Source: learning_curve_summary.csv

## Slide 47 - Nicotine: Logistic learning curve

Time: Q&A supplement.

Training is resubstitution; held-out mean and fold SD are shown. Training subsets are nested class-stratified prefixes with fixed outer tests. Every size is retuned; no extrapolation beyond observed sizes is supported.

Source: learning_curve_summary.csv

## Slide 48 - Nicotine: Random forest learning curve

Time: Q&A supplement.

Training is resubstitution; held-out mean and fold SD are shown. Training subsets are nested class-stratified prefixes with fixed outer tests. Every size is retuned; no extrapolation beyond observed sizes is supported.

Source: learning_curve_summary.csv

## Slide 49 - Legalh: Logistic learning curve

Time: Q&A supplement.

Training is resubstitution; held-out mean and fold SD are shown. Training subsets are nested class-stratified prefixes with fixed outer tests. Every size is retuned; no extrapolation beyond observed sizes is supported.

Source: learning_curve_summary.csv

## Slide 50 - Legalh: RBF SVC learning curve

Time: Q&A supplement.

Training is resubstitution; held-out mean and fold SD are shown. Training subsets are nested class-stratified prefixes with fixed outer tests. Every size is retuned; no extrapolation beyond observed sizes is supported.

Source: learning_curve_summary.csv

## Slide 51 - Legalh: Random forest learning curve

Time: Q&A supplement.

Training is resubstitution; held-out mean and fold SD are shown. Training subsets are nested class-stratified prefixes with fixed outer tests. Every size is retuned; no extrapolation beyond observed sizes is supported.

Source: learning_curve_summary.csv

## Slide 52 - Cannabis: one-attribute classifiers (1/2)

Time: Q&A supplement.

Preserved original Cannabis analysis. Each original input uses the same logistic grid and nested folds; all encoded columns of a categorical attribute enter together. Low standalone linear performance does not rule out nonlinear or conditional information.

Source: single_attribute_summary.csv; stage_06_single_attribute.md

## Slide 53 - Cannabis: one-attribute classifiers (2/2)

Time: Q&A supplement.

Preserved original Cannabis analysis. Each original input uses the same logistic grid and nested folds; all encoded columns of a categorical attribute enter together. Low standalone linear performance does not rule out nonlinear or conditional information.

Source: single_attribute_summary.csv; stage_06_single_attribute.md

## Slide 54 - Sample distribution: Age

Time: Q&A supplement.

Documented source categories and observed counts. These distributions describe the released online sample, not national population shares. Rare category support limits generalisation.

Source: data_checks.json; DBDescription.pdf

## Slide 55 - Sample distribution: Gender

Time: Q&A supplement.

Documented source categories and observed counts. These distributions describe the released online sample, not national population shares. Rare category support limits generalisation.

Source: data_checks.json; DBDescription.pdf

## Slide 56 - Sample distribution: Country

Time: Q&A supplement.

Documented source categories and observed counts. These distributions describe the released online sample, not national population shares. Rare category support limits generalisation.

Source: data_checks.json; DBDescription.pdf

## Slide 57 - Sample distribution: Ethnicity

Time: Q&A supplement.

Documented source categories and observed counts. These distributions describe the released online sample, not national population shares. Rare category support limits generalisation.

Source: data_checks.json; DBDescription.pdf

## Slide 58 - Sample Education categories (1/2)

Time: Q&A supplement.

Ordered source Education categories are retained in full. Narrative counts differ by one at a few levels; the released values match the source code tables.

Source: data_checks.json; DBDescription.pdf Tables 5.3 and 5.5

## Slide 59 - Sample Education categories (2/2)

Time: Q&A supplement.

Ordered source Education categories are retained in full. Narrative counts differ by one at a few levels; the released values match the source code tables.

Source: data_checks.json; DBDescription.pdf Tables 5.3 and 5.5

## Slide 60 - Sample distribution: Nscore

Time: Q&A supplement.

Histogram redrawn from verified raw-to-quantified source mappings and observed counts, using 20 bins. Source-valid values are discrete and bounded. Training-fold scaling is used in classifiers.

Source: documented_score_maps.json; DBDescription.pdf

## Slide 61 - Sample distribution: Escore

Time: Q&A supplement.

Histogram redrawn from verified raw-to-quantified source mappings and observed counts, using 20 bins. Source-valid values are discrete and bounded. Training-fold scaling is used in classifiers.

Source: documented_score_maps.json; DBDescription.pdf

## Slide 62 - Sample distribution: Oscore

Time: Q&A supplement.

Histogram redrawn from verified raw-to-quantified source mappings and observed counts, using 20 bins. Source-valid values are discrete and bounded. Training-fold scaling is used in classifiers.

Source: documented_score_maps.json; DBDescription.pdf

## Slide 63 - Sample distribution: Ascore

Time: Q&A supplement.

Histogram redrawn from verified raw-to-quantified source mappings and observed counts, using 20 bins. Source-valid values are discrete and bounded. Training-fold scaling is used in classifiers.

Source: documented_score_maps.json; DBDescription.pdf

## Slide 64 - Sample distribution: Cscore

Time: Q&A supplement.

Histogram redrawn from verified raw-to-quantified source mappings and observed counts, using 20 bins. Source-valid values are discrete and bounded. Training-fold scaling is used in classifiers.

Source: documented_score_maps.json; DBDescription.pdf

## Slide 65 - Sample distribution: Impulsivity

Time: Q&A supplement.

Histogram redrawn from verified raw-to-quantified source mappings and observed counts, using 20 bins. Source-valid values are discrete and bounded. Training-fold scaling is used in classifiers.

Source: documented_score_maps.json; DBDescription.pdf

## Slide 66 - Sample distribution: SS

Time: Q&A supplement.

Histogram redrawn from verified raw-to-quantified source mappings and observed counts, using 20 bins. Source-valid values are discrete and bounded. Training-fold scaling is used in classifiers.

Source: documented_score_maps.json; DBDescription.pdf

## Slide 67 - Sources and reproducibility

Time: Q&A supplement.

Figshare is the primary source; UCI is an alternative copy with the centrally handled Impulsive alias. Raw files and original results remain unchanged. The source pack contains all figures and tables required to compile these slides. See README for analysis and build commands.

Source: data/README.md; README.md; final_review.md
