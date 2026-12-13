# Speaker notes - three-substance IDA presentation

15 main slides total 15.0 minutes, followed by 5 minutes of Q&A. Slides 16-27 are supporting backups. Suggested unconfirmed allocation: presenter 1 slides 1-4 (4.1 min), presenter 2 slides 5-8 (4.0 min), presenter 3 slides 9-11 (3.4 min), presenter 4 slides 12-15 (3.5 min). No names or assigned December 14/17 date are invented.

All new findings are exploratory. Internal outer tests and source-only country tests were held out from fitting, but there is no independently recruited cohort. Main values come from saved verified evidence. PDF text/tables/charts are vector content, with editable builder source.

## Slide 1 - Reported drug use in the last year

Time: 0.9 min. Suggested presenter 1; assignment unconfirmed.

The target is reported past-year use, not future use, addiction or diagnosis. The instructor yearly definition is fixed and distinct from the published Fehrman split. One binary label per substance uses the same inputs and protocol. Legalh means source legal highs; Semeron is a fictitious control, never a target. The original Cannabis findings motivate additional exploratory experiments, not independent confirmation.

Source: AGENTS.md; experiment.yaml; extensions.yaml. Fehrman, Egan and Mirkes (2019), DOI 10.25392/leicester.data.c.4337687.v1, CC BY 4.0.

## Slide 2 - Source data and quality audit

Time: 0.9 min. Suggested presenter 1; assignment unconfirmed.

The full documentation audit compares demographic source codes, every psychological raw-to-quantified value and count, and all substance responses. ID gaps are documented, not filled. The source already removed 166 inattentive cases including nine endorsers. Remaining control endorsements flag possible overclaiming without proving which records are invalid. No dates, quantities or validated cross-drug logical constraints allow further deterministic exclusion. Canonical Impulsivity is UCI Impulsive. Raw files and original metrics are preserved.

Source: additional_audit.json; value_audit.csv; documented_score_maps.json; DBDescription.pdf Chapters 1, 4 and 5.

## Slide 3 - Encoding and nested validation

Time: 1.2 min. Suggested presenter 1; assignment unconfirmed.

The 36 encoded columns preserve category meaning without treating source code gaps as distances. No imputation or engineered scores are needed. Both classification errors misrepresent reported use; absent asymmetric research costs, BA weights classes equally and avoids Legalh majority dominance. All target/cohort comparisons share memberships, while targets/cohorts use the same procedure with different stratification. The supplied quantification is historical full-survey metadata; a raw-score geographic control addresses that limitation. No thresholds, class weights or grids changed after outer results.

Source: src/preprocessing.py; primary and extension split manifests; extension_protocol.md; sklearn nested-CV documentation.

## Slide 4 - EDA and target balance ranking

Time: 1.1 min. Suggested presenter 1; assignment unconfirmed.

Cannabis was originally selected after EDA. Nicotine and Legalh are verified as second/third by balance, not selected on model quality. UK/USA yearly rates differ sharply: Cannabis 29.4/87.6%, Nicotine 41.9/76.8%, Legalh 14.3/54.6%. These are sample patterns, not national prevalence. Score distributions overlap, and SS/Impulsivity correlate around 0.62. Source input distributions and the full original single-attribute table are preserved in backups. Target choice uses this same sample, so it remains exploratory.

Source: balance_ranking.csv; eda_category_rates.csv; original single_attribute_summary.csv; preserved EDA figures.

## Slide 5 - Multi-substance classifier comparison

Time: 0.9 min. Suggested presenter 2; assignment unconfirmed.

Highest observed means are Cannabis logistic 0.8157 (SD 0.0192), Nicotine SVC 0.7180 (SD 0.0348), Legalh logistic 0.7397 (SD 0.0203). Original fixed grids are in backup. Shrinkage stabilises rare levels/correlated scores; SVC explores locality; shallow trees/larger leaves constrain forest variance. The same 200-tree count and seed apply. Legalh baseline predicts Non-user, unlike Cannabis/Nicotine, but all baseline BA values are 0.5. Family selection on these outer estimates adds optimism; no external winner test exists.

Source: multisubstance_summary.csv; original model_summary.csv; model grids in experiment.yaml.

## Slide 6 - Predictive importance differs by substance

Time: 0.9 min. Suggested presenter 2; assignment unconfirmed.

Five permutations per original attribute per outer fold regenerate all encoded columns together. Full results have 108 target/family/attribute cells. Rankings are model-dependent: the common logistic reference makes cross-target interpretation consistent. An attribute useful alone may contribute little once correlated information remains. Permutation can make unusual combinations. These are predictive associations, not causes or proof that a low-ranked attribute is irrelevant.

Source: permutation_importance.csv; permutation_repeats.csv; 3 targets x 3 families x 12 attributes.

## Slide 7 - Feature ablation study

Time: 1.0 min. Suggested presenter 2; assignment unconfirmed.

Removing Country costs about 0.0203 Cannabis, 0.0037 Nicotine, 0.0149 Legalh. Reduced four-input means lose 0.0172, 0.0096, 0.0201. The reduced set uses training-only mutual information; it is not copied from the original full-sample importance. Demographics are discrete and scores continuous for this selection. Selection repeats inside inner fits and selected attributes can vary across folds/targets. Pairing is by identical held-out rows. Saved bootstrap intervals condition on fixed OOF predictions and do not capture retraining or independent population uncertainty. These ablations apply to logistic only.

Source: ablation_summary.csv; reduced_selection_frequency.csv; paired_feature_comparisons.csv; fold-specific selected-attribute states.

## Slide 8 - Learning curves and sample size

Time: 1.2 min. Suggested presenter 2; assignment unconfirmed.

Curves use nested, class-stratified prefixes, with fixed outer tests; smaller samples are subsets of larger ones. Actual sizes are around 149/376/753/1130/1508, depending on target. Training curves are resubstitution; fold SD and all size/model scores are in the report. At full size logistic train/test gaps are about .008/.013/.008; forest .122/.075/.100. Nicotine SVC rises .6842 to .7180. Nonmonotone test scores are expected. Curves cannot uniquely distinguish underfitting from representation limits or irreducible self-report noise, estimate gains beyond the observed sizes, or prove that this sample is sufficient.

Source: learning_curve_summary.csv; saved nested training memberships; training and held-out fold scores.

## Slide 9 - Classification with fold-fitted PCA

Time: 1.1 min. Suggested presenter 3; assignment unconfirmed.

Sample-SD scaling, removal of training-constant columns, eigenvectors and component counts are recomputed inside each inner and outer fit. No descriptive PCA is reused. The scaled no-PCA control changes binary scaling relative to the original pipeline, so it is necessary to isolate PCA effects. Leading Broken Stick keeps equality and stops at first failure; zero components means intercept-only, never forced to one. The condition ratio is lambda_i >= lambda_1/10. Kaiser/condition satisfy a descriptive one-point tolerance in mean scores, but conditional fixed-OOF intervals do not establish non-inferiority. Broken Stick loss for Legalh is .0095 against matched control and .0110 against original no-PCA; the baseline distinction matters.

Source: pca_classification_summary.csv; pca_fold_dimensions.csv; paired_feature_comparisons.csv; Lecture_4-3.pdf slide 36.

## Slide 10 - Geographic generalisation

Time: 1.1 min. Suggested presenter 3; assignment unconfirmed.

Within UK/USA uses the same five/three protocol and all families, without the constant Country input. Supplementary logistic runs require n>=50 and >=15 of each class; Other is a mixed/unspecified group. For transfer, only source rows participate in three-fold selection and scaling, then the whole destination is predicted. Both directions are below pooled logistic BA for each substance, but source sample sizes and minority support differ, so transfer need not be below a within-country model. The six raw psychological score controls remove the released full-survey quantification; similar poor transfer limits persist. Conditional test intervals omit retraining/domain uncertainty. No country-specific causal explanation or national deployment claim is established.

Source: within_country_summary.csv; country_support.csv; transfer_summary.csv; raw_score_transfer_summary.csv.

## Slide 11 - Statistical inference is a separate analysis

Time: 1.2 min. Suggested presenter 3; assignment unconfirmed.

Univariate MW is two-sided and tie-corrected; rank-biserial is positive for larger User scores. Nominal tests use 19,999 conditional fixed-margin null draws and plus-one p-values, avoiding sparse asymptotic chi-square assumptions. Intervals are pointwise, not simultaneous or population/recruitment-cluster uncertainty. Pure-outcome categories in the original 34-column design create separation concerns for Cannabis/Legalh. Grouping fixed without outcomes uses four age/education groups, UK/USA/other, White/other recorded ethnicities, Gender and seven per-SD scores. HC0 is not a cluster correction. No penalised classifier coefficient is reused as classical inference. The 72-test family includes all 36 univariate plus 36 adjusted attribute tests.

Source: attribute_inference.csv; inference_diagnostics.json; logistic_inference_coefficients.csv; extension_protocol.md.

## Slide 12 - Association and predictive importance differ

Time: 1.0 min. Suggested presenter 4; assignment unconfirmed.

The SS ORs are approximately 1.798 [1.477,2.190], 1.395 [1.199,1.624], 1.766 [1.469,2.123]. Their coefficient Holm p-values are separately corrected across 51 secondary terms. The joint 72-test attribute correction finds common Age/Country/SS associations, with other patterns substance-specific. Nscore and Impulsivity univariate associations need not remain after adjustment and may add little conditional prediction. Nicotine Country has a significant grouped Wald result but only .0037 refitted ablation loss. Predictive compensation, correlation, thresholds and coarsened inference explain why those are compatible. Holm decisions are not inferred from pointwise interval exclusion. No causal inference or independently validated discovery follows.

Source: multivariable_attribute_inference.csv; univariate_inference.csv; logistic_inference_coefficients.csv; ablation/permutation summaries.

## Slide 13 - Semeron exclusion sensitivity

Time: 0.6 min. Suggested presenter 4; assignment unconfirmed.

All exclusion cohorts have 1,877 people. New results include all nine target/family comparisons, not only the previous preferred Cannabis model. Aggregate changes remain below one point. This does not prove validity of responses or erase survey selection bias. The eight were not automatically excluded from primary data. A small ranking flip under this choice is another reason to avoid asserting a uniquely superior family.

Source: sensitivity_summary.csv; original sensitivity_summary.json; extension cohort manifests.

## Slide 14 - Updated research recommendations

Time: 0.9 min. Suggested presenter 4; assignment unconfirmed.

Final primary refits select Cannabis logistic alpha=10, Nicotine SVC C=1 gamma=scale, Legalh logistic alpha=1. They preserve all original attributes and the original representation. The quoted quality is the earlier nested tuned-family estimate, not training or final full-data tuning quality. A small family lead does not establish superiority. We do not deploy a post-hoc optimal PCA/ablation combination: all such choices would need confirmation. Default thresholds remain fixed, especially relevant to Legalh User recall.

Source: recommendations.json; multisubstance_summary.csv; preserved original recommendation.json.

## Slide 15 - Limits and plausible research value

Time: 1.0 min. Suggested presenter 4; assignment unconfirmed.

The study answers the stated research question with remaining error. It can guide survey research and future measurement design, without claiming savings or behaviour change. All extra work is exploratory, motivated by original results, and no new independent cohort was collected. More rows from the same mixture are not equivalent to independent geographic evidence. Unknown recruitment dependence limits inferential intervals. The main talk ends here at 15.0 minutes; remaining slides support five minutes of Q&A.

Source: additional_results.md; extension_protocol.md; final_review.md; source DOI 10.25392/leicester.data.c.4337687.v1, CC BY 4.0.

## Slide 16 - Backup: UK to USA transfers

Time: Q&A backup. Suggested presenter 4; assignment unconfirmed.

These destination errors are computed after source-only fitting. Conditional bootstrap intervals, source/destination memberships and every search trace are saved. They are same-survey domain holdouts, not external-cohort validation. Compare them cautiously with different-size within-country training runs.

Source: transfer_summary.csv; *_transfer_* split/search/prediction artifacts.

## Slide 17 - Backup: USA to UK transfers

Time: Q&A backup. Suggested presenter 4; assignment unconfirmed.

These destination errors are computed after source-only fitting. Conditional bootstrap intervals, source/destination memberships and every search trace are saved. They are same-survey domain holdouts, not external-cohort validation. Compare them cautiously with different-size within-country training runs.

Source: transfer_summary.csv; *_transfer_* split/search/prediction artifacts.

## Slide 18 - Backup: adjusted attribute tests

Time: Q&A backup. Suggested presenter 4; assignment unconfirmed.

These are HC0 block Wald p-values for the grouped inference design. They differ in null and coding from univariate raw-level tests. The report provides all effects, bootstrap intervals, raw p-values, corrected p-values and all 51 secondary coefficient tests. Pointwise intervals are not simultaneous Holm intervals.

Source: attribute_inference.csv; report Appendices D and E.

## Slide 19 - Backup: univariate SS effect intervals

Time: Q&A backup. Suggested presenter 4; assignment unconfirmed.

The effect is based on pairwise superiority with half credit for ties. The p-values are two-sided tie-corrected MW with Holm correction in the 72-test family. Bootstrap intervals are pointwise and condition on class support. Nominal Monte Carlo p-values use 19,999 fixed-margin draws and plus-one correction. None accounts for unknown recruitment clusters.

Source: univariate_inference.csv; SciPy mannwhitneyu/random_table documentation.

## Slide 20 - Backup: PCA fold-specific dimensions

Time: Q&A backup. Suggested presenter 4; assignment unconfirmed.

Each outer count is refitted after inner selection, on that outer training set only. Inner counts can differ as well, including handling of rare training-constant indicators. The no-PCA control has 36 active encoded inputs in outer fits. Descriptive Kaiser/Broken Stick/condition dimensions remain 15/2/25. Their full eigenvalues are preserved in the report.

Source: pca_fold_dimensions.csv; *_states.json; Lecture_4-3.pdf slide 36.

## Slide 21 - Backup: raw-score transfer control

Time: Q&A backup. Suggested presenter 4; assignment unconfirmed.

The supplied psychological quantification uses whole-survey margins. This provenance-motivated six-run control substitutes original raw scores and repeats the logistic source-only procedure without calibrating on destination respondents. Raw sum/count steps are treated numerically in this sensitivity. They do not replace the primary inputs, and all raw source files remain unchanged.

Source: raw_score_transfer_summary.csv; *_raw_scores_* artifacts; Original.csv and DBDescription.pdf.

## Slide 22 - Preserved original backup: Psychological distributions

Preserved original supporting evidence; Q&A only. Original full archive remains unchanged.

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

These empirical histograms show every original psychological input. Quantified measurements are discrete and bounded, with source-valid extremes. Scaling occurs inside each classifier training fold. Histograms are descriptive only and are not used to fit a validation transform.

Source: Unchanged Quantified.csv; eda_score_summary.csv; eda_score_distributions.png.



## Slide 23 - Preserved original backup: Demographic distributions

Preserved original supporting evidence; Q&A only. Original full archive remains unchanged.

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

These are sample distributions, not population estimates. Age and Education are ordered, Gender/Country/Ethnicity nominal. Rare categories retain their source meanings. Regularisation addresses unstable fits; no target-guided merging is performed. Education labels are source categories rather than exact years of schooling.

Source: data_checks.json demographic_checks; DBDescription.pdf code tables; eda_category_rates.csv.



## Slide 24 - Preserved original backup: Education and ethnicity

Preserved original supporting evidence; Q&A only. Original full archive remains unchanged.

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

Every education and ethnicity level appears. Abbreviations preserve meanings: Some college is some college/university without certificate or degree; Certificate/diploma is the source professional qualification level. White respondents comprise 1,720 of 1,885. Mixed-Black/Asian has only three, all Users, so its BA is undefined. These small groups preclude reliable demographic generalisation.

Source: data_checks.json demographic_checks; DBDescription.pdf Tables 5.3 and 5.5.



## Slide 25 - Preserved original backup: Original grids and course cutoffs

Preserved original supporting evidence; Q&A only. Original full archive remains unchanged.

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

Lecture_4-3 slide 36 explicitly gives inclusive condition and leading Broken Stick. The PS05 notebook condition uses strict >, but no eigenvalue lies on the cutoff here: lambda_1/10=0.449233 and lambda_26=0.448311. Both boundaries retain 25. A data-matrix singular-value condition would retain 33 but is a different convention, not this course rule. Each grid is searched only inside outer training.

Source: ../course-materials/slides/Lecture_4-3.pdf slide 36 of 74; related/PS05_student.ipynb; pca_eigenvalues.csv; configs/experiment.yaml.



## Slide 26 - Preserved original backup: Original Cannabis single attributes

Preserved original supporting evidence; Q&A only. Original full archive remains unchanged.

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

Every original attribute is evaluated under the same logistic family, alpha grid and outer/inner splits. Country is grouped as seven nominal indicators, not seven separate tests. The low score for Escore cannot rule out nonlinear information. No input is dropped based on these standalone results.

Source: single_attribute_summary.csv; reports/stage_06_single_attribute.md.



## Slide 27 - Preserved original backup: Original provenance

Preserved original supporting evidence; Q&A only. Original full archive remains unchanged.

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

Data attribution is retained; raw data stay out of Git. The Figshare quantified file is primary and UCI is an alternative copy, with Impulsive centrally aliased. The source narrative differs by one count for some education levels; actual data match the code tables. Shared numeric evidence supplies report and slides. See README for exact commands and reports/final_review.md for actual review evidence. No remote repository or submission is published.

Source: data/README.md; https://doi.org/10.25392/leicester.data.c.4337687.v1 ; run_manifest.json; README.md. Scikit-learn method references: https://scikit-learn.org/stable/ .
