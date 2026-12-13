# Speaker notes - IDA final presentation

15 main slides total 15.0 minutes, followed by up to 5 minutes of Q&A. Slides 16-21 are backups. Proposed four-person allocation: presenter 1 slides 1-4 (3.6 min), presenter 2 slides 5-8 (4.2 min), presenter 3 slides 9-11 (3.3 min), presenter 4 slides 12-15 (3.9 min). Names and allocation remain unconfirmed. Presentation date remains December 14 or 17, 2026, as assigned by the course.

The deck is PDF with vector text, tables and charts. Edit this source script and rebuild to change content.

## Slide 1 - Past-year Cannabis use

Time: 0.6 min. Suggested presenter 1 (allocation unconfirmed).

Introduce the project as classification of reported past-year consumption. The inputs are demographics and personality scores. The goal is to quantify within-survey associations and compare methods, with no causal or clinical claim. The sample was collected in 2011-2012.

Source: Fehrman, Egan and Mirkes (2019), https://doi.org/10.25392/leicester.data.c.4337687.v1 . CC BY 4.0. recommendation.json.

## Slide 2 - Problem and yearly target

Time: 0.9 min. Suggested presenter 1 (allocation unconfirmed).

Define the locked yearly target before presenting any results. CL3-CL6 are all inside the last year; CL0-CL2 are outside it. The published Fehrman split includes CL2 as a user and answers a different question. Semeron is a fictitious control, not a target. A false user misrepresents a Non-user response; a false non-user misses a User response. The potential value is survey research and future measurement design, with no unmeasured savings claim.

Source: AGENTS.md; configs/experiment.yaml; DBDescription.pdf recency tables.

## Slide 3 - Data and preprocessing

Time: 1.2 min. Suggested presenter 1 (allocation unconfirmed).

The raw files remain unchanged and published MD5 values match. Original and quantified IDs align; demographic and response counts match source tables. UCI Impulsive maps centrally to Figshare Impulsivity. The representation has 36 columns: 13 ordered thresholds, 16 nominal indicators and seven scores. Boundary crossings count equally for distance models, rather than source-code gaps. The original attributes cover the question, so no additional features were invented. Semeron endorsement alone does not establish invalidity; the source already excluded 166 inattentive cases, including nine endorsers. Keep the primary cohort and predeclare the eight-row sensitivity.

Source: data/README.md; data_checks.json; reports/stage_02_preparation.md; DBDescription.pdf Chapters 1 and 5.

## Slide 4 - EDA target selection

Time: 0.9 min. Suggested presenter 1 (allocation unconfirmed).

Both candidates provide meaningful yearly classes. Cannabis is slightly closer to balanced and shows associations useful for the course comparisons. Alcohol, caffeine and chocolate are almost all yearly Users; rare drugs offer fewer positive examples. The choice is exploratory and informed by this full sample. Nested CV will control later fold-level fitting and tuning, not undo the initial exploratory adaptation.

Source: eda_class_balance.csv; eda_category_rates.csv; reports/stage_03_eda.md.

## Slide 5 - Personality scores overlap across classes

Time: 1.0 min. Suggested presenter 2 (allocation unconfirmed).

Users have higher SS, openness and impulsivity and lower conscientiousness, but distributions overlap. Escore differs little. These unadjusted differences are not adjusted feature importance or causes. The score histograms and class-conditional boxplots cover all seven inputs; demographic distributions appear in backup slides and the report. Sparse ethnic categories and small country groups have wide uncertainty, so we retain their meanings without target-guided merging. EDA supports shrinkage and comparison of additive and nonlinear boundaries.

Source: eda_score_effects.csv; eda_score_correlations.csv; eda_* input distribution figures.

## Slide 6 - PCA and linear dimensionality

Time: 1.0 min. Suggested presenter 2 (allocation unconfirmed).

The covariance eigenvalues sum to 36. Normalising them to unit sum, as in the lecture, leaves the condition ratio unchanged. Kaiser uses a strict above-mean cutoff. Broken Stick retains equality and stops at the first fraction below its expectation. The available lecture confirms the leading-subspace convention, not a count of later crossings. Dimensions are 15, 2 and 25. The first two explain 22.32% of encoded variance, the first fifteen 71.28% and the first twenty-five 93.09%. Full one-hot coding creates three zero directions. Dimensions depend on encoding and rare-category weighting, not twelve latent traits. No full-sample PCA enters a classifier pipeline.

Source: ../course-materials/slides/Lecture_4-3.pdf slide 36 of 74, E. Mirkes (2026); related/PS05_student.ipynb; pca_summary.json; pca_eigenvalues.csv.

## Slide 7 - Nested stratified cross-validation

Time: 1.2 min. Suggested presenter 2 (allocation unconfirmed).

Each outer test has 377 people and each outer training set 1,508. Within the training set, grid search selects settings using three folds. Only after selection do we predict the untouched outer test. Fixed category dictionaries come from source documentation. Psychological means and scales are learned within each fit; the original supplied quantification is treated as released measurement metadata. Balanced accuracy equally weights both classes and gives the majority baseline 0.5. Accuracy, precision, F1 and recalls are diagnostics. Default thresholds remain fixed. Unknown recruitment dependence, exploratory EDA and later family selection limit claims. Fold SD is not a population confidence interval.

Source: primary_splits.json; configs/experiment.yaml; reports/stage_05_evaluation.md. https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html .

## Slide 8 - One original attribute at a time

Time: 1.0 min. Suggested presenter 2 (allocation unconfirmed).

All twelve original attributes were evaluated with the same nested protocol and alpha grid. The six leading results appear here; the complete twelve-row table is in backup. Country reaches 0.7623, SS 0.7090, Age 0.6956. A score-only logistic fit tests a linear log-odds association, so near-baseline results cannot exclude interactions or nonlinear information. These are standalone comparisons, not causal relevance or conditional importance. All original inputs remain in the full models.

Source: single_attribute_summary.csv; single_*_folds.csv; reports/stage_06_single_attribute.md.

## Slide 9 - Three classifier families and a baseline

Time: 1.2 min. Suggested presenter 3 (allocation unconfirmed).

The L2 grid spans alpha 100 to 0.1, the inverse of C in scikit-learn 1.10. SVC explores C=0.1,1,10 and gamma=scale,0.03,0.1. Gamma scale derives its value from training data only. Forest uses 200 trees and searches max_depth 4 or unlimited, leaves 2 or 10, and max_features 0.5 or 1.0. Larger leaves and shallower trees constrain variance with fewer than 2,000 people. Fixed tree count limits Monte Carlo variability without another search axis. The nearly balanced classes do not justify extra class weighting. Full grids and selected settings are in backup and the report.

Source: configs/experiment.yaml; src/models.py; reports/stage_07_models.md.

## Slide 10 - Comparable outer-fold results

Time: 1.0 min. Suggested presenter 3 (allocation unconfirmed).

The means are logistic 0.8157, forest 0.8123, SVC 0.8090 and majority 0.5000. Fold SDs are 0.0192, 0.0125, 0.0127 and zero. These evaluate each family plus its inner tuning procedure. No score from inner tuning is presented as prediction quality. All fitted methods improve over baseline within this survey, while their differences are small. Family selection on these estimates can introduce optimism, and the five folds have overlapping training sets. We make no significance or universal best-model claim.

Source: model_summary.csv; logistic_folds.csv; forest_folds.csv; svm_folds.csv; baseline_folds.csv.

## Slide 11 - Aggregate and country-specific errors

Time: 1.1 min. Suggested presenter 3 (allocation unconfirmed).

The total is 348 errors, about 18.5%. User precision is 0.8359 and F1 is 0.8232. The large country prevalence contrast helps the aggregate score. Within UK respondents the model misses many Users; within USA respondents it misses many Non-users. UK within-group BA is 0.7204, USA 0.5840. These are diagnostics within the same survey, not leave-country-out transfer estimates. User recall also differs by age: 0.9683 for 18-24 and 0.4267 for 45-54. Tiny groups do not support stable claims; the 65+ perfect result has only one User, and one ethnicity group has no Non-users, so BA is undefined.

Source: logistic_predictions.csv; subgroup_errors.csv; reports/stage_09_results.md.

## Slide 12 - Informative inputs in the fitted model

Time: 0.9 min. Suggested presenter 4 (allocation unconfirmed).

Five permutations per original attribute per outer fold use seed 42+fold. The pipeline rebuilds every encoded column belonging to that original attribute. Leading mean BA drops are Country 0.0574, Age 0.0378, Oscore 0.0335 and SS 0.0247. This is conditional predictive information in the selected model, unlike the standalone comparison. Impulsivity is useful alone but adds little after overlapping information remains. Small negative drops can be noise or redundancy. Permutation can create uncommon combinations of correlated attributes. None of this establishes causes or clinical relevance.

Source: permutation_importance.csv; permutation_repeats.csv; reports/stage_09_results.md.

## Slide 13 - Semeron exclusion sensitivity

Time: 0.7 min. Suggested presenter 4 (allocation unconfirmed).

The source already removed 166 inattentive cases, including nine Semeron endorsers. Eight remain in the released data. All eight are Cannabis Users in our yearly definition. Removing them leaves 1,877 people, 991 Users and 886 Non-users. Logistic nested BA is 0.8153, close to primary 0.8157. The split algorithm and seeds are identical but row memberships differ with the cohort. We keep the original primary cohort and do not use sensitivity performance to pick a cleaning rule.

Source: configs/experiment.yaml; sensitivity_summary.json; sensitivity_splits.json.

## Slide 14 - Recommended research reference

Time: 0.9 min. Suggested presenter 4 (allocation unconfirmed).

Recommend logistic as a simple research reference rather than declaring it universally best. The final three-fold selection on all 1,885 respondents chooses alpha=10. Outer folds chose 10,100,10,1,100, which varies because their training sets differ. Full-cohort scales and refit are only for the final research object. Its family quality comes from the earlier nested evaluation, not its own training or full-data tuning score. All 12 original inputs remain, with the fixed yearly Cannabis definition.

Source: recommendation.json; logistic_folds.csv; reports/stage_10_recommendation.md.

## Slide 15 - Research value and limits

Time: 1.4 min. Suggested presenter 4 (allocation unconfirmed).

Return to the initial question. The model addresses classification within this survey with substantial remaining error, but it does not demonstrate future-use prediction, addiction diagnosis, behaviour change or measured cost savings. Country-level diagnostics caution against transferring the aggregate score. Full-sample EDA and later family selection remain sources of optimism. A plausible next research step is independent validation with a prespecified protocol. Main talk ends at 15 minutes; the remaining slides support five minutes of questions.

Source: reports/stage_01_problem.md; stage_05_evaluation.md; stage_09_results.md; stage_10_recommendation.md. Dataset DOI: 10.25392/leicester.data.c.4337687.v1 .

## Slide 16 - Backup: psychological distributions

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

These empirical histograms show every original psychological input. Quantified measurements are discrete and bounded, with source-valid extremes. Scaling occurs inside each classifier training fold. Histograms are descriptive only and are not used to fit a validation transform.

Source: Unchanged Quantified.csv; eda_score_summary.csv; eda_score_distributions.png.

## Slide 17 - Backup: demographic distributions

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

These are sample distributions, not population estimates. Age and Education are ordered, Gender/Country/Ethnicity nominal. Rare categories retain their source meanings. Regularisation addresses unstable fits; no target-guided merging is performed. Education labels are source categories rather than exact years of schooling.

Source: data_checks.json demographic_checks; DBDescription.pdf code tables; eda_category_rates.csv.

## Slide 18 - Backup: education and ethnicity

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

Every education and ethnicity level appears. Abbreviations preserve meanings: Some college is some college/university without certificate or degree; Certificate/diploma is the source professional qualification level. White respondents comprise 1,720 of 1,885. Mixed-Black/Asian has only three, all Users, so its BA is undefined. These small groups preclude reliable demographic generalisation.

Source: data_checks.json demographic_checks; DBDescription.pdf Tables 5.3 and 5.5.

## Slide 19 - Backup: search spaces and course cutoffs

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

Lecture_4-3 slide 36 explicitly gives inclusive condition and leading Broken Stick. The PS05 notebook condition uses strict >, but no eigenvalue lies on the cutoff here: lambda_1/10=0.449233 and lambda_26=0.448311. Both boundaries retain 25. A data-matrix singular-value condition would retain 33 but is a different convention, not this course rule. Each grid is searched only inside outer training.

Source: ../course-materials/slides/Lecture_4-3.pdf slide 36 of 74; related/PS05_student.ipynb; pca_eigenvalues.csv; configs/experiment.yaml.

## Slide 20 - Backup: all one-attribute results

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

Every original attribute is evaluated under the same logistic family, alpha grid and outer/inner splits. Country is grouped as seven nominal indicators, not seven separate tests. The low score for Escore cannot rule out nonlinear information. No input is dropped based on these standalone results.

Source: single_attribute_summary.csv; reports/stage_06_single_attribute.md.

## Slide 21 - Backup: provenance and reproducibility

Time: Q&A backup. Suggested presenter 4 (allocation unconfirmed).

Data attribution is retained; raw data stay out of Git. The Figshare quantified file is primary and UCI is an alternative copy, with Impulsive centrally aliased. The source narrative differs by one count for some education levels; actual data match the code tables. Shared numeric evidence supplies report and slides. See README for exact commands and reports/final_review.md for actual review evidence. No remote repository or submission is published.

Source: data/README.md; https://doi.org/10.25392/leicester.data.c.4337687.v1 ; run_manifest.json; README.md. Scikit-learn method references: https://scikit-learn.org/stable/ .
