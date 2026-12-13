# Additional experiments - protocol fixed before model runs

Date: 13 December 2026. Status: design fixed; no extension performance conclusion
is drawn here. Original Cannabis tables, figures, models and config have a SHA-256
snapshot in outputs/tables/original_snapshot.json. The original report, deck,
notes and review are archived in reports/original_cannabis/ and
presentation/original_cannabis/. New evidence goes into outputs/*/extensions/.

## Selection, data audit and common evaluation

Rank real substances by absolute distance of the yearly User fraction from 0.5.
The verified top three are Cannabis (999/1,885 Users), Nicotine (1,060) and Legalh
(564). Semeron never enters the ranking. Keep the primary Cannabis definition and
results; extend to a separate yearly binary target for each additional substance.
Recheck raw checksums, source schemas/counts, every documented psychological
score/code/count, original-to-quantified mappings and response alignment. Flag
possible quality concerns without inventing cross-drug logical rules or silently
excluding unusual but valid people. Keep all released rows in primary runs.

Reuse the exact five outer / three inner shuffled stratified procedure, seeds
42/43, balanced accuracy, original encoding and fixed grids. For one target,
comparisons share outer test rows and inner folds. Stratification necessarily
gives different memberships for different targets or cohorts. Learned scaling,
feature selection, PCA and tuning stay inside training. Majority baselines may
predict Non-user for Legalh; their balanced accuracy remains 0.5.

## Experiments

1. Compare the three existing families and baseline for every target. Verify
   exact agreement of the Cannabis rerun with the original results. Compute
   held-out permutation importance for every family, not only a selected winner,
   using five repeats per original attribute per outer fold. Repeat the
   Semeron exclusion sensitivity for all three families and all three targets.
2. With the predeclared logistic reference, compare all inputs, no Country,
   demographic-only, psychological-only, and four informative original attributes.
   The reduced set is selected by mutual information within every training fit,
   including every inner fit; it is not copied from full-sample permutation.
   Demographics are discrete for selection and psychological measurements
   continuous. The same scoring/seed is used for every target. Selection
   frequencies are descriptive, not evidence of uniquely necessary inputs.
3. Learning curves use all three families at 10%, 25%, 50%, 75% and 100% of each
   outer training set, keeping its outer test fixed. Use nested, stratified
   class-specific random prefixes to make smaller samples subsets of larger
   ones. Retune on three inner folds within each subset. Record both resubstitution
   training and held-out scores. One subset draw per outer fold is used; fold SD
   includes split/subset variation and is not a confidence interval. There is no
   extrapolation beyond 1,885 or evidence that a plateau proves data sufficiency.
4. Logistic PCA pipelines recompute all source-verified criteria inside each
   training fit. Standardise nonconstant encoded columns with sample SD; remove
   only training-constant columns. Compare Kaiser, leading Broken Stick and
   eigenvalue condition c=10 with a matched all-column-scaled no-PCA control as
   well as the original no-PCA pipeline. This isolates PCA from changed binary
   scaling. A zero-component rule gives an intercept-only model, never a silently
   forced one-component solution. Predeclare a descriptive practical tolerance
   of 0.01 balanced accuracy; this is not a formal non-inferiority margin/test.
5. Within UK and USA, run all families under the same nested protocol without
   Country, which is constant. The logistic reference also runs in other
   geographic categories with at least 50 rows and 15 of each class; report
   ineligibility and counts for small groups. Other is a mixed/unspecified
   source category, not one country. For UK-to-USA and USA-to-UK transfer, tune
   only in the source country with the existing three-fold inner protocol,
   refit on the source, then evaluate the whole destination. Destination labels
   never tune preprocessing, hyperparameters or thresholds. These destination
   respondents are held out from fitting, but come from the same historical
   survey and are not an independently recruited validation cohort.
6. Statistical inference is separate from predictive tuning. Use two-sided
   tie-corrected Mann-Whitney tests on ordered categories and quantified scores,
   with rank-biserial effects (positive means larger in Users). Nominal inputs
   use a conditional fixed-margin Monte Carlo Pearson independence test, avoiding
   invalid sparse-cell asymptotics, and Cramer's V. Use 1,999 class-stratified
   bootstrap draws for pointwise 95% effect intervals and 19,999 null draws for
   nominal tests with plus-one p-values. These are conditional iid-style survey
   calculations, not population or recruitment-cluster uncertainty.
7. Fit a separate, unpenalised multivariable binomial GLM for each target, with
   HC0 sandwich covariance. Rare original levels can produce separation, so
   first record outcome support and attempt the full reference-coded design as
   a diagnostic. The predeclared inferential model coarsens Age to four bands,
   Education to four ordered groups, Country to UK/USA/other, and Ethnicity to
   White/other recorded categories. This covariate-only grouping reduces sparse
   parameters; it changes the estimand and is not substituted into predictive
   models. Psychological effects are per sample SD. Report odds ratios,
   pointwise 95% robust intervals and joint attribute-block Wald tests. Record
   convergence, conditioning and separation diagnostics, and withhold invalid
   full-design inference rather than regularising it and calling it ordinary MLE.
8. Apply Holm correction jointly across all 72 primary tests (36 univariate and
   36 adjusted attribute tests). Apply a separate Holm family to all secondary
   non-intercept coefficient tests across targets. Pointwise effect/OR intervals
   are not simultaneous intervals and do not determine Holm significance.
   Compare these full-sample exploratory associations with held-out predictive
   importance, without equating a small p-value with a useful or causal feature.

For paired ablation/PCA comparisons, save differences in mean outer balanced
accuracy. Conditional paired bootstrap intervals from fixed out-of-fold
predictions describe respondent-level variation only; they do not capture model
retraining, dependent folds, unknown recruitment clustering or external transfer.
Use the same distinction for conditional destination-test intervals. No naive
independent-fold t-test or claim of independently validated discovery is planned.

## Interpretation and materials

Execute, audit and document every experiment before updating comparative
conclusions. The extension is exploratory: it was motivated by the original
full-sample results, and there is no new external cohort. Preserve every original
metric and retain its archived artifacts. Update the main report coherently,
include the original analysis as preserved evidence, and keep the main deck at
15 minutes with supporting detail in Q&A backups and speaker notes.

Method references: SciPy Mann-Whitney and random_table documentation;
statsmodels GLM, Wald tests and multipletests documentation; the existing
scikit-learn nested-CV references and course Lecture_4-3.pdf slide 36.

## Provenance-motivated geographic control

The audit confirms that the released psychological quantification was originally
estimated on the whole survey. Our own fitted scalers and searches are
source-only, but the supplied quantification is not an independently fixed
external measurement map. Add a six-run logistic reference sensitivity for
UK-to-USA and USA-to-UK across all three targets using the Original.csv raw
psychological scores instead. This control is motivated by source provenance,
not selection of destination performance. It uses the same fixed grids, source
inner folds, remaining demographic encoding and default threshold. It does not
replace the primary representation or create an independent survey cohort.
Run with `python scripts/run_extensions.py --stage raw_geography`.
