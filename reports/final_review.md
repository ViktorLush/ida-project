# Final review - original project and additional experiments

Status: complete, updated 13 December 2026. All nine additional tasks were
executed and verified before the comparative conclusions and consolidated
materials were written. Historical stage notes describe the original Cannabis
phase; this review and additional_results.md describe the extended study.

## Deliverables and preserved evidence

- `reports/ida_final_report.pdf`: 34 pages, including full effects, intervals,
  corrected tests, adjusted odds ratios, geographic results, original
  single-attribute/eigenvalue evidence and all primary selected settings.
- `presentation/ida_presentation.pdf`: 15 main slides timed to **15.0 minutes**,
  plus 12 Q&A backups. Speaker notes cover all 27 slides and propose an
  unconfirmed four-person allocation. The five-minute Q&A is separate.
- Original report, deck, notes and review remain identically archived in
  `reports/original_cannabis/` and `presentation/original_cannabis/`. Every one of
  the 179 recorded original artifacts is unchanged or identically archived.
  Original numerical tables, figures, models and experiment.yaml were not edited.
- Original notebooks 01-04 retain their successful historical execution. Five
  new notebooks 05-09 passed in separate fresh kernels. Their dependency on
  explicitly generated/verified evidence is stated; loading a table is never
  represented as retraining a classifier.

## Coverage of all additional tasks

| Task | Executed evidence | Report pages | Slides |
|---|---|---|---|
| Three substances | 18 real targets ranked; top three verified. Three families plus baseline per target and all-family original-attribute importance | 4, 6, 8 | 4-6 |
| Ablation | 15 logistic target/group comparisons: all, no Country, demographic, psychological, training-selected four-input subset | 7 | 7 |
| Learning curves | 45 target/family/size cells, nested stratified prefixes, retuning at each size, training and held-out scores | 9-11 | 8 |
| PCA classification | 12 fold-fitted target/criterion/control comparisons plus original-pipeline reference, dimensions and paired diagnostics | 12, 24 | 9, 20, 25 |
| Geography | 26 within-country nested comparisons, 18 primary UK/USA transfers, six raw-score logistic transfer controls | 13-14, 25 | 10, 16-17, 21 |
| Statistical analysis | 36 univariate and 36 separate grouped multivariable attribute tests, joint 72-test Holm family, effects/intervals, 51 secondary corrected coefficients; full-design separation diagnosed | 15-16, 26-27, 29-30, 32-33 | 11-12, 18-19 |
| Quality audit | Every documented value/count/mapping and response alignment checked; all nine target/family Semeron exclusion runs | 2-3, 17 | 2, 13 |
| Comparative conclusions | Common/substance-specific patterns, ablation/permutation distinction, practical PCA tolerance, curve/geographic limits and recommendations | 7-18 | 6-15 |
| Materials/review | Shared code, five new executed notebooks, protocol/commands, current manifest, consolidated report and timed deck | 19 and appendices | All main slides, notes and backups |

There are **107 distinct nested experiments** (535 held-out outer fits), counting
reused 100% curve/reference cells only once. The 18 primary transfers, six
raw-score controls and three final full-cohort research refits are separate.
Every grid, inner search, partition, prediction, selected attribute and PCA
dimension is generated locally under ignored outputs/*/extensions/ paths.

## Original grading checklist coverage

| Grading item | Report pages | Presentation slides |
|---|---|---|
| Problem, motivation, yearly task and inputs | 1 | 1, 15 |
| Preparation, exclusions, encoding/scaling, missingness and reasons | 2-3 | 2-3, 13, 22-24 |
| EDA, balance, distributions, relationships and target choice | 4, 20-22 | 4, 22-24 |
| Metric/procedure justification, classifiers, tuning and estimates | 5-6, 12, 28, 31, 34 | 3, 5, 9, 25 |
| Results, errors, model limits and plausible impact | 6-18, 23, 25-33 | 5-21 |
| Structure, provenance and consistent numbers | 19, appendices and this review | Timed main sequence, notes and backups |

All 12 original single-attribute results are preserved on report page 23 and
slide 26. Source-verified descriptive PCA remains Kaiser 15 / leading Broken
Stick 2 / eigenvalue condition 25; it never chooses classifier dimensions.
New classification dimensions are fitted independently inside each training fit.

## Actual executed verification

1. Rechecked published MD5 values for all three unchanged raw files; source
   schemas/counts, missingness and duplicate IDs/allowed-input profiles. Extracted
   psychological code/value/count tables from the PDF and checked every
   Original/Quantified mapping and response. No invalid values or mismatches.
2. `python -m unittest discover -s tests`: **28 tests passed**. New focused checks
   cover learning prefixes, training-only PCA scaling, constants, honest zero-PC
   handling, adaptive selection/scaling on held-out extremes, paired intervals,
   rank-biserial orientation/ties, Cramer's V and full-rank inferential coding.
3. `python scripts/check_extensions.py`: all experiment checks passed. It
   recomputes every nested fold score from held-out predictions, verifies
   memberships and training-only means, reproduces outer selection/PCA from
   training rows, checks curve prefixes/source isolation, and verifies all 24
   geographic test scores. It recomputes both Holm corrections, checks effect/OR
   intervals and confirms final refit scaling.
4. Cannabis exactly reproduces original primary predictions and scores. All 179
   historical artifact hashes pass. The original run manifest remains historical;
   current extended source/config/data/package hashes are separately recorded in
   extensions/extension_manifest.json. Historical provenance is not overwritten.
5. All five additional notebooks passed fresh kernels. Notebook 05 reruns the
   source audit, 08 reruns separate inference and 09 reruns the experiment audit.
   Other cells explicitly load verified saved fitting evidence. Original notebooks
   are not rerun here, preventing rewrites of preserved original output files.
6. `uv pip check --python .venv/bin/python`: **64 installed packages compatible**.
   Direct pins and the complete installed lock are retained. Syntax compilation
   and `git diff --check` pass. PDFs are marked binary in .gitattributes so their
   significant structural whitespace is not treated as source text damage.
7. Built, rendered and visually inspected every **34 report pages** and **27
   slides**. Tables and scientific plots fit without clipped content, broken
   characters or out-of-page text. The deck retains vector PDF text/tables/charts,
   editable builder source, the existing visual style and a 15-minute main talk.
8. `python scripts/final_review.py`: experiment, provenance, notebook and material
   consistency checks pass. Displayed classification, ablation, PCA and transfer
   numbers agree in both PDFs. Full sensitivity/statistics are present and all
   slides have notes. Machine-readable evidence is in
   outputs/tables/extensions/final_review.json.

## Findings and interpretation limits

The verified balance order is Cannabis (53.00% Users), Nicotine (56.23%) and
Legalh (29.92%). Observed leading nested means are **0.8157 logistic**, **0.7180
SVC**, and **0.7397 logistic**, respectively. These are exploratory family choices;
small leads and full-cohort refits do not create an independent post-selection
test. Original Cannabis TN=727, FP=159, FN=189 and TP=810 remain unchanged.

Combined inputs lead logistic ablations. Demographic-only exceeds psychological-
only for every target. Moderate PCA has small observed loss against matched
scaling; the 0.01 tolerance is descriptive, not established non-inferiority.
Broken Stick has a Cannabis tradeoff. Forest gaps suggest variance; learning
curves do not prove sample sufficiency or forecast out-of-range data gains.

Country is excluded in geographic models, and no destination labels tune a
model. Transfer is weaker than pooled validation, although not uniformly worse
than within-country fitting. Raw-score controls support similar qualitative
limits. These are same-survey held-out tests, not an independently recruited
external cohort. Source-supplied full-survey quantification is explicitly
separated from project-fitted training-only preprocessing.

Grouped GLMs give exploratory adjusted associations under independent-observation,
functional-form and covariance assumptions. Their coarsening changes the estimand
and never replaces predictive coding. Ordinary inference from separated original-
category fits is withheld. Pointwise intervals are neither simultaneous nor
recruitment-cluster/population intervals. Significance, predictive importance,
refitted ablation and causality are different questions.

No causal, clinical, addiction, future-consumption or individual high-stakes claim
is made. No remote repository, publication, message to another person, deployment
or Canvas submission was performed. No additional analysis blocker remains.

## Remaining logistics

The assigned presentation date remains December 14 or December 17, 2026, and named
presenter allocation is unconfirmed. Report submission remains due through Canvas
by December 20, 2026, 23:59. Artifact preparation is not submission.
