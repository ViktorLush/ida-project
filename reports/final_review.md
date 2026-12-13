# Final review - original project and additional experiments

Status: complete, updated 13 December 2026. All nine additional tasks were
executed and verified before the comparative conclusions and consolidated
materials were written. Historical stage notes describe the original Cannabis
phase; this review and additional_results.md describe the extended study.

## Deliverables and preserved evidence

- `reports/ida_final_report.pdf`: 38 pages, including full effects, intervals,
  corrected tests, adjusted odds ratios, geographic results, original
  single-attribute/eigenvalue evidence and all primary selected settings.
- `presentation/ida_presentation.pdf`: 16 main slides timed to **15.0 minutes**,
  plus 51 supplementary slides for Q&A. All 67 slides have source-linked notes;
  the five-minute Q&A is separate. Presenter allocation remains unconfirmed.
- Original report, deck, notes and review remain identically archived in
  `reports/original_cannabis/` and `presentation/original_cannabis/`. Every one of
  the 179 recorded original artifacts is unchanged or identically archived.
  Original numerical tables, figures, models and experiment.yaml were not edited.
- Original notebooks 01-04 retain their successful historical execution. Five
  new notebooks 05-09 passed in separate fresh kernels. Their dependency on
  explicitly generated/verified evidence is stated; loading a table is never
  represented as retraining a classifier.

## Coverage of all additional tasks

| Task | Executed evidence | Report sections | Main slides / supplementary evidence |
|---|---|---|---|
| Three substances | 18 real targets ranked; top three verified; three families plus baseline per target and all-family attribute importance | EDA, multi-substance classification, predictive importance; Appendix E | 4, 8–9; classification-error tables |
| Ablation | 15 logistic target/group comparisons, including training-selected four-input subsets | Ablation and adaptive reduced features; paired intervals in Appendix E | 10 |
| Learning curves | 45 target/family/size cells; nested prefixes; retuning; training and held-out scores | Learning curves; full points in Appendix E | 11; all eight other curves in supplement |
| PCA classification | 12 fold-fitted target/criterion/control comparisons, original reference and dimensions | PCA classification; Appendix B descriptive eigenvalues | 12; formulas and per-fold dimension tables |
| Geography | 26 within-country comparisons, 18 primary transfers, six raw-score controls | Geographic prediction, raw-score control; Appendices C/E | 13; full transfer, within-country and raw-score tables |
| Statistics | 36 univariate + 36 adjusted tests; 72-test Holm family; 51 secondary coefficients; separation diagnosis | Separate inference, significance and predictive contribution; Appendix D | 14; methods, adjusted tests and univariate SS intervals |
| Audit | All documented values/counts/mappings checked; nine target/family Semeron exclusion runs | Source/audit; Semeron sensitivity | 2, 15; SVC/forest sensitivity tables |
| Conclusions | Common/substance-specific patterns; model limits and research recommendations | Updated recommendations and limits | 16; source-linked notes |
| Materials/review | Shared evidence; executed notebooks; native LaTeX report/Beamer; standalone source packs | Reproducibility and sources; this review | Complete main talk, notes and supplement |

There are **107 distinct nested experiments** (535 held-out outer fits), counting
reused 100% curve/reference cells only once. The 18 primary transfers, six
raw-score controls and three final full-cohort research refits are separate.
Every grid, inner search, partition, prediction, selected attribute and PCA
dimension is generated locally under ignored outputs/*/extensions/ paths.

## Original grading checklist coverage

| Grading item | Report evidence | Presentation evidence |
|---|---|---|
| Problem, motivation, yearly task and inputs | Opening problem statement | 1, 16 |
| Preparation, exclusions, encoding/scaling and reasons | Source/audit and representation | 2–3, 15; sample distributions |
| EDA, balance, input relationships and target choice | EDA; Appendix A | 4–5; all 12 input distributions |
| Metric/procedure, classifiers, tuning and estimates | Evaluation, classification, PCA; selected settings in Appendix D | 6–8, 12; exact grids, one-attribute tables, PCA criteria |
| Results, errors, limitations and plausible impact | Results sections and recommendations; detailed appendices | 8–16; class recalls, within/cross-country and statistical tables |
| Structure, provenance and consistent numbers | Numbered sections, figures/tables, sources and this review | 15-minute main sequence; sources in notes and supplementary slides |

All 12 original single-attribute results are preserved in Appendix B and slides
52–53. Source-verified descriptive PCA remains Kaiser 15 / leading Broken Stick
2 / eigenvalue condition 25; it never chooses classifier dimensions. New
classification dimensions are fitted independently inside each training fit.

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
7. Replaced only artifact rendering in this LaTeX revision: the verified analysis,
   raw files, labels, splits, metrics and conclusions remain unchanged. The previous
   consolidated PDFs/notes are retained under `pre_latex/`; the original archive
   is untouched. Native report tables, formulas and captions are editable; vector
   scientific plots and preserved EDA images are bundled with source.
8. Compiled and rendered **38 report pages** and **67 slides** for visual review.
   Corrected the initial overflowing URL and slide captions, then recompiled and
   reviewed the revised PDFs. There are no overfull boxes or undefined references.
   The white 16:9 Beamer layout uses a consistent 12pt body, no shrink-to-fit,
   16 main slides timed to 15 minutes, and 51 supplementary slides. All 26 slide
   charts are unique; no image is repeated. Long Education labels are preserved
   in readable tables rather than shortened to fit.
9. Both complete LaTeX source ZIPs were extracted and independently compiled,
   without raw survey data or repository Python imports. Every packaged source,
   table and graphic matches the current local asset. `build_latex.py` and the
   existing build commands compile current sources without rerunning experiments.
10. `python scripts/final_review.py`: experiment, provenance, notebook and PDF
    consistency checks pass. Classification, ablation, PCA, transfer and raw-score
    numbers agree across both PDFs. Full sensitivity/statistics are present and
    all slides have notes. Machine-readable evidence is in
    `outputs/tables/extensions/final_review.json` and `latex_review.json`.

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
