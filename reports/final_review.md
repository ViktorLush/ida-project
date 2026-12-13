# Stage 13 - Final review and grading coverage

Status: complete. All thirteen stages are implemented and documented in order.

## Deliverables

- `reports/ida_final_report.pdf`: 18-page report, including input EDA, all PCA
  eigenvalues and every selected outer-fold setting.
- `presentation/ida_presentation.pdf`: 15 main slides timed to 15.0 minutes,
  plus six backups for five minutes of Q&A. The deck is PDF; edit the source
  script to regenerate its vector text, tables and evidence charts.
- `presentation/speaker_notes.md`: explanations, citations, timing and a proposed
  four-person allocation. The allocation is not represented as a confirmed team
  agreement.
- Four executed notebooks and reproducible shared computation in `src/`, with
  orchestration and artifact builders in `scripts/`.

## Grading coverage in both formats

| Requirement | Report pages | Presentation slides |
|---|---|---|
| Problem, yearly Cannabis target, inputs, motivation and scope | 1 | 1-2, 15 |
| Dataset, checks, encoding/scaling reasons, missingness, features and exclusions | 2 | 3, 13; backup 17-18 |
| EDA, class balance, distributions, relationships and post-EDA target choice | 3-4, 13-16 | 4-5; backup 16-18 |
| Course PCA conventions, eigenvalues and dimensions | 5, 17 | 6; backup 19 |
| One metric and nested procedure, leakage prevention and justification | 6 | 7, 9 |
| All twelve original-attribute comparisons | 7 | 8; complete table in backup 20 |
| Three classifier families, baseline, search spaces, chosen settings and held-out quality | 8-9, 18 | 9-10, 14; backup 19 |
| Error analysis, useful attributes, Semeron sensitivity, recommendation and limits | 9-11 | 10-15 |
| Structure, provenance, consistency and reproducibility | 12 and appendices | Timed main sequence, speaker notes and backup 21 |

## Actual executed verification

1. Rechecked published MD5 values for all three unchanged raw files. Re-ran the
   source schema/count/missingness checks. The table remains 1,885 x 32, with
   zero duplicate IDs, zero duplicate non-ID records and zero duplicate profiles
   across the twelve allowed predictors.
2. `python -m unittest discover -s tests`: all **20 tests passed**. Coverage
   includes the locked yearly target, alias collision, nominal/ordered encoding,
   fold-fitted scaling, cohort rules, PCA cutoffs/equality, split isolation,
   coverage and baseline balanced accuracy.
3. Executed EDA, PCA, all twelve original-attribute experiments, all three full
   families and baseline, held-out diagnostics, Semeron exclusion sensitivity
   and the final research refit. No unrun metrics are reported. Grids did not
   expand after outer scores and default thresholds remained fixed.
4. `python scripts/execute_notebooks.py`: all four notebooks passed in separate
   fresh kernels, rerunning the computations in stage order. The sandbox's first
   local-socket attempt was blocked; execution succeeded with permission for
   localhost kernel sockets. No global kernel was installed. Source notebook
   cells contain no hidden dependence on a prior notebook kernel.
5. `uv pip check --python .venv/bin/python`: all **59 installed packages** were
   compatible. requirements.txt pins direct dependencies; requirements.lock.txt
   records the exact package set. Source syntax compilation and `git diff
   --check` passed.
6. `python scripts/final_review.py`: all **10 audit groups passed**. It checks
   published raw integrity, the locked cohort/label, stored outer and inner ID
   memberships, every saved fold metric against held-out predictions for all
   16 primary comparisons, training-only scaler means, the exclusion cohort,
   grouped permutation support, undefined subgroup metrics, course PCA results,
   package/source hashes, notebook execution records, PDF metrics and timing.
   Machine-readable evidence is in ignored outputs/tables/final_review.json.
7. Built and rendered the 18-page report and 21-slide deck, inspecting every
   page/slide and the final revised PCA pages. Text and tables fit, long table
   cells wrap, evidence is legible, page numbering is consistent and there are
   no clipped content blocks. Every model mean, every original-attribute mean,
   sensitivity estimate, error count and yearly label agrees across the PDFs
   and saved evidence. The presentation builder rejects text/table overflow.

## Course clarification resolved

The user supplied `../course-materials/slides/Lecture_4-3.pdf`, slide 36 of 74.
The page was read and visually inspected. It normalises eigenvalues to sum one,
uses strict above-mean Kaiser, stops Broken Stick at the first fraction below its
expectation (retaining equality), and defines the condition cutoff as
lambda_i >= lambda_1/10. The condition ratio is invariant to the normalisation.
The `related/PS05_student.ipynb` strict condition variant gives the same answer
here. Code, tests, config, notebooks, report and slides reflect the lecture:
**Kaiser 15, leading Broken Stick 2, condition rule 25**. The late source
clarification did not change these numerical results or any classifier result.

## Result and interpretation check

Cannabis remains the only target: 999 Users and 886 Non-users under CL3-CL6 / 
CL0-CL2. The recommended research family is logistic regression, mean outer
balanced accuracy **0.8157**, fold SD **0.0192**. Forest (0.8123) and SVC (0.8090)
are close; no superiority claim follows. Its 159 false users and 189 false
non-users are explicitly reported. Country-specific errors show the limits of
the aggregate estimate (UK within-group BA 0.7204, USA 0.5840). The eight-row
exclusion sensitivity gives 0.8153. The final full-cohort alpha=10 refit has no
new independent test score. Full-sample exploration, family selection, the
survey design and source-supplied quantification remain limitations.

No causal, clinical, future-consumption or individual high-stakes claim appears.
No remote repository, message to another person, deployment, publication or
Canvas submission was performed. Existing user edits and newly supplied course
materials were preserved. Raw source files remain unchanged and ignored by Git.

## Remaining logistical questions

- The assigned presentation date is December 14 or December 17, 2026; it is not
  confirmed. Speaker names and final allocation also remain unconfirmed.
- Report submission is through Canvas by December 20, 2026, 23:59. Preparation
  of these artifacts does not constitute submission.

There are no remaining analysis or artifact-generation blockers.
