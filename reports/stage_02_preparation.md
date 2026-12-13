# Stage 2 - Dataset and preparation

Status: complete.

The primary source is the instructor-listed Figshare collection (Fehrman, Egan
and Mirkes, 2019; DOI 10.25392/leicester.data.c.4337687.v1; CC BY 4.0).
The released online survey was collected in 2011-2012. DBDescription.pdf describes
1,885 respondents, 12 inputs, 18 real substances and fictitious Semeron. Canonical
headers follow Figshare; Impulsive is centrally aliased to Impulsivity.

## Decisions fixed before EDA

- Keep all released respondents in the primary analysis. Eight non-CL0 Semeron
  responses flag possible overclaiming, but do not independently establish which
  remaining records are invalid. The source already removed 166 inattentive
  respondents, including nine control endorsers. Do not silently repeat an
  undocumented cleaning rule. Predeclare an exclusion sensitivity analysis for
  the eventual preferred model, without using it to pick the primary cohort.
- Keep ID for traceable split manifests only. Exclude it and all 19 response
  columns from predictors. No rows are manufactured for unused IDs.
- No missing-value imputation: the checks verify completeness. Undocumented or
  missing category codes fail validation rather than silently becoming zero.
- Age and Education: K-1 cumulative binary threshold indicators in the documented
  category order. This retains ordering and permits separate effects at each
  boundary without using the quantified source-code gaps as distances. A distance
  model does assume equal contribution per crossed category boundary; this is a
  rank convention rather than an estimate of years or years of education.
- Gender, Country and Ethnicity: full one-hot encoding with fixed documented
  categories. Nominal numeric codes have no metric meaning. Keep rare categories
  initially to preserve their meaning; regularisation and uncertainty reporting
  address the small groups rather than inventing a substantive merger.
- Standardise the seven psychological measurements using training-fold means and
  standard deviations. This makes regularised and distance-based models less
  sensitive to score scale. Binary indicators remain 0/1 for classification.
  The preprocessor always belongs inside the fitted classifier pipeline.
- No engineered inputs: the original 12 already cover the stated research
  question. Interactions can be explored by nonlinear classifiers without adding
  arbitrary scores to a sample of only 1,885 respondents.
- Use only the shared yearly transformation, CL0-CL2 = 0 and CL3-CL6 = 1.
  Target choice and final target counts remain deferred to Stage 3.

Full one-hot encoding creates linear dependencies. This is acceptable for
regularised classifiers and trees; Stage 4 will explicitly report zero
eigenvalues in its separate descriptive PCA representation.

## Verification

Commands: `.venv/bin/python scripts/download_data.py`,
`.venv/bin/python scripts/check_data.py`,
`.venv/bin/python -m unittest discover -s tests`.
Raw files were already present and all three published MD5 values matched;
the downloader did not replace them. The 1,885 x 32 schema, source category and
response counts, absence of missing values, and original/quantified ID alignment
passed. The eight pre-existing tests passed before extending preprocessing.
The older check called all 31 non-ID columns "features"; that duplicate check
includes responses. The added `duplicate_predictor_rows` field checks just the
twelve allowed inputs. The rerun found zero predictor-only duplicate rows, zero
duplicate non-ID records and zero duplicate IDs. Encoding all inputs produced
1,885 x 36 finite columns. All 14 tests passed, including fold-fitted scaling,
nominal and ordered encoding, cohort rules, and rejection of the alternative
published target split. No rows were removed and no missing values were created.
