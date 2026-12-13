# Stage 4 - PCA and linear dimensionality

Status: complete; conventions verified against Lecture_4-3.pdf slide 36 of 74.
Command: `python scripts/run_pca.py`. Criterion boundaries have focused tests.

## Representation and scope

Use the 36 encoded inputs from Stage 2: 5 Age thresholds, 8 Education thresholds,
16 nominal one-hot indicators and 7 scores. Centre each column and divide by its
sample standard deviation (ddof=1). Diagonalise Z'Z/(n-1), so trace = 36 and the
mean eigenvalue is exactly one up to floating-point error. All 1,885 rows enter
this descriptive, target-free calculation. No fitted PCA, means or scales from
this analysis enter a classifier evaluation. Classification with PCA is optional
and is not performed.

Standardising binary indicators gives rare categories as much individual
variance weight as common ones. Multiple columns also give a categorical
attribute more weight than a single score. The result is a dimension of this
explicit representation, not an estimate of twelve independent personality
constructs. Three essentially zero eigenvalues arise from full nominal one-hot
dependencies after centring; numerical positive rank is 33 (relative tolerance
1e-12). Zero directions are not counted by the condition criterion.

## Criteria and executed results

| Criterion | Precise convention | Retained dimension |
|---|---|---:|
| Kaiser | eigenvalue strictly greater than 1 | 15 |
| Broken Stick | leading consecutive variance fractions >= b_j = (1/36) sum from i=j to 36 of 1/i, stop at first fraction strictly below expectation | 2 |
| Condition, c=10 | largest k with lambda_1/lambda_k <= 10, positive eigenvalues only | 25 |

The first eigenvalues are 4.492330, 3.543204 and 2.055069. The first two explain
22.32% of encoded variance, the first fifteen 71.28%, and the first twenty-five
93.09%. Full precision eigenvalues, explained fractions, cumulative fractions
and Broken Stick expectations are saved in outputs/tables/pca_eigenvalues.csv.
Loadings are saved in pca_loadings.csv and the scree figure in
outputs/figures/pca_scree.png.

## Convention verification and sensitivity

The course source supplied during the work is
`../course-materials/slides/Lecture_4-3.pdf`, slide 36 of 74 (E. Mirkes, Data
Mining, 2026). It was read and visually inspected. It normalises eigenvalues to
unit sum and retains components with lambda_i >= lambda_1/10. Normalisation
cancels from this ratio, so the declared covariance-eigenvalue rule matches the
course exactly and the retained dimension remains **25**. The nearby 26th
eigenvalue is 0.448311, below lambda_1/10 = 0.449233, so this is not a boundary tie.
The user-provided `related/PS05_student.ipynb` restates the rule with strict >.
We follow the lecture's inclusive >=; both give 25 for this dataset. Source
confirmation also fixes Broken Stick: stop at the first fraction < expectation,
retaining exact equality. This boundary adjustment leaves its dimension at 2.
`condition_course_verified` is now true. The alternative data-matrix singular
condition sqrt(lambda_1/lambda_k) <= 10 gives **33**, but is not the course rule.

Broken Stick also has convention sensitivity: counting every individual
crossing, including later crossings after component 3 first fails, gives **21**.
The course's leading-subspace convention gives **2** and is recorded in
config, tests, tables and this report. These heuristic rules disagree markedly;
they do not establish an optimal predictive dimension. No classifier loses
features based on these full-sample descriptive results.
