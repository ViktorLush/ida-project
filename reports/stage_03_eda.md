# Stage 3 - EDA and target selection

Status: complete. Command: `python scripts/run_eda.py`.
Shared functions in src/eda.py write ten figures and five descriptive tables.
All 1,885 released respondents remain in the primary cohort.

## Target decision, made after inspecting EDA and before fitting classifiers

Select **Cannabis**. The yearly mapping gives 999 Users (53.00%) and 886 Non-users
(47.00%), the closest balance among the real substances. Nicotine is also viable
(1,060 Users, 825 Non-users; 56.23% Users), but Cannabis provides a slightly more
balanced comparison and clear variation across demographics and personality
scores to study. Alcohol, caffeine and chocolate offer very few Non-users; the
rarer substances would provide smaller User groups for this short project.
Semeron is excluded from consideration. No classifier performance influenced
this choice. Config now records Cannabis as the sole target. The Stage 1 research
question is henceforth past-year Cannabis User / Non-user classification from
the twelve demographic and psychological inputs.

## Distributions and relationships

- Every original input is covered: five demographic distribution/rate figures,
  histograms and class-conditional boxplots for all seven scores, and the score
  correlation heatmap. Cannabis and nicotine both appear in candidate EDA.
- Cannabis yearly rates by age are 83.36% (18-24), 49.48% (25-34), 34.55%
  (35-44), 25.51% (45-54), 27.96% (55-64), and 5.56% (65+). The last group
  contains only 18 people, so its estimate is imprecise. Ordered thresholds
  accommodate a steep initial difference without imposing source-code distances.
- Country is associated with the target: UK 29.41% (n=1,044), USA 87.61%
  (n=557). This could reflect recruitment, cohort composition and context. It is
  not a national prevalence estimate or a causal country effect. New Zealand has
  only five respondents and Mixed-Black/Asian ethnicity only three. Wilson bands
  illustrate small-group instability, not population-representative uncertainty.
- Cannabis Users have higher SS (standardised mean difference 0.995), Oscore
  (0.845) and Impulsivity (0.614), and lower Cscore (-0.583). Escore differs
  little (-0.045). These are unadjusted descriptive differences with substantial
  overlap and possible confounding, not feature importance or causal effects.
- SS and Impulsivity correlate at about 0.62, so their separate information may
  overlap. Regularisation is sensible; Stage 4 will quantify linear redundancy.
  Score histograms show bounded/discrete quantified measurements. Boxplot outliers
  are within the source's legitimate score range and are not grounds for deletion.

## Consequences for later stages

Keep the Stage 2 representation. Do not merge small ethnic groups or delete score
extremes based on exploratory target rates. Regularised models can shrink unstable
coefficients; trees and a nonlinear kernel can test departures from an additive
boundary. Stage 5 will freeze a stratified protocol before any classifier run.
Stage 9 should include country/age error diagnostics with group counts and avoid
strong conclusions for tiny groups. No resampling or class weights are needed
for a 53/47 primary balance unless justified as a separate experiment.

EDA uses the whole released sample as requested by the stage order. The target
and representation are therefore exploratory choices informed by this sample.
Nested validation later controls fold-level fitting and tuning, not this earlier
exploratory adaptation. There is no untouched external confirmation sample.

## Evidence

Tables: outputs/tables/eda_class_balance.csv, eda_score_summary.csv,
eda_category_rates.csv, eda_score_effects.csv, eda_score_correlations.csv.
Figures: outputs/figures/eda_*.png. These are descriptive associations only.
The source provenance and attribution are in data/README.md. Re-running EDA
reproduces candidate summaries and never silently reselects the target.
