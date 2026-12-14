# Cocaine analysis review

The `Coke` profile addresses self-reported past-year cocaine use. Users have CL3–CL6 and Non-users have CL0–CL2. The documented file contains 417 Users and 1,468 Non-users. Coke was selected by request and ranks eighth of the 18 real substances by balance.

| Project requirement | Evidence |
| --- | --- |
| Provenance, audit, encoding and EDA | Report sections 1–3 and Appendix A. Slides 1–4 and the Country supplement. Raw MD5, documented mappings, category counts and response alignment checked. |
| Dimensionality and evaluation | Report sections 4–5 and 9. Slides 5 and 10 and the PCA supplement. Shared target-free eigenvalues and training-fold PCA are described separately. |
| Model tuning, importance and ablations | Report sections 6–7 and Appendix B. Slides 6–8 and the settings and one-attribute supplements. The saved tuning traces cover all outer folds. |
| Learning, geography, inference and sensitivity | Report sections 8 and 10–12. Slides 9 and 11–13 and supplementary figures and tables. |
| Recommendations and limits | Report section 13 and slide 14. RBF SVC reached 0.6103 mean outer BA with 33.6% User recall. The study has internal and geographic holdouts from the same survey. |

Executed checks:

- `python scripts/run_coke.py` verified 48 distinct nested runs, six primary UK/USA transfers, two raw-score controls and the full-cohort research refit. It checked training and held-out memberships and regenerated scores from saved predictions. The inference audit reproduced the joint 24-test attribute and separate 17-test coefficient Holm corrections.
- `python scripts/check_extensions.py` passed on the original extension profile. All 179 original artifacts passed the preservation check. `python -m unittest discover -s tests` passed all 28 tests.
- `notebooks/coke_analysis.ipynb` ran in a fresh local kernel and displays the saved evidence for each analysis section.
- `python scripts/build_latex.py --profile coke --verify-packages` compiled the 15-page report and the 25-slide Beamer deck. Both extracted source ZIPs compiled independently. The final PDFs were rendered for visual inspection and checked for page-boundary clipping and numerical agreement. No overfull boxes or undefined references appeared.
- The 14 main slides total 15 minutes. The 11 supplementary slides support five minutes of Q&A. All charts use distinct source graphics. The slide notes identify evidence and timing.

The full Coke summaries, folds, predictions and verification status are saved under `outputs/tables/extensions/coke/`. The report lists the full model settings, outcome counts, error rates and inference intervals.
