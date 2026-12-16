# Cocaine analysis review

The `Coke` profile addresses self-reported past-year cocaine use. Users have CL3–CL6 and Non-users have CL0–CL2. The documented file contains 417 Users and 1,468 Non-users.

The predeclared default-cut comparison is unchanged: majority 0.5000, logistic 0.5867, random forest 0.5891, RBF SVC 0.6103 with 33.6% User recall. Added train-only rules sit beside those rows. The highest observed added mean is balanced-weight RBF SVC at 0.7068. Paired intervals do not separate it from the logistic rules near 0.704. User precision for that SVC is 38.0%.

| Project requirement | Evidence |
| --- | --- |
| Provenance, audit, encoding and EDA | Report sections 1–3 and Appendix A. Slides 1–4 and the Country supplement. |
| Dimensionality and evaluation | Report sections 4–5 and 10. Slides 5 and 10 and the PCA supplement. |
| Model tuning, importance and ablations | Report sections 6 and 8 and Appendix B. Slides 6–8 and 15 and the settings and one-attribute supplements. |
| Decision rules and held-out errors | Report section 7. Slides 12–14 and 16, plus the balanced-weight transfer supplement. Confusion counts and logistic score densities are figures. |
| Learning, geography, inference and sensitivity | Report sections 9 and 11–13. Slides 9 and 16 and supplementary figures and tables. |
| Recommendations and limits | Report section 14 and slide 17. The default-cut SVC remains the saved full-cohort recommendation. The added rules are exploratory and were not used to replace it. |

Executed checks in this pass:

- `python scripts/run_coke.py` rechecked the saved nested runs, UK/USA transfers, raw-score controls and the full-cohort research refit. All listed checks passed. The frozen default-cut files were not replaced.
- `python -m unittest discover -s tests` passed 36 tests, including the operating-point tests.
- `python scripts/export_coke.py` regenerated the report from the saved tables.
- `python scripts/build_latex.py --profile coke` compiled an 18-page report and a 33-slide deck with 0 overfull or undefined-reference warnings. The new confusion, score, comparison and transfer pages were rendered and checked for clipping and for the reported counts.
- The 17 main slides total 15 minutes. The 16 supplementary slides support five minutes of Q&A.

`notebooks/coke_analysis.ipynb` was not re-executed in this pass. The decision-rule summaries are under `outputs/tables/extensions/coke/` with tags other than the frozen `__all` files.
