# Stage 11 - Report assembly

Status: complete. `python scripts/build_report.py` generated the 18-page
`reports/ida_final_report.pdf` from the saved evidence tables. The report covers
the problem, preparation, EDA and target decision, explicit PCA conventions,
validation, all twelve original-attribute comparisons, three tuned families and
baseline, error analysis, Semeron sensitivity, recommendation and limitations.
Appendices include all input distributions, complete eigenvalues and every
outer-fold selected hyperparameter setting.

All 18 pages were rendered for visual inspection. Tables wrap without clipping,
page numbering is consistent, and the long eigenvalue table fits one appendix
page. Text extraction confirms the expected labels and numerical results. The
report states the course-verified condition convention and the alternate
dimensions explicitly. Numerical content is loaded from the same generated
evidence used for presentation assembly; no metrics are hand-edited in the PDF.

The source is scripts/build_report.py with shared helpers in src/reporting.py.
The PDF stays in the existing reports/ path as required by the repository rules.
