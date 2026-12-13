# Editable LaTeX report

`ida_final_report.tex` is the main source. The `figures/` and `tables/` folders are required inputs, included in `ida_final_report_latex.zip`.

From this directory, compile using either:

```sh
tectonic ida_final_report.tex
# or a TeX Live / MiKTeX installation:
latexmk -pdf ida_final_report.tex
```

The source pack compiles without the survey raw data or Python environment. In the repository, `python scripts/build_latex.py --target report` compiles and packages the current source, preserving manual TeX edits. `python scripts/export_latex.py` explicitly regenerates the report text, numerical tables and figures from existing verified evidence; it does not rerun experiments and overwrites generated source.

The report preserves the verified three-substance analysis and includes complete supporting numerical tables, pointwise intervals and limitations. Pre-LaTeX PDFs remain in `pre_latex/`; the original Cannabis archive remains unchanged.
