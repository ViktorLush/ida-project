# Editable LaTeX Beamer presentation

`ida_presentation.tex` contains the main talk, using a white 16:9 projector layout. `supplement.tex` contains Q&A evidence. Required figures and numerical table fragments are included in `ida_presentation_latex.zip`.

From this directory, compile using either:

```sh
tectonic ida_presentation.tex
# or a TeX Live / MiKTeX installation:
latexmk -pdf ida_presentation.tex
```

The source pack compiles without raw survey data or Python. In the repository, `python scripts/build_latex.py --target presentation` compiles and packages current sources without replacing manual edits. `python scripts/export_latex.py` explicitly refreshes figures, tables, supplements and notes from verified saved evidence; it does not rerun experiments. The main talk source is maintained directly.

`speaker_notes.md` gives sources and a 15-minute allocation across 16 main slides. Supplementary slides support the five-minute Q&A and are outside the talk timing. `slide_manifest.json` records that structure. Pre-LaTeX PDFs and notes remain in `pre_latex/`; the original Cannabis archive is unchanged.
