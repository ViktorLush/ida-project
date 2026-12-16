# IDA final project · Past-year cocaine use

The project classifies self-reported cocaine use in the last year from 12 demographic and psychological measurements. The target is the source column `Coke`. User means CL3–CL6 and Non-user means CL0–CL2. Fictitious Semeron serves as a data-quality control.

## Setup and analysis

Use Python 3.12 and run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/check_data.py
python scripts/run_coke.py
python -m unittest discover -s tests
```

The downloader checks the Figshare source files against their published checksums. Raw data and fitted models stay local. `run_coke.py` runs the analysis on a fresh checkout and verifies existing saved results on an analyzed checkout. Coke tables are under `outputs/tables/extensions/coke/` and fitted models are under `outputs/models/extensions/coke/`. The notebook `notebooks/coke_analysis.ipynb` displays the verified evidence for exploration.

The two configs specify one Coke target, five shuffled stratified outer folds (seed 42), three shuffled stratified inner folds (seed 43) and balanced accuracy. Model selection and fitted preprocessing use training data for each split. The verified sample contains 417 Users and 1,468 Non-users. Among the predeclared default-cut families, RBF SVC reached a mean outer balanced accuracy of 0.6103 and identified 33.6% of Users across held-out predictions. `python scripts/run_coke_decisions.py` adds train-only decision rules beside those files. Balanced class weights on the RBF SVC reach 0.7068 on the same folds. Paired intervals do not separate that result from the logistic rules near 0.704, and User precision stays near 38%. Estimates are exploratory and come from one survey.

## Report and presentation

Install Tectonic or a TeX distribution with `latexmk` to compile the LaTeX sources. Run the exporter if regenerating the sources and figures from verified results. The build command also works directly with the checked-in sources and figures.

```bash
python scripts/export_coke.py
python scripts/build_latex.py --profile coke
```

Add `--verify-packages` to compile each extracted LaTeX source ZIP as a separate check. The Beamer deck is timed for 15 minutes plus five minutes of Q&A.

- Report [LaTeX](reports/coke/coke_report.tex) · [PDF](reports/coke/coke_report.pdf)
- Presentation [Beamer LaTeX](presentation/coke/coke_presentation.tex) · [PDF](presentation/coke/coke_presentation.pdf)
