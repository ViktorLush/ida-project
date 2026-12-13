# Notebooks

The task and the grading checklist are fixed in `AGENTS.md`. Use the yearly User / Non-user label (User = CL3–CL6, Non-user = CL0–CL2) and the same cross-validation procedure in every notebook.

Implemented notebooks, executed in fresh kernels in stage order:

- `01_data_and_eda.ipynb`
- `02_pca.ipynb`
- `03_single_attribute.ipynb`
- `04_model_comparison.ipynb`

Notebooks should import shared functions from `src/` and run top-to-bottom.

The common protocol is five outer and three inner stratified shuffled folds,
seeds 42/43, using balanced accuracy. Cannabis is the selected yearly target.
Run all four without global kernel installation:

```bash
python scripts/execute_notebooks.py
```

This reruns the analyses and the final research refit. Rebuild the report and
presentation afterward, then run `scripts/final_review.py`. A temporary kernel
specification points to the current Python. The environment must permit local
Jupyter kernel sockets. Notebooks import shared functions rather than maintaining
separate preprocessing, label mappings or evaluation implementations.

Initial dataset verification is a script:

```bash
python scripts/check_data.py
```
