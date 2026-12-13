# Notebooks

The task and the grading checklist are fixed in `AGENTS.md`. Use the yearly User / Non-user label (User = CL3–CL6, Non-user = CL0–CL2) and the same cross-validation procedure in every notebook.

Original notebooks, executed historically in fresh kernels in stage order:

- `01_data_and_eda.ipynb`
- `02_pca.ipynb`
- `03_single_attribute.ipynb`
- `04_model_comparison.ipynb`

Notebooks should import shared functions from `src/` and run top-to-bottom.

The common protocol is five outer and three inner stratified shuffled folds,
seeds 42/43, using balanced accuracy. Cannabis is the selected yearly target.
Run all four without global kernel installation:

```bash
python scripts/execute_notebooks.py --group original
```

This reruns the analyses and the final research refit. Rebuild the report and
presentation afterward, then run `scripts/final_review.py`. A temporary kernel
specification points to the current Python. The environment must permit local
Jupyter kernel sockets. Notebooks import shared functions rather than maintaining
separate preprocessing, label mappings or evaluation implementations.

Additional notebooks, all executed in fresh kernels:

- `05_multi_substance_and_audit.ipynb`
- `06_ablation_and_learning.ipynb`
- `07_pca_and_geographic_generalization.ipynb`
- `08_statistical_inference.ipynb`
- `09_additional_comparative_analysis.ipynb`

First run the extension commands in the project README to generate and verify
the additional fits. Then run:

```bash
python scripts/execute_notebooks.py --group extension
```

These notebooks read the explicitly verified saved fitting evidence; 05 reruns
the value audit, 08 reruns separate exploratory inference, and 09 reruns the
experiment checks. They do not pretend that reading cached results retrains a
classifier. Fresh kernels verify the absence of hidden notebook state. Use a
separate clean copy to rerun original training, because the extended working
copy intentionally preserves original output hashes. Cannabis, Nicotine and
Legalh share the same yearly rule and validation procedure; no new independently
recruited cohort was obtained.

Initial dataset verification is a script:

```bash
python scripts/check_data.py
```
