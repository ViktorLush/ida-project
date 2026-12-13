"""Orchestrate the declared full-input comparisons and record provenance."""
from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version
import pandas as pd
import matplotlib.pyplot as plt

from src.config import PROJECT_ROOT, load_config
from src.data import INPUT_COLS, load_quantified
from src.preprocessing import analysis_frame
from src.evaluation import evaluate_nested, save_split_plan, TABLES
from src.models import model_specs
from src.eda import save_figure


def sha256(path):
    """Hash an input/output file without modifying it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_run_manifest():
    """Record exact settings, source hashes and installed analysis dependencies."""
    sources=[*sorted((PROJECT_ROOT/"src").glob("*.py")),
             *sorted((PROJECT_ROOT/"scripts").glob("*.py")),
             PROJECT_ROOT/"configs/experiment.yaml",PROJECT_ROOT/"requirements.txt",
             PROJECT_ROOT/"requirements.lock.txt"]
    manifest=dict(python=platform.python_version(),
                  packages={p:version(p) for p in ["numpy","pandas","scipy","scikit-learn","matplotlib","seaborn","PyYAML",
                                                  "nbformat","nbclient","ipykernel","reportlab","pypdf"]},
                  config=load_config(),
                  raw_sha256={k:sha256(PROJECT_ROOT/v) for k,v in load_config()["paths"].items()},
                  source_sha256={str(p.relative_to(PROJECT_ROOT)):sha256(p) for p in sources})
    (TABLES/"run_manifest.json").write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def run_models():
    """Execute Stage 8 without expanding grids using outer results."""
    frame=analysis_frame(load_quantified())
    save_split_plan(frame)
    results=[]
    for name,(pipeline,grid) in model_specs().items():
        results.append(evaluate_nested(frame,pipeline,grid,INPUT_COLS,name))
    table=pd.DataFrame(results).sort_values("mean_balanced_accuracy",ascending=False)
    table.to_csv(TABLES/"model_summary.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.barh(table.experiment,table.mean_balanced_accuracy,xerr=table.sd_balanced_accuracy,
            color="#0b8d80",capsize=4)
    ax.axvline(.5,linestyle="--",color="#9d4b44")
    ax.set(xlim=(.4,.95),xlabel="Mean outer balanced accuracy (error bars: fold SD)",
           title="Full-input model comparison: identical nested folds")
    ax.invert_yaxis()
    fig.tight_layout()
    save_figure(fig,"model_comparison")
    write_run_manifest()
    return table
