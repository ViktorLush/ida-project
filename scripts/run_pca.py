#!/usr/bin/env python3
"""Reproduce Stage 4 descriptive PCA, never classifier training."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import load_quantified
from src.pca import run_pca
if __name__ == "__main__":
    table, summary = run_pca(load_quantified())
    print(json.dumps(summary,indent=2))
    print(table.to_string(index=False))
