#!/usr/bin/env python3
"""Reproduce Stage 3 EDA; target selection is a documented separate decision."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_quantified
from src.eda import run_eda

if __name__ == "__main__":
    counts, rates, effects = run_eda(load_quantified())
    print(counts.to_string(index=False))
    print(effects.to_string(index=False))
