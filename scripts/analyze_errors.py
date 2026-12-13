#!/usr/bin/env python3
"""Reproduce Stage 9 diagnostics from saved Stage 8 fold pipelines/predictions."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.error_analysis import run_error_analysis
if __name__ == "__main__":
    name,groups,importance,sensitivity=run_error_analysis()
    print(name)
    print(groups.to_string(index=False))
    print(importance.to_string(index=False))
    print(json.dumps(sensitivity,indent=2))
