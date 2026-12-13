#!/usr/bin/env python3
"""Execute separate, explicitly exploratory statistical inference."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.inference import run_inference
if __name__ == "__main__":
    tests,coefficients,diagnostics=run_inference()
    print(tests[["target","attribute","analysis","p_value","p_holm_72","reject_holm_72"]].to_string(index=False))
