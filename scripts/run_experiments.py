#!/usr/bin/env python3
"""Execute the predeclared Stage 8 full-input nested model comparison."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments import run_models
if __name__ == "__main__":
    print(run_models().to_string(index=False))
