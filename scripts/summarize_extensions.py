#!/usr/bin/env python3
"""Summarise only successfully verified additional experiments."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.extension_analysis import run_comparative_analysis
if __name__ == "__main__":
    _,recommendations=run_comparative_analysis()
    print(recommendations)
