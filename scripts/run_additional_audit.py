#!/usr/bin/env python3
"""Run the documentation-level value audit before additional model experiments."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.additional_audit import run_additional_audit
if __name__ == "__main__":
    ranking,audit=run_additional_audit()
    print(ranking.to_string(index=False))
    print(audit)
