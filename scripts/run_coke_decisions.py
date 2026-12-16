#!/usr/bin/env python3
"""Fit Coke decision-rule variants beside the frozen default-cut results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decision_experiments import run_decision_rules
from src.decision_transfer import run_balanced_geographic_transfer


if __name__ == "__main__":
    run_decision_rules()
    run_balanced_geographic_transfer()
