#!/usr/bin/env python3
"""Run one additional stage or all predictive stages, with safe fit resumption."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.additional_audit import run_additional_audit
from src.extension_preservation import prepare_original_snapshot
from src.extension_experiments import (run_multisubstance, run_ablations, run_learning_curves,
                                      run_pca_classification, run_geography, run_sensitivity,
                                      run_importance, run_raw_score_transfer)

STAGES = dict(audit=run_additional_audit,multisubstance=run_multisubstance,
              ablation=run_ablations,learning=run_learning_curves,
              pca=run_pca_classification,geography=run_geography,
              sensitivity=run_sensitivity,importance=run_importance,
              raw_geography=run_raw_score_transfer)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["all",*STAGES],default="all")
    stage = parser.parse_args().stage
    prepare_original_snapshot()
    for name,function in STAGES.items():
        if stage in ["all",name]:
            print(f"START {name}",flush=True)
            function()
            print(f"COMPLETE {name}",flush=True)
