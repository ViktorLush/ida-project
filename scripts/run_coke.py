#!/usr/bin/env python3
"""Run the Coke analysis, or verify its existing saved results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_coke import verify_coke
from src.additional_audit import run_additional_audit
from src.data import load_quantified
from src.eda import run_eda
from src.extension_analysis import (feature_selection_and_dimensions, load_extension_evidence,
                                    paired_comparisons, refit_recommended)
from src.extension_config import TABLES
from src.extension_experiments import (run_ablations, run_geography, run_importance,
                                       run_learning_curves, run_models, run_pca_classification,
                                       run_raw_score_transfer, run_sensitivity)
from src.inference import run_inference
from src.pca import run_pca
from src.preprocessing import analysis_frame
from src.single_attribute import run_single_attributes


def main():
    if (TABLES/'experiment_verification.json').exists():
        print('Checking saved Coke evidence.', flush=True)
        verify_coke()
        return

    run_additional_audit()
    frame = analysis_frame(load_quantified())
    run_eda(frame)
    run_pca(frame)
    run_single_attributes(frame)
    for run in (run_models, run_ablations, run_learning_curves, run_pca_classification,
                run_geography, run_sensitivity, run_importance, run_raw_score_transfer,
                run_inference):
        print(f'Starting {run.__name__}', flush=True)
        run()
    evidence = load_extension_evidence(require_verified=False)
    paired_comparisons(evidence)
    feature_selection_and_dimensions()
    refit_recommended(evidence)
    verify_coke()


if __name__ == '__main__':
    main()
