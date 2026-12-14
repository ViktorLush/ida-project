#!/usr/bin/env python3
"""Run the Coke (cocaine) analysis with the existing three-substance protocol."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['IDA_EXTENSION_PROFILE'] = 'coke'

import pandas as pd
from scripts.check_extensions import verify_extensions
from scripts.run_extensions import STAGES
from src.data import INPUT_COLS, load_quantified
from src.eda import candidate_category_rates
from src.evaluation import evaluate_nested
from src.extension_config import MODELS, TABLES
from src.extension_analysis import (feature_selection_and_dimensions, load_extension_evidence,
                                    paired_comparisons, refit_recommended)
from src.extension_experiments import experiment_tag
from src.inference import run_inference
from src.models import logistic_spec
from src.preprocessing import analysis_frame


def main():
    STAGES['audit']()
    frame = analysis_frame(load_quantified())
    candidate_category_rates(frame, ['Coke']).to_csv(TABLES/'eda_category_rates.csv', index=False)
    print('Completed Coke audit and EDA. Target selection follows the requested source column.', flush=True)
    print('Using shared descriptive input-only PCA and the fixed 5/3 nested evaluation.', flush=True)
    rows = []
    for attribute in INPUT_COLS:
        pipeline, grid = logistic_spec([attribute])
        tag = experiment_tag('Coke', 'logistic', f'single_{attribute}')
        result = evaluate_nested(frame, pipeline, grid, [attribute], tag, target='Coke',
                                 output_dir=TABLES, model_dir=MODELS)
        rows.append(dict(attribute=attribute, target='Coke', model='logistic', variant='single',
                         cohort='all', train_fraction=1.0, **result))
    pd.DataFrame(rows).sort_values('mean_balanced_accuracy', ascending=False).to_csv(
        TABLES/'single_attribute_summary.csv', index=False)
    for name, run in STAGES.items():
        if name != 'audit':
            print(f'START {name}', flush=True)
            run()
            print(f'COMPLETE {name}', flush=True)
    run_inference()
    verify_extensions()
    evidence = load_extension_evidence()
    paired_comparisons(evidence)
    feature_selection_and_dimensions(evidence)
    refit_recommended(evidence)
    verify_extensions()


if __name__ == '__main__':
    main()
