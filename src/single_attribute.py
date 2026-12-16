"""Evaluate each original attribute together with its encoded columns."""
import pandas as pd

from src.data import INPUT_COLS
from src.extension_config import TABLES
from src.extension_experiments import run_nested_cached


def run_single_attributes(frame):
    """Use the Coke logistic grid and nested folds for every single input."""
    results = []
    for attribute in INPUT_COLS:
        result = run_nested_cached(frame, 'logistic', variant='single', suffix=f'single_{attribute}')
        results.append(dict(attribute=attribute, **result))
    table = pd.DataFrame(results).sort_values('mean_balanced_accuracy', ascending=False)
    table.to_csv(TABLES/'single_attribute_summary.csv', index=False)
    return table
