"""Descriptive correlation PCA and explicit linear dimension conventions."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import load_config
from src.data import INPUT_COLS
from src.preprocessing import make_preprocessor, analysis_frame
from src.extension_config import TABLES


def dimension_criteria(eigenvalues, condition_constant=10.0):
    """Apply strict Kaiser, leading Broken Stick, and covariance ratio <= c.

    Input is descending nonnegative correlation-matrix eigenvalues. Broken Stick
    stops at its first strict failure (fraction < expectation), retaining equality,
    as in Lecture_4-3.pdf slide 36, even if a later component crosses its threshold.
    The covariance convention is lambda_1 / lambda_k <= c. Also expose the
    alternative singular-value convention sqrt(lambda_1/lambda_k) <= c.
    """
    values = np.asarray(eigenvalues, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Need a finite nonempty eigenvalue vector")
    if np.any(np.diff(values) > 1e-10) or np.any(values < -1e-10) or values.sum() <= 0:
        raise ValueError("Eigenvalues must be descending, nonnegative, with positive sum")
    if condition_constant < 1:
        raise ValueError("Condition constant must be at least one")
    values = np.maximum(values, 0)
    p = len(values)
    fractions = values / values.sum()
    broken = np.array([np.sum(1/np.arange(j, p+1))/p for j in range(1,p+1)])
    above = fractions >= broken
    failures = np.flatnonzero(~above)
    positive = values > max(values[0]*1e-12, 1e-12)
    return dict(
        kaiser=int(np.sum(values > 1.0)),
        broken_stick=int(failures[0]) if len(failures) else p,
        broken_stick_total_crossings=int(above.sum()),
        condition_covariance=int(np.sum(positive & (values >= values[0]/condition_constant))),
        condition_singular_alternative=int(np.sum(positive & (values >= values[0]/condition_constant**2))),
        positive_rank=int(positive.sum()),
    ), broken


def run_pca(frame):
    """Save all eigenvalues, loadings and dimensions for the primary cohort.

    All 36 encoded columns receive sample-standard-deviation scaling for this
    descriptive analysis, so each has unit variance and Kaiser has its usual
    correlation-PCA interpretation. This deliberately weights rare indicators
    heavily; dimensions describe this representation, not 12 latent traits.
    """
    frame = analysis_frame(frame)
    encoder = make_preprocessor()
    matrix = encoder.fit_transform(frame[INPUT_COLS])
    scales = matrix.std(axis=0, ddof=1)
    if np.any(scales == 0):
        raise ValueError("Descriptive PCA has constant encoded columns")
    z = (matrix-matrix.mean(axis=0))/scales
    covariance = z.T @ z / (len(z)-1)
    eigenvalues, vectors = np.linalg.eigh(covariance)
    eigenvalues, vectors = np.maximum(eigenvalues[::-1],0), vectors[:,::-1]
    criteria, broken = dimension_criteria(
        eigenvalues, load_config()["pca"]["condition_constant"])
    ratios = eigenvalues / eigenvalues.sum()
    table = pd.DataFrame(dict(component=np.arange(1,len(ratios)+1),
                              eigenvalue=eigenvalues, explained_fraction=ratios,
                              cumulative_fraction=np.cumsum(ratios), broken_stick_fraction=broken))
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "pca_eigenvalues.csv", index=False)
    pd.DataFrame(vectors, index=encoder.get_feature_names_out(),
                 columns=[f"PC{i}" for i in table.component]).to_csv(TABLES / "pca_loadings.csv")
    summary = dict(n_rows=len(z), encoded_dimensions=z.shape[1],
                   covariance_trace=float(eigenvalues.sum()), **criteria,
                   condition_course_verified=load_config()["pca"]["condition_course_verified"],
                   condition_convention="lambda_1/lambda_k <= 10; positive eigenvalues only",
                   broken_stick_convention="retain leading consecutive fractions >= expectation; stop at first <")
    (TABLES / "pca_summary.json").write_text(json.dumps(summary,indent=2)+'\n')
    return table, summary


def scree_figure(table):
    """Plot the saved target-free eigenvalues and variance fractions."""
    fig, axes = plt.subplots(1,2,figsize=(12,4.5))
    axes[0].plot(table.component, table.eigenvalue, "o-", label="Eigenvalue")
    axes[0].axhline(1,linestyle="--",color="#9d4b44",label="Kaiser > 1")
    axes[0].set(xlabel="Principal component",ylabel="Correlation eigenvalue")
    axes[0].legend()
    axes[1].plot(table.component, table.explained_fraction,"o-",label="Observed variance fraction")
    axes[1].plot(table.component, table.broken_stick_fraction,"--",label="Broken Stick expectation")
    axes[1].set(xlabel="Principal component",ylabel="Fraction of total variance")
    axes[1].legend()
    fig.tight_layout()
    return fig
