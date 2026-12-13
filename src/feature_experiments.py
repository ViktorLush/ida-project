"""Training-only original-attribute selection and course-criterion PCA."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from src.data import INPUT_COLS, DEMOGRAPHIC_COLS
from src.preprocessing import make_preprocessor
from src.pca import dimension_criteria


class ReducedAttributePreprocessor(TransformerMixin, BaseEstimator):
    """Select k original attributes by training MI, then fit their shared encoding."""

    def __init__(self, k=4, n_neighbors=5, random_state=42):
        self.k = k
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y):
        if not 1 <= self.k <= len(INPUT_COLS):
            raise ValueError("Reduced selection requires 1..12 original attributes")
        values = X[INPUT_COLS].to_numpy().copy()
        for i,col in enumerate(INPUT_COLS):
            if col in DEMOGRAPHIC_COLS:
                values[:,i] = np.unique(values[:,i], return_inverse=True)[1]
        self.scores_ = mutual_info_classif(
            values, y,
            discrete_features=[c in DEMOGRAPHIC_COLS for c in INPUT_COLS],
            n_neighbors=self.n_neighbors, random_state=self.random_state)
        # Stable tie order and retain original order in the downstream schema.
        chosen = set(np.argsort(-self.scores_, kind="stable")[:self.k])
        self.selected_attributes_ = [c for i,c in enumerate(INPUT_COLS) if i in chosen]
        self.preprocessor_ = make_preprocessor(self.selected_attributes_).fit(X, y)
        self.n_features_in_ = len(INPUT_COLS)
        return self

    def transform(self, X):
        return self.preprocessor_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.preprocessor_.get_feature_names_out()


class CoursePCA(TransformerMixin, BaseEstimator):
    """Fit sample-SD scaling, eigenvectors and a course cutoff inside every fit.

    Training-constant columns are removed before correlation PCA. A zero-component
    cutoff emits one zero column so the classifier can fit its intercept alone.
    scaled_no_pca returns the same active, standardised inputs without rotation.
    """

    def __init__(self, criterion="kaiser", condition_constant=10.0):
        self.criterion = criterion
        self.condition_constant = condition_constant

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.active_ = X.std(axis=0, ddof=1) > 1e-12
        self.n_active_ = int(self.active_.sum())
        if self.n_active_ == 0:
            self.mean_, self.scale_, self.eigenvalues_ = np.array([]), np.array([]), np.array([])
            self.n_components_ = 0
            self.components_ = np.empty((0,0))
            return self
        active = X[:,self.active_]
        self.mean_ = active.mean(axis=0)
        self.scale_ = active.std(axis=0, ddof=1)
        z = (active-self.mean_) / self.scale_
        covariance = np.atleast_2d(z.T @ z / (len(z)-1))
        values, vectors = np.linalg.eigh(covariance)
        self.eigenvalues_ = np.maximum(values[::-1], 0)
        criteria,_ = dimension_criteria(self.eigenvalues_, self.condition_constant)
        if self.criterion == "scaled_no_pca":
            self.n_components_ = self.n_active_
            self.components_ = np.eye(self.n_active_)
        elif self.criterion in ["kaiser", "broken_stick", "condition_covariance"]:
            self.n_components_ = criteria[self.criterion]
            self.components_ = vectors[:,::-1][:,:self.n_components_].T
        else:
            raise ValueError(f"Unknown PCA criterion: {self.criterion}")
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.n_components_ == 0:
            return np.zeros((len(X),1))
        z = (X[:,self.active_]-self.mean_) / self.scale_
        return z @ self.components_.T
