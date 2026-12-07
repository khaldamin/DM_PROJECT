"""Scikit-learn adapters for Cupid's raw-DataFrame preprocessing."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from .preprocessing import CupidDataPreprocessor


class CupidFoldPreprocessor(BaseEstimator, TransformerMixin):
    """Learn Cupid transformations from only the rows passed to ``fit``."""

    def __init__(self, target_col="compatible"):
        self.target_col = target_col

    def fit(self, X, y=None):
        if not hasattr(X, "copy") or not hasattr(X, "columns"):
            raise TypeError("CupidFoldPreprocessor expects a pandas DataFrame")
        self.preprocessor_ = CupidDataPreprocessor(target_col=self.target_col)
        train_df = X.copy()
        if y is not None:
            train_df[self.target_col] = np.asarray(y)
        self.preprocessor_.fit_transform(train_df)
        self.feature_names_ = self.preprocessor_.feature_names
        return self

    def transform(self, X):
        if not hasattr(self, "preprocessor_"):
            raise RuntimeError("CupidFoldPreprocessor must be fitted before transform")
        return self.preprocessor_.transform(X)


def make_cupid_pipeline(estimator, target_col="compatible"):
    """Build a raw-DataFrame preprocessing pipeline for CV and evaluation."""
    return Pipeline([
        ("preprocessor", CupidFoldPreprocessor(target_col=target_col)),
        ("classifier", estimator),
    ])
