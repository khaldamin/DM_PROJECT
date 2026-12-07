"""Shared, reproducible splitters for Cupid classification experiments."""

from sklearn.model_selection import StratifiedKFold


def make_stratified_kfold(n_splits=3, random_state=42):
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
