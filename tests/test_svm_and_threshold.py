"""Unit tests for calibrated CupidSVM, OOF threshold optimization, and SVM experiment."""

import hashlib
import importlib
from pathlib import Path
import warnings

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from src.models import BaseModel, CupidAdaBoost, CupidSVM
from src.train_and_evaluate import (
    evaluate_probabilities_at_threshold,
    find_best_f1_threshold,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _snapshot_results():
    results_dir = PROJECT_ROOT / "results"
    return {
        path.relative_to(results_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in results_dir.rglob("*")
        if path.is_file()
    }


def test_cupid_svm_uses_calibrated_classifier_without_future_warning(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        clf = CupidSVM(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=42)
        clf.fit(X, y)
        preds = clf.predict(X)
        proba = clf.predict_proba(X)

    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert future_warnings == [], f"Unexpected FutureWarnings: {[str(w.message) for w in future_warnings]}"
    assert isinstance(clf.model, CalibratedClassifierCV)
    assert preds.shape == (80,)
    assert proba.shape == (80, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)

    save_path = str(tmp_path / "svm.pkl")
    clf.save(save_path)
    loaded = BaseModel.load(save_path)
    np.testing.assert_array_equal(preds, loaded.predict(X))


def test_cupid_svm_without_probability_wraps_plain_svc():
    clf = CupidSVM(C=0.5, kernel="linear", probability=False, random_state=42)
    assert isinstance(clf.model, SVC)


def test_find_best_f1_threshold_improves_skewed_probabilities():
    y_true = np.array([0] * 60 + [1] * 40)
    # Positives sit around 0.40, negatives around 0.25 -> 0.50 gives zero recall.
    y_proba = np.concatenate([
        np.linspace(0.10, 0.30, 60),
        np.linspace(0.35, 0.48, 40),
    ])

    best_t, best_f1, sweep_rows = find_best_f1_threshold(y_true, y_proba, model_name="Test")
    default_metrics = evaluate_probabilities_at_threshold(y_true, y_proba, threshold=0.5, model_name="Test")
    opt_metrics = evaluate_probabilities_at_threshold(y_true, y_proba, threshold=best_t, model_name="Test")

    assert 0.30 <= best_t <= 0.35
    assert best_f1 == opt_metrics["F1-Score"]
    assert opt_metrics["F1-Score"] > default_metrics["F1-Score"]
    assert len(sweep_rows) == 121


def test_cupid_adaboost_fit_predict_proba_importances_and_save(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    clf = CupidAdaBoost(n_estimators=20, learning_rate=0.5, max_depth=1, random_state=42)
    clf.fit(X, y)
    preds = clf.predict(X)
    proba = clf.predict_proba(X)
    importances = clf.get_feature_importances()

    assert preds.shape == (80,)
    assert set(np.unique(preds)).issubset({0, 1})
    assert proba.shape == (80, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert len(importances) == 5
    assert np.isclose(importances.sum(), 1.0)

    save_path = str(tmp_path / "adaboost.pkl")
    clf.save(save_path)
    loaded = BaseModel.load(save_path)
    np.testing.assert_array_equal(preds, loaded.predict(X))


def test_svm_experiment_has_no_import_time_side_effects():
    before = _snapshot_results()
    importlib.reload(importlib.import_module("experiments.svm_experiment"))
    assert _snapshot_results() == before
