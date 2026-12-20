import json
import hashlib
import os
import shutil
import uuid

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.train_and_evaluate import main
from src.data.preprocessing import CupidDataPreprocessor
from src.models import BaseModel


def _synthetic_data(n_rows=30):
    data = {"compatible": np.array([0, 1] * (n_rows // 2))}
    for column in CupidDataPreprocessor().categorical_cols:
        data[column] = ["A", "B", "C"] * (n_rows // 3)
    for column in CupidDataPreprocessor().numerical_raw_cols:
        data[column] = np.linspace(1, 10, n_rows)
    return pd.DataFrame(data)


def test_pipeline_writes_expected_artifacts_and_compatible_models(monkeypatch):
    import src.train_and_evaluate as training
    temp_dir = os.path.abspath(f".training-artifacts-{uuid.uuid4().hex}")
    original_read_csv = pd.read_csv
    project_results = os.path.abspath("results")
    historical_hashes = {
        os.path.relpath(path, project_results): hashlib.sha256(open(path, "rb").read()).hexdigest()
        for root, _, files in os.walk(project_results)
        for name in files
        for path in [os.path.join(root, name)]
    }
    monkeypatch.setattr(pd, "read_csv", lambda _path: _synthetic_data())
    original_tune = training.tune_hyperparameters
    tuning_splitters = []
    reporting_splitters = []
    original_run_cv = training.run_cross_validation

    def small_tune(**kwargs):
        tuning_splitters.append(kwargs["cv"])
        kwargs["param_grid"] = {"classifier__max_depth": [2]}
        kwargs["n_iter"] = 1
        kwargs["n_jobs"] = 1
        return original_tune(**kwargs)

    def record_cv(*args, **kwargs):
        reporting_splitters.append(kwargs["cv"])
        return original_run_cv(*args, **kwargs)

    monkeypatch.setattr(training, "tune_hyperparameters", small_tune)
    monkeypatch.setattr(training, "run_cross_validation", record_cv)
    monkeypatch.setattr(training, "CupidRandomForest", lambda **kw: __import__(
            "src.models", fromlist=["CupidDecisionTree"]
        ).CupidDecisionTree(max_depth=2, random_state=42))

    try:
        run_dir = main(output_root=temp_dir)
        results_dir = str(run_dir)
        assert len(tuning_splitters) == 1
        assert len(reporting_splitters) == 5
        assert all(splitter is tuning_splitters[0] for splitter in reporting_splitters)
        synthetic_train, _ = train_test_split(
            _synthetic_data(), test_size=0.2, random_state=42,
            stratify=_synthetic_data()["compatible"],
        )
        X_cv = synthetic_train.drop(columns="compatible")
        y_cv = synthetic_train["compatible"].to_numpy()
        tuning_folds = list(tuning_splitters[0].split(X_cv, y_cv))
        reporting_folds = list(reporting_splitters[0].split(synthetic_train, y_cv))
        for (train_a, valid_a), (train_b, valid_b) in zip(tuning_folds, reporting_folds):
            np.testing.assert_array_equal(train_a, train_b)
            np.testing.assert_array_equal(valid_a, valid_b)

        comparison = original_read_csv(os.path.join(results_dir, "tables", "model_comparison.csv"))
        assert comparison["Model"].tolist() == [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "AdaBoost",
            "XGBoost",
            "Tuned XGBoost",
            "Logistic Regression (OOF Threshold)",
            "Tuned XGBoost (OOF Threshold)",
        ]
        assert "Threshold" in comparison.columns
        assert os.path.getsize(os.path.join(results_dir, "tables", "tuning_results.csv")) > 0
        tuning = original_read_csv(os.path.join(results_dir, "tables", "tuning_results.csv"))
        assert {"mean_test_score", "std_test_score", "rank_test_score", "mean_fit_time", "mean_score_time"}.issubset(tuning.columns)
        assert tuning["rank_test_score"].is_monotonic_increasing
        threshold_table = original_read_csv(os.path.join(results_dir, "tables", "threshold_optimization.csv"))
        assert {"Model", "Threshold", "OOF_Accuracy", "OOF_Precision", "OOF_Recall", "OOF_F1"}.issubset(threshold_table.columns)
        assert set(threshold_table["Model"]) == {"Logistic Regression", "Tuned XGBoost"}
        cv = original_read_csv(os.path.join(results_dir, "tables", "cross_validation.csv"))
        assert {"Model", "Fold", "F1-Score"}.issubset(cv.columns)
        assert {"Mean", "Std"}.issubset(set(cv["Fold"]))
        tuned_cv = cv[cv["Model"] == "Tuned XGBoost (RandomizedSearchCV)"]
        assert {"Mean", "Std"}.issubset(set(tuned_cv["Fold"]))

        with open(os.path.join(results_dir, "summary.json"), encoding="utf-8") as summary_file:
            summary = json.load(summary_file)
        assert summary["best_model"] == "Tuned XGBoost"
        assert "best_cv_score" in summary
        assert "best_cv_std" in summary
        assert "best_threshold" in summary
        assert 0.2 <= summary["best_threshold"] <= 0.8
        assert "optimal_threshold_metrics" in summary
        assert "threshold_optimization" in summary
        assert {"Logistic Regression", "Tuned XGBoost"}.issubset(summary["threshold_optimization"].keys())
        preprocessor = CupidDataPreprocessor.load(os.path.join(results_dir, "preprocessor.pkl"))
        model = BaseModel.load(os.path.join(results_dir, "best_model.pkl"))
        raw_observation = _synthetic_data().drop(columns="compatible").iloc[[0]]
        transformed = preprocessor.transform(raw_observation)
        assert model.predict(transformed).shape == (1,)
        assert model.predict_proba(transformed).shape == (1, 2)

        assert historical_hashes == {
            os.path.relpath(path, project_results): hashlib.sha256(open(path, "rb").read()).hexdigest()
            for root, _, files in os.walk(project_results)
            for name in files
            for path in [os.path.join(root, name)]
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
