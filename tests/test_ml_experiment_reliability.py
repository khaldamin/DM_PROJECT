import json
import hashlib
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from experiments.feature_selection_analysis import select_feature_count
from experiments.knn_experiment import (
    KNN_PARAMETER_DISTRIBUTIONS,
    KNN_SEARCH_TRIALS,
)
from experiments.learning_curves import compute_cv_learning_curve
from experiments.statistical_model_comparison import (
    apply_holm_correction,
    corrected_resampled_t_test,
    holm_bonferroni,
)
from src.data.pipeline import CupidDataPreprocessor, make_cupid_pipeline
from src.evaluation.experiment_tracking import ExperimentRun
from src.evaluation.splitters import make_stratified_kfold
from src.evaluation.tuning import tune_hyperparameters
from src.models import CupidKNN

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _snapshot_result_files():
    results_dir = PROJECT_ROOT / "results"
    return {
        path.relative_to(results_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in results_dir.rglob("*") if path.is_file()
    }


def _raw_data(n_rows=60):
    data = {
        "compatible": np.array([0, 1] * (n_rows // 2)),
        "a_location": ["Paris", "Lyon"] * (n_rows // 2),
        "b_location": ["Lyon", "Paris"] * (n_rows // 2),
        "a_career_field": ["Engineering", "Arts"] * (n_rows // 2),
        "b_career_field": ["Arts", "Engineering"] * (n_rows // 2),
        "a_love_language": ["Words", "Time"] * (n_rows // 2),
        "b_love_language": ["Time", "Words"] * (n_rows // 2),
    }
    for column in CupidDataPreprocessor().numerical_raw_cols:
        data[column] = np.linspace(1, 10, n_rows)
    return pd.DataFrame(data)


def test_experiment_run_publishes_versioned_outputs_and_preserves_history(tmp_path):
    historical = tmp_path / "results" / "model_comparison.csv"
    historical.parent.mkdir(parents=True)
    historical.write_text("historical,untouched\n", encoding="utf-8")
    previous_bytes = historical.read_bytes()
    metadata = {
        "model": "test model",
        "model_params": {"seed": 42},
        "preprocessing": "fold-local",
        "cv": {"n_splits": 3},
        "metrics": {"F1": 0.5},
        "train_rows": 12,
        "test_rows": 4,
        "seed": 42,
    }

    with ExperimentRun(tmp_path, "tracking test") as run:
        run.write_dataframe("tables/metrics.csv", pd.DataFrame({"F1": [0.5]}), index=False)
        final_dir = run.publish(metadata)

    manifest = json.loads((final_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "test model"
    assert manifest["library_versions"]["scikit-learn"]
    assert (final_dir / "tables" / "metrics.csv").is_file()
    artifact = manifest["artifacts"][0]
    artifact_path = final_dir / artifact["path"]
    assert artifact["size_bytes"] == artifact_path.stat().st_size
    assert artifact["sha256"] == hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    assert manifest["artifact_inventory_excludes"].startswith("manifest.json")
    assert historical.read_bytes() == previous_bytes
    assert not list((tmp_path / "results" / "experiments").rglob("*.tmp"))


def test_experiment_run_aborts_without_publishing_partial_directory(tmp_path):
    run = ExperimentRun(tmp_path, "incomplete")
    staged_file = run.path("metrics.csv")
    staged_file.write_text("partial\n", encoding="utf-8")
    final_dir = run.final_dir
    run.abort()
    assert not final_dir.exists()
    assert not run.staging_dir.exists()


def test_experiment_run_rejects_paths_outside_staging_area(tmp_path):
    run = ExperimentRun(tmp_path, "path safety")
    with pytest.raises(ValueError):
        run.path("../outside.csv")
    run.abort()


def test_experiment_run_refuses_empty_result_sets(tmp_path):
    metadata = {
        "model": "empty", "model_params": {}, "preprocessing": "none",
        "cv": {"type": "none"}, "metrics": {}, "train_rows": 0,
        "test_rows": 0, "seed": 42,
    }
    run = ExperimentRun(tmp_path, "empty")
    with pytest.raises(ValueError, match="without result artifacts"):
        run.publish(metadata)
    run.abort()
    assert not run.final_dir.exists()


def test_learning_curve_counts_match_rows_really_used_and_are_stratified():
    data = _raw_data()
    X = data.drop(columns="compatible")
    y = data["compatible"].to_numpy()
    results = compute_cv_learning_curve(
        X, y, lambda: DecisionTreeClassifier(max_depth=2, random_state=42),
        train_sizes=[0.5, 1.0], n_splits=3, random_state=42,
    )
    assert results["Training_Samples_Mean"].tolist() == [20.0, 40.0]
    assert results["Training_Samples_Min"].tolist() == [20, 40]
    assert results["Training_Samples_Max"].tolist() == [20, 40]
    assert results["Fraction_of_Fold_Train"].tolist() == [0.5, 1.0]


def test_learning_curve_preprocessor_excludes_validation_only_categories(monkeypatch):
    data = _raw_data()
    splitter = make_stratified_kfold(3, 42)
    first_train, first_validation = next(splitter.split(data.drop(columns="compatible"), data.compatible))
    data.loc[first_validation[0], "a_location"] = "validation-only-category"
    learned_categories = []
    original_fit_transform = CupidDataPreprocessor.fit_transform

    def record_categories(preprocessor, frame):
        result = original_fit_transform(preprocessor, frame)
        learned_categories.append(
            preprocessor.encoder.named_transformers_["cat"].categories_[0].tolist()
        )
        return result

    monkeypatch.setattr(CupidDataPreprocessor, "fit_transform", record_categories)
    compute_cv_learning_curve(
        data.drop(columns="compatible"), data.compatible.to_numpy(),
        lambda: DecisionTreeClassifier(max_depth=2, random_state=42),
        train_sizes=[1.0], n_splits=3, random_state=42,
    )
    assert len(learned_categories) == 3
    assert "validation-only-category" not in learned_categories[0]
    assert "validation-only-category" in data.iloc[first_validation]["a_location"].values


def test_tuning_integer_cv_is_stratified_shuffled_and_reproducible():
    X = np.arange(120, dtype=float).reshape(60, 2)
    y = np.array([0, 1] * 30)
    _, _, _, search = tune_hyperparameters(
        DecisionTreeClassifier(random_state=42),
        {"max_depth": [1, 2]},
        X,
        y,
        method="grid",
        cv=3,
        scoring="f1",
        n_jobs=1,
        random_state=17,
        return_search=True,
    )
    assert isinstance(search.cv, StratifiedKFold)
    assert search.cv.shuffle is True
    assert search.cv.random_state == 17
    first = list(search.cv.split(X, y))
    second = list(search.cv.split(X, y))
    for (train_a, valid_a), (train_b, valid_b) in zip(first, second):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(valid_a, valid_b)


def test_main_cv_and_tuning_can_share_exact_fold_indices():
    X = np.arange(120, dtype=float).reshape(60, 2)
    y = np.array([0, 1] * 30)
    shared = make_stratified_kfold(n_splits=3, random_state=42)
    from_tuning = list(shared.split(X, y))
    from_reporting = list(shared.split(X, y))
    for (train_a, valid_a), (train_b, valid_b) in zip(from_tuning, from_reporting):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(valid_a, valid_b)


def test_feature_count_search_fits_fold_local_preprocessing_on_training_input_only():
    data = _raw_data()
    X_train = data.drop(columns="compatible")
    y_train = data["compatible"].to_numpy()
    cv = make_stratified_kfold(n_splits=3, random_state=42)
    search = select_feature_count(
        X_train, y_train, LogisticRegression(max_iter=100),
        cv=cv, candidates=[3, 5], n_jobs=1,
    )
    assert search.refit is False
    assert set(search.cv_results_["param_selector__k"].data) == {3, 5}
    assert "compatible" not in X_train.columns


def test_knn_defaults_and_raw_dataframe_pipeline_are_usable():
    model = CupidKNN()
    assert model.n_neighbors == 5
    assert model.weights == "uniform"
    assert model.metric == "minkowski"
    assert model.p == 2

    data = _raw_data(30)
    X = data.drop(columns="compatible")
    y = data["compatible"].to_numpy()
    pipeline = make_cupid_pipeline(model.model)
    pipeline.fit(X.iloc[:24], y[:24])
    assert pipeline.predict(X.iloc[24:]).shape == (6,)
    assert pipeline.predict_proba(X.iloc[24:]).shape == (6, 2)


def test_knn_grid_and_search_budget_are_explicit():
    assert KNN_PARAMETER_DISTRIBUTIONS == {
        "classifier__n_neighbors": [3, 5, 7, 9, 11],
        "classifier__weights": ["uniform", "distance"],
        "classifier__p": [1, 2],
    }
    assert KNN_SEARCH_TRIALS == 10


def test_corrected_resampled_test_returns_finite_one_sided_result():
    splits = [(np.arange(6), np.arange(6, 8)), (np.arange(2, 8), np.arange(0, 2))]
    statistic, p_value, difference = corrected_resampled_t_test(
        [0.8, 0.82], [0.7, 0.71], splits
    )
    assert statistic > 0
    assert 0 <= p_value <= 1
    assert difference == pytest.approx(0.105)


def test_holm_bonferroni_adjusts_three_p_values_and_preserves_order():
    adjusted = holm_bonferroni([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_holm_bonferroni_handles_equal_zero_and_near_one_values():
    assert holm_bonferroni([0.02, 0.02, 0.02]) == pytest.approx([0.06, 0.06, 0.06])
    assert holm_bonferroni([0.0, 0.0, 0.999]) == pytest.approx([0.0, 0.0, 0.999])
    assert holm_bonferroni([0.99, 0.995, 1.0]) == pytest.approx([1.0, 1.0, 1.0])


def test_holm_bonferroni_rejects_invalid_p_values():
    for values in ([float("nan"), 0.2], [-0.01], [1.01], [[0.1, 0.2]]):
        with pytest.raises(ValueError):
            holm_bonferroni(values)


def test_statistical_significance_is_based_on_adjusted_p_values():
    raw = [0.01, 0.03, 0.04]
    rows = apply_holm_correction([{"p_value_raw": p} for p in raw], alpha=0.05)
    assert [row["p_value_raw"] for row in rows] == raw
    assert [row["p_value_adjusted"] for row in rows] == pytest.approx([0.03, 0.06, 0.06])
    assert [row["Significant_at_alpha_0_05"] for row in rows] == [True, False, False]


def test_logistic_notebook_cv_search_and_oof_use_raw_features_and_fold_pipeline():
    notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "03_logistic_regression.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = ["".join(cell.get("source", [])) for cell in notebook["cells"]]
    assert "raw_train_df," in cells[8]
    assert "raw_data=True" in cells[8]
    assert "make_cupid_pipeline(LogisticRegression" in cells[9]
    assert "grid.fit(X_raw_train, y_train)" in cells[9]
    assert "cross_val_predict(" in cells[12]
    assert "threshold_search," in cells[12]
    assert "X_raw_train," in cells[12]
    assert "RUN.publish(" in cells[20]


def test_experiment_modules_have_no_import_time_result_side_effects():
    before = _snapshot_result_files()
    modules = [
        "experiments.ablation_study",
        "experiments.advanced_shap_analysis",
        "experiments.clustering_extended_analysis",
        "experiments.error_analysis",
        "experiments.feature_selection_analysis",
        "experiments.knn_experiment",
        "experiments.learning_curves",
        "experiments.model_robustness",
        "experiments.run_all_experiments",
        "experiments.shap_audit",
        "experiments.statistical_model_comparison",
        "src.run_archetype_affinity",
        "src.run_clustering",
        "src.run_shap_analysis",
        "src.train_and_evaluate",
    ]
    for module_name in modules:
        importlib.reload(importlib.import_module(module_name))
    assert _snapshot_result_files() == before
