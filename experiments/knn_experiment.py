"""Compare an experimental KNN model without changing production artifacts."""

from pathlib import Path
import json
import sys
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    make_scorer,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pipeline import make_cupid_pipeline
from src.evaluation.experiment_tracking import ExperimentRun
from src.evaluation.splitters import make_stratified_kfold
from src.models import (
    CupidDecisionTree, CupidKNN, CupidLogisticRegression, CupidRandomForest,
    CupidSVM, CupidXGBoost,
)

KNN_PARAMETER_DISTRIBUTIONS = {
    "classifier__n_neighbors": [3, 5, 7, 9, 11],
    "classifier__weights": ["uniform", "distance"],
    "classifier__p": [1, 2],
}
KNN_SEARCH_TRIALS = 10
KNN_SEARCH_MAX_ROWS = 10000


def _metrics(y_true, y_pred, y_probability):
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_probability)),
    }


def _evaluate_cv(name, estimator, X, y, splits):
    fold_rows = []
    for fold, (train_idx, validation_idx) in enumerate(splits, start=1):
        pipeline = make_cupid_pipeline(clone(estimator))
        started = perf_counter()
        pipeline.fit(X.iloc[train_idx], y[train_idx])
        fit_seconds = perf_counter() - started
        started = perf_counter()
        predicted = pipeline.predict(X.iloc[validation_idx])
        probability = pipeline.predict_proba(X.iloc[validation_idx])[:, 1]
        prediction_seconds = perf_counter() - started
        fold_rows.append({
            "Model": name,
            "Fold": fold,
            **_metrics(y[validation_idx], predicted, probability),
            "Fit_Seconds": fit_seconds,
            "Prediction_Seconds": prediction_seconds,
        })
    return fold_rows


def _evaluate_test(name, estimator, X_train, y_train, X_test, y_test):
    pipeline = make_cupid_pipeline(clone(estimator))
    started = perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = perf_counter() - started
    started = perf_counter()
    predicted = pipeline.predict(X_test)
    probability = pipeline.predict_proba(X_test)[:, 1]
    prediction_seconds = perf_counter() - started
    return {
        "Model": name,
        "Evaluation": "External test",
        **_metrics(y_test, predicted, probability),
        "Fit_Seconds": fit_seconds,
        "Prediction_Seconds": prediction_seconds,
    }


def _load_tuned_xgb_params():
    summary_path = ROOT / "results" / "summary.json"
    with summary_path.open(encoding="utf-8") as stream:
        summary = json.load(stream)
    params = summary.get("best_params")
    required = {"n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree"}
    if not isinstance(params, dict) or not required.issubset(params):
        raise ValueError("results/summary.json lacks the tuned XGBoost parameters required for comparison")
    return {key: params[key] for key in required}


def run_knn_experiment():
    """Tune KNN on a reproducible training subset and compare all models."""
    data = pd.read_csv(ROOT / "data" / "raw" / "cupid_algorithm_dataset.csv")
    train_df, test_df = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["compatible"]
    )
    y_train = train_df["compatible"].to_numpy()
    X_train = train_df.drop(columns="compatible")
    y_test = test_df["compatible"].to_numpy()
    X_test = test_df.drop(columns="compatible")

    # Bound exact-distance tuning work; all CV comparators use this same subset/folds.
    search_df, _ = train_test_split(
        train_df,
        train_size=min(KNN_SEARCH_MAX_ROWS, len(train_df)),
        random_state=42,
        stratify=train_df["compatible"],
    )
    X_search = search_df.drop(columns="compatible")
    y_search = search_df["compatible"].to_numpy()
    splitter = make_stratified_kfold(n_splits=3, random_state=42)
    cv_splits = list(splitter.split(X_search, y_search))

    knn_pipeline = make_cupid_pipeline(CupidKNN(n_jobs=1).model)
    search = RandomizedSearchCV(
        estimator=knn_pipeline,
        param_distributions=KNN_PARAMETER_DISTRIBUTIONS,
        n_iter=KNN_SEARCH_TRIALS,
        scoring={
            "F1": make_scorer(f1_score, zero_division=0),
            "Accuracy": "accuracy",
            "Precision": make_scorer(precision_score, zero_division=0),
            "Recall": make_scorer(recall_score, zero_division=0),
            "ROC-AUC": "roc_auc",
        },
        refit="F1",
        cv=cv_splits,
        n_jobs=1,
        random_state=42,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(X_search, y_search)
    tuned_params = {
        key.replace("classifier__", ""): value
        for key, value in search.best_params_.items()
    }
    tuned_knn = CupidKNN(**tuned_params, n_jobs=1).model

    tuned_xgb_params = _load_tuned_xgb_params()
    model_specs = {
        "Logistic Regression": CupidLogisticRegression(max_iter=1000, random_state=42).model,
        "Decision Tree": CupidDecisionTree(max_depth=12, min_samples_split=10, random_state=42).model,
        "Random Forest": CupidRandomForest(
            n_estimators=100, max_depth=14, n_jobs=-1, random_state=42
        ).model,
        "SVM": CupidSVM(C=1.0, kernel="rbf", gamma="scale", probability=True,
                        random_state=42).model,
        "XGBoost": CupidXGBoost(
            n_estimators=150, max_depth=6, learning_rate=0.08,
            n_jobs=-1, random_state=42,
        ).model,
        "Tuned XGBoost": CupidXGBoost(**tuned_xgb_params, n_jobs=-1, random_state=42).model,
        "KNN": tuned_knn,
    }

    cv_fold_rows = []
    test_rows = []
    for name, estimator in model_specs.items():
        print(f"Evaluating {name} on shared 3-fold partitions...")
        cv_fold_rows.extend(_evaluate_cv(name, estimator, X_search, y_search, cv_splits))
        test_rows.append(_evaluate_test(name, estimator, X_search, y_search, X_test, y_test))

    cv_folds = pd.DataFrame(cv_fold_rows)
    cv_summary = cv_folds.groupby("Model", sort=False).agg(
        **{f"{metric}_Mean": (metric, "mean") for metric in
           ("Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC")},
        **{f"{metric}_Std": (metric, "std") for metric in
           ("Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC")},
        Fit_Seconds_Mean=("Fit_Seconds", "mean"),
        Prediction_Seconds_Mean=("Prediction_Seconds", "mean"),
    ).reset_index()
    external_test = pd.DataFrame(test_rows)

    tuning_results = pd.DataFrame(search.cv_results_)
    tuning_columns = [
        "params", "mean_test_F1", "std_test_F1", "rank_test_F1",
        "mean_test_Accuracy", "mean_test_Precision", "mean_test_Recall",
        "mean_test_ROC-AUC", "mean_fit_time", "mean_score_time",
    ]
    tuning_results = tuning_results[tuning_columns].sort_values("rank_test_F1")

    fig, ax = plt.subplots(figsize=(12, 6))
    positions = np.arange(len(external_test))
    ax.bar(positions, external_test["F1-Score"], color="#4C72B0")
    ax.set_xticks(positions)
    ax.set_xticklabels(external_test["Model"], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("External-test F1-score")
    ax.set_title("Model comparison on one shared external test split")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()

    with ExperimentRun(ROOT, "knn_model_comparison") as run:
        run.write_dataframe("cv_fold_metrics.csv", cv_folds, index=False)
        run.write_dataframe("cv_summary.csv", cv_summary, index=False)
        run.write_dataframe("external_test_metrics.csv", external_test, index=False)
        run.write_dataframe("knn_tuning_results.csv", tuning_results, index=False)
        run.save_figure("external_test_model_comparison.png", fig, dpi=300, bbox_inches="tight")
        plt.close(fig)
        output_dir = run.publish({
            "model": list(model_specs),
            "model_params": {
                "knn_parameter_grid": KNN_PARAMETER_DISTRIBUTIONS,
                "knn_randomized_search_trials": KNN_SEARCH_TRIALS,
                "knn_search_max_rows": KNN_SEARCH_MAX_ROWS,
                "knn_best_params": tuned_params,
                "other_model_configurations": {
                    "Logistic Regression": {"max_iter": 1000, "random_state": 42},
                    "Decision Tree": {"max_depth": 12, "min_samples_split": 10, "random_state": 42},
                    "Random Forest": {"n_estimators": 100, "max_depth": 14, "random_state": 42},
                    "SVM": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "probability": True, "random_state": 42},
                    "XGBoost": {"n_estimators": 150, "max_depth": 6, "learning_rate": 0.08, "random_state": 42},
                    "Tuned XGBoost": tuned_xgb_params,
                },
            },
            "preprocessing": "Fold-local Cupid preprocessing; numeric features standardized for distance-based KNN",
            "cv": {"type": "StratifiedKFold", "n_splits": 3, "shuffle": True,
                   "random_state": 42, "comparison_rows": len(search_df),
                   "final_comparison_training_rows": len(search_df),
                   "knn_tuning_trials": 10,
                   "knn_cv_selection_note": "KNN CV metrics use the same folds as its hyperparameter selection; use external-test metrics for the unbiased model comparison."},
            "metrics": {
                "cv_summary": cv_summary.to_dict(orient="records"),
                "external_test": external_test.to_dict(orient="records"),
                "knn_best_cv_f1": float(search.best_score_),
            },
            "train_rows": len(search_df),
            "test_rows": len(test_df),
            "outer_training_partition_rows": len(train_df),
            "seed": 42,
            "production_artifacts_changed": False,
        })
    print(f"Best KNN parameters: {tuned_params}; inner-CV F1={search.best_score_:.4f}")
    print(f"Versioned KNN comparison published to: {output_dir}")
    return output_dir


if __name__ == "__main__":
    run_knn_experiment()
