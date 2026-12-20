"""Dedicated bounded SVM benchmark without blocking full-dataset training.

Because kernel SVC scales roughly quadratically to cubically with sample count,
this script evaluates and tunes SVM on a reproducible stratified subset of the
outer training split (default: 10,000 rows), then compares the default and tuned
SVM models on the exact same untouched 20,000-row external test set.

No production artifacts under ``results/`` are modified automatically; outputs
are published atomically under ``results/experiments/svm_model_comparison/``.
"""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pipeline import make_cupid_pipeline
from src.evaluation.experiment_tracking import ExperimentRun
from src.evaluation.splitters import make_stratified_kfold
from src.models import CupidSVM

SVM_MAX_ROWS = 10000
SVM_SEARCH_TRIALS = 6
SVM_PARAMETER_DISTRIBUTIONS = {
    "classifier__estimator__C": [0.25, 0.5, 1.0, 2.0, 5.0],
    "classifier__estimator__kernel": ["rbf", "linear"],
    "classifier__estimator__gamma": ["scale", "auto"],
}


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
        "Train_Rows": int(len(y_train)),
        **_metrics(y_test, predicted, probability),
        "Fit_Seconds": fit_seconds,
        "Prediction_Seconds": prediction_seconds,
    }


def _make_calibrated_svc(C=1.0, kernel="rbf", gamma="scale", random_state=42):
    return CalibratedClassifierCV(
        estimator=SVC(C=C, kernel=kernel, gamma=gamma, random_state=random_state),
        method="sigmoid",
        cv=3,
        ensemble=False,
    )


def run_svm_experiment(max_rows=SVM_MAX_ROWS, n_iter=SVM_SEARCH_TRIALS, output_root=None):
    """Tune and benchmark calibrated SVM on a bounded stratified subset."""
    data = pd.read_csv(ROOT / "data" / "raw" / "cupid_algorithm_dataset.csv")
    train_df, test_df = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["compatible"]
    )
    y_test = test_df["compatible"].to_numpy()
    X_test = test_df.drop(columns="compatible")

    subset_size = min(int(max_rows), len(train_df))
    search_df, _ = train_test_split(
        train_df,
        train_size=subset_size,
        random_state=42,
        stratify=train_df["compatible"],
    )
    X_search = search_df.drop(columns="compatible")
    y_search = search_df["compatible"].to_numpy()

    splitter = make_stratified_kfold(n_splits=3, random_state=42)
    cv_splits = list(splitter.split(X_search, y_search))

    svm_pipeline = make_cupid_pipeline(_make_calibrated_svc(random_state=42))
    print(f"Tuning calibrated SVM on {len(search_df)} stratified rows ({n_iter} trials, 3-fold CV)...")
    search = RandomizedSearchCV(
        estimator=svm_pipeline,
        param_distributions=SVM_PARAMETER_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring={
            "F1": make_scorer(f1_score, zero_division=0),
            "Accuracy": "accuracy",
            "Precision": make_scorer(precision_score, zero_division=0),
            "Recall": make_scorer(recall_score, zero_division=0),
            "ROC-AUC": "roc_auc",
        },
        refit="F1",
        cv=cv_splits,
        n_jobs=-1,
        random_state=42,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(X_search, y_search)

    best_params = {
        key.replace("classifier__estimator__", ""): value
        for key, value in search.best_params_.items()
    }
    print(f"Best SVM params: {best_params} (CV F1={search.best_score_:.4f})")

    model_specs = {
        "SVM (RBF default, 10k)": CupidSVM(
            C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=42
        ).model,
        "SVM (Tuned, 10k)": _make_calibrated_svc(**best_params, random_state=42),
    }

    cv_fold_rows = []
    test_rows = []
    for name, estimator in model_specs.items():
        print(f"Evaluating {name}...")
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

    with ExperimentRun(output_root or ROOT, "svm_model_comparison") as run:
        run.write_dataframe("cv_fold_metrics.csv", cv_folds, index=False)
        run.write_dataframe("cv_summary.csv", cv_summary, index=False)
        run.write_dataframe("external_test_metrics.csv", external_test, index=False)
        run.write_dataframe("svm_tuning_results.csv", tuning_results, index=False)
        output_dir = run.publish({
            "model": list(model_specs),
            "model_params": {
                "svm_parameter_grid": SVM_PARAMETER_DISTRIBUTIONS,
                "svm_search_trials": int(n_iter),
                "svm_max_rows": int(subset_size),
                "svm_best_params": best_params,
                "calibration": "CalibratedClassifierCV(method='sigmoid', cv=3, ensemble=False)",
            },
            "preprocessing": "Fold-local Cupid preprocessing with StandardScaler and OneHotEncoder",
            "cv": {
                "type": "StratifiedKFold",
                "n_splits": 3,
                "shuffle": True,
                "random_state": 42,
                "comparison_rows": len(search_df),
                "scoring": "f1",
                "note": "Kernel SVM is evaluated on a bounded stratified training subset; external test metrics use the full untouched 20,000-row test split.",
            },
            "metrics": {
                "cv_summary": cv_summary.to_dict(orient="records"),
                "external_test": external_test.to_dict(orient="records"),
                "svm_best_cv_f1": float(search.best_score_),
            },
            "train_rows": len(search_df),
            "test_rows": len(test_df),
            "outer_training_partition_rows": len(train_df),
            "seed": 42,
            "production_artifacts_changed": False,
        })

    print(f"Versioned SVM comparison published to: {output_dir}")
    return output_dir


if __name__ == "__main__":
    run_svm_experiment()
