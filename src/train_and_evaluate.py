import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.abspath('.'))

from src.data.preprocessing import CupidDataPreprocessor
from src.data.pipeline import CupidFoldPreprocessor

from src.models import (
    CupidLogisticRegression,
    CupidDecisionTree,
    CupidRandomForest,
    CupidAdaBoost,
    CupidXGBoost,
)
from src.evaluation.metrics import evaluate_classification_model, print_evaluation_summary
from src.evaluation.tuning import tune_hyperparameters
from src.evaluation.cross_validation import run_cross_validation
from src.evaluation.splitters import make_stratified_kfold
from src.evaluation.experiment_tracking import ExperimentRun

THRESHOLD_GRID = np.round(np.linspace(0.20, 0.80, 121), 4)
XGB_SEARCH_ITERATIONS = 24
CV_SPLITS = 3


def evaluate_probabilities_at_threshold(y_true, y_proba, threshold=0.5, model_name="Model"):
    """Compute binary classification metrics from probabilities at a fixed threshold."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "Model": model_name,
        "Threshold": float(threshold),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_proba)),
        "LogLoss": float(log_loss(y_true, y_proba)),
        "Confusion_Matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def find_best_f1_threshold(y_true, y_proba, thresholds=None, model_name="Model"):
    """Find the probability threshold maximizing F1 strictly on OOF predictions."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    grid = THRESHOLD_GRID if thresholds is None else np.asarray(thresholds, dtype=float)

    sweep_rows = []
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in grid:
        y_pred = (y_proba >= threshold).astype(int)
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        sweep_rows.append({
            "Model": model_name,
            "Threshold": float(threshold),
            "OOF_Accuracy": acc,
            "OOF_Precision": prec,
            "OOF_Recall": rec,
            "OOF_F1": f1,
        })
        if f1 > best_f1 or (np.isclose(f1, best_f1) and abs(threshold - 0.5) < abs(best_threshold - 0.5)):
            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold, float(best_f1), sweep_rows


def _build_cv_pipeline(estimator):
    return Pipeline([
        ("preprocessor", CupidFoldPreprocessor(target_col="compatible")),
        ("classifier", estimator),
    ])


def main(output_root=None, n_iter=XGB_SEARCH_ITERATIONS, n_splits=CV_SPLITS):
    print("==================================================")
    print(" Cupid Matchmaking Model Training & Evaluation")
    print("==================================================")

    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "raw" / "cupid_algorithm_dataset.csv"
    run = ExperimentRun(output_root or project_root, "model_training")

    # 1. Preprocessing & Feature Engineering
    print("\n[1/6] Loading data and performing Feature Engineering...")
    raw_df = pd.read_csv(data_path)
    raw_train_df, raw_test_df = train_test_split(
        raw_df, test_size=0.2, random_state=42, stratify=raw_df['compatible']
    )
    X_raw_train = raw_train_df.drop(columns=['compatible'])
    X_raw_test = raw_test_df.drop(columns=['compatible'])
    y_train = raw_train_df['compatible'].to_numpy()
    y_test = raw_test_df['compatible'].to_numpy()

    # Fit final preprocessing statistics on precisely the outer training rows.
    preprocessor = CupidDataPreprocessor(test_size=0.2, random_state=42)
    X_train, _ = preprocessor.fit_transform(raw_train_df)
    X_test = preprocessor.transform(raw_test_df)
    print(f"Preprocessed train shape: {X_train.shape}, test shape: {X_test.shape}")

    # 2. Core full-dataset models (SVM is benchmarked separately in experiments/svm_experiment.py
    #    on a bounded stratified subset because kernel SVC does not scale well to 80k rows.)
    models = {
        "Logistic Regression": CupidLogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": CupidDecisionTree(max_depth=12, min_samples_split=10, random_state=42),
        "Random Forest": CupidRandomForest(n_estimators=100, max_depth=14, n_jobs=-1, random_state=42),
        "AdaBoost": CupidAdaBoost(n_estimators=100, learning_rate=0.5, max_depth=1, random_state=42),
        "XGBoost": CupidXGBoost(n_estimators=150, max_depth=6, learning_rate=0.08, n_jobs=-1, random_state=42),
    }

    results = []
    metric_keys = ("Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Threshold")

    # 2. Tune XGBoost on the outer training rows only. Each CV clone fits a
    # fresh preprocessor on that fold's training partition.
    print(f"\n[2/6] Tuning XGBoost Hyperparameters via RandomizedSearchCV ({n_iter} trials, {n_splits}-fold CV)...")
    xgb_pipeline = _build_cv_pipeline(CupidXGBoost(n_jobs=-1, random_state=42).model)
    param_grid = {
        'classifier__n_estimators': [100, 150, 200, 250],
        'classifier__max_depth': [3, 4, 5, 6, 8],
        'classifier__learning_rate': [0.03, 0.05, 0.08, 0.12],
        'classifier__subsample': [0.7, 0.8, 0.9, 1.0],
        'classifier__colsample_bytree': [0.6, 0.7, 0.8, 0.9],
    }
    cv_splitter = make_stratified_kfold(n_splits=n_splits, random_state=42)

    best_xgb_sk, best_params, best_score, search = tune_hyperparameters(
        estimator=xgb_pipeline,
        param_grid=param_grid,
        X_train=X_raw_train,
        y_train=y_train,
        method='random',
        n_iter=n_iter,
        cv=cv_splitter,
        scoring='f1',
        n_jobs=-1,
        random_state=42,
        return_search=True
    )

    best_idx = int(search.best_index_)
    best_cv_std = float(search.cv_results_["std_test_score"][best_idx])
    print(f"Best XGBoost Params: {best_params}")
    print(f"Best CV F1-Score: {best_score:.4f} (+/- {best_cv_std:.4f})")

    # 3. Train & Evaluate Models on Holdout Test Set (default threshold = 0.50)
    print("\n[3/6] Evaluating Models on Holdout Test Set (threshold=0.50)...")
    tuned_metrics = evaluate_classification_model(
        best_xgb_sk, X_raw_test, y_test, model_name="Tuned XGBoost"
    )
    tuned_metrics["Threshold"] = 0.5
    print_evaluation_summary(tuned_metrics)

    fitted_models = {}
    for name, model in models.items():
        print(f"   -> Training {name}...")
        model.fit(X_train, y_train)
        fitted_models[name] = model
        metrics = evaluate_classification_model(model, X_test, y_test, model_name=name)
        metrics["Threshold"] = 0.5
        print_evaluation_summary(metrics)
        results.append({key: metrics[key] for key in metric_keys})
    results.append({key: tuned_metrics[key] for key in metric_keys})

    # 4. Zero-leakage Out-Of-Fold threshold optimization (strictly on outer train CV)
    print("\n[4/6] Optimizing Decision Threshold via Out-Of-Fold CV (LR & Tuned XGBoost)...")
    threshold_sweep_rows = []
    threshold_summary = {}
    tuned_xgb_params = {
        key.replace('classifier__', ''): value for key, value in best_params.items()
    }

    oof_candidates = [
        (
            "Logistic Regression",
            CupidLogisticRegression(max_iter=1000, random_state=42).model,
            fitted_models["Logistic Regression"].predict_proba(X_test)[:, 1],
        ),
        (
            "Tuned XGBoost",
            CupidXGBoost(**tuned_xgb_params, n_jobs=-1, random_state=42).model,
            best_xgb_sk.predict_proba(X_raw_test)[:, 1],
        ),
    ]

    for model_name, estimator, test_proba in oof_candidates:
        oof_pipeline = _build_cv_pipeline(estimator)
        oof_proba = cross_val_predict(
            oof_pipeline,
            X_raw_train,
            y_train,
            cv=cv_splitter,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        opt_threshold, opt_oof_f1, sweep_rows = find_best_f1_threshold(
            y_train, oof_proba, model_name=model_name
        )
        threshold_sweep_rows.extend(sweep_rows)

        test_at_opt = evaluate_probabilities_at_threshold(
            y_test,
            test_proba,
            threshold=opt_threshold,
            model_name=f"{model_name} (OOF Threshold)",
        )
        test_at_default = evaluate_probabilities_at_threshold(
            y_test,
            test_proba,
            threshold=0.5,
            model_name=model_name,
        )
        print(
            f"   -> {model_name}: OOF threshold={opt_threshold:.4f} "
            f"(OOF F1={opt_oof_f1:.4f}) | "
            f"Test F1: {test_at_default['F1-Score']:.4f} -> {test_at_opt['F1-Score']:.4f} | "
            f"Recall: {test_at_default['Recall']:.4f} -> {test_at_opt['Recall']:.4f}"
        )
        results.append({key: test_at_opt[key] for key in metric_keys})
        threshold_summary[model_name] = {
            "optimal_threshold_oof": float(opt_threshold),
            "oof_f1_at_optimal_threshold": float(opt_oof_f1),
            "oof_f1_at_default_threshold": float(f1_score(y_train, (oof_proba >= 0.5).astype(int), zero_division=0)),
            "external_test_default": {
                k: v for k, v in test_at_default.items() if k != "Model"
            },
            "external_test_optimal": {
                k: v for k, v in test_at_opt.items() if k != "Model"
            },
        }

    results_df = pd.DataFrame(results)
    run.write_dataframe("tables/model_comparison.csv", results_df, index=False)
    run.write_dataframe("model_comparison.csv", results_df, index=False)
    tuning_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    run.write_dataframe("tables/tuning_results.csv", tuning_df, index=False)
    run.write_dataframe("tables/threshold_optimization.csv", pd.DataFrame(threshold_sweep_rows), index=False)

    # 5. Stratified K-Fold Cross-Validation
    print("\n[5/6] Running Stratified K-Fold Cross-Validation...")
    cv_rows = []
    for cv_name, cv_model, cv_params in [
        ("Logistic Regression", CupidLogisticRegression, {"max_iter": 1000, "random_state": 42}),
        ("Decision Tree", CupidDecisionTree, {"max_depth": 12, "min_samples_split": 10, "random_state": 42}),
        ("Random Forest", CupidRandomForest, {"n_estimators": 100, "max_depth": 14, "n_jobs": -1, "random_state": 42}),
        ("AdaBoost", CupidAdaBoost, {"n_estimators": 100, "learning_rate": 0.5, "max_depth": 1, "random_state": 42}),
        ("XGBoost", CupidXGBoost, {"n_estimators": 150, "max_depth": 6, "learning_rate": 0.08, "n_jobs": -1, "random_state": 42}),
    ]:
        cv_summary, cv_scores = run_cross_validation(
            cv_model, cv_params, raw_train_df, n_splits=n_splits, random_state=42,
            raw_data=True, cv=cv_splitter
        )
        for fold, score in enumerate(cv_scores["F1-Score"], start=1):
            cv_rows.append({"Model": cv_name, "Fold": fold, "F1-Score": float(score)})
        cv_rows.extend([
            {"Model": cv_name, "Fold": "Mean", "F1-Score": float(cv_summary["mean_F1-Score"])},
            {"Model": cv_name, "Fold": "Std", "F1-Score": float(cv_summary["std_F1-Score"])},
        ])

    for fold in range(n_splits):
        cv_rows.append({
            "Model": "Tuned XGBoost (RandomizedSearchCV)",
            "Fold": fold + 1,
            "F1-Score": float(search.cv_results_[f"split{fold}_test_score"][best_idx]),
        })
    cv_rows.extend([
        {"Model": "Tuned XGBoost (RandomizedSearchCV)", "Fold": "Mean", "F1-Score": float(best_score)},
        {"Model": "Tuned XGBoost (RandomizedSearchCV)", "Fold": "Std", "F1-Score": best_cv_std},
    ])
    run.write_dataframe("tables/cross_validation.csv", pd.DataFrame(cv_rows), index=False)

    # 6. Persist the exact fitted estimator and preprocessor from the search refit.
    print("\n[6/6] Saving Best Model and Artifacts...")
    fitted_fold_preprocessor = best_xgb_sk.named_steps["preprocessor"]
    preprocessor = fitted_fold_preprocessor.preprocessor_
    run.write_object("preprocessor.pkl", preprocessor)
    tuned_xgb = CupidXGBoost(**tuned_xgb_params, n_jobs=-1, random_state=42)
    tuned_xgb.model = best_xgb_sk.named_steps["classifier"]
    run.write_object("best_model.pkl", tuned_xgb)
    print("Saved the RandomizedSearchCV refit model and its fitted fold preprocessor.")

    xgb_opt_summary = threshold_summary["Tuned XGBoost"]
    summary = {
        "best_model": "Tuned XGBoost",
        "best_params": tuned_xgb_params,
        "best_cv_score": float(best_score),
        "best_cv_std": best_cv_std,
        "best_threshold": xgb_opt_summary["optimal_threshold_oof"],
        "evaluation": {
            "model_artifact": "best_model.pkl",
            "preprocessor_artifact": "preprocessor.pkl",
            "test_rows": int(len(y_test)),
            "test_size": 0.2,
            "random_state": 42,
            "scoring": "f1",
            "cv_splits": int(n_splits),
            "tuning_trials": int(n_iter),
            "svm_benchmark_script": "experiments/svm_experiment.py",
        },
        "metrics": {
            key: (None if pd.isna(tuned_metrics[key]) else float(tuned_metrics[key]))
            for key in ("Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC")
        },
        "optimal_threshold_metrics": {
            key: xgb_opt_summary["external_test_optimal"][key]
            for key in ("Threshold", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "LogLoss")
        },
        "threshold_optimization": threshold_summary,
    }
    run.write_json("summary.json", summary)

    run_dir = run.publish({
        "model": [row["Model"] for row in results],
        "model_params": {
            "best_tuned_xgboost": summary["best_params"],
            "tuning_trials": int(n_iter),
            "baseline_models": {
                name: {
                    key: value for key, value in vars(model).items()
                    if key != "model" and not key.startswith("_")
                }
                for name, model in models.items()
            },
        },
        "preprocessing": {
            "implementation": "CupidDataPreprocessor; tuning and OOF threshold use CupidFoldPreprocessor per fold",
            "feature_count": int(X_train.shape[1]),
        },
        "cv": {
            "type": "StratifiedKFold",
            "n_splits": int(n_splits),
            "shuffle": True,
            "random_state": 42,
            "scoring": "f1",
        },
        "metrics": {
            "external_test": results,
            "tuned_xgboost_cv_f1": float(best_score),
            "tuned_xgboost_cv_f1_std": best_cv_std,
            "threshold_optimization": threshold_summary,
            "foldwise_cv": cv_rows,
        },
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "seed": 42,
        "production_artifacts_changed": False,
    })

    print("\nTraining and Evaluation pipeline complete!")
    print(f"Versioned training artifacts published to: {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
