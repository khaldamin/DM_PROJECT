import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.abspath('.'))

import joblib
from src.data.preprocessing import CupidDataPreprocessor
from src.data.pipeline import CupidFoldPreprocessor

from src.models import (
    CupidLogisticRegression,
    CupidDecisionTree,
    CupidRandomForest,
    CupidXGBoost,
    CupidSVM
)
from src.evaluation.metrics import evaluate_classification_model, print_evaluation_summary
from src.evaluation.tuning import tune_hyperparameters
from src.evaluation.cross_validation import run_cross_validation
from src.evaluation.splitters import make_stratified_kfold
from src.evaluation.experiment_tracking import ExperimentRun


def main(output_root=None):
    print("==================================================")
    print(" Cupid Matchmaking Model Training & Evaluation")
    print("==================================================")

    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "raw" / "cupid_algorithm_dataset.csv"
    run = ExperimentRun(output_root or project_root, "model_training")

    # 1. Preprocessing & Feature Engineering
    print("\n[1/5] Loading data and performing Feature Engineering...")
    raw_df = pd.read_csv(data_path)
    raw_train_df, raw_test_df = train_test_split(
        raw_df, test_size=0.2, random_state=42, stratify=raw_df['compatible']
    )
    y_train = raw_train_df['compatible'].to_numpy()
    y_test = raw_test_df['compatible'].to_numpy()

    # Fit all final preprocessing statistics on precisely the outer training rows.
    preprocessor = CupidDataPreprocessor(test_size=0.2, random_state=42)
    X_train, _ = preprocessor.fit_transform(raw_train_df)
    X_test = preprocessor.transform(raw_test_df)
    print(f"Preprocessed train shape: {X_train.shape}, test shape: {X_test.shape}")

    # 2. Model Dictionary
    models = {
        "Logistic Regression": CupidLogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": CupidDecisionTree(max_depth=12, min_samples_split=10, random_state=42),
        "Random Forest": CupidRandomForest(n_estimators=100, max_depth=14, n_jobs=-1, random_state=42),
        "XGBoost": CupidXGBoost(n_estimators=150, max_depth=6, learning_rate=0.08, n_jobs=-1, random_state=42),
        "SVM": CupidSVM(C=1.0, kernel='rbf', gamma='scale', probability=True, random_state=42)
    }

    results = []

    # 2. Tune XGBoost on the outer training rows only. Each CV clone fits a
    # fresh preprocessor on that fold's training partition.
    print("\n[2/5] Tuning XGBoost Model Hyperparameters via RandomizedSearchCV...")
    xgb_pipeline = Pipeline([
        ('preprocessor', CupidFoldPreprocessor(target_col='compatible')),
        ('classifier', CupidXGBoost(n_jobs=-1, random_state=42).model)
    ])
    param_grid = {
        'classifier__n_estimators': [100, 150, 200],
        'classifier__max_depth': [4, 6, 8],
        'classifier__learning_rate': [0.03, 0.08, 0.12],
        'classifier__subsample': [0.7, 0.8, 0.9],
        'classifier__colsample_bytree': [0.7, 0.8, 0.9]
    }
    cv_splitter = make_stratified_kfold(n_splits=3, random_state=42)
    
    best_xgb_sk, best_params, best_score, search = tune_hyperparameters(
        estimator=xgb_pipeline,
        param_grid=param_grid,
        X_train=raw_train_df.drop(columns=['compatible']),
        y_train=y_train,
        method='random',
        n_iter=6,
        cv=cv_splitter,
        scoring='f1',
        n_jobs=-1,
        random_state=42,
        return_search=True
    )

    print(f"Best XGBoost Params: {best_params}")
    print(f"Best CV F1-Score: {best_score:.4f}")

    # 3. Train & Evaluate Models on Holdout Test Set
    print("\n[3/5] Evaluating Models on Holdout Test Set...")
    # Evaluate Tuned XGBoost
    # RandomizedSearchCV refits its best pipeline on all outer-training rows.
    # The fitted sklearn pipeline's fold preprocessing and refit are used for
    # evaluation; keep the separately persisted Flask objects in sync below.
    tuned_metrics = evaluate_classification_model(
        best_xgb_sk, raw_test_df.drop(columns=['compatible']), y_test,
        model_name="Tuned XGBoost"
    )
    print_evaluation_summary(tuned_metrics)

    # Compare the four original configurations on the same outer test set.
    for name, model in models.items():
        print(f"   -> Training {name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_classification_model(model, X_test, y_test, model_name=name)
        print_evaluation_summary(metrics)
        results.append({key: metrics[key] for key in
                        ("Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC")})
    results.append({key: tuned_metrics[key] for key in
                    ("Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC")})

    results_df = pd.DataFrame(results)
    run.write_dataframe("tables/model_comparison.csv", results_df, index=False)
    run.write_dataframe("model_comparison.csv", results_df, index=False)
    tuning_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    run.write_dataframe("tables/tuning_results.csv", tuning_df, index=False)

    # 4. Stratified K-Fold Cross-Validation
    print("\n[4/5] Running Stratified K-Fold Cross-Validation...")
    # Save fold-wise F1 scores as true CV results, separate from test metrics.
    cv_rows = []
    for cv_name, cv_model, cv_params in [
        ("Logistic Regression", CupidLogisticRegression, {"max_iter": 1000, "random_state": 42}),
        ("Decision Tree", CupidDecisionTree, {"max_depth": 12, "min_samples_split": 10, "random_state": 42}),
        ("Random Forest", CupidRandomForest, {"n_estimators": 100, "max_depth": 14, "n_jobs": -1, "random_state": 42}),
        ("XGBoost", CupidXGBoost, {"n_estimators": 150, "max_depth": 6, "learning_rate": 0.08, "n_jobs": -1, "random_state": 42}),
    ]:
        cv_summary, cv_scores = run_cross_validation(
            cv_model, cv_params, raw_train_df, n_splits=3, random_state=42,
            raw_data=True, cv=cv_splitter
        )
        for fold, score in enumerate(cv_scores["F1-Score"], start=1):
            cv_rows.append({"Model": cv_name, "Fold": fold, "F1-Score": float(score)})
        cv_rows.extend([
            {"Model": cv_name, "Fold": "Mean", "F1-Score": float(cv_summary["mean_F1-Score"])},
            {"Model": cv_name, "Fold": "Std", "F1-Score": float(cv_summary["std_F1-Score"])},
        ])
    cv_rows.append({"Model": "Tuned XGBoost (RandomizedSearchCV)", "Fold": "Mean", "F1-Score": float(best_score)})
    run.write_dataframe("tables/cross_validation.csv", pd.DataFrame(cv_rows), index=False)

    # 5. Persist the exact fitted estimator and preprocessor from the search refit.
    print("\n[5/5] Saving Best Model and Artifacts...")
    fitted_fold_preprocessor = best_xgb_sk.named_steps["preprocessor"]
    preprocessor = fitted_fold_preprocessor.preprocessor_
    run.write_object("preprocessor.pkl", preprocessor)
    tuned_xgb = CupidXGBoost(
        n_estimators=best_params.get('classifier__n_estimators', 150),
        max_depth=best_params.get('classifier__max_depth', 6),
        learning_rate=best_params.get('classifier__learning_rate', 0.08),
        subsample=best_params.get('classifier__subsample', 0.8),
        colsample_bytree=best_params.get('classifier__colsample_bytree', 0.8),
        n_jobs=-1,
        random_state=42
    )
    tuned_xgb.model = best_xgb_sk.named_steps["classifier"]
    run.write_object("best_model.pkl", tuned_xgb)
    print("Saved the RandomizedSearchCV refit model and its fitted fold preprocessor.")

    summary = {
            "best_model": "Tuned XGBoost",
            "best_params": {key.replace('classifier__', ''): value for key, value in best_params.items()},
            "best_cv_score": float(best_score),
            "evaluation": {
                "model_artifact": "best_model.pkl",
                "preprocessor_artifact": "preprocessor.pkl",
                "test_rows": int(len(y_test)),
                "test_size": 0.2,
                "random_state": 42,
                "scoring": "f1",
            },
            "metrics": {
                key: (None if pd.isna(tuned_metrics[key]) else float(tuned_metrics[key]))
                for key in ("Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC")
            }
        }
    run.write_json("summary.json", summary)

    run_dir = run.publish({
        "model": [row["Model"] for row in results],
        "model_params": {
            "best_tuned_xgboost": summary["best_params"],
            "tuning_trials": 6,
            "baseline_models": {
                name: {
                    key: value for key, value in vars(model).items()
                    if key != "model" and not key.startswith("_")
                }
                for name, model in models.items()
            },
        },
        "preprocessing": {
            "implementation": "CupidDataPreprocessor; tuning uses CupidFoldPreprocessor per fold",
            "feature_count": int(X_train.shape[1]),
        },
        "cv": {"type": "StratifiedKFold", "n_splits": 3, "shuffle": True,
               "random_state": 42, "scoring": "f1"},
        "metrics": {
            "external_test": results,
            "tuned_xgboost_cv_f1": float(best_score),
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
