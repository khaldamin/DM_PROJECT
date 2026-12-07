"""Learning curves with fold-local preprocessing and auditable sample counts."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pipeline import CupidFoldPreprocessor
from src.evaluation.experiment_tracking import ExperimentRun
from src.evaluation.splitters import make_stratified_kfold
from src.models.xgboost_model import CupidXGBoost


def _stratified_subset_indices(train_indices, y, fraction, random_state):
    train_indices = np.asarray(train_indices, dtype=int)
    if fraction >= 1:
        return train_indices.copy()
    requested = max(2 * len(np.unique(y[train_indices])), int(np.floor(fraction * len(train_indices))))
    requested = min(requested, len(train_indices))
    if requested == len(train_indices):
        return train_indices.copy()
    selected, _ = train_test_split(
        train_indices,
        train_size=requested,
        random_state=random_state,
        stratify=y[train_indices],
    )
    return np.asarray(selected, dtype=int)


def compute_cv_learning_curve(X, y, estimator_factory, train_sizes=None, n_splits=3, random_state=42):
    """Evaluate fresh preprocessing/model fits for each fold and training fraction."""
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 8)
    train_sizes = np.asarray(train_sizes, dtype=float)
    if np.any((train_sizes <= 0) | (train_sizes > 1)):
        raise ValueError("train_sizes must be fractions in the interval (0, 1]")

    y = np.asarray(y)
    splitter = make_stratified_kfold(n_splits=n_splits, random_state=random_state)
    splits = list(splitter.split(X, y))
    rows = []
    for fraction in train_sizes:
        train_f1, validation_f1, used_counts = [], [], []
        for fold, (train_idx, validation_idx) in enumerate(splits):
            subset_idx = _stratified_subset_indices(
                train_idx, y, fraction, random_state + fold
            )
            pipeline = Pipeline([
                ("preprocessor", CupidFoldPreprocessor()),
                ("classifier", estimator_factory()),
            ])
            pipeline.fit(X.iloc[subset_idx], y[subset_idx])
            train_prediction = pipeline.predict(X.iloc[subset_idx])
            validation_prediction = pipeline.predict(X.iloc[validation_idx])
            train_f1.append(f1_score(y[subset_idx], train_prediction, zero_division=0))
            validation_f1.append(f1_score(y[validation_idx], validation_prediction, zero_division=0))
            used_counts.append(len(subset_idx))
        rows.append({
            "Fraction_of_Fold_Train": float(fraction),
            "Training_Samples_Mean": float(np.mean(used_counts)),
            "Training_Samples_Min": int(np.min(used_counts)),
            "Training_Samples_Max": int(np.max(used_counts)),
            "Train_F1_Mean": float(np.mean(train_f1)),
            "Train_F1_Std": float(np.std(train_f1)),
            "Val_F1_Mean": float(np.mean(validation_f1)),
            "Val_F1_Std": float(np.std(validation_f1)),
        })
    return pd.DataFrame(rows)


def compute_learning_curves():
    data_path = ROOT / "data" / "raw" / "cupid_algorithm_dataset.csv"
    df_raw = pd.read_csv(data_path)
    train_df, holdout_df = train_test_split(
        df_raw,
        test_size=0.2,
        random_state=42,
        stratify=df_raw["compatible"],
    )
    X_train = train_df.drop(columns="compatible")
    y_train = train_df["compatible"].to_numpy()
    train_sizes = np.linspace(0.1, 1.0, 8)
    n_splits = 3

    results = compute_cv_learning_curve(
        X_train,
        y_train,
        estimator_factory=lambda: CupidXGBoost(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42,
        ).model,
        train_sizes=train_sizes,
        n_splits=n_splits,
        random_state=42,
    )

    x = results["Training_Samples_Mean"].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, results["Train_F1_Mean"], "o-", color="#e74c3c", label="Fold training F1")
    ax.fill_between(
        x,
        results["Train_F1_Mean"] - results["Train_F1_Std"],
        results["Train_F1_Mean"] + results["Train_F1_Std"],
        alpha=0.15,
        color="#e74c3c",
    )
    ax.plot(x, results["Val_F1_Mean"], "s-", color="#2ecc71", label="Fold validation F1")
    ax.fill_between(
        x,
        results["Val_F1_Mean"] - results["Val_F1_Std"],
        results["Val_F1_Mean"] + results["Val_F1_Std"],
        alpha=0.15,
        color="#2ecc71",
    )
    ax.set_title("XGBoost Learning Curve — fold-local preprocessing")
    ax.set_xlabel("Training rows per fold (mean actually used)")
    ax.set_ylabel("F1-score")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout()

    with ExperimentRun(ROOT, "learning_curves") as run:
        run.write_dataframe("learning_curves.csv", results, index=False)
        run.save_figure("learning_curve_xgboost.png", fig, dpi=300, bbox_inches="tight")
        plt.close(fig)
        output_dir = run.publish({
            "model": "XGBoost",
            "model_params": {
                "n_estimators": 100, "max_depth": 5, "learning_rate": 0.1,
                "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42,
            },
            "preprocessing": "CupidFoldPreprocessor fitted separately for every fold and fraction",
            "cv": {"type": "StratifiedKFold", "n_splits": n_splits,
                   "shuffle": True, "random_state": 42,
                   "fractions_of_fold_train": train_sizes.tolist()},
            "metrics": {
                "max_fraction_train_f1": float(results.iloc[-1]["Train_F1_Mean"]),
                "max_fraction_validation_f1": float(results.iloc[-1]["Val_F1_Mean"]),
                "actual_training_sample_counts": results[[
                    "Training_Samples_Mean", "Training_Samples_Min", "Training_Samples_Max"
                ]].to_dict(orient="records"),
            },
            "train_rows": len(train_df),
            "test_rows": len(holdout_df),
            "external_test_evaluated": False,
            "seed": 42,
        })
    print(f"Versioned learning-curve experiment published to: {output_dir}")
    return output_dir


if __name__ == "__main__":
    compute_learning_curves()
