"""Compare classifiers with fold-local preprocessing and corrected CV inference."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pipeline import CupidFoldPreprocessor
from src.evaluation.experiment_tracking import ExperimentRun
from src.evaluation.splitters import make_stratified_kfold
from src.models import (
    CupidDecisionTree,
    CupidLogisticRegression,
    CupidRandomForest,
    CupidXGBoost,
)


def corrected_resampled_t_test(reference_scores, comparison_scores, splits):
    """Nadeau-Bengio corrected one-sided paired test for fold score differences."""
    differences = np.asarray(reference_scores, dtype=float) - np.asarray(comparison_scores, dtype=float)
    if len(differences) < 2:
        raise ValueError("At least two paired folds are required")
    mean_difference = float(np.mean(differences))
    variance = float(np.var(differences, ddof=1))
    test_train_ratio = float(np.mean([len(valid) / len(train) for train, valid in splits]))
    corrected_se = np.sqrt((1.0 / len(differences) + test_train_ratio) * variance)
    if corrected_se == 0:
        statistic = 0.0 if mean_difference == 0 else np.copysign(np.inf, mean_difference)
        p_value = 1.0 if mean_difference <= 0 else 0.0
    else:
        statistic = mean_difference / corrected_se
        p_value = float(student_t.sf(statistic, df=len(differences) - 1))
    return float(statistic), p_value, mean_difference


def holm_bonferroni(p_values):
    """Return Holm-adjusted p-values in their original order."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1:
        raise ValueError("p_values must be a one-dimensional sequence")
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("p_values must contain finite values between 0 and 1")
    if values.size == 0:
        return []

    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    multipliers = values.size - np.arange(values.size)
    sorted_adjusted = np.maximum.accumulate(sorted_values * multipliers)
    adjusted = np.empty_like(sorted_adjusted)
    adjusted[order] = np.minimum(sorted_adjusted, 1.0)
    return adjusted.tolist()


def apply_holm_correction(comparison_rows, alpha=0.05):
    """Annotate comparisons with adjusted p-values and adjusted-alpha decisions."""
    raw_p_values = [row["p_value_raw"] for row in comparison_rows]
    adjusted_p_values = holm_bonferroni(raw_p_values)
    for row, adjusted_p_value in zip(comparison_rows, adjusted_p_values):
        row["p_value_adjusted"] = adjusted_p_value
        row["Significant_at_alpha_0_05"] = bool(adjusted_p_value < alpha)
    return comparison_rows


def run_statistical_comparison():
    print("Cupid Matchmaking: fold-local statistical model comparison")
    data_path = ROOT / "data" / "raw" / "cupid_algorithm_dataset.csv"
    df_raw = pd.read_csv(data_path)
    train_df, holdout_df = train_test_split(
        df_raw,
        test_size=0.2,
        random_state=42,
        stratify=df_raw["compatible"],
    )

    # Keep the original 25,000-row analysis subset, selected before any fit.
    cv_df, _ = train_test_split(
        train_df,
        train_size=min(25000, len(train_df)),
        random_state=42,
        stratify=train_df["compatible"],
    )
    y_cv = cv_df["compatible"].to_numpy()
    X_cv = cv_df.drop(columns="compatible")
    splitter = make_stratified_kfold(n_splits=10, random_state=42)
    splits = list(splitter.split(X_cv, y_cv))

    model_specs = {
        "Logistic Regression": CupidLogisticRegression(max_iter=500, random_state=42),
        "Decision Tree": CupidDecisionTree(max_depth=10, random_state=42),
        "Random Forest": CupidRandomForest(
            n_estimators=80, max_depth=12, n_jobs=-1, random_state=42
        ),
        "XGBoost": CupidXGBoost(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            n_jobs=-1, random_state=42,
        ),
    }

    fold_scores = {}
    fit_times = {}
    for name, wrapper in model_specs.items():
        pipeline = Pipeline([
            ("preprocessor", CupidFoldPreprocessor()),
            ("classifier", wrapper.model),
        ])
        cv_result = cross_validate(
            pipeline,
            X_cv,
            y_cv,
            cv=splits,
            scoring="f1",
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        fold_scores[name] = cv_result["test_score"].astype(float).tolist()
        fit_times[name] = cv_result["fit_time"].astype(float).tolist()
        print(f"{name}: mean CV F1={np.mean(fold_scores[name]):.4f}")

    reference = fold_scores["XGBoost"]
    test_rows = []
    for name in ("Logistic Regression", "Decision Tree", "Random Forest"):
        statistic, p_value, difference = corrected_resampled_t_test(
            reference, fold_scores[name], splits
        )
        test_rows.append({
            "Comparison": f"XGBoost vs {name}",
            "Test_Method": "Nadeau-Bengio corrected resampled t-test (one-sided)",
            "Alternative_Hypothesis": "mean fold F1(XGBoost) > mean fold F1(comparison model)",
            "Difference_Direction": "positive values favor XGBoost",
            "XGBoost_Mean_F1": float(np.mean(reference)),
            "Baseline_Mean_F1": float(np.mean(fold_scores[name])),
            "Mean_Difference": difference,
            "Corrected_t_Statistic": statistic,
            "p_value": p_value,
            "p_value_raw": p_value,
        })
    apply_holm_correction(test_rows, alpha=0.05)
    statistics_table = pd.DataFrame(test_rows)
    fold_table = pd.DataFrame([
        {"Model": name, "Fold": fold + 1, "F1-Score": score,
         "Fit_Seconds": fit_times[name][fold]}
        for name, scores in fold_scores.items()
        for fold, score in enumerate(scores)
    ])

    with ExperimentRun(ROOT, "statistical_model_comparison") as run:
        run.write_dataframe("statistical_tests.csv", statistics_table, index=False)
        run.write_dataframe("fold_scores.csv", fold_table, index=False)

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.boxplot(list(fold_scores.values()), tick_labels=list(fold_scores.keys()))
        ax.set_title("10-fold Stratified CV F1 — fold-local preprocessing")
        ax.set_ylabel("Fold F1-Score")
        ax.grid(True, linestyle="--", alpha=0.5, axis="y")
        fig.tight_layout()
        run.save_figure("model_comparison_cv_boxplot.png", fig, dpi=300, bbox_inches="tight")
        plt.close(fig)

        output_dir = run.publish({
            "model": list(model_specs),
            "model_params": {
                name: {
                    key: value for key, value in vars(wrapper).items()
                    if key != "model" and not key.startswith("_")
                }
                for name, wrapper in model_specs.items()
            },
            "preprocessing": "CupidFoldPreprocessor fitted inside each fold; raw features",
            "cv": {"type": "StratifiedKFold", "n_splits": 10, "shuffle": True,
                   "random_state": 42, "subset_rows": len(cv_df)},
            "metrics": {
                name: {"F1_mean": float(np.mean(scores)), "F1_std": float(np.std(scores))}
                for name, scores in fold_scores.items()
            },
            "train_rows": len(cv_df),
            "test_rows": 0,
            "external_holdout_rows_excluded": len(holdout_df),
            "seed": 42,
            "statistical_test": "Nadeau-Bengio corrected resampled t-test",
            "statistical_inference": {
                "method": "Nadeau-Bengio corrected resampled t-test",
                "alternative_hypothesis": "mean fold F1(XGBoost) > mean fold F1(comparison model)",
                "difference_direction": "Mean_Difference = XGBoost mean fold F1 minus comparison model mean fold F1; positive favors XGBoost.",
                "p_value_adjustment": "Holm-Bonferroni across the three prespecified comparisons",
                "alpha": 0.05,
                "significance_column_uses": "p_value_adjusted",
                "interpretation": "Exploratory evidence only; results are not confirmatory.",
                "comparisons": test_rows,
            },
        })
    print(f"Versioned experiment published to: {output_dir}")
    return output_dir


if __name__ == "__main__":
    run_statistical_comparison()
