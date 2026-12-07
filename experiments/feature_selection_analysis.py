"""Feature-count selection using inner CV and a once-only external test."""

from pathlib import Path
import sys
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pipeline import CupidFoldPreprocessor
from src.data.preprocessing import CupidDataPreprocessor
from src.evaluation.experiment_tracking import ExperimentRun
from src.evaluation.splitters import make_stratified_kfold
from src.models.xgboost_model import CupidXGBoost


def make_feature_selection_pipeline(estimator):
    return Pipeline([
        ("preprocessor", CupidFoldPreprocessor()),
        ("selector", SelectKBest(score_func=f_classif)),
        ("classifier", estimator),
    ])


def select_feature_count(X_train, y_train, estimator, cv, candidates=None, n_jobs=-1):
    """Choose k using training data only; the function accepts no test inputs."""
    if candidates is None:
        candidates = [5, 10, 15, 20, 30, "all"]
    search = GridSearchCV(
        make_feature_selection_pipeline(clone(estimator)),
        param_grid={"selector__k": list(candidates)},
        scoring={"F1": "f1", "ROC-AUC": "roc_auc"},
        refit=False,
        cv=cv,
        n_jobs=n_jobs,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(X_train, y_train)
    return search


def _descriptive_rankings(train_df):
    """Produce training-only rankings for description; they do not select k."""
    preprocessor = CupidDataPreprocessor()
    X_train, y_train = preprocessor.fit_transform(train_df)
    f_selector = SelectKBest(score_func=f_classif, k="all").fit(X_train, y_train)
    f_scores = np.nan_to_num(f_selector.scores_, nan=0.0, posinf=0.0, neginf=0.0)
    mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
    l1_model = LogisticRegression(
        penalty="l1", solver="liblinear", C=0.1, random_state=42, max_iter=1000
    ).fit(X_train, y_train)
    ranking = pd.DataFrame({
        "Feature": preprocessor.feature_names,
        "ANOVA_F_Score": f_scores,
        "Mutual_Information": mi_scores,
        "L1_Absolute_Coeff": np.abs(l1_model.coef_[0]),
    }).sort_values("ANOVA_F_Score", ascending=False)
    return ranking, len(preprocessor.feature_names)


def run_feature_selection():
    df_raw = pd.read_csv(ROOT / "data" / "raw" / "cupid_algorithm_dataset.csv")
    train_df, test_df = train_test_split(
        df_raw,
        test_size=0.2,
        random_state=42,
        stratify=df_raw["compatible"],
    )
    X_train = train_df.drop(columns="compatible")
    y_train = train_df["compatible"].to_numpy()
    X_test = test_df.drop(columns="compatible")
    y_test = test_df["compatible"].to_numpy()

    ranking, feature_count = _descriptive_rankings(train_df)
    candidates = [5, 10, 15, 20, 30, "all"]
    if feature_count < 30:
        candidates = sorted({min(value, feature_count) for value in candidates if value != "all"}) + ["all"]

    n_splits = 3
    seed = 42
    cv = make_stratified_kfold(n_splits=n_splits, random_state=seed)
    base_estimator = CupidXGBoost(
        n_estimators=100, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed,
    ).model
    search_started = perf_counter()
    search = select_feature_count(
        X_train, y_train, base_estimator, cv=cv, candidates=candidates, n_jobs=-1
    )
    search_seconds = perf_counter() - search_started

    # Explicit final refit on the full outer training split; test is not passed to selection.
    best_index = int(np.nanargmax(search.cv_results_["mean_test_F1"]))
    best_params = search.cv_results_["params"][best_index]
    best_cv_f1 = float(search.cv_results_["mean_test_F1"][best_index])
    final_pipeline = clone(search.estimator).set_params(**best_params)
    fit_started = perf_counter()
    final_pipeline.fit(X_train, y_train)
    final_fit_seconds = perf_counter() - fit_started
    selected_count = int(final_pipeline.named_steps["selector"].get_support().sum())

    prediction_started = perf_counter()
    y_pred = final_pipeline.predict(X_test)
    y_score = final_pipeline.predict_proba(X_test)[:, 1]
    prediction_seconds = perf_counter() - prediction_started
    final_metrics = {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_test, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, y_score)),
        "Selected_Feature_Count": selected_count,
        "Final_Train_Seconds": final_fit_seconds,
        "Test_Prediction_Seconds": prediction_seconds,
        "Selection_Search_Seconds": search_seconds,
    }

    cv_results = pd.DataFrame(search.cv_results_)
    cv_results = cv_results[[
        "param_selector__k", "mean_test_F1", "std_test_F1", "rank_test_F1",
        "mean_test_ROC-AUC", "std_test_ROC-AUC", "mean_fit_time",
    ]].copy()
    cv_results["param_selector__k"] = cv_results["param_selector__k"].astype(str)

    fig, ax = plt.subplots(figsize=(9, 5))
    labels = cv_results["param_selector__k"].tolist()
    ax.plot(labels, cv_results["mean_test_F1"], "o-", label="Inner CV F1")
    ax.plot(labels, cv_results["mean_test_ROC-AUC"], "s-", label="Inner CV ROC-AUC")
    ax.axvline(labels.index(str(best_params["selector__k"])), color="#c0392b",
               linestyle="--", alpha=0.7, label=f"Selected k={best_params['selector__k']}")
    ax.set_title("Feature-count selection by inner CV (test set excluded)")
    ax.set_xlabel("Number of selected features (all = full fold feature set)")
    ax.set_ylabel("Cross-validation score")
    ax.set_ylim(0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()
    fig.tight_layout()

    with ExperimentRun(ROOT, "feature_selection") as run:
        run.write_dataframe("training_feature_rankings.csv", ranking, index=False)
        run.write_dataframe("feature_count_cv.csv", cv_results, index=False)
        run.write_dataframe("external_test_metrics.csv", pd.DataFrame([final_metrics]), index=False)
        run.save_figure("feature_count_cv.png", fig, dpi=300, bbox_inches="tight")
        plt.close(fig)
        output_dir = run.publish({
            "model": "XGBoost with SelectKBest(f_classif)",
            "model_params": {
                "n_estimators": 100, "max_depth": 5, "learning_rate": 0.1,
                "subsample": 0.8, "colsample_bytree": 0.8,
                "selected_k": best_params["selector__k"],
            },
            "preprocessing": "CupidFoldPreprocessor and SelectKBest fitted inside each CV fold",
            "cv": {"type": "StratifiedKFold", "n_splits": n_splits,
                   "shuffle": True, "random_state": seed,
                   "scoring": {"refit": "F1", "also_reported": "ROC-AUC"},
                   "k_candidates": candidates},
            "metrics": {
                "best_inner_cv_f1": best_cv_f1,
                "external_test": final_metrics,
            },
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "seed": seed,
            "feature_count_selection": "Chosen using inner CV only; external holdout evaluated once after selection.",
        })
    print(f"Selected k={best_params['selector__k']} by inner CV; test F1={final_metrics['F1-Score']:.4f}")
    print(f"Versioned feature-selection experiment published to: {output_dir}")
    return output_dir


if __name__ == "__main__":
    run_feature_selection()
