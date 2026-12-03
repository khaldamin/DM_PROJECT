"""Generate only missing figures from existing, validated project results.

This module never trains or tunes models and never writes result tables. The
canonical comparison inputs are ``results/model_comparison.csv`` and
``results/summary.json``. Existing figures and all result files are preserved.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, auc, roc_curve


COMPARISON_COLUMNS = {
    "Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"
}
PREDICTION_COLUMNS = {"y_true", "y_proba", "y_pred"}
TUNING_COLUMNS = {"mean_test_score", "std_test_score", "rank_test_score", "params"}
CANONICAL_COMPARISON = Path("results") / "model_comparison.csv"
CANONICAL_SUMMARY = Path("results") / "summary.json"
TUNING_RESULTS = Path("results") / "tables" / "tuning_results.csv"


def _warn(message):
    print(f"[WARNING] {message}")


def _read_model_comparison(root):
    path = root / CANONICAL_COMPARISON
    if not path.is_file():
        raise FileNotFoundError(f"Fichier canonique absent : {path}")

    comparison = pd.read_csv(path)
    missing = sorted(COMPARISON_COLUMNS - set(comparison.columns))
    if missing:
        raise ValueError(f"Colonnes requises absentes : {', '.join(missing)}")
    if comparison.empty or comparison["Model"].isna().any():
        raise ValueError("Le tableau de comparaison est vide ou contient des modèles sans nom.")
    if comparison["Model"].duplicated().any():
        raise ValueError("Le tableau de comparaison contient des modèles en double.")

    metrics = comparison[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].apply(
        pd.to_numeric, errors="coerce"
    )
    values = metrics.to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Les métriques doivent être finies et comprises entre 0 et 1.")
    comparison[metrics.columns] = metrics
    return comparison


def _read_best_model(root, comparison):
    path = root / CANONICAL_SUMMARY
    if not path.is_file():
        _warn(f"Résumé canonique absent ({path}); aucun modèle ne sera mis en évidence.")
        return None
    try:
        with path.open(encoding="utf-8") as summary_file:
            summary = json.load(summary_file)
        best_model = summary.get("best_model") if isinstance(summary, dict) else None
        if not isinstance(best_model, str) or best_model not in set(comparison["Model"]):
            raise ValueError("best_model absent ou non présent dans le CSV canonique.")
        return best_model
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        _warn(f"Résumé canonique incompatible ({exc}); aucun modèle ne sera mis en évidence.")
        return None


def _read_saved_predictions(root):
    path = root / "results" / "tables" / "logistic_regression_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Prédictions enregistrées absentes : {path}")
    predictions = pd.read_csv(path)
    missing = sorted(PREDICTION_COLUMNS - set(predictions.columns))
    if missing:
        raise ValueError(f"Colonnes de prédiction absentes : {', '.join(missing)}")

    numeric = predictions[["y_true", "y_proba", "y_pred"]].apply(
        pd.to_numeric, errors="coerce"
    )
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Les prédictions enregistrées contiennent des valeurs non finies.")
    if not set(numeric["y_true"].unique()).issubset({0, 1}):
        raise ValueError("y_true doit contenir uniquement les classes 0 et 1.")
    if not set(numeric["y_pred"].unique()).issubset({0, 1}):
        raise ValueError("y_pred doit contenir uniquement les classes 0 et 1.")
    if ((numeric["y_proba"] < 0) | (numeric["y_proba"] > 1)).any():
        raise ValueError("y_proba doit être comprise entre 0 et 1.")
    return numeric


def _save_only_if_missing(fig, path):
    if path.exists():
        print(f"[SKIP] Figure existante préservée : {path}")
        plt.close(fig)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[OK] Figure créée : {path}")
    return True


def _generate_comparison_figure(root, figures_dir):
    path = figures_dir / "model_comparison.png"
    if path.exists():
        print(f"[SKIP] Figure existante préservée : {path}")
        return
    try:
        comparison = _read_model_comparison(root)
        best_model = _read_best_model(root, comparison)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        _warn(f"Figure de comparaison ignorée : {exc}")
        return

    names = comparison["Model"].astype(str).tolist()
    scores = {
        "Accuracy": comparison["Accuracy"].to_numpy(),
        "F1-Score": comparison["F1-Score"].to_numpy(),
        "ROC-AUC": comparison["ROC-AUC"].to_numpy(),
    }
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))
    for offset, (metric, color) in zip(
        (-width, 0, width),
        (("Accuracy", "#4C72B0"), ("F1-Score", "#DD8452"), ("ROC-AUC", "#55A868")),
    ):
        bars = ax.bar(x + offset, scores[metric], width, label=metric, color=color, alpha=0.9)
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8,
            )

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    title = "Model Comparison — Accuracy, F1-Score, ROC-AUC"
    if best_model:
        title += f" (best: {best_model})"
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    _save_only_if_missing(fig, path)


def _generate_prediction_figures(root, figures_dir):
    confusion_path = figures_dir / "confusion_matrix.png"
    roc_path = figures_dir / "roc_curve.png"
    needs_confusion = not confusion_path.exists()
    needs_roc = not roc_path.exists()
    if not needs_confusion:
        print(f"[SKIP] Figure existante préservée : {confusion_path}")
    if not needs_roc:
        print(f"[SKIP] Figure existante préservée : {roc_path}")
    if not needs_confusion and not needs_roc:
        return

    try:
        predictions = _read_saved_predictions(root)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        if needs_confusion:
            _warn(f"Matrice de confusion ignorée : {exc}")
        if needs_roc:
            _warn(f"Courbe ROC ignorée : {exc}")
        return

    if needs_confusion:
        matrix = pd.crosstab(
            predictions["y_true"], predictions["y_pred"],
        ).reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Not Compatible", "Compatible"],
        ).plot(ax=ax, cmap="Blues", colorbar=True)
        ax.set_title("Confusion Matrix — Logistic Regression", fontsize=14, fontweight="bold")
        fig.tight_layout()
        _save_only_if_missing(fig, confusion_path)

    if needs_roc:
        if predictions["y_true"].nunique() != 2:
            _warn("Courbe ROC ignorée : y_true doit contenir les deux classes.")
            return
        fpr, tpr, _ = roc_curve(predictions["y_true"], predictions["y_proba"])
        score = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, lw=2, color="#4C72B0", label=f"Logistic Regression (AUC = {score:.4f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random classifier")
        ax.set(xlim=(-0.01, 1.0), ylim=(0.0, 1.02), xlabel="False Positive Rate", ylabel="True Positive Rate")
        ax.set_title("ROC Curve — Logistic Regression", fontsize=14, fontweight="bold", pad=12)
        ax.legend(loc="lower right")
        ax.grid(linestyle="--", alpha=0.4)
        fig.tight_layout()
        _save_only_if_missing(fig, roc_path)


def _generate_feature_importance(root, figures_dir):
    path = figures_dir / "feature_importance.png"
    if path.exists():
        print(f"[SKIP] Figure existante préservée : {path}")
        return
    model_path = root / "results" / "best_model.pkl"
    preprocessor_path = root / "results" / "preprocessor.pkl"
    if not model_path.is_file() or not preprocessor_path.is_file():
        _warn("Importance des caractéristiques ignorée : modèle ou préprocesseur sauvegardé absent.")
        return

    try:
        import joblib

        model_wrapper = joblib.load(model_path)
        preprocessor = joblib.load(preprocessor_path)
        estimator = getattr(model_wrapper, "model", model_wrapper)
        importance = np.asarray(estimator.feature_importances_, dtype=float)
        feature_names = list(preprocessor.feature_names)
        if len(importance) != len(feature_names) or not np.isfinite(importance).all():
            raise ValueError("Importances et noms de caractéristiques incompatibles.")
    except Exception as exc:
        _warn(f"Importance des caractéristiques ignorée : artefacts incompatibles ({exc}).")
        return

    top_indices = np.argsort(importance)[-20:]
    top_values = importance[top_indices]
    top_names = [feature_names[index] for index in top_indices]
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.viridis_r(np.linspace(0.2, 0.9, len(top_names)))
    ax.barh(top_names, top_values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Feature importance")
    ax.set_title("Feature Importance — Saved Tuned XGBoost (Top 20)", fontsize=14, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.tight_layout()
    _save_only_if_missing(fig, path)


def _report_tuning_status(root):
    path = root / TUNING_RESULTS
    if not path.is_file():
        _warn("Aucun résultat de tuning disponible; aucun tableau de remplacement ne sera créé.")
        return
    try:
        tuning = pd.read_csv(path)
        missing = sorted(TUNING_COLUMNS - set(tuning.columns))
        if tuning.empty or missing:
            details = f"colonnes absentes: {', '.join(missing)}" if missing else "données invalides"
            _warn(f"Résultats de tuning incompatibles ({details}); fichier laissé inchangé.")
            return
        scores = pd.to_numeric(tuning["mean_test_score"], errors="coerce")
        if scores.isna().any() or not np.isfinite(scores.to_numpy()).all():
            _warn("Résultats de tuning incompatibles (scores invalides); fichier laissé inchangé.")
            return
        print("[WARNING] Le fichier de tuning existant est laissé inchangé; sa provenance n'est pas vérifiée ici.")
    except (OSError, pd.errors.ParserError, ValueError) as exc:
        _warn(f"Résultats de tuning illisibles ({exc}); fichier laissé inchangé.")


def generate_missing_figures(root=None):
    """Create missing figures only, using persisted results without retraining."""
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parent
    figures_dir = root / "results" / "figures"
    print("Generating missing figures from existing results; no training or tuning is run.")
    _report_tuning_status(root)
    _generate_comparison_figure(root, figures_dir)
    _generate_prediction_figures(root, figures_dir)
    _generate_feature_importance(root, figures_dir)


if __name__ == "__main__":
    generate_missing_figures()
