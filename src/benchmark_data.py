"""Shared loading and provenance labels for the Flask model benchmark."""

import json
from pathlib import Path

import pandas as pd


REQUIRED_COMPARISON_COLUMNS = {
    "Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"
}


def project_root() -> Path:
    """Return the repository root, independent of the process working directory."""
    return Path(__file__).resolve().parents[1]


def load_benchmark_summary(root=None):
    """Load and validate only the canonical summary JSON."""
    root = Path(root) if root is not None else project_root()
    summary_path = root / "results" / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Required benchmark summary unavailable: {summary_path}")

    with summary_path.open(encoding="utf-8") as summary_file:
        summary = json.load(summary_file)
    if (
        not isinstance(summary, dict)
        or not summary.get("best_model")
        or not isinstance(summary.get("metrics"), dict)
    ):
        raise ValueError(f"{summary_path} must define best_model and metrics")
    return summary


def load_benchmark_data(root=None):
    """Load the canonical comparison CSV and summary JSON, or raise a useful error."""
    root = Path(root) if root is not None else project_root()
    comparison_path = root / "results" / "model_comparison.csv"
    if not comparison_path.is_file():
        raise FileNotFoundError(f"Required benchmark comparison unavailable: {comparison_path}")

    comparison = pd.read_csv(comparison_path)
    missing_columns = sorted(REQUIRED_COMPARISON_COLUMNS - set(comparison.columns))
    if missing_columns:
        raise ValueError(
            f"{comparison_path} is missing required columns: {', '.join(missing_columns)}"
        )
    summary = load_benchmark_summary(root)
    best_model = summary["best_model"]

    models = comparison.to_dict(orient="records")
    for model in models:
        independently_verified = model["Model"] == best_model
        model["independently_re_evaluated"] = independently_verified
        model["verification_status"] = (
            "Réévalué depuis le modèle sauvegardé"
            if independently_verified
            else "Valeur enregistrée ; non réévaluée indépendamment"
        )
    return models, summary
