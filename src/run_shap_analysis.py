"""
Script to compute SHAP Global & Local Figures.
"""

import os
import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.evaluation.shap_explainer import CupidExplainer
from src.evaluation.experiment_tracking import ExperimentRun

def run_shap_generation():
    print("=" * 65)
    print("  GENERATING SHAP EXPLAINABILITY FIGURES (GLOBAL & LOCAL)")
    print("=" * 65)

    data_path = ROOT / "data" / "raw" / "cupid_algorithm_dataset.csv"
    df = pd.read_csv(data_path)
    run = ExperimentRun(ROOT, "shap_analysis")
    figures_dir = run.path("figures/.path").parent

    explainer = CupidExplainer()

    # Preprocess a sample of 200 pairs for global SHAP summary
    print("[1/2] Computing Global SHAP Summary Plot...")
    sample_df = df.drop(columns=['compatible', 'pair_id', 'compatibility_score', 'relationship_longevity_months'], errors='ignore').iloc[:200]
    X_sample = explainer.preprocessor.transform(sample_df)

    global_fig = explainer.explain_global(
        X_sample, output_path=str(figures_dir / "shap_summary.png")
    )
    print(f"-> Saved Global SHAP Summary to {global_fig}")

    # Local waterfall explanation for a specific couple
    print("[2/2] Computing Local SHAP Waterfall Explanation for Sample Profile Pair...")
    pair_df = df.iloc[[0]]
    local_explanation = explainer.explain_local_instance(
        pair_df, output_path=str(figures_dir / "shap_waterfall.png")
    )
    print(f"-> Saved Local SHAP Waterfall to {local_explanation['waterfall_plot']}")
    print("Top local feature drivers:")
    for driver in local_explanation['top_drivers']:
        print(f"  * {driver['feature']}: {driver['shap_value']} ({driver['impact']})")

    summary_path = ROOT / "results" / "summary.json"
    model_params = None
    if summary_path.is_file():
        with summary_path.open(encoding="utf-8") as stream:
            summary = json.load(stream)
        model_params = summary.get("best_params") if isinstance(summary, dict) else None
    output_dir = run.publish({
        "model": "Saved production model (SHAP explanations)",
        "model_params": model_params,
        "preprocessing": "Saved production preprocessor",
        "cv": {"type": "not_applicable", "reason": "post-hoc model explanation"},
        "metrics": {"global_sample_rows": len(sample_df),
                    "local_top_drivers": local_explanation["top_drivers"]},
        "train_rows": 0,
        "test_rows": len(sample_df),
        "seed": 42,
    })
    print(f"Versioned SHAP outputs published to: {output_dir}")

    print("\nSHAP explainability figures generated successfully!")

if __name__ == "__main__":
    run_shap_generation()

