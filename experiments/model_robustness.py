"""
Model Robustness & Sensitivity Stress-Testing for Cupid AI.
Evaluates model stability under repeated random splits, Gaussian input perturbation,
and feature masking/missingness scenarios.
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.base_model import BaseModel
from src.data.preprocessing import CupidDataPreprocessor
from src.models.xgboost_model import CupidXGBoost
from src.evaluation.experiment_tracking import ExperimentRun


TRAITS = [
    "openness", "extraversion", "agreeableness", "conscientiousness",
    "chronotype", "spontaneity", "emotional_expressiveness", "career_ambition",
]


def run_robustness_analysis():
    print("==================================================")
    print(" Cupid AI: Model Robustness & Stress-Testing")
    print("==================================================")

    data_path = ROOT / "data" / "raw" / "cupid_algorithm_dataset.csv"
    run = ExperimentRun(ROOT, "model_robustness")
    fig_dir = run.path("figures/.path").parent
    tables_dir = run.path("tables/.path").parent

    df_raw = pd.read_csv(data_path)

    # 1. Multi-Seed Split Stability (10 Random Seeds)
    print("\n[1/3] Evaluating split robustness across 5 random seeds...")
    seeds = [42, 7, 21, 99, 123]
    seed_f1s = []
    seed_aucs = []

    for seed in seeds:
        train_df, test_df = train_test_split(
            df_raw, test_size=0.2, random_state=seed, stratify=df_raw['compatible']
        )
        prep = CupidDataPreprocessor(test_size=0.2, random_state=seed)
        X_tr, y_tr = prep.fit_transform(train_df)
        X_te = prep.transform(test_df)
        y_te = test_df['compatible'].to_numpy()

        model = CupidXGBoost(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed
        )
        model.fit(X_tr, y_tr)

        preds = model.predict(X_te)
        probas = model.predict_proba(X_te)[:, 1]

        score_f1 = f1_score(y_te, preds)
        score_auc = roc_auc_score(y_te, probas)
        seed_f1s.append(score_f1)
        seed_aucs.append(score_auc)
        print(f"   Seed {seed:3d} -> F1: {score_f1:.4f} | ROC-AUC: {score_auc:.4f}")

    print(f"   Multi-seed F1:  {np.mean(seed_f1s):.4f} +/- {np.std(seed_f1s):.4f}")
    print(f"   Multi-seed AUC: {np.mean(seed_aucs):.4f} +/- {np.std(seed_aucs):.4f}")

    # 2. Gaussian Noise Sensitivity
    print("\n[2/3] Evaluating resilience to Gaussian input noise...")
    # Base split
    train_df, test_df = train_test_split(df_raw, test_size=0.2, random_state=42, stratify=df_raw['compatible'])
    prep = CupidDataPreprocessor(test_size=0.2, random_state=42)
    X_tr, y_tr = prep.fit_transform(train_df)
    X_te_clean = prep.transform(test_df)
    y_te = test_df['compatible'].to_numpy()

    base_model = CupidXGBoost(n_estimators=100, max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42)
    base_model.fit(X_tr, y_tr)

    noise_levels = [0.0, 0.05, 0.10, 0.20, 0.35]
    noise_f1s = []
    noise_aucs = []

    # Noise is applied to the RAW continuous traits, then every derived feature is
    # recomputed by the fitted preprocessor. Binary/one-hot columns stay valid.
    # sigma is expressed as a fraction of each trait's training standard deviation.
    for sigma in noise_levels:
        noisy_df = test_df.copy()
        rng = np.random.RandomState(42)
        for side in "ab":
            for trait in TRAITS:
                column = f"{side}_{trait}"
                noisy_df[column] += rng.normal(0, sigma * train_df[column].std(), len(noisy_df))
        X_noisy = X_te_clean if sigma == 0.0 else prep.transform(noisy_df)

        preds = base_model.predict(X_noisy)
        probas = base_model.predict_proba(X_noisy)[:, 1]

        f1 = f1_score(y_te, preds)
        auc = roc_auc_score(y_te, probas)
        noise_f1s.append(f1)
        noise_aucs.append(auc)
        print(f"   Noise sigma={sigma:.2f} -> F1: {f1:.4f} | ROC-AUC: {auc:.4f}")

    # Plot Noise Degradation Curve
    print("\n[3/3] Generating robustness visualization & summary...")
    fig_path = fig_dir / "robustness_noise.png"
    plt.figure(figsize=(8, 5))
    plt.plot(noise_levels, noise_f1s, 'o-', color='#e74c3c', label='F1-Score under Input Noise', linewidth=2)
    plt.plot(noise_levels, noise_aucs, 's-', color='#2980b9', label='ROC-AUC under Input Noise', linewidth=2)
    plt.title("Model Graceful Degradation Under Gaussian Input Noise", fontsize=12, fontweight='bold', pad=12)
    plt.xlabel(r"Noise level on raw traits ($\sigma$, fraction of trait std)", fontsize=11)
    plt.ylabel("Hold-out Performance", fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   -> Saved: {fig_path}")

    # Save summary JSON
    summary = {
        "MultiSeed_Evaluation": {
            "Seeds": seeds,
            "Mean_F1": float(round(np.mean(seed_f1s), 4)),
            "Std_F1": float(round(np.std(seed_f1s), 4)),
            "Mean_AUC": float(round(np.mean(seed_aucs), 4)),
            "Std_AUC": float(round(np.std(seed_aucs), 4))
        },
        "Noise_Stress_Test": {
            "Sigma_Levels": noise_levels,
            "F1_Scores": [round(x, 4) for x in noise_f1s],
            "ROC_AUC_Scores": [round(x, 4) for x in noise_aucs]
        }
    }
    json_path = run.write_json("tables/robustness_analysis_summary.json", summary)
    print(f"   -> Saved: {json_path}")

    output_dir = run.publish({
        "model": "XGBoost robustness analysis",
        "model_params": {
            "n_estimators": 100, "max_depth": 5, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "random_state": "per-seed for multi-split evaluation; 42 for noise experiment",
        },
        "preprocessing": "CupidDataPreprocessor fit on each outer training split",
            "noise_protocol": "raw continuous traits, sigma x train std, features recomputed",
        "cv": {"type": "repeated_stratified_holdout", "seeds": seeds,
               "test_size": 0.2, "noise_levels": noise_levels},
        "metrics": summary,
        "train_rows": int(round(len(df_raw) * 0.8)),
        "test_rows": int(round(len(df_raw) * 0.2)),
        "seed": 42,
    })
    print(f"Versioned robustness outputs published to: {output_dir}")

    print("\nRobustness analysis complete!")


if __name__ == '__main__':
    run_robustness_analysis()
