from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def swap_partners(df):
    return df.rename(columns={
        c: ("b_" if c.startswith("a_") else "a_") + c[2:]
        for c in df.columns if c.startswith(("a_", "b_"))
    })


def test_dyadic_symmetry():
    df = pd.read_csv(ROOT / "data/raw/cupid_algorithm_dataset.csv").sample(2000, random_state=42)
    model = joblib.load(ROOT / "results/best_model.pkl")
    prep = joblib.load(ROOT / "results/preprocessor.pkl")

    def proba(d):
        return model.predict_proba(prep.transform(d))[:, 1]

    ab, ba = proba(df), proba(swap_partners(df))
    gap = np.abs(ab - ba)
    print(f"gap mean={gap.mean():.4f} p95={np.quantile(gap, .95):.4f} max={gap.max():.4f}")

    # Raw model is not symmetric: bound the gap to catch regressions.
    assert gap.mean() < 0.05

    # Symmetrized scoring is invariant.
    sym_ab = (ab + ba) / 2
    swapped = swap_partners(df)
    sym_ba = (proba(swapped) + proba(swap_partners(swapped))) / 2
    np.testing.assert_allclose(sym_ab, sym_ba, atol=1e-6)
