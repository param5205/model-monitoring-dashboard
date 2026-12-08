"""
drift_detection.py
------------------
Performs data drift detection between reference and current datasets using
the two-sample Kolmogorov-Smirnov (KS) test for each numerical feature.
"""

import os
import pandas as pd
from scipy.stats import ks_2samp

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ALPHA = 0.05  # significance level

FEATURE_COLS = [
    "age", "income", "credit_score", "loan_amount",
    "employment_years", "num_accounts", "delinquencies",
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load reference and current datasets."""
    ref_path = os.path.join(DATA_DIR, "reference_data.csv")
    cur_path = os.path.join(DATA_DIR, "current_data.csv")
    ref_df = pd.read_csv(ref_path)
    cur_df = pd.read_csv(cur_path)
    return ref_df, cur_df


def detect_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> pd.DataFrame:
    """
    Run KS test for each feature and return a drift summary DataFrame.
    A feature is flagged as drifted if p-value < ALPHA.
    """
    results = []
    for col in FEATURE_COLS:
        stat, p_value = ks_2samp(ref_df[col], cur_df[col])
        drifted = bool(p_value < ALPHA)
        results.append({
            "feature": col,
            "ks_statistic": round(stat, 4),
            "p_value": round(p_value, 6),
            "drifted": drifted,
        })
    return pd.DataFrame(results)


def get_drift_summary() -> pd.DataFrame:
    """Convenience function: load data and detect drift."""
    ref_df, cur_df = load_data()
    return detect_drift(ref_df, cur_df)


if __name__ == "__main__":
    summary = get_drift_summary()
    print("\n=== Data Drift Detection Summary ===\n")
    print(summary.to_string(index=False))
    n_drifted = summary["drifted"].sum()
    print(f"\nTotal features drifted: {n_drifted} / {len(summary)}")
