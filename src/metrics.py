"""
metrics.py
----------
Computes classification performance metrics (accuracy, precision, recall, F1)
for model monitoring over time.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

FEATURE_COLS = [
    "age", "income", "credit_score", "loan_amount",
    "employment_years", "num_accounts", "delinquencies",
]


def compute_metrics(df: pd.DataFrame, model) -> dict:
    """Compute classification metrics for a given dataframe and model."""
    X = df[FEATURE_COLS]
    y_true = df["approved"]
    y_pred = model.predict(X)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "n_samples": len(df),
    }


def compute_metrics_over_time(
    ref_df: pd.DataFrame, cur_df: pd.DataFrame, model
) -> pd.DataFrame:
    """
    Compute metrics for reference and current datasets and return a
    comparison DataFrame suitable for time-series style display.
    """
    ref_metrics = compute_metrics(ref_df, model)
    cur_metrics = compute_metrics(cur_df, model)

    rows = [
        {"dataset": "Reference (Training)", **ref_metrics},
        {"dataset": "Current (Production)", **cur_metrics},
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    model_path = os.path.join(MODEL_DIR, "model.pkl")
    model = joblib.load(model_path)

    ref_df = pd.read_csv(os.path.join(DATA_DIR, "reference_data.csv"))
    cur_df = pd.read_csv(os.path.join(DATA_DIR, "current_data.csv"))

    result = compute_metrics_over_time(ref_df, cur_df, model)
    print("\n=== Performance Metrics Comparison ===\n")
    print(result.round(4).to_string(index=False))
