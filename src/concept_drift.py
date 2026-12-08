"""
concept_drift.py
----------------
Detects *concept drift* — changes in the relationship between inputs and the
target — using three complementary signals:

1. Meta-classifier (domain classifier): train a model to distinguish reference
   rows from production rows. High accuracy means the distributions differ
   significantly (covariate + concept shift).
2. Population Stability Index (PSI) per feature.
3. Model performance decay: accuracy on reference vs. production.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")

FEATURE_COLS = [
    "age", "income", "credit_score", "loan_amount",
    "employment_years", "num_accounts", "delinquencies",
]


def load_data():
    ref_path = os.path.join(DATA_DIR, "reference_data.csv")
    cur_path = os.path.join(DATA_DIR, "current_data.csv")
    return pd.read_csv(ref_path), pd.read_csv(cur_path)


def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index for a single feature."""
    def _scale(series):
        series = np.asarray(series, dtype=float)
        breakpoints = np.linspace(0, 100, buckets + 1)
        scales = np.percentile(series, breakpoints)
        scales[0] = -np.inf
        scales[-1] = np.inf
        return scales

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    breakpoints = _scale(expected)

    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]

    # Avoid division by zero
    expected_percents = (expected_counts + 1e-6) / (len(expected) + 1e-6)
    actual_percents = (actual_counts + 1e-6) / (len(actual) + 1e-6)

    return float(np.sum((actual_percents - expected_percents) *
                        np.log(actual_percents / expected_percents)))


def detect_meta_classifier(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict:
    """
    Train a LogisticRegression to distinguish reference (label 0) from
    current (label 1). ROC-AUC > 0.7 indicates strong distributional shift.
    """
    ref = ref_df[FEATURE_COLS].copy()
    cur = cur_df[FEATURE_COLS].copy()
    ref["domain"] = 0
    cur["domain"] = 1
    data = pd.concat([ref, cur], ignore_index=True)

    X = data[FEATURE_COLS]
    y = data["domain"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    prob = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, prob)
    acc = accuracy_score(y_test, clf.predict(X_test))

    return {
        "method": "Meta-Classifier (Logistic Regression)",
        "auc": round(auc, 4),
        "accuracy": round(acc, 4),
        "concept_drift": bool(auc > 0.70),
        "detail": (
            "High AUC means a model can easily tell reference from production "
            "rows — evidence of covariate/concept shift."
        ),
    }


def compute_psi_table(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature. PSI > 0.25 indicates significant shift."""
    rows = []
    for col in FEATURE_COLS:
        score = psi(ref_df[col].values, cur_df[col].values)
        rows.append({
            "feature": col,
            "psi": round(score, 4),
            "shift": bool(score > 0.25),
            "interpretation": (
                "Significant" if score > 0.25 else
                "Moderate" if score > 0.10 else "Stable"
            ),
        })
    return pd.DataFrame(rows)


def detect_performance_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame, model) -> dict:
    """Compare model accuracy on reference vs production data."""
    ref_metrics = compute_metrics(ref_df, model)
    cur_metrics = compute_metrics(cur_df, model)
    drop = ref_metrics["accuracy"] - cur_metrics["accuracy"]
    return {
        "reference_accuracy": round(ref_metrics["accuracy"], 4),
        "current_accuracy": round(cur_metrics["accuracy"], 4),
        "accuracy_drop": round(drop, 4),
        "concept_drift": bool(drop > 0.05),
        "detail": (
            "Accuracy drop > 5% suggests the decision boundary no longer "
            "fits the production data."
        ),
    }


def detect_concept_drift(model) -> dict:
    """Run all concept drift detectors and return an aggregated verdict."""
    from metrics import compute_metrics
    ref_df, cur_df = load_data()

    meta = detect_meta_classifier(ref_df, cur_df)
    psi_df = compute_psi_table(ref_df, cur_df)
    perf = detect_performance_drift(ref_df, cur_df, model)

    n_psi_shift = int(psi_df["shift"].sum())
    signals = []
    if meta["concept_drift"]:
        signals.append("Meta-classifier AUC > 0.70")
    if n_psi_shift > 0:
        signals.append(f"{n_psi_shift} feature(s) with PSI > 0.25")
    if perf["concept_drift"]:
        signals.append(f"Accuracy drop {perf['accuracy_drop']:.2%} > 5%")

    return {
        "meta_classifier": meta,
        "psi_table": psi_df,
        "performance_drift": perf,
        "concept_drift_detected": len(signals) > 0,
        "signals": signals,
        "verdict": (
            "CONCEPT DRIFT DETECTED" if signals else "NO CONCEPT DRIFT"
        ),
    }


if __name__ == "__main__":
    import joblib
    model_path = os.path.join(BASE_DIR, "models", "model.pkl")
    model = joblib.load(model_path)
    result = detect_concept_drift(model)
    print(result["verdict"])
    print("Signals:", result["signals"])
    print("\nPSI Table:\n", result["psi_table"].to_string(index=False))
