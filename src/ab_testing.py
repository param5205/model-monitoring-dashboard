"""
ab_testing.py
-------------
A/B model testing: trains two candidate models (Random Forest and Logistic
Regression) and compares their predictions and metrics side-by-side on the
current (production) dataset.
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

FEATURE_COLS = [
    "age", "income", "credit_score", "loan_amount",
    "employment_years", "num_accounts", "delinquencies",
]


def _metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def train_models() -> dict:
    """Train Model A (Random Forest) and Model B (Logistic Regression)."""
    ref_path = os.path.join(DATA_DIR, "reference_data.csv")
    df = pd.read_csv(ref_path)
    X = df[FEATURE_COLS]
    y = df["approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Model A (Random Forest)": RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42
        ),
        "Model B (Logistic Regression)": LogisticRegression(
            max_iter=1000, random_state=42
        ),
    }

    results = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        results[name] = {
            "model": clf,
            "metrics": _metrics(y_test, y_pred),
        }
        # Persist for later use
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(clf, os.path.join(MODEL_DIR, f"ab_model_{safe_name}.pkl"))

    return results


def compare_on_current() -> dict:
    """Evaluate both A/B models on current production data."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    cur_path = os.path.join(DATA_DIR, "current_data.csv")
    cur_df = pd.read_csv(cur_path)
    X_cur = cur_df[FEATURE_COLS]
    y_cur = cur_df["approved"]

    comparison = []
    for fname, label in [("ab_model_randomforest.pkl", "Model A (Random Forest)"),
                         ("ab_model_logisticregression.pkl", "Model B (Logistic Regression)")]:
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            continue
        model = joblib.load(path)
        y_pred = model.predict(X_cur)
        y_prob = model.predict_proba(X_cur)[:, 1] if hasattr(model, "predict_proba") else None
        m = _metrics(y_cur, y_pred)
        comparison.append({
            "model": label,
            "accuracy": round(m["accuracy"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f1": round(m["f1"], 4),
            "n_samples": len(cur_df),
        })

    if not comparison:
        # Train on the fly if no saved models
        results = train_models()
        for name, res in results.items():
            y_pred = res["model"].predict(X_cur)
            m = _metrics(y_cur, y_pred)
            comparison.append({
                "model": name,
                "accuracy": round(m["accuracy"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
                "n_samples": len(cur_df),
            })

    # Determine winner by F1
    winner = max(comparison, key=lambda x: x["f1"]) if comparison else None
    return {
        "comparison": comparison,
        "winner": winner["model"] if winner else None,
        "message": (
            f"Recommended: {winner['model']}" if winner else "No models available."
        ),
    }


if __name__ == "__main__":
    res = compare_on_current()
    print(res["message"])
    for c in res["comparison"]:
        print(c)
