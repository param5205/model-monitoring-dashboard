"""
retraining_pipeline.py
----------------------
Automated model retraining with versioning.

When data drift exceeds a configurable threshold, the pipeline retrains a
Random Forest on the combined reference + current data, serializes it with a
version tag (v2, v3, ...), and marks it as the active model in SQLite.
"""

import os
import sys
import joblib
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

from database import (
    init_db, insert_model_version, get_model_versions,
    get_active_model_version, set_active_model,
)
from drift_detection import detect_drift

FEATURE_COLS = [
    "age", "income", "credit_score", "loan_amount",
    "employment_years", "num_accounts", "delinquencies",
]


def next_version() -> str:
    """Compute the next model version string (v1, v2, ...)."""
    versions = get_model_versions()
    if not versions:
        return "v1"
    nums = []
    for v in versions:
        try:
            nums.append(int(v["version"].lstrip("v")))
        except (ValueError, AttributeError):
            continue
    return f"v{max(nums) + 1}" if nums else "v1"


def retrain_on_drift(drift_threshold: int = 3) -> dict:
    """
    Retrain if the number of drifted features >= drift_threshold.
    Returns a result dict with version, accuracy, and whether retraining occurred.
    """
    init_db()
    ref_path = os.path.join(DATA_DIR, "reference_data.csv")
    cur_path = os.path.join(DATA_DIR, "current_data.csv")
    ref_df = pd.read_csv(ref_path)
    cur_df = pd.read_csv(cur_path)

    drift_summary = detect_drift(ref_df, cur_df)
    n_drifted = int(drift_summary["drifted"].sum())

    result = {
        "retrained": False,
        "n_drifted": n_drifted,
        "threshold": drift_threshold,
        "version": None,
        "accuracy": None,
        "message": "",
    }

    if n_drifted < drift_threshold:
        result["message"] = (
            f"Only {n_drifted} feature(s) drifted (threshold {drift_threshold}). "
            "No retraining triggered."
        )
        return result

    # Combine reference + current for retraining
    combined = pd.concat([ref_df, cur_df], ignore_index=True)
    X = combined[FEATURE_COLS]
    y = combined["approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42
    )
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    version = next_version()
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f"model_{version}.pkl")
    joblib.dump(model, path)

    insert_model_version(version, path, acc, is_active=True)
    set_active_model(version)

    result.update({
        "retrained": True,
        "version": version,
        "accuracy": round(acc, 4),
        "path": path,
        "message": (
            f"Retrained model {version} on {len(combined)} samples. "
            f"Test accuracy: {acc:.4f}."
        ),
    })
    return result


def force_retrain() -> dict:
    """Manually trigger retraining regardless of drift threshold."""
    return retrain_on_drift(drift_threshold=0)


if __name__ == "__main__":
    res = retrain_on_drift()
    print(res["message"])
