"""
streaming_simulator.py
----------------------
Simulates a live production data stream by periodically generating records,
running them through the active model, and writing predictions to SQLite.
Use this to demo real-time monitoring without external infrastructure.
"""

import os
import sys
import time
import threading
import numpy as np
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
CUR_PATH = os.path.join(DATA_DIR, "current_data.csv")

from database import (
    init_db, insert_prediction, get_prediction_stats,
    insert_alert, insert_drift_check, get_active_model_version, set_active_model,
)
from drift_detection import load_data, detect_drift
from metrics import compute_metrics

FEATURE_COLS = [
    "age", "income", "credit_score", "loan_amount",
    "employment_years", "num_accounts", "delinquencies",
]


class StreamingSimulator:
    def __init__(self, interval_seconds: float = 3.0):
        self.interval = interval_seconds
        self.running = False
        self.thread = None
        self.model = None
        self.model_version = "v1"
        self.cur_df = None
        self.stats = {"total": 0, "drifted_features": 0, "alerts": 0}

    # ------------------------------------------------------------------
    def _load_model(self):
        """Load the active model version from the database / models folder."""
        active = get_active_model_version()
        path = None
        if active and os.path.exists(active["path"]):
            path = active["path"]
            self.model_version = active["version"]
        else:
            path = os.path.join(MODEL_DIR, "model.pkl")
            self.model_version = "v1"
        self.model = joblib.load(path)
        return self.model

    def _load_current_data(self):
        self.cur_df = pd.read_csv(CUR_PATH)

    def _generate_record(self) -> dict:
        """Sample one production-like record and run it through the model."""
        row = self.cur_df.sample(n=1).iloc[0]
        X = row[FEATURE_COLS].values.reshape(1, -1)
        prob = float(self.model.predict_proba(X)[0][1])
        pred = int(prob >= 0.5)
        actual = int(row["approved"])
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "age": float(row["age"]),
            "income": float(row["income"]),
            "credit_score": float(row["credit_score"]),
            "loan_amount": float(row["loan_amount"]),
            "employment_years": float(row["employment_years"]),
            "num_accounts": float(row["num_accounts"]),
            "delinquencies": float(row["delinquencies"]),
            "predicted_approved": pred,
            "approval_probability": prob,
            "actual_approved": actual,
        }

    def _check_drift_and_alert(self) -> None:
        """Periodically run KS drift detection on streamed predictions vs reference."""
        ref_df, _ = load_data()
        recent = get_recent_predictions(limit=200)
        if len(recent) < 30:
            return
        stream_df = pd.DataFrame(recent)
        for col in FEATURE_COLS:
            from scipy.stats import ks_2samp
            stat, p = ks_2samp(ref_df[col], stream_df[col])
            drifted = bool(p < 0.05)
            insert_drift_check(col, stat, p, drifted)
            if drifted:
                insert_alert(
                    "High", "Data Drift",
                    f"Live stream feature '{col}' drifted (KS={stat:.3f}, p={p:.6f})",
                    "Investigate distribution shift; consider retraining.",
                )

    # ------------------------------------------------------------------
    def _loop(self):
        self._load_model()
        self._load_current_data()
        init_db()
        drift_counter = 0
        while self.running:
            rec = self._generate_record()
            insert_prediction(rec, model_version=self.model_version)
            drift_counter += 1
            if drift_counter >= 20:  # check drift every ~20 records
                self._check_drift_and_alert()
                drift_counter = 0
            time.sleep(self.interval)

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)

    def get_stats(self):
        return get_prediction_stats()


# Singleton instance used by Streamlit
simulator = StreamingSimulator()
