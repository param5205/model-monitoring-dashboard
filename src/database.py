"""
database.py
-----------
SQLite persistence layer for the Model Monitoring Dashboard.
Stores predictions, drift checks, alerts, and model versions so the
dashboard can operate beyond batch CSV uploads.
"""

import os
import sqlite3
from datetime import datetime
from typing import List, Dict, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "monitoring.db")


def get_conn():
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they do not exist."""
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            age REAL,
            income REAL,
            credit_score REAL,
            loan_amount REAL,
            employment_years REAL,
            num_accounts REAL,
            delinquencies REAL,
            predicted_approved INTEGER,
            approval_probability REAL,
            actual_approved INTEGER,
            model_version TEXT,
            correct INTEGER
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS drift_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            feature TEXT,
            ks_statistic REAL,
            p_value REAL,
            drifted INTEGER
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            severity TEXT,
            type TEXT,
            message TEXT,
            action TEXT,
            acknowledged INTEGER DEFAULT 0
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS model_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version TEXT,
            path TEXT,
            accuracy REAL,
            trained_at TEXT,
            is_active INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()


# -------------------- Predictions --------------------
def insert_prediction(record: dict, model_version: str = "v1") -> None:
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
        INSERT INTO predictions
        (timestamp, age, income, credit_score, loan_amount, employment_years,
         num_accounts, delinquencies, predicted_approved, approval_probability,
         actual_approved, model_version, correct)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record.get("timestamp", datetime.now().isoformat()),
        record.get("age"), record.get("income"), record.get("credit_score"),
        record.get("loan_amount"), record.get("employment_years"),
        record.get("num_accounts"), record.get("delinquencies"),
        record.get("predicted_approved"), record.get("approval_probability"),
        record.get("actual_approved"), model_version,
        int(record.get("predicted_approved") == record.get("actual_approved"))
    ))
    conn.commit()
    conn.close()


def get_recent_predictions(limit: int = 100) -> List[Dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_prediction_stats() -> Dict:
    conn = get_conn()
    total = conn.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()["c"]
    correct = conn.execute(
        "SELECT COUNT(*) AS c FROM predictions WHERE correct = 1"
    ).fetchone()["c"]
    avg_prob = conn.execute(
        "SELECT AVG(approval_probability) AS v FROM predictions"
    ).fetchone()["v"]
    conn.close()
    return {
        "total": total or 0,
        "correct": correct or 0,
        "accuracy": (correct / total) if total else 0.0,
        "avg_probability": avg_prob or 0.0,
    }


# -------------------- Drift Checks --------------------
def insert_drift_check(feature: str, ks_stat: float, p_value: float, drifted: bool) -> None:
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
        INSERT INTO drift_checks (timestamp, feature, ks_statistic, p_value, drifted)
        VALUES (?, ?, ?, ?, ?)
    """, (datetime.now().isoformat(), feature, ks_stat, p_value, int(drifted)))
    conn.commit()
    conn.close()


def get_latest_drift_checks() -> List[Dict]:
    conn = get_conn()
    rows = conn.execute("""
        SELECT * FROM drift_checks
        WHERE id IN (
            SELECT MAX(id) FROM drift_checks GROUP BY feature
        )
        ORDER BY feature
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# -------------------- Alerts --------------------
def insert_alert(severity: str, atype: str, message: str, action: str) -> None:
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
        INSERT INTO alerts (timestamp, severity, type, message, action, acknowledged)
        VALUES (?, ?, ?, ?, ?, 0)
    """, (datetime.now().isoformat(), severity, atype, message, action))
    conn.commit()
    conn.close()


def get_alerts(acknowledged: Optional[int] = None) -> List[Dict]:
    conn = get_conn()
    if acknowledged is None:
        rows = conn.execute("SELECT * FROM alerts ORDER BY id DESC").fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM alerts WHERE acknowledged = ? ORDER BY id DESC",
            (acknowledged,)
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def acknowledge_alert(alert_id: int) -> None:
    conn = get_conn()
    conn.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))
    conn.commit()
    conn.close()


# -------------------- Model Versions --------------------
def insert_model_version(version: str, path: str, accuracy: float, is_active: bool = False) -> None:
    conn = get_conn()
    c = conn.cursor()
    if is_active:
        conn.execute("UPDATE model_versions SET is_active = 0")
    c.execute("""
        INSERT INTO model_versions (version, path, accuracy, trained_at, is_active)
        VALUES (?, ?, ?, ?, ?)
    """, (version, path, accuracy, datetime.now().isoformat(), int(is_active)))
    conn.commit()
    conn.close()


def get_model_versions() -> List[Dict]:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM model_versions ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_active_model_version() -> Optional[Dict]:
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM model_versions WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def set_active_model(version: str) -> None:
    conn = get_conn()
    conn.execute("UPDATE model_versions SET is_active = 0")
    conn.execute(
        "UPDATE model_versions SET is_active = 1 WHERE version = ?", (version,)
    )
    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    print("Database initialized at", DB_PATH)
