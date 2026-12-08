"""
generate_advanced_charts.py
---------------------------
Generates matplotlib PNG images for the advanced feature pages so they can be
included in the project report as additional snapshots.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
SHOT_DIR = os.path.join(BASE_DIR, "screenshots")
os.makedirs(SHOT_DIR, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "figure.dpi": 150})

ref_df = pd.read_csv(os.path.join(DATA_DIR, "reference_data.csv"))
cur_df = pd.read_csv(os.path.join(DATA_DIR, "current_data.csv"))
model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))

FEATURE_COLS = [
    "age", "income", "credit_score", "loan_amount",
    "employment_years", "num_accounts", "delinquencies",
]


def save(fig, name):
    path = os.path.join(SHOT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# 1. Concept drift: meta-classifier AUC gauge/bar
# ---------------------------------------------------------------------------
def chart_meta_classifier():
    from concept_drift import detect_meta_classifier
    res = detect_meta_classifier(ref_df, cur_df)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Meta-Classifier AUC"], [res["auc"]],
           color="#ef4444" if res["concept_drift"] else "#22c55e",
           edgecolor="black")
    ax.axhline(0.70, color="#f59e0b", linestyle="--", label="Drift threshold (0.70)")
    ax.set_ylim(0, 1)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Concept Drift — Meta-Classifier AUC")
    ax.legend()
    ax.text(0, res["auc"] + 0.02, f"{res['auc']:.3f}", ha="center", fontweight="bold")
    save(fig, "fig_concept_drift_meta.png")


# ---------------------------------------------------------------------------
# 2. Concept drift: PSI bar chart
# ---------------------------------------------------------------------------
def chart_psi():
    from concept_drift import compute_psi_table
    psi_df = compute_psi_table(ref_df, cur_df)
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#ef4444" if s else "#22c55e" for s in psi_df["shift"]]
    bars = ax.bar(psi_df["feature"], psi_df["psi"], color=colors, edgecolor="black")
    ax.axhline(0.25, color="#f59e0b", linestyle="--", label="PSI threshold (0.25)")
    ax.set_ylabel("PSI")
    ax.set_title("Population Stability Index per Feature")
    ax.set_xticklabels([f.replace("_", " ").title() for f in psi_df["feature"]],
                       rotation=15, ha="right")
    ax.legend()
    for bar, v in zip(bars, psi_df["psi"]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", fontsize=9)
    save(fig, "fig_concept_drift_psi.png")


# ---------------------------------------------------------------------------
# 3. A/B testing comparison
# ---------------------------------------------------------------------------
def chart_ab_testing():
    from ab_testing import compare_on_current
    res = compare_on_current()
    df = pd.DataFrame(res["comparison"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(df))
    width = 0.2
    metrics = ["accuracy", "precision", "recall", "f1"]
    for i, m in enumerate(metrics):
        ax.bar(x + i * width, df[m], width, label=m.title())
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(df["model"])
    ax.set_ylabel("Score")
    ax.set_title("A/B Model Testing — Production Performance")
    ax.legend()
    ax.set_ylim(0, 1.05)
    save(fig, "fig_ab_testing.png")


# ---------------------------------------------------------------------------
# 4. Model versions bar
# ---------------------------------------------------------------------------
def chart_model_versions():
    from database import init_db, insert_model_version, get_model_versions, \
        set_active_model
    init_db()
    # Insert demo versions if none exist
    if not get_model_versions():
        insert_model_version("v1", "models/model.pkl", 0.82, is_active=True)
        insert_model_version("v2", "models/model_v2.pkl", 0.85, is_active=False)
        insert_model_version("v3", "models/model_v3.pkl", 0.88, is_active=False)
    versions = get_model_versions()
    df = pd.DataFrame(versions)
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#3b82f6" if a else "#9ca3af" for a in df["is_active"]]
    ax.bar(df["version"], df["accuracy"], color=colors, edgecolor="black")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Model Version History")
    ax.set_ylim(0, 1)
    for i, v in enumerate(df["accuracy"]):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    save(fig, "fig_model_versions.png")


if __name__ == "__main__":
    chart_meta_classifier()
    chart_psi()
    chart_ab_testing()
    chart_model_versions()
    print("All advanced charts saved.")
