"""
generate_charts.py
------------------
Generates high-quality chart images (PNG) for the project report screenshots.
These charts mirror the visualizations shown in the Streamlit dashboard.
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
SHOT_DIR = os.path.join(BASE_DIR, "screenshots")

os.makedirs(SHOT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150,
})

FEATURE_COLS = [
    "age", "income", "credit_score", "loan_amount",
    "employment_years", "num_accounts", "delinquencies",
]

ref_df = pd.read_csv(os.path.join(DATA_DIR, "reference_data.csv"))
cur_df = pd.read_csv(os.path.join(DATA_DIR, "current_data.csv"))
model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))

COLORS = {"reference": "#3b82f6", "current": "#ef4444"}


def save(fig, name):
    path = os.path.join(SHOT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# 1. KS Statistic bar chart (feature drift)
# ---------------------------------------------------------------------------
def chart_ks_statistic():
    stats, pvals, drifted = [], [], []
    for col in FEATURE_COLS:
        stat, p = ks_2samp(ref_df[col], cur_df[col])
        stats.append(stat)
        pvals.append(p)
        drifted.append(p < 0.05)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#ef4444" if d else "#22c55e" for d in drifted]
    bars = ax.bar(FEATURE_COLS, stats, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(0.3, color="#f59e0b", linestyle="--", linewidth=1.5,
               label="Drift threshold (KS ≈ 0.30)")
    ax.set_ylabel("KS Statistic")
    ax.set_title("Feature Data Drift — KS Statistic per Feature")
    ax.set_xticklabels([c.replace("_", " ").title() for c in FEATURE_COLS],
                       rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bar, p in zip(bars, pvals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"p={p:.4f}", ha="center", va="bottom", fontsize=9)
    save(fig, "fig_ks_statistic.png")


# ---------------------------------------------------------------------------
# 2. Feature distribution overlays (top drifted features)
# ---------------------------------------------------------------------------
def chart_distributions():
    drifted = []
    for col in FEATURE_COLS:
        _, p = ks_2samp(ref_df[col], cur_df[col])
        drifted.append((col, p))
    drifted.sort(key=lambda x: x[1])
    top3 = [c for c, _ in drifted[:3]]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, top3):
        ax.hist(ref_df[col], bins=30, alpha=0.6, label="Reference",
                color=COLORS["reference"], density=True)
        ax.hist(cur_df[col], bins=30, alpha=0.6, label="Current",
                color=COLORS["current"], density=True)
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel(col.replace("_", " ").title())
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("Feature Distribution Comparison (Reference vs. Current)", fontsize=14)
    save(fig, "fig_distributions.png")


# ---------------------------------------------------------------------------
# 3. All feature distributions (grid)
# ---------------------------------------------------------------------------
def chart_all_distributions():
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.ravel()
    for i, col in enumerate(FEATURE_COLS):
        ax = axes[i]
        ax.hist(ref_df[col], bins=30, alpha=0.6, label="Reference",
                color=COLORS["reference"], density=True)
        ax.hist(cur_df[col], bins=30, alpha=0.6, label="Current",
                color=COLORS["current"], density=True)
        ax.set_title(col.replace("_", " ").title(), fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8)
    axes[-1].axis("off")
    fig.suptitle("All Feature Distributions — Reference vs. Current", fontsize=14)
    save(fig, "fig_all_distributions.png")


# ---------------------------------------------------------------------------
# 4. Performance metrics comparison (bar chart)
# ---------------------------------------------------------------------------
def chart_performance():
    from metrics import compute_metrics_over_time
    metrics_df = compute_metrics_over_time(ref_df, cur_df, model)
    melted = metrics_df.melt(id_vars=["dataset"],
                             value_vars=["accuracy", "precision", "recall", "f1"],
                             var_name="metric", value_name="value")
    melted["metric"] = melted["metric"].str.title()

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(melted["metric"].unique()))
    width = 0.35
    ref_vals = melted[melted["dataset"] == "Reference (Training)"].sort_values("metric")["value"].values
    cur_vals = melted[melted["dataset"] == "Current (Production)"].sort_values("metric")["value"].values
    ax.bar(x - width / 2, ref_vals, width, label="Reference (Training)",
           color=COLORS["reference"], edgecolor="black", linewidth=0.5)
    ax.bar(x + width / 2, cur_vals, width, label="Current (Production)",
           color=COLORS["current"], edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(melted["metric"].unique())
    ax.set_ylabel("Score")
    ax.set_title("Model Performance: Reference vs. Current")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (r, c) in enumerate(zip(ref_vals, cur_vals)):
        ax.text(i - width / 2, r + 0.02, f"{r:.3f}", ha="center", fontsize=9)
        ax.text(i + width / 2, c + 0.02, f"{c:.3f}", ha="center", fontsize=9)
    save(fig, "fig_performance.png")


# ---------------------------------------------------------------------------
# 5. Confusion matrix (current data)
# ---------------------------------------------------------------------------
def chart_confusion_matrix():
    from sklearn.metrics import confusion_matrix
    X_cur = cur_df[FEATURE_COLS]
    y_cur = cur_df["approved"]
    y_pred = model.predict(X_cur)
    cm = confusion_matrix(y_cur, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True,
                xticklabels=["Pred. 0", "Pred. 1"],
                yticklabels=["Actual 0", "Actual 1"], ax=ax)
    ax.set_title("Confusion Matrix — Current (Production) Data")
    save(fig, "fig_confusion_matrix.png")


# ---------------------------------------------------------------------------
# 6. Approval probability distribution
# ---------------------------------------------------------------------------
def chart_probability_distribution():
    X_cur = cur_df[FEATURE_COLS]
    probs = model.predict_proba(X_cur)[:, 1]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(probs, bins=30, color="#3b82f6", edgecolor="black", alpha=0.7)
    ax.axvline(0.5, color="#ef4444", linestyle="--", linewidth=2, label="Threshold (0.5)")
    ax.set_xlabel("Approval Probability")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Model Approval Probabilities (Current Data)")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "fig_probability_distribution.png")


# ---------------------------------------------------------------------------
# 7. Accuracy over datasets (line style)
# ---------------------------------------------------------------------------
def chart_accuracy_trend():
    from metrics import compute_metrics_over_time
    metrics_df = compute_metrics_over_time(ref_df, cur_df, model)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    datasets = metrics_df["dataset"].tolist()
    acc = metrics_df["accuracy"].tolist()
    ax.plot(datasets, acc, marker="o", linewidth=2, markersize=8, color="#3b82f6")
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy Trend Across Datasets")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    for i, v in enumerate(acc):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
    save(fig, "fig_accuracy_trend.png")


# ---------------------------------------------------------------------------
# 8. Drift status summary (donut)
# ---------------------------------------------------------------------------
def chart_drift_donut():
    drifted_count = 0
    stable_count = 0
    for col in FEATURE_COLS:
        _, p = ks_2samp(ref_df[col], cur_df[col])
        if p < 0.05:
            drifted_count += 1
        else:
            stable_count += 1

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie([drifted_count, stable_count],
           labels=["Drifted", "Stable"],
           colors=["#ef4444", "#22c55e"],
           autopct="%1.1f%%", startangle=90,
           wedgeprops=dict(width=0.4, edgecolor="white"))
    ax.set_title("Feature Drift Status Summary")
    save(fig, "fig_drift_donut.png")


# ---------------------------------------------------------------------------
# 9. Feature correlation heatmap (current)
# ---------------------------------------------------------------------------
def chart_correlation_heatmap():
    fig, ax = plt.subplots(figsize=(7, 6))
    corr = cur_df[FEATURE_COLS].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0,
                fmt=".2f", square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap — Current Data")
    save(fig, "fig_correlation_heatmap.png")


# ---------------------------------------------------------------------------
# 10. Income vs Credit Score scatter (colored by approval)
# ---------------------------------------------------------------------------
def chart_scatter_income_credit():
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(cur_df["income"], cur_df["credit_score"],
                         c=cur_df["approved"], cmap="RdYlGn",
                         alpha=0.6, edgecolors="black", linewidth=0.3)
    ax.set_xlabel("Income")
    ax.set_ylabel("Credit Score")
    ax.set_title("Income vs Credit Score (colored by Loan Approval)")
    plt.colorbar(scatter, ax=ax, label="Approved (1) / Rejected (0)")
    ax.grid(alpha=0.3)
    save(fig, "fig_scatter_income_credit.png")


# ---------------------------------------------------------------------------
# Run all
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    chart_ks_statistic()
    chart_distributions()
    chart_all_distributions()
    chart_performance()
    chart_confusion_matrix()
    chart_probability_distribution()
    chart_accuracy_trend()
    chart_drift_donut()
    chart_correlation_heatmap()
    chart_scatter_income_credit()
    print(f"\nAll charts saved to {SHOT_DIR}")
