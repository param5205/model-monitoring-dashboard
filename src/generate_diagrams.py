"""
generate_diagrams.py
--------------------
Generates system-design diagrams (Use Case, DFD, Class, Activity, ER/Database,
Architecture) as PNG images for the project report screenshots.
These satisfy the report's snapshot requirement (15-20 snapshots).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Ellipse
import matplotlib.patches as mpatches

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOT_DIR = os.path.join(BASE_DIR, "screenshots")
os.makedirs(SHOT_DIR, exist_ok=True)

BOX_STYLE = dict(boxstyle="round,pad=0.5", linewidth=1.5, edgecolor="#1f2937",
                 facecolor="#eff6ff", mutation_scale=1)
BOX_STYLE_PROC = dict(boxstyle="round,pad=0.5", linewidth=1.5, edgecolor="#1f2937",
                      facecolor="#dbeafe", mutation_scale=1)
BOX_STYLE_DATA = dict(boxstyle="round,pad=0.4", linewidth=1.5, edgecolor="#1f2937",
                      facecolor="#fef3c7", mutation_scale=1)


def save(fig, name):
    path = os.path.join(SHOT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def add_box(ax, xy, w, h, text, style=BOX_STYLE, fontsize=10, ha="center"):
    x, y = xy
    box = FancyBboxPatch((x - w / 2, y - h / 2), w, h, **style)
    ax.add_patch(box)
    ax.text(x, y, text, ha=ha, va="center", fontsize=fontsize,
            wrap=True, zorder=3)
    return box


def add_arrow(ax, start, end, label=None, lw=1.6, color="#374151",
              fontsize=9, style="-|>", connectionstyle="arc3,rad=0.0"):
    a = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=14,
                        linewidth=lw, color=color, connectionstyle=connectionstyle,
                        shrinkA=8, shrinkB=8)
    ax.add_patch(a)
    if label:
        mx = (start[0] + end[0]) / 2
        my = (start[1] + end[1]) / 2
        ax.text(mx, my + 0.15, label, ha="center", va="bottom",
                fontsize=fontsize, color="#111827",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))


# ===========================================================================
# 1. USE CASE DIAGRAM
# ===========================================================================
def diagram_use_case():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # Actor
    ax.add_patch(Ellipse((1, 3.5), 1.6, 1.0, edgecolor="#111827", facecolor="#f3f4f6",
                         linewidth=1.5))
    ax.add_patch(Rectangle((1 - 0.35, 3.0), 0.7, 0.9, edgecolor="#111827",
                           facecolor="#f3f4f6", linewidth=1.5))
    ax.plot([0.65, 1.35], [2.55, 2.55], color="#111827", lw=1.5)
    ax.text(1, 4.2, "User / Administrator", ha="center", va="center",
            fontsize=10, fontweight="bold")

    # System boundary
    boundary = FancyBboxPatch((3.2, 0.7), 7.6, 5.2,
                              boxstyle="round,pad=0.4", linewidth=1.8,
                              edgecolor="#1f2937", facecolor="none", linestyle="--")
    ax.add_patch(boundary)
    ax.text(7.0, 6.35, "Model Monitoring Dashboard", ha="center", va="center",
            fontsize=11, fontweight="bold")

    # Use cases (ellipses)
    use_cases = [
        ("View Dashboard Overview", 5.0, 5.6),
        ("Monitor Data Drift", 7.0, 5.6),
        ("Track Model Performance", 9.0, 5.6),
        ("View Prediction Logs", 5.0, 4.0),
        ("Review Alerts", 7.0, 4.0),
        ("Download Reports", 9.0, 4.0),
    ]
    for text, x, y in use_cases:
        ax.add_patch(Ellipse((x, y), 2.6, 0.9, edgecolor="#1f2937",
                             facecolor="#eff6ff", linewidth=1.4))
        ax.text(x, y, text, ha="center", va="center", fontsize=9)

    # Association lines actor -> use cases
    for text, x, y in use_cases:
        add_arrow(ax, (1.8, 3.5), (x - 1.4, y), label=None, lw=1.2,
                  color="#6b7280")

    ax.set_title("Figure 4.1: Use Case Diagram", fontsize=13, fontweight="bold", pad=12)
    save(fig, "fig_use_case_diagram.png")


# ===========================================================================
# 2. DATA FLOW DIAGRAM (DFD)
# ===========================================================================
def diagram_dfd():
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # External entity
    add_box(ax, (1, 5), 1.9, 1.0, "Data Source\n(Reference & Current CSV)", style=BOX_STYLE_DATA)
    # Process
    add_box(ax, (4.5, 5), 2.2, 1.0, "ETL & Preprocessing\n(Data Loading)", style=BOX_STYLE_PROC)
    # Process 2
    add_box(ax, (4.5, 3.2), 2.2, 1.0, "Drift Detection\n(KS Test)", style=BOX_STYLE_PROC)
    # Process 3
    add_box(ax, (4.5, 1.4), 2.2, 1.0, "Performance Metrics\n(Accuracy, Precision, Recall, F1)", style=BOX_STYLE_PROC)
    # Data store
    add_box(ax, (8.5, 5), 2.2, 1.0, "Trained Model\n(model.pkl)", style=BOX_STYLE_DATA)
    # Data store 2
    add_box(ax, (8.5, 3.2), 2.2, 1.0, "Drift Results\n(Feature Drift Table)", style=BOX_STYLE_DATA)
    # Data store 3
    add_box(ax, (8.5, 1.4), 2.2, 1.0, "Prediction Logs\n(Alerts & History)", style=BOX_STYLE_DATA)
    # Output
    add_box(ax, (10.9, 3.2), 1.0, 1.0, "Dashboard\n(Streamlit)", style=BOX_STYLE)

    # Flows
    add_arrow(ax, (2.0, 5), (3.4, 5), "raw data")
    add_arrow(ax, (5.6, 5), (6.6, 5), "processed data")
    add_arrow(ax, (5.6, 5), (6.4, 4.4), "to drift")
    add_arrow(ax, (5.6, 3.7), (6.4, 3.2), "drift results")
    add_arrow(ax, (5.6, 3.2), (6.6, 3.2), "to dashboard")
    add_arrow(ax, (5.6, 3.2), (6.4, 1.9), "to metrics")
    add_arrow(ax, (5.6, 1.9), (6.6, 1.4), "metrics results")
    add_arrow(ax, (6.7, 1.4), (7.4, 1.4), "to dashboard")
    add_arrow(ax, (8.5, 5), (9.6, 5), "model")
    add_arrow(ax, (9.6, 5), (9.6, 4.35), "", lw=0)  # placeholder no-op
    add_arrow(ax, (9.6, 4.35), (10.4, 4.35), "predictions")
    add_arrow(ax, (10.9, 4.15), (10.9, 3.7), "", lw=0)
    add_arrow(ax, (7.4, 3.2), (10.4, 3.2), "drift + metrics")

    ax.set_title("Figure 4.2: Data Flow Diagram (DFD) — Level 0", fontsize=13,
                 fontweight="bold", pad=12)
    save(fig, "fig_dfd.png")


# ===========================================================================
# 3. CLASS DIAGRAM
# ===========================================================================
def diagram_class():
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8)
    ax.axis("off")

    classes = [
        {
            "name": "DataGenerator",
            "attrs": ["+ generate_reference_data()", "+ generate_current_data()", "+ save_datasets()"],
            "methods": [],
            "xy": (2.2, 6.2),
        },
        {
            "name": "ModelTrainer",
            "attrs": ["+ train_model()", "+ evaluate()"],
            "methods": [],
            "xy": (6.5, 6.2),
        },
        {
            "name": "DriftDetector",
            "attrs": ["+ load_data()", "+ detect_drift()", "+ get_drift_summary()"],
            "methods": [],
            "xy": (10.8, 6.2),
        },
        {
            "name": "Metrics",
            "attrs": ["+ compute_metrics()", "+ compute_metrics_over_time()"],
            "methods": [],
            "xy": (2.2, 2.6),
        },
        {
            "name": "App (Streamlit)",
            "attrs": ["+ page_overview()", "+ page_data_drift()", "+ page_performance()", "+ page_prediction_logs()", "+ page_alerts()"],
            "methods": [],
            "xy": (10.8, 2.6),
        },
    ]

    for cls in classes:
        x, y = cls["xy"]
        w, h = 3.4, 2.6
        # header
        ax.add_patch(FancyBboxPatch((x - w / 2, y + h / 2 - 0.6), w, 0.6,
                                    edgecolor="#1f2937", facecolor="#3b82f6",
                                    mutation_scale=1))
        ax.text(x, y + h / 2 - 0.3, cls["name"], ha="center", va="center",
                fontsize=10, color="white", fontweight="bold", zorder=4)
        # attributes
        ay = y + h / 2 - 0.9
        for attr in cls["attrs"]:
            ax.text(x - w / 2 + 0.15, ay, attr, ha="left", va="center",
                    fontsize=8.5, zorder=4)
            ay -= 0.32
        # outer border
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    edgecolor="#1f2937", facecolor="none",
                                    linewidth=1.5, mutation_scale=1))

    # Relationships
    add_arrow(ax, (3.9, 6.2), (5.6, 6.2), "uses model", lw=1.4)
    add_arrow(ax, (7.35, 5.9), (9.45, 6.2), "feeds drift", lw=1.4)
    add_arrow(ax, (3.9, 2.6), (5.6, 2.6), "uses model", lw=1.4)
    add_arrow(ax, (7.35, 2.9), (9.45, 2.6), "displays", lw=1.4)

    ax.set_title("Figure 4.3: Class Diagram", fontsize=13, fontweight="bold", pad=12)
    save(fig, "fig_class_diagram.png")


# ===========================================================================
# 4. ACTIVITY DIAGRAM
# ===========================================================================
def diagram_activity():
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8)
    ax.axis("off")

    nodes = [
        ("Start", 2, 7, "start"),
        ("Load Reference & Current Data", 2, 5.6, "action"),
        ("Train / Load ML Model", 2, 4.2, "action"),
        ("Run KS Test Drift Detection", 2, 2.8, "decision"),
        ("Compute Performance Metrics", 6.5, 4.2, "action"),
        ("Render Dashboard (Streamlit)", 6.5, 2.8, "action"),
        ("End", 6.5, 1.2, "end"),
    ]
    for text, x, y, kind in nodes:
        if kind == "start":
            ax.add_patch(mpatches.Circle((x, y), 0.35, edgecolor="#111827",
                                         facecolor="#111827"))
        elif kind == "end":
            ax.add_patch(mpatches.Circle((x, y), 0.4, edgecolor="#111827",
                                         facecolor="none", linewidth=1.8))
            ax.add_patch(mpatches.Circle((x, y), 0.28, edgecolor="#111827",
                                         facecolor="#111827"))
        elif kind == "decision":
            ax.add_patch(mpatches.Polygon([[x, y+0.6],[x+0.8,y],[x,y-0.6],[x-0.8,y]],
                                          closed=True, edgecolor="#1f2937",
                                          facecolor="#fef3c7", linewidth=1.5))
            ax.text(x, y, text, ha="center", va="center", fontsize=8.5, zorder=4)
            continue
        else:
            add_box(ax, (x, y), 3.6, 1.0, text, fontsize=9)
            continue
        ax.text(x, y, text, ha="center", va="center", fontsize=9,
                color="white" if kind == "start" else "#111827", zorder=4,
                fontweight="bold")

    add_arrow(ax, (2, 6.65), (2, 6.1), "", lw=1.5)
    add_arrow(ax, (2, 5.1), (2, 4.7), "", lw=1.5)
    add_arrow(ax, (2, 3.7), (2, 3.4), "", lw=1.5)
    add_arrow(ax, (2.8, 2.8), (5.7, 4.7), "drift + metrics", lw=1.5)
    add_arrow(ax, (5.7, 3.7), (6.5, 3.3), "", lw=1.5)
    add_arrow(ax, (6.5, 2.3), (6.5, 1.6), "", lw=1.5)

    ax.set_title("Figure 4.4: Activity Diagram — Monitoring Workflow", fontsize=13,
                 fontweight="bold", pad=12)
    save(fig, "fig_activity_diagram.png")


# ===========================================================================
# 5. DATABASE / ER DIAGRAM
# ===========================================================================
def diagram_er():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    entities = [
        {
            "name": "predictions",
            "cols": ["prediction_id PK", "age", "income", "credit_score", "loan_amount",
                     "predicted_approved", "approval_probability", "actual_approved", "timestamp"],
            "xy": (3, 4.6),
        },
        {
            "name": "drift_results",
            "cols": ["feature", "ks_statistic", "p_value", "drifted_flag", "checked_at"],
            "xy": (7, 4.6),
        },
        {
            "name": "alerts",
            "cols": ["alert_id PK", "severity", "type", "message", "action", "created_at"],
            "xy": (3, 2.2),
        },
    ]
    for ent in entities:
        x, y = ent["xy"]
        w, h = 4.6, 0.4 + 0.32 * len(ent["cols"])
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    edgecolor="#1f2937", facecolor="#f9fafb",
                                    linewidth=1.5, mutation_scale=1))
        ax.text(x, y + h / 2 - 0.25, ent["name"], ha="center", va="center",
                fontsize=9.5, fontweight="bold", zorder=4)
        ax.plot([x - w / 2 + 0.2, x + w / 2 - 0.2], [y + h / 2 - 0.55] * 2,
                color="#9ca3af", lw=0.8)
        ay = y + h / 2 - 0.75
        for col in ent["cols"]:
            ax.text(x - w / 2 + 0.15, ay, col, ha="left", va="center",
                    fontsize=8.5, zorder=4)
            ay -= 0.32

    add_arrow(ax, (5.2, 4.6), (6.4, 4.6), "1:N", lw=1.4)
    add_arrow(ax, (3, 4.0), (3, 2.8), "generates", lw=1.4)

    ax.set_title("Figure 4.5: Database Design — Entity Relationship Diagram",
                 fontsize=13, fontweight="bold", pad=12)
    save(fig, "fig_er_diagram.png")


# ===========================================================================
# 6. SYSTEM ARCHITECTURE DIAGRAM
# ===========================================================================
def diagram_architecture():
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    layers = [
        ("Presentation Layer", "Streamlit Web App\n(Overview, Drift, Performance,\nLogs, Alerts)", 2, 4, "#eff6ff"),
        ("Application Layer", "Python Business Logic\n(Drift Detection, Metrics,\nPrediction Logging)", 6, 4, "#dbeafe"),
        ("Data Layer", "CSV Datasets\n(reference_data.csv,\ncurrent_data.csv)", 10, 4, "#fef3c7"),
    ]
    for name, desc, x, y, color in layers:
        w, h = 3.4, 2.2
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    edgecolor="#1f2937", facecolor=color,
                                    linewidth=1.5, mutation_scale=1))
        ax.text(x, y + 0.35, name, ha="center", va="center",
                fontsize=10, fontweight="bold", zorder=4)
        ax.text(x, y - 0.45, desc, ha="center", va="center",
                fontsize=8, zorder=4)

    add_arrow(ax, (3.7, 4), (5.3, 4), "", lw=1.6)
    add_arrow(ax, (7.7, 4), (9.3, 4), "", lw=1.6)

    # Model layer note
    ax.add_patch(FancyBboxPatch((6 - 1.7, 1.2), 3.4, 1.2,
                                edgecolor="#1f2937", facecolor="#e0e7ff",
                                linewidth=1.5, mutation_scale=1))
    ax.text(6, 1.8, "Trained Model\n(model.pkl — Random Forest)", ha="center",
            va="center", fontsize=9, fontweight="bold", zorder=4)
    add_arrow(ax, (6, 2.9), (6, 2.2), "", lw=1.6)

    ax.set_title("Figure 4.6: System Architecture — Three-Tier Architecture",
                 fontsize=13, fontweight="bold", pad=12)
    save(fig, "fig_architecture.png")


if __name__ == "__main__":
    diagram_use_case()
    diagram_dfd()
    diagram_class()
    diagram_activity()
    diagram_er()
    diagram_architecture()
    print(f"\nAll diagrams saved to {SHOT_DIR}")
