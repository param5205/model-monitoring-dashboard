"""
app.py
------
Main Streamlit application for the Model Monitoring Dashboard.
Includes core monitoring plus advanced features:
  - Live streaming simulation
  - Concept drift detection
  - Automated retraining with versioning
  - A/B model testing
  - Deployment configuration
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Core modules
from drift_detection import load_data, detect_drift
from metrics import compute_metrics_over_time

# Advanced modules
from database import (
    init_db, insert_alert, get_alerts, acknowledge_alert,
    get_model_versions, get_active_model_version, set_active_model,
    insert_model_version, get_recent_predictions, get_prediction_stats,
)
from streaming_simulator import simulator
from concept_drift import detect_concept_drift
from retraining_pipeline import retrain_on_drift, force_retrain, next_version
from ab_testing import compare_on_current

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
REF_PATH = os.path.join(DATA_DIR, "reference_data.csv")
CUR_PATH = os.path.join(DATA_DIR, "current_data.csv")

FEATURE_COLS = [
    "age", "income", "credit_score", "loan_amount",
    "employment_years", "num_accounts", "delinquencies",
]

st.set_page_config(
    page_title="Model Monitoring Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Initialize database on first run
# ---------------------------------------------------------------------------
init_db()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_datasets():
    ref_df = pd.read_csv(REF_PATH)
    cur_df = pd.read_csv(CUR_PATH)
    return ref_df, cur_df


@st.cache_resource
def load_model():
    active = get_active_model_version()
    path = active["path"] if active and os.path.exists(active["path"]) else MODEL_PATH
    return joblib.load(path), (active["version"] if active else "v1")


def make_prediction_log(n_rows: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    cur_df = pd.read_csv(CUR_PATH)
    sample = cur_df.sample(n=min(n_rows, len(cur_df)), random_state=7)
    model, _ = load_model()
    X = sample[FEATURE_COLS]
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    log = pd.DataFrame({
        "prediction_id": range(1, len(sample) + 1),
        "age": sample["age"].round(1),
        "income": sample["income"].round(0),
        "credit_score": sample["credit_score"].round(0),
        "loan_amount": sample["loan_amount"].round(0),
        "predicted_approved": preds,
        "approval_probability": probs.round(3),
        "actual_approved": sample["approved"].values,
    })
    log["correct"] = log["predicted_approved"] == log["actual_approved"]
    return log


# ===========================================================================
# PAGE: Overview
# ===========================================================================
def page_overview(ref_df, cur_df, model, model_version):
    st.title("📊 Model Monitoring Dashboard")
    st.markdown(
        "Real-time monitoring of machine learning model performance in production, "
        "including data drift detection, concept drift, and automated alerting."
    )

    drift_summary = detect_drift(ref_df, cur_df)
    n_drifted = int(drift_summary["drifted"].sum())
    n_features = len(drift_summary)

    metrics_df = compute_metrics_over_time(ref_df, cur_df, model)
    cur_metrics = metrics_df[metrics_df["dataset"] == "Current (Production)"].iloc[0]
    ref_metrics = metrics_df[metrics_df["dataset"] == "Reference (Training)"].iloc[0]

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Predictions", f"{len(cur_df):,}",
                  delta=f"vs {len(ref_df):,} reference")
    with col2:
        st.metric("Model Accuracy", f"{cur_metrics['accuracy']:.2%}",
                  delta=f"{(cur_metrics['accuracy'] - ref_metrics['accuracy']):.2%} vs reference")
    with col3:
        drift_status = "DRIFT DETECTED" if n_drifted > 0 else "STABLE"
        st.metric("Data Drift Status", drift_status,
                  delta=f"{n_drifted}/{n_features} features drifted",
                  delta_color="inverse" if n_drifted > 0 else "normal")
    with col4:
        st.metric("Active Model Version", model_version)
    with col5:
        st.metric("Precision", f"{cur_metrics['precision']:.2%}")

    st.divider()

    st.subheader("🔍 Feature Drift Detection (Kolmogorov-Smirnov Test)")
    st.caption("A feature is flagged as drifted when the KS test p-value < 0.05.")
    display_df = drift_summary.copy()
    display_df["drifted"] = display_df["drifted"].map(
        {True: "⚠️ Drifted", False: "✅ Stable"}
    )
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "feature": "Feature",
            "ks_statistic": st.column_config.NumberColumn("KS Statistic", format="%.4f"),
            "p_value": st.column_config.NumberColumn("p-value", format="%.6f"),
            "drifted": "Status",
        },
    )

    st.divider()
    st.subheader("📋 Recent Prediction Log (Preview)")
    log = make_prediction_log(10)
    st.dataframe(log, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE: Data Drift
# ===========================================================================
def page_data_drift(ref_df, cur_df):
    st.title("🔍 Data Drift Detection")
    st.markdown(
        "Compare the distribution of each feature between reference "
        "(training) and current (production) datasets using the KS test."
    )

    drift_summary = detect_drift(ref_df, cur_df)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=drift_summary["feature"],
        y=drift_summary["ks_statistic"],
        name="KS Statistic",
        marker_color=["#ef4444" if d else "#22c55e" for d in drift_summary["drifted"]],
        text=drift_summary["p_value"].apply(lambda p: f"p={p:.4f}"),
        textposition="outside",
    ))
    fig.add_hline(y=0.3, line_dash="dash", line_color="#f59e0b",
                  annotation_text="Drift threshold (KS ≈ 0.30)",
                  annotation_position="top right")
    fig.update_layout(
        title="KS Statistic per Feature",
        xaxis_title="Feature",
        yaxis_title="KS Statistic",
        height=450,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("📈 Feature Distribution Comparison")
    drifted_features = drift_summary[drift_summary["drifted"]]["feature"].tolist()
    selected = st.multiselect(
        "Select features to visualize",
        options=FEATURE_COLS,
        default=(drifted_features[:3] if drifted_features else FEATURE_COLS[:3]),
    )
    for col in selected:
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=ref_df[col], name="Reference", opacity=0.6,
            marker_color="#3b82f6", nbinsx=30
        ))
        fig.add_trace(go.Histogram(
            x=cur_df[col], name="Current", opacity=0.6,
            marker_color="#ef4444", nbinsx=30
        ))
        fig.update_layout(
            barmode="overlay",
            title=f"Distribution: {col.replace('_', ' ').title()}",
            xaxis_title=col.replace("_", " ").title(),
            yaxis_title="Count",
            height=350,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("📊 Drift Test Results")
    st.dataframe(
        drift_summary,
        use_container_width=True,
        hide_index=True,
        column_config={
            "feature": "Feature",
            "ks_statistic": st.column_config.NumberColumn("KS Statistic", format="%.4f"),
            "p_value": st.column_config.NumberColumn("p-value", format="%.6f"),
            "drifted": "Drifted?",
        },
    )


# ===========================================================================
# PAGE: Performance Monitoring
# ===========================================================================
def page_performance(ref_df, cur_df, model):
    st.title("📈 Performance Monitoring")
    st.markdown(
        "Track classification metrics (accuracy, precision, recall, F1) "
        "for the model on reference vs. current data."
    )

    metrics_df = compute_metrics_over_time(ref_df, cur_df, model)
    melted = metrics_df.melt(
        id_vars=["dataset"],
        value_vars=["accuracy", "precision", "recall", "f1"],
        var_name="metric", value_name="value",
    )
    melted["metric"] = melted["metric"].str.title()

    fig = px.bar(
        melted, x="metric", y="value", color="dataset", barmode="group",
        text_auto=".2%",
        color_discrete_map={
            "Reference (Training)": "#3b82f6",
            "Current (Production)": "#ef4444",
        },
    )
    fig.update_layout(
        title="Performance Metrics: Reference vs. Current",
        xaxis_title="Metric",
        yaxis_title="Score",
        yaxis=dict(tickformat=".0%"),
        legend_title="Dataset",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("📋 Metrics Detail Table")
    st.dataframe(
        metrics_df.round(4),
        use_container_width=True,
        hide_index=True,
        column_config={
            "dataset": "Dataset",
            "accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
            "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
            "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
            "f1": st.column_config.NumberColumn("F1 Score", format="%.4f"),
            "n_samples": "Samples",
        },
    )

    st.divider()
    st.subheader("🎯 Confusion Matrix (Current Data)")
    from sklearn.metrics import confusion_matrix
    X_cur = cur_df[FEATURE_COLS]
    y_cur = cur_df["approved"]
    y_pred = model.predict(X_cur)
    cm = confusion_matrix(y_cur, y_pred)

    fig = go.Figure(data=go.Heatmap(
        z=cm, x=["Predicted 0", "Predicted 1"],
        y=["Actual 0", "Actual 1"], colorscale="Blues", showscale=True
    ))
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        height=400,
    )
    for i in range(2):
        for j in range(2):
            fig.add_annotation(
                x=j, y=i, text=str(cm[i][j]),
                showarrow=False, font=dict(color="white", size=16)
            )
    st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# PAGE: Prediction Logs
# ===========================================================================
def page_prediction_logs():
    st.title("📋 Prediction Logs")
    st.markdown("View recent model predictions with confidence scores and correctness.")

    log = make_prediction_log(200)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Logged", f"{len(log):,}")
    with col2:
        st.metric("Correct Predictions", f"{log['correct'].mean():.2%}")
    with col3:
        st.metric("Avg Approval Probability", f"{log['approval_probability'].mean():.2%}")

    st.divider()
    filter_correct = st.selectbox(
        "Filter by correctness",
        options=["All", "Correct only", "Incorrect only"],
        index=0,
    )
    if filter_correct == "Correct only":
        log = log[log["correct"]]
    elif filter_correct == "Incorrect only":
        log = log[~log["correct"]]

    st.dataframe(
        log,
        use_container_width=True,
        hide_index=True,
        column_config={
            "prediction_id": "ID",
            "age": "Age",
            "income": st.column_config.NumberColumn("Income", format="%.0f"),
            "credit_score": st.column_config.NumberColumn("Credit Score", format="%.0f"),
            "loan_amount": st.column_config.NumberColumn("Loan Amount", format="%.0f"),
            "predicted_approved": st.column_config.NumberColumn("Predicted", format="%d"),
            "approval_probability": st.column_config.NumberColumn("Probability", format="%.3f"),
            "actual_approved": st.column_config.NumberColumn("Actual", format="%d"),
            "correct": "Correct?",
        },
    )
    st.divider()
    st.download_button(
        "⬇️ Download Prediction Log (CSV)",
        data=log.to_csv(index=False).encode("utf-8"),
        file_name="prediction_log.csv",
        mime="text/csv",
    )


# ===========================================================================
# PAGE: Alerts
# ===========================================================================
def page_alerts(ref_df, cur_df):
    st.title("🚨 Alerts")
    st.markdown("Automated alerts for data drift and performance degradation.")

    drift_summary = detect_drift(ref_df, cur_df)
    drifted = drift_summary[drift_summary["drifted"]]

    alerts = []
    if len(drifted) > 0:
        for _, row in drifted.iterrows():
            alerts.append({
                "severity": "High", "type": "Data Drift",
                "message": f"Feature '{row['feature']}' has drifted (KS={row['ks_statistic']}, p={row['p_value']:.6f})",
                "action": "Investigate feature distribution and consider retraining.",
            })
    else:
        alerts.append({
            "severity": "Low", "type": "System",
            "message": "No data drift detected. All features stable.",
            "action": "Continue routine monitoring.",
        })

    model, _ = load_model()
    metrics_df = compute_metrics_over_time(ref_df, cur_df, model)
    cur_acc = metrics_df[metrics_df["dataset"] == "Current (Production)"]["accuracy"].iloc[0]
    ref_acc = metrics_df[metrics_df["dataset"] == "Reference (Training)"]["accuracy"].iloc[0]
    if cur_acc < ref_acc - 0.05:
        alerts.append({
            "severity": "High", "type": "Performance",
            "message": f"Model accuracy dropped from {ref_acc:.2%} to {cur_acc:.2%} (>5% decline)",
            "action": "Review predictions and consider retraining.",
        })
    else:
        alerts.append({
            "severity": "Low", "type": "Performance",
            "message": f"Model performance stable (accuracy {cur_acc:.2%})",
            "action": "No action required.",
        })

    for alert in alerts:
        color = "#ef4444" if alert["severity"] == "High" else "#22c55e"
        with st.container(border=True):
            c1, c2 = st.columns([1, 5])
            with c1:
                st.markdown(f"<span style='color:{color};font-weight:bold'>{alert['severity']}</span>", unsafe_allow_html=True)
                st.caption(alert["type"])
            with c2:
                st.markdown(f"**{alert['message']}**")
                st.caption(f"Suggested action: {alert['action']}")

    st.divider()
    st.subheader("📋 Stored Alerts (SQLite)")
    stored = get_alerts()
    if stored:
        for a in stored:
            cols = st.columns([0.1, 0.15, 0.15, 0.35, 0.25])
            with cols[0]:
                st.write(a["severity"])
            with cols[1]:
                st.write(a["type"])
            with cols[2]:
                st.write(a["timestamp"][:16])
            with cols[3]:
                st.write(a["message"])
            with cols[4]:
                if not a["acknowledged"]:
                    if st.button("Acknowledge", key=f"ack_{a['id']}"):
                        acknowledge_alert(a["id"])
                        st.rerun()
                else:
                    st.write("✅")
    else:
        st.info("No stored alerts yet. Run drift detection to generate alerts.")


# ===========================================================================
# PAGE: Live Streaming
# ===========================================================================
def page_live_streaming():
    st.title("🔴 Live Streaming Simulation")
    st.markdown(
        "Simulates a live production data stream. Records are generated every "
        "few seconds, scored by the active model, and persisted to SQLite. "
        "Drift is checked periodically on the live stream."
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶️ Start Streaming", disabled=simulator.running):
            simulator.start()
            st.success("Streaming started.")
    with col2:
        if st.button("⏹️ Stop Streaming", disabled=not simulator.running):
            simulator.stop()
            st.info("Streaming stopped.")

    status = "🟢 Running" if simulator.running else "🔴 Stopped"
    st.metric("Stream Status", status)

    stats = simulator.get_stats()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Streamed Predictions", stats["total"])
    with c2:
        st.metric("Stream Accuracy", f"{stats['accuracy']:.2%}")
    with c3:
        st.metric("Avg Probability", f"{stats['avg_probability']:.2%}")
    with c4:
        st.metric("Active Model", simulator.model_version)

    st.divider()
    st.subheader("📥 Recent Streamed Predictions")
    recent = get_recent_predictions(50)
    if recent:
        df = pd.DataFrame(recent)
        display_cols = ["timestamp", "age", "income", "credit_score",
                        "loan_amount", "predicted_approved", "approval_probability",
                        "actual_approved", "correct", "model_version"]
        st.dataframe(df[display_cols], use_container_width=True, hide_index=True)
    else:
        st.info("No predictions streamed yet. Start streaming to see live data.")

    st.divider()
    st.subheader("⚙️ Streaming Configuration")
    interval = st.slider("Interval (seconds per record)", 1, 10, 3)
    simulator.interval = interval


# ===========================================================================
# PAGE: Concept Drift
# ===========================================================================
def page_concept_drift(ref_df, cur_df, model):
    st.title("🧬 Concept Drift Detection")
    st.markdown(
        "Concept drift occurs when the relationship between inputs and the "
        "target changes over time. This page uses three complementary signals:"
    )
    st.markdown(
        "- **Meta-classifier:** trains a model to distinguish reference from production rows (AUC > 0.70 = shift).\n"
        "- **PSI (Population Stability Index):** per-feature distributional shift (PSI > 0.25 = significant).\n"
        "- **Performance decay:** accuracy drop > 5% between reference and production."
    )

    if st.button("🔍 Run Concept Drift Detection"):
        with st.spinner("Analyzing concept drift..."):
            result = detect_concept_drift(model)

        st.subheader("Verdict")
        if result["concept_drift_detected"]:
            st.error(f"🚨 {result['verdict']}")
        else:
            st.success(f"✅ {result['verdict']}")

        if result["signals"]:
            st.markdown("**Signals detected:**")
            for s in result["signals"]:
                st.write(f"• {s}")

        st.divider()
        st.subheader("📊 Meta-Classifier Results")
        mc = result["meta_classifier"]
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("AUC", mc["auc"])
        with c2:
            st.metric("Accuracy", mc["accuracy"])
        with c3:
            st.metric("Drift Detected", "Yes" if mc["concept_drift"] else "No")
        st.caption(mc["detail"])

        st.divider()
        st.subheader("📈 PSI Table (Feature Stability)")
        st.dataframe(
            result["psi_table"],
            use_container_width=True,
            hide_index=True,
            column_config={
                "feature": "Feature",
                "psi": st.column_config.NumberColumn("PSI", format="%.4f"),
                "shift": "Shift?",
                "interpretation": "Interpretation",
            },
        )

        st.divider()
        st.subheader("📉 Performance Drift")
        pd_ = result["performance_drift"]
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Reference Accuracy", f"{pd_['reference_accuracy']:.2%}")
        with c2:
            st.metric("Current Accuracy", f"{pd_['current_accuracy']:.2%}")
        with c3:
            st.metric("Accuracy Drop", f"{pd_['accuracy_drop']:.2%}")
        st.caption(pd_["detail"])


# ===========================================================================
# PAGE: Automated Retraining
# ===========================================================================
def page_retraining(ref_df, cur_df):
    st.title("🔄 Automated Retraining Pipeline")
    st.markdown(
        "Automatically retrain the model when data drift exceeds a threshold. "
        "Each retrained model is versioned (v1, v2, ...) and stored in SQLite."
    )

    col1, col2 = st.columns(2)
    with col1:
        threshold = st.slider("Drift threshold (features drifted)", 1, 7, 3)
    with col2:
        if st.button("🚀 Trigger Retraining Now"):
            with st.spinner("Retraining model..."):
                res = retrain_on_drift(drift_threshold=threshold)
            if res["retrained"]:
                st.success(res["message"])
            else:
                st.info(res["message"])

    st.divider()
    st.subheader("📦 Model Versions")
    versions = get_model_versions()
    if versions:
        ver_df = pd.DataFrame(versions)
        st.dataframe(
            ver_df[["version", "accuracy", "trained_at", "is_active"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "is_active": "Active",
                "accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
            },
        )
    else:
        st.info("No model versions recorded yet.")

    st.divider()
    st.subheader("⚡ Manual Force Retrain")
    st.caption("Retrain regardless of drift threshold (useful for testing).")
    if st.button("Force Retrain on Combined Data"):
        with st.spinner("Force retraining..."):
            res = force_retrain()
        if res["retrained"]:
            st.success(res["message"])
        else:
            st.info(res["message"])

    st.divider()
    st.subheader("🔄 Drift Analysis for Retraining Decision")
    drift_summary = detect_drift(ref_df, cur_df)
    n_drifted = int(drift_summary["drifted"].sum())
    st.metric("Features Currently Drifted", f"{n_drifted} / {len(drift_summary)}")
    st.dataframe(
        drift_summary,
        use_container_width=True,
        hide_index=True,
        column_config={
            "feature": "Feature",
            "ks_statistic": st.column_config.NumberColumn("KS Statistic", format="%.4f"),
            "p_value": st.column_config.NumberColumn("p-value", format="%.6f"),
            "drifted": "Drifted?",
        },
    )


# ===========================================================================
# PAGE: A/B Testing
# ===========================================================================
def page_ab_testing():
    st.title("🧪 A/B Model Testing")
    st.markdown(
        "Compare two candidate models side-by-side on current production data. "
        "Model A = Random Forest, Model B = Logistic Regression."
    )

    if st.button("🔄 Run A/B Comparison"):
        with st.spinner("Training and evaluating models..."):
            result = compare_on_current()

        st.subheader("Results")
        comp_df = pd.DataFrame(result["comparison"])
        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "f1": st.column_config.NumberColumn("F1 Score", format="%.4f"),
            },
        )
        st.success(f"🏆 {result['message']}")

        # Bar chart
        melted = comp_df.melt(id_vars=["model"], var_name="metric", value_name="value")
        fig = px.bar(
            melted, x="metric", y="value", color="model", barmode="group",
            text_auto=".3f",
        )
        fig.update_layout(title="A/B Model Metrics Comparison", yaxis=dict(tickformat=".3f"))
        st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# PAGE: Deployment
# ===========================================================================
def page_deployment():
    st.title("☁️ Deployment Configuration")
    st.markdown(
        "Files and instructions to deploy the dashboard to Streamlit Cloud, "
        "Heroku, or any Docker-compatible platform."
    )

    st.subheader("📁 Required Deployment Files")
    st.code("""
Model Monitoring Dashboard/
├── app.py
├── requirements.txt
├── Dockerfile
├── .streamlit/
│   └── config.toml
├── data/
│   ├── reference_data.csv
│   └── current_data.csv
├── models/
│   └── model.pkl
└── src/
    ├── database.py
    ├── streaming_simulator.py
    ├── concept_drift.py
    ├── retraining_pipeline.py
    ├── ab_testing.py
    ├── drift_detection.py
    ├── metrics.py
    └── generate_report.py
    """, language="text")

    st.subheader("🐳 Dockerfile")
    st.code("""
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501
HEALTHCHECK CMD curl -f http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.headless", "true", "--server.port=8501"]
    """, language="dockerfile")

    st.subheader("⚙️ .streamlit/config.toml")
    st.code("""
[server]
headless = true
port = 8501
enableCORS = false
enableXsrfProtection = false

[browser]
gatherUsageStats = false
    """, language="toml")

    st.subheader("📋 requirements.txt (with advanced deps)")
    st.code("""
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.15.0
joblib>=1.3.0
scipy>=1.10.0
    """, language="text")

    st.subheader("🚀 Deployment Steps")
    steps = [
        "1. Push code to GitHub.",
        "2. Connect repository to Streamlit Cloud (share.streamlit.io).",
        "3. Set main file path to `app.py`.",
        "4. Deploy — the app will be available at `https://<your-app>.streamlit.app`.",
        "5. For Docker: `docker build -t model-monitor .` and `docker run -p 8501:8501 model-monitor`.",
    ]
    for s in steps:
        st.write(s)

    st.divider()
    st.subheader("🔐 Production Notes")
    st.markdown(
        "- Replace SQLite with PostgreSQL for concurrent production use.\n"
        "- Add authentication (Streamlit Auth0, Firebase, or OAuth2).\n"
        "- Set environment variables for secrets instead of hardcoding.\n"
        "- Enable HTTPS and rate limiting at the reverse-proxy level."
    )


# ===========================================================================
# MAIN ROUTER
# ===========================================================================
def main():
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "Overview",
            "Data Drift",
            "Performance Monitoring",
            "Prediction Logs",
            "Alerts",
            "Live Streaming",
            "Concept Drift",
            "Automated Retraining",
            "A/B Testing",
            "Deployment",
        ],
        index=0,
    )

    st.sidebar.divider()
    st.sidebar.caption("Model Monitoring Dashboard — Advanced Features")
    st.sidebar.caption("B.Tech CSE Project — Meerut Institute of Technology")
    st.sidebar.caption("Param Pratap Bhardwaj (2302920100099)")

    ref_df, cur_df = load_datasets()
    model, model_version = load_model()

    if page == "Overview":
        page_overview(ref_df, cur_df, model, model_version)
    elif page == "Data Drift":
        page_data_drift(ref_df, cur_df)
    elif page == "Performance Monitoring":
        page_performance(ref_df, cur_df, model)
    elif page == "Prediction Logs":
        page_prediction_logs()
    elif page == "Alerts":
        page_alerts(ref_df, cur_df)
    elif page == "Live Streaming":
        page_live_streaming()
    elif page == "Concept Drift":
        page_concept_drift(ref_df, cur_df, model)
    elif page == "Automated Retraining":
        page_retraining(ref_df, cur_df)
    elif page == "A/B Testing":
        page_ab_testing()
    elif page == "Deployment":
        page_deployment()


if __name__ == "__main__":
    main()
