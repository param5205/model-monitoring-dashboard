# Model Monitoring Dashboard

A comprehensive model monitoring dashboard built with Python and Streamlit for tracking machine learning model performance in production, detecting data drift, and alerting on anomalies.

## Project Details

- **Title:** Model Monitoring Dashboard
- **Author:** Param Pratap Bhardwaj (Roll No: 2302920100099)
- **Supervisor:** Ms. Pragya Rahguvanshi
- **Department:** Computer Science & Engineering
- **Institution:** Meerut Institute of Technology, Meerut

## Features

### Core Monitoring
1. **Overview** - Key metrics: total predictions, model accuracy, drift status, active alerts
2. **Data Drift Detection** - Statistical comparison of reference vs. current data distributions using KS tests
3. **Performance Monitoring** - Model accuracy, precision, recall, and F1-score over time
4. **Prediction Logs** - View recent model predictions with confidence scores
5. **Alerts** - List of triggered drift and performance alerts

### Advanced Features
6. **Live Streaming Simulation** - Background simulator generates production-like records, scores them through the active model, and persists predictions to SQLite with periodic drift checks
7. **Concept Drift Detection** - Meta-classifier (ROC-AUC), Population Stability Index (PSI), and performance decay analysis to detect changes in the input-target relationship
8. **Automated Retraining Pipeline** - Auto-retrains the model when drift exceeds a configurable threshold, versions models (v1, v2, ...), and promotes them to active in SQLite
9. **A/B Model Testing** - Compares Random Forest vs. Logistic Regression side-by-side on current production data
10. **Cloud Deployment** - Dockerfile, Streamlit Cloud configuration, and deployment instructions

## Software Requirements & Dependencies

| Package | Minimum Version | Purpose |
|---------|----------------|---------|
| streamlit | 1.28.0 | Web application framework |
| pandas | 2.0.0 | Data manipulation and analysis |
| numpy | 1.24.0 | Numerical computing |
| scikit-learn | 1.3.0 | Machine learning model and metrics |
| matplotlib | 3.7.0 | Static visualizations |
| seaborn | 0.12.0 | Statistical data visualization |
| plotly | 5.15.0 | Interactive charts |
| joblib | 1.3.0 | Model serialization |
| scipy | 1.10.0 | Statistical tests (KS test) |

## Installation & Running

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Linux/Mac
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate sample data and train the model

```bash
python src/data_generator.py
python src/model_train.py
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`.

## Project Structure

```
Model Monitoring Dashboard/
├── app.py                 # Main Streamlit dashboard application
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── data/                  # Reference, current datasets & SQLite database
│   ├── reference_data.csv
│   ├── current_data.csv
│   └── monitoring.db
├── models/                # Trained ML models
│   └── model.pkl
├── src/                   # Source code modules
│   ├── data_generator.py      # Synthetic data generation
│   ├── model_train.py         # Model training and serialization
│   ├── drift_detection.py     # Data drift detection logic (KS test)
│   ├── metrics.py             # Performance metrics computation
│   ├── database.py            # SQLite persistence layer
│   ├── streaming_simulator.py # Live data stream simulation
│   ├── concept_drift.py       # Concept drift detection (meta-classifier, PSI)
│   ├── retraining_pipeline.py # Automated retraining with versioning
│   └── ab_testing.py          # A/B model testing
├── screenshots/           # Dashboard screenshots for report
└── assets/                # Static assets (CSS, images)
```

## Navigation Pages

| Page | Description |
|------|-------------|
| Overview | Key metrics and drift status summary |
| Data Drift | KS test per feature with distribution plots |
| Performance Monitoring | Accuracy, precision, recall, F1 + confusion matrix |
| Prediction Logs | Recent predictions with confidence scores |
| Alerts | Drift and performance alerts |
| Live Streaming | Real-time simulation with SQLite persistence |
| Concept Drift | Meta-classifier, PSI, and performance decay |
| Automated Retraining | Drift-triggered model retraining & versioning |
| A/B Testing | Model A vs. Model B comparison |
| Deployment | Docker & cloud deployment configuration |

## How It Works

1. **Data Generation:** Synthetic reference (training) and current (production) datasets are generated with intentional distribution shifts to simulate real-world drift.
2. **Model Training:** A Random Forest classifier is trained on the reference data and serialized using joblib.
3. **Drift Detection:** The Kolmogorov-Smirnov (KS) test compares feature distributions between reference and current data. Features with p-value < 0.05 are flagged as drifted.
4. **Monitoring:** The dashboard loads live prediction logs, computes performance metrics, and displays drift status with visual charts.
5. **Advanced Monitoring:** Live streaming, concept drift detection, automated retraining, and A/B testing extend the core monitoring capabilities.

## Deployment

See the **Deployment** page in the dashboard for Dockerfile, `.streamlit/config.toml`, and step-by-step instructions to deploy on Streamlit Cloud, Heroku, or any Docker-compatible platform.
