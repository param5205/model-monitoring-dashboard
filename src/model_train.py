"""
model_train.py
--------------
Trains a Random Forest classifier on the reference dataset and serializes
the trained model using joblib for use by the Streamlit dashboard.
"""

import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RANDOM_SEED = 42


def train_model() -> None:
    """Train the model on reference data and save it to models/model.pkl."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    ref_path = os.path.join(DATA_DIR, "reference_data.csv")
    df = pd.read_csv(ref_path)

    feature_cols = [
        "age", "income", "credit_score", "loan_amount",
        "employment_years", "num_accounts", "delinquencies",
    ]
    X = df[feature_cols]
    y = df["approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=RANDOM_SEED
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("Model training complete.")
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    model_path = os.path.join(MODEL_DIR, "model.pkl")
    joblib.dump(model, model_path)
    print(f"\nTrained model saved to {model_path}")


if __name__ == "__main__":
    train_model()
