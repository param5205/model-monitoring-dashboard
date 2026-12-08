"""
data_generator.py
-----------------
Generates synthetic reference (training) and current (production) datasets
for the Model Monitoring Dashboard. The current dataset includes intentional
distribution shifts to simulate real-world data drift.
"""

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RANDOM_SEED = 42


def generate_reference_data(n_samples: int = 2000) -> pd.DataFrame:
    """Generate the reference (training) dataset with stable distributions."""
    np.random.seed(RANDOM_SEED)

    data = {
        "age": np.random.normal(40, 12, n_samples).clip(18, 80),
        "income": np.random.normal(60000, 15000, n_samples).clip(20000, 200000),
        "credit_score": np.random.normal(700, 80, n_samples).clip(300, 850),
        "loan_amount": np.random.normal(200000, 50000, n_samples).clip(50000, 500000),
        "employment_years": np.random.exponential(5, n_samples).clip(0, 45),
        "num_accounts": np.random.poisson(3, n_samples).clip(1, 20),
        "delinquencies": np.random.poisson(0.5, n_samples).clip(0, 10),
    }
    df = pd.DataFrame(data)

    # Target variable: loan approval (1 = approved, 0 = rejected)
    logit = (
        0.00001 * df["income"]
        + 0.002 * df["credit_score"]
        - 0.000003 * df["loan_amount"]
        + 0.05 * df["employment_years"]
        - 0.3 * df["delinquencies"]
        - 3.0
    )
    prob = 1 / (1 + np.exp(-logit))
    df["approved"] = (np.random.rand(n_samples) < prob).astype(int)

    return df


def generate_current_data(n_samples: int = 1500) -> pd.DataFrame:
    """
    Generate the current (production) dataset with intentional distribution shifts
    (drift) in age, income, and credit_score to simulate production changes.
    """
    np.random.seed(RANDOM_SEED + 1)

    data = {
        # Drifted: higher mean age
        "age": np.random.normal(48, 14, n_samples).clip(18, 80),
        # Drifted: higher mean income
        "income": np.random.normal(75000, 18000, n_samples).clip(20000, 250000),
        # Drifted: lower mean credit score
        "credit_score": np.random.normal(650, 90, n_samples).clip(300, 850),
        # Similar distribution
        "loan_amount": np.random.normal(210000, 55000, n_samples).clip(50000, 600000),
        # Similar distribution
        "employment_years": np.random.exponential(5.5, n_samples).clip(0, 45),
        # Similar distribution
        "num_accounts": np.random.poisson(3.2, n_samples).clip(1, 20),
        # Similar distribution
        "delinquencies": np.random.poisson(0.6, n_samples).clip(0, 10),
    }
    df = pd.DataFrame(data)

    # Target variable with a slightly different decision boundary
    logit = (
        0.000009 * df["income"]
        + 0.0018 * df["credit_score"]
        - 0.0000025 * df["loan_amount"]
        + 0.045 * df["employment_years"]
        - 0.35 * df["delinquencies"]
        - 2.8
    )
    prob = 1 / (1 + np.exp(-logit))
    df["approved"] = (np.random.rand(n_samples) < prob).astype(int)

    return df


def save_datasets() -> None:
    """Generate and save reference and current datasets to CSV files."""
    os.makedirs(DATA_DIR, exist_ok=True)

    ref_df = generate_reference_data()
    cur_df = generate_current_data()

    ref_path = os.path.join(DATA_DIR, "reference_data.csv")
    cur_path = os.path.join(DATA_DIR, "current_data.csv")

    ref_df.to_csv(ref_path, index=False)
    cur_df.to_csv(cur_path, index=False)

    print(f"Reference data saved to {ref_path} ({ref_df.shape})")
    print(f"Current data saved to {cur_path} ({cur_df.shape})")


if __name__ == "__main__":
    save_datasets()
