"""
EDA Promo - Sample Dataset Generator
====================================

Generates ``sample_data/sample_sales_data.csv`` — a realistic retail
dataset with 2,000 rows covering:

- Transaction IDs & timestamps
- Customer demographics (country, gender)
- Product & category information
- Sales metrics (quantity, price, revenue, profit)
- Ratings & loyalty scores
- Deliberate data-quality issues (missing values, duplicates,
  outliers) so the app's cleaning & insight features can be
  demonstrated.

Run::

    python scripts/generate_sample_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

N_ROWS: int = 2_000
RANDOM_STATE: int = 42
OUTPUT_PATH: Path = Path(__file__).resolve().parent.parent / "sample_data" / "sample_sales_data.csv"

CATEGORIES = {
    "Electronics": ["Laptop", "Smartphone", "Tablet", "Headphones", "Smartwatch"],
    "Clothing": ["T-Shirt", "Jeans", "Jacket", "Sneakers", "Dress"],
    "Home": ["Coffee Maker", "Vacuum", "Lamp", "Blanket", "Toaster"],
    "Sports": ["Yoga Mat", "Dumbbells", "Treadmill", "Bicycle", "Resistance Bands"],
    "Books": ["Fiction", "Non-Fiction", "Children", "Cookbook", "Biography"],
}

COUNTRIES = ["USA", "UK", "Germany", "France", "India", "Canada", "Australia", "Japan"]
GENDERS = ["Male", "Female", "Other"]
PAYMENT_METHODS = ["Credit Card", "PayPal", "Debit Card", "Apple Pay", "Cash on Delivery"]

# ----------------------------------------------------------------------
# Generator
# ----------------------------------------------------------------------

def generate_dataset() -> pd.DataFrame:
    """
    Build the sample sales DataFrame.

    Returns
    -------
    pd.DataFrame
        The generated dataset.
    """
    rng = np.random.default_rng(RANDOM_STATE)

    # Categories & products
    category = rng.choice(list(CATEGORIES.keys()), size=N_ROWS, p=[0.35, 0.25, 0.15, 0.15, 0.10])
    product = np.array([
        rng.choice(CATEGORIES[cat]) for cat in category
    ])

    # Timestamps across 2024
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2024-12-31")
    timestamps = pd.to_datetime(
        start + (end - start) * rng.random(N_ROWS)
    )

    # Numeric fields with realistic distributions
    quantity = rng.integers(1, 10, size=N_ROWS)
    unit_price = np.round(rng.uniform(5, 500, size=N_ROWS), 2)

    # Revenue with a mild positive skew
    revenue = np.round(quantity * unit_price * rng.uniform(0.9, 1.1, size=N_ROWS), 2)
    profit_margin = rng.uniform(0.05, 0.40, size=N_ROWS)
    profit = np.round(revenue * profit_margin, 2)

    # Ratings (mostly positive, with some low outliers)
    rating = np.clip(rng.normal(4.0, 0.8, size=N_ROWS), 1, 5).round(1)

    # Loyalty score in [0, 100]
    loyalty_score = np.clip(rng.normal(60, 20, size=N_ROWS), 0, 100).round(1)

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:05d}" for i in range(1, N_ROWS + 1)],
            "timestamp": timestamps,
            "country": rng.choice(COUNTRIES, size=N_ROWS),
            "gender": rng.choice(GENDERS, size=N_ROWS, p=[0.48, 0.50, 0.02]),
            "age": rng.integers(18, 75, size=N_ROWS),
            "category": category,
            "product": product,
            "payment_method": rng.choice(PAYMENT_METHODS, size=N_ROWS),
            "quantity": quantity,
            "unit_price": unit_price,
            "revenue": revenue,
            "profit": profit,
            "rating": rating,
            "loyalty_score": loyalty_score,
            "is_returned": rng.choice([True, False], size=N_ROWS, p=[0.08, 0.92]),
        }
    )
    return df


def inject_data_quality_issues(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add realistic data-quality issues:

    - ~3% missing values in several columns
    - 15 duplicate rows
    - A small set of extreme outliers in revenue
    - One constant column ("source") and one high-cardinality
      column ("customer_note")
    """
    rng = np.random.default_rng(RANDOM_STATE)
    df = df.copy()

    # Missing values (~3% in specific columns)
    for col in ["age", "unit_price", "rating", "loyalty_score", "payment_method"]:
        mask = rng.random(len(df)) < 0.03
        df.loc[mask, col] = np.nan

    # Duplicate rows (15)
    dup_indices = rng.choice(len(df), size=15, replace=False)
    duplicates = df.iloc[dup_indices].copy()
    df = pd.concat([df, duplicates], ignore_index=True)

    # Outliers in revenue (5 extreme values)
    outlier_indices = rng.choice(len(df), size=5, replace=False)
    df.loc[outlier_indices, "revenue"] = df.loc[outlier_indices, "revenue"] * 20

    # Constant column
    df["source"] = "web"

    # High-cardinality text column
    df["customer_note"] = [
        rng.choice([
            "Please deliver before 5pm",
            "Gift wrap needed",
            "Leave at front door",
            "Ring doorbell",
            "Call on arrival",
            "Signature required",
        ])
        for _ in range(len(df))
    ]

    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main() -> None:
    """Generate and save the sample dataset."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Generating sample sales dataset...")
    df = generate_dataset()
    print(f"  - Base rows: {len(df):,}")
    print("Injecting data-quality issues...")
    df = inject_data_quality_issues(df)
    print(f"  - Final rows: {len(df):,}")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"✅ Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()