from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def load_raw_csv(csv_path: str) -> pd.DataFrame:
    """Load raw Telco churn CSV.

    Args:
        csv_path: Path to raw CSV file.

    Returns:
        DataFrame with raw data.
    """
    df = pd.read_csv(csv_path)
    return df


def clean_telco(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Telco churn dataset and standardize schema.

    - Strips whitespace in column names
    - Coerces TotalCharges to numeric
    - Drops rows with missing target
    - Normalizes target to Yes/No strings

    Args:
        df: Raw dataframe

    Returns:
        Cleaned dataframe
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Drop rows with missing target BEFORE coercing objects to string
    if "Churn" in df.columns:
        df = df[~df["Churn"].isna()].copy()
        # Normalize target to Yes/No
        df["Churn"] = df["Churn"].replace({"1": "Yes", "0": "No", 1: "Yes", 0: "No"})

    # Trim strings for non-target object columns
    object_cols = [c for c in df.select_dtypes(include=["object"]).columns if c != "Churn"]
    for col in object_cols:
        df[col] = df[col].astype(str).str.strip()

    # Fill simple missing values
    numeric_cols: List[str] = (
        [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in df.columns]
    )
    for col in numeric_cols:
        df[col] = df[col].astype(float)
        df[col] = df[col].fillna(df[col].median())

    # For categoricals, fill missing with most frequent
    categorical_cols = [
        c
        for c in df.columns
        if df[c].dtype == "object" and c not in {"customerID", "Churn"}
    ]
    for col in categorical_cols:
        mode = df[col].mode(dropna=True)
        fill_value = mode.iloc[0] if not mode.empty else "Unknown"
        df[col] = df[col].fillna(fill_value)

    return df


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Create simple features for churn model.

    - tenure buckets
    - charges per tenure ratio
    """
    df = df.copy()
    if "tenure" in df.columns:
        df["tenure_bucket"] = pd.cut(
            df["tenure"], bins=[-np.inf, 6, 12, 24, 48, np.inf], labels=["<=6", "6-12", "12-24", "24-48", ">48"],
        ).astype(str)
    if {"MonthlyCharges", "tenure"}.issubset(df.columns):
        df["charges_per_tenure"] = df["MonthlyCharges"] / (df["tenure"].replace(0, np.nan))
        df["charges_per_tenure"] = df["charges_per_tenure"].fillna(0.0)
    return df

