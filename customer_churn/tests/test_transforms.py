from __future__ import annotations

import pandas as pd

from etl.transforms import clean_telco, feature_engineer


def test_clean_telco_handles_missing_and_types():
    df = pd.DataFrame({
        "tenure": [1, 2, None],
        "MonthlyCharges": [10.0, None, 30.0],
        "TotalCharges": ["20.0", " ", None],
        "Churn": ["Yes", "No", None],
        "gender": ["Male", "Female", "Female"],
    })
    cleaned = clean_telco(df)
    assert cleaned["TotalCharges"].dtype.kind in {"f"}
    assert cleaned["MonthlyCharges"].isna().sum() == 0
    assert cleaned["tenure"].isna().sum() == 0
    assert cleaned.shape[0] == 2  # dropped missing target


def test_feature_engineer_creates_columns():
    df = pd.DataFrame({
        "tenure": [1, 12, 60],
        "MonthlyCharges": [10.0, 20.0, 30.0],
    })
    fe = feature_engineer(df)
    assert "tenure_bucket" in fe.columns
    assert "charges_per_tenure" in fe.columns

