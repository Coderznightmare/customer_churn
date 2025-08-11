from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml.train import main as train_main


def test_train_runs_fast(tmp_path: Path):
    # Ensure processed data exists
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([
        {"tenure": 1, "MonthlyCharges": 10.0, "TotalCharges": 10.0, "gender": "Male", "Churn": "No"},
        {"tenure": 2, "MonthlyCharges": 20.0, "TotalCharges": 40.0, "gender": "Female", "Churn": "Yes"},
        {"tenure": 3, "MonthlyCharges": 30.0, "TotalCharges": 90.0, "gender": "Female", "Churn": "No"},
        {"tenure": 4, "MonthlyCharges": 40.0, "TotalCharges": 160.0, "gender": "Male", "Churn": "Yes"},
    ])
    df.to_parquet(processed_dir / "churn_processed.parquet", index=False)

    result = train_main("config/config.yml", models=["logreg"], n_trials=1)
    assert result["name"] == "logreg"
    assert Path(result["path"]).exists()

