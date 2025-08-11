from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yaml
from sqlalchemy import create_engine

from .transforms import clean_telco, feature_engineer, load_raw_csv


def read_config(path: str | Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract(raw_path: str) -> pd.DataFrame:
    return load_raw_csv(raw_path)


def transform(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_telco(df)
    df = feature_engineer(df)
    return df


def save_parquet(df: pd.DataFrame, processed_dir: str, processed_filename: str) -> str:
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / processed_filename
    df.to_parquet(out_path, index=False)
    return str(out_path)


def load_to_postgres(df: pd.DataFrame, uri: str, table: str) -> None:
    engine = create_engine(uri)
    with engine.begin() as conn:
        df.to_sql(table, con=conn, if_exists="replace", index=False)


def main(config_path: str, to_parquet: bool = True, to_postgres: bool = False) -> dict:
    cfg = read_config(config_path)
    raw_path = cfg["data"]["raw_path"]
    df_raw = extract(raw_path)
    df = transform(df_raw)

    artifacts: dict[str, Optional[str]] = {"parquet": None, "postgres_table": None}

    if to_parquet:
        artifacts["parquet"] = save_parquet(
            df,
            cfg["data"]["processed_dir"],
            cfg["data"]["processed_filename"],
        )

    if to_postgres or cfg["database"]["load_to_postgres"]:
        load_to_postgres(df, cfg["database"]["uri"], cfg["database"]["table"])
        artifacts["postgres_table"] = cfg["database"]["table"]

    return artifacts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETL for churn dataset")
    parser.add_argument("--config", required=True, help="Path to config.yml")
    parser.add_argument("--to-parquet", action="store_true", help="Write processed parquet")
    parser.add_argument("--to-postgres", action="store_true", help="Load processed to Postgres")
    args = parser.parse_args()

    outputs = main(args.config, to_parquet=args.to_parquet, to_postgres=args.to_postgres)
    print(json.dumps(outputs))

