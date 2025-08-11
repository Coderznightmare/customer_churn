### ETL DAG

- DAG id: `etl_churn_dag`
- Tasks: single Python task calling `etl.extract_load.main`
- Output: Parquet written to `data/processed/churn_processed.parquet` and optional Postgres load

