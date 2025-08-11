from __future__ import annotations

from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# Airflow runs from /opt/airflow. Ensure project code is mounted there via docker-compose.
from etl.extract_load import main as etl_main


CONFIG_PATH = str(Path("config/config.yml"))


def _run_etl() -> None:
    etl_main(CONFIG_PATH, to_parquet=True, to_postgres=False)


with DAG(
    dag_id="etl_churn_dag",
    schedule_interval=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["churn", "etl"],
) as dag:
    run_etl = PythonOperator(task_id="run_etl", python_callable=_run_etl)

    run_etl

