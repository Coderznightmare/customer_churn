## Customer Churn Prediction (ETL + ML + API + Monitoring)

Production-ready reference project implementing an end-to-end customer churn pipeline:

- ETL with Airflow: ingest → transform → load
- ML training: split → tune → evaluate → persist
- FastAPI prediction service
- Streamlit monitoring dashboard (drift + performance)
- Docker and docker-compose for local stack (Postgres + Airflow + API)
- CI with GitHub Actions (lint, test, build)

### Quickstart

Requirements: Python 3.10+, Docker, docker-compose

1) Create virtual env and install deps

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell
pip install -r requirements.txt
```

2) Explore the sample data

```bash
python -m pip install jupyter
jupyter notebook notebooks/exploratory.ipynb
```

3) Run ETL locally (without Airflow)

```bash
python -m etl.extract_load --config config/config.yml --to-parquet
```

4) Train models

```bash
python -m ml.train --config config/config.yml --models logreg random_forest xgboost
```

5) Run API locally

```bash
uvicorn api.app:app --reload --port 8000
```

6) Streamlit dashboard

```bash
streamlit run monitoring/dashboard.py
```

### Docker compose (local stack)

```bash
docker compose up --build
```

Services: Postgres, Airflow (webserver: http://localhost:8080), API (http://localhost:8000/docs)

### Project structure

```
customer_churn/
  README.md
  requirements.txt
  docker-compose.yml
  Dockerfile
  config/
    config.yml
  data/
    raw/
    processed/
  etl/
    __init__.py
    dags/
      etl_churn_dag.py
    transforms.py
    extract_load.py
  ml/
    __init__.py
    train.py
    models.py
    predict.py
  api/
    __init__.py
    app.py
  monitoring/
    __init__.py
    dashboard.py
  models/
    README.md
  reports/
    evaluation.json
  tests/
    __init__.py
    test_transforms.py
    test_train.py
    test_api.py
  notebooks/
    exploratory.ipynb
  .github/
    workflows/
      ci.yml
```

### Configuration

See `config/config.yml`. Supports local filesystem (default), optional S3/GCS, Postgres target for ETL load, and model hyperparameters.

### Notes

- XGBoost is optional; if not available, training will skip it. Docker images include it by default.
- Minimal sample dataset included in `data/raw/telecom_churn_sample.csv`.

