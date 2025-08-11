from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split


def _feasible_stratify(y: pd.Series, n_train: int, n_test: int) -> bool:
    if y.nunique() < 2:
        return False
    counts = y.value_counts()
    if counts.min() < 2:
        return False
    if n_test < y.nunique() or n_train < y.nunique():
        return False
    return True

from .models import build_pipeline, build_preprocessing, get_estimator, get_optuna_space


def read_config(path: str | Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def stratified_split(
    df: pd.DataFrame,
    target: str,
    test_size: float,
    val_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = df[target]
    X = df.drop(columns=[target])

    if len(y) < 10:
        n_samples = len(y)
        n_classes = y.nunique()
        test_size_int = max(2, n_classes)
        train_size_int = n_samples - test_size_int
        use_stratify = _feasible_stratify(y, train_size_int, test_size_int)
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size_int, random_state=random_state, stratify=y if use_stratify else None
        )
        if len(y_train_val) < 4 or not _feasible_stratify(y_train_val, len(y_train_val) // 2, len(y_train_val) // 2):
            X_train, y_train = X_train_val, y_train_val
            X_val, y_val = X_train_val.copy(), y_train_val.copy()
        else:
            val_size_int = max(2, min(len(y_train_val) // 2, y_train_val.nunique()))
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_val,
                y_train_val,
                test_size=val_size_int,
                random_state=random_state,
                stratify=y_train_val if _feasible_stratify(y_train_val, len(y_train_val) - val_size_int, val_size_int) else None,
            )
    else:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y if y.nunique() >= 2 else None
        )
        val_size_adj = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=val_size_adj,
            random_state=random_state,
            stratify=y_train_val if y_train_val.nunique() >= 2 else None,
        )
    df_train = X_train.copy()
    df_train[target] = y_train.values
    df_val = X_val.copy()
    df_val[target] = y_val.values
    df_test = X_test.copy()
    df_test[target] = y_test.values
    return df_train, df_val, df_test


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> Dict:
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(2 * (precision_score(y_true, y_pred) * recall_score(y_true, y_pred)) / max(precision_score(y_true, y_pred) + recall_score(y_true, y_pred), 1e-9)),
    }
    cm = confusion_matrix(y_true, y_pred).tolist()
    metrics["confusion_matrix"] = cm
    return metrics


def train_and_tune(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    target: str,
    numerical: List[str],
    categorical: List[str],
    model_name: str,
    n_trials: int,
    random_state: int,
):
    preprocessor = build_preprocessing(numerical, categorical)

    def objective(trial: optuna.Trial) -> float:
        est = get_estimator(model_name)
        params = get_optuna_space(model_name)(trial)
        est.set_params(**params)
        pipe = build_pipeline(preprocessor, est)
        pipe.fit(df_train.drop(columns=[target]), (df_train[target] == "Yes").astype(int))
        y_val_prob = pipe.predict_proba(df_val.drop(columns=[target]))[:, 1]
        score = roc_auc_score((df_val[target] == "Yes").astype(int), y_val_prob)
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_trial.params
    best_est = get_estimator(model_name)
    best_est.set_params(**best_params)
    best_pipe = build_pipeline(preprocessor, best_est)
    best_pipe.fit(df_train.drop(columns=[target]), (df_train[target] == "Yes").astype(int))

    return best_pipe, study.best_value, best_params


def save_artifacts(model: object, model_dir: str, project_version: str) -> str:
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    model_path = Path(model_dir) / f"model_{project_version}_{ts}.joblib"
    joblib.dump(model, model_path)
    return str(model_path)


def main(config_path: str, models: List[str] | None = None, n_trials: int | None = None) -> Dict:
    cfg = read_config(config_path)
    processed_path = Path(cfg["data"]["processed_dir"]) / cfg["data"]["processed_filename"]
    df = pd.read_parquet(processed_path)

    df_train, df_val, df_test = stratified_split(
        df,
        target=cfg["data"]["target"],
        test_size=cfg["training"]["test_size"],
        val_size=cfg["training"]["val_size"],
        random_state=cfg["training"]["random_state"],
    )

    # Filter features to those present in the dataframe
    available_columns = set(df_train.columns)
    numerical_features = [c for c in cfg["features"]["numerical"] if c in available_columns]
    categorical_features = [c for c in cfg["features"]["categorical"] if c in available_columns]

    candidate_models = models or cfg["training"]["models"]
    best_overall = {
        "name": None,
        "auc": -1.0,
        "params": None,
        "path": None,
    }

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    for m in candidate_models:
        try:
            pipe, best_auc, params = train_and_tune(
                df_train,
                df_val,
                cfg["data"]["target"],
                numerical_features,
                categorical_features,
                m,
                n_trials or cfg["training"]["n_trials"],
                cfg["training"]["random_state"],
            )
        except Exception as e:  # skip unavailable models, e.g., xgboost missing
            print(f"Skipping model {m}: {e}")
            continue

        if best_auc > best_overall["auc"]:
            best_overall.update({"name": m, "auc": best_auc, "params": params, "path": None})
            # Hold-out test evaluation
            y_test_prob = pipe.predict_proba(df_test.drop(columns=[cfg["data"]["target"]]))[:, 1]
            y_test_true = (df_test[cfg["data"]["target"]] == "Yes").astype(int)
            eval_metrics = evaluate_predictions(y_test_true, y_test_prob, cfg["training"]["threshold"])
            eval_metrics["best_model"] = m
            eval_metrics["best_params"] = params
            with open(reports_dir / "evaluation.json", "w", encoding="utf-8") as f:
                json.dump(eval_metrics, f, indent=2)

            model_path = save_artifacts(pipe, str(model_dir), cfg["project"]["version"])
            best_overall["path"] = model_path

    return best_overall


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train churn models")
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", nargs="*", default=None, help="Subset of models to train")
    parser.add_argument("--n-trials", type=int, default=None, help="Optuna trials per model")
    args = parser.parse_args()

    result = main(args.config, models=args.models, n_trials=args.n_trials)
    print(json.dumps(result))

