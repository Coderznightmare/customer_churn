from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import optuna
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier  # type: ignore
except Exception:  # pragma: no cover
    XGBClassifier = None  # type: ignore


@dataclass
class FeatureConfig:
    numerical: List[str]
    categorical: List[str]


def build_preprocessing(numerical: List[str], categorical: List[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler(with_mean=False))])
    categorical_transformer = Pipeline(
        steps=[(
            "ohe",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        )]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical),
            ("cat", categorical_transformer, categorical),
        ]
    )
    return preprocessor


def get_estimator(name: str):
    name = name.lower()
    if name in {"logreg", "logistic", "logistic_regression"}:
        return LogisticRegression(max_iter=200, n_jobs=None)
    if name in {"rf", "random_forest"}:
        return RandomForestClassifier(n_estimators=200, random_state=42)
    if name in {"xgb", "xgboost"} and XGBClassifier is not None:
        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=2,
            random_state=42,
        )
    raise ValueError(f"Unknown or unavailable model: {name}")


def get_optuna_space(model_name: str):
    m = model_name.lower()
    if m in {"logreg", "logistic", "logistic_regression"}:
        def suggest(trial: optuna.Trial):
            C = trial.suggest_float("C", 1e-3, 10.0, log=True)
            penalty = trial.suggest_categorical("penalty", ["l2"])
            solver = trial.suggest_categorical("solver", ["lbfgs"])
            return {"C": C, "penalty": penalty, "solver": solver, "max_iter": 500}
        return suggest
    if m in {"rf", "random_forest"}:
        def suggest(trial: optuna.Trial):
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            }
        return suggest
    if m in {"xgb", "xgboost"} and XGBClassifier is not None:
        def suggest(trial: optuna.Trial):
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            }
        return suggest
    raise ValueError(f"No hyperparameter space for model: {model_name}")


def build_pipeline(preprocessor: ColumnTransformer, estimator) -> Pipeline:
    return Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])

