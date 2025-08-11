from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd


@dataclass
class LoadedModel:
    model: Any
    version: str
    path: str


def load_latest_model(models_dir: str = "models") -> Optional[LoadedModel]:
    paths = sorted(glob.glob(str(Path(models_dir) / "model_*_*.joblib")))
    if not paths:
        return None
    latest = paths[-1]
    model = joblib.load(latest)
    # Extract version from filename: model_{version}_{timestamp}.joblib
    name = Path(latest).name
    parts = name.split("_")
    version = parts[1] if len(parts) >= 3 else "unknown"
    return LoadedModel(model=model, version=version, path=latest)


def predict_payload(model: Any, payload: Dict[str, Any]) -> Tuple[int, float]:
    df = pd.DataFrame([payload])
    proba = model.predict_proba(df)[:, 1][0]
    label = int(proba >= 0.5)
    return label, float(proba)

