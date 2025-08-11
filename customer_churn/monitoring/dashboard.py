from __future__ import annotations

from pathlib import Path
from typing import List

import json
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Churn Monitoring", layout="wide")
st.title("📉 Churn Model Monitoring Dashboard")

eval_path = Path("reports/evaluation.json")
log_path = Path("reports/predictions_log.csv")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Latest Evaluation")
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        st.json(metrics)
    else:
        st.info("No evaluation report found. Train a model to populate it.")

with col2:
    st.subheader("Recent Predictions Log")
    if log_path.exists():
        df_log = pd.read_csv(log_path)
        st.dataframe(df_log.tail(200), use_container_width=True)
    else:
        st.info("No predictions logged yet.")


st.subheader("Simple Drift Check (PSI)")

def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    # Protect against degenerate arrays
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    quantiles = np.linspace(0, 100, buckets + 1)
    cuts = np.unique(np.percentile(expected, quantiles))
    if len(cuts) < 2:
        return 0.0
    expected_bins = np.clip(np.digitize(expected, cuts, right=True) - 1, 0, len(cuts) - 2)
    actual_bins = np.clip(np.digitize(actual, cuts, right=True) - 1, 0, len(cuts) - 2)
    exp_counts = np.bincount(expected_bins, minlength=len(cuts) - 1) / len(expected)
    act_counts = np.bincount(actual_bins, minlength=len(cuts) - 1) / len(actual)
    # Avoid zeros
    exp_counts = np.where(exp_counts == 0, 1e-6, exp_counts)
    act_counts = np.where(act_counts == 0, 1e-6, act_counts)
    psi = np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts))
    return float(psi)


if log_path.exists():
    df_log = pd.read_csv(log_path)
    if "probability" in df_log.columns:
        probs = df_log["probability"].values
        baseline = probs[: max(50, len(probs) // 4)]
        recent = probs[-max(50, len(probs) // 4) :]
        psi = compute_psi(np.array(baseline), np.array(recent))
        st.metric("Probability PSI (baseline vs recent)", f"{psi:.4f}", help=">0.2 moderate drift, >0.3 significant drift")
else:
    st.info("No logs to compute drift.")

