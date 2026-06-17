from __future__ import annotations

from typing import Dict

import numpy as np


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_persistence: np.ndarray,
    *,
    smape_eps: float = 1e-6,
    nrmse_denominator: str = "mean_abs",
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_persistence = np.asarray(y_persistence, dtype=np.float64)

    if not (y_true.shape == y_pred.shape == y_persistence.shape):
        raise ValueError("y_true, y_pred, and y_persistence must have identical shapes.")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all() and np.isfinite(y_persistence).all()):
        raise ValueError("Metric inputs contain NaN or Inf.")

    error = y_true - y_pred
    mse = float(np.mean(error ** 2))
    mae = float(np.mean(np.abs(error)))

    smape_denom = np.abs(y_true) + np.abs(y_pred)
    mask = smape_denom > smape_eps
    smape = float(np.mean(2.0 * np.abs(error[mask]) / smape_denom[mask]) * 100.0) if mask.any() else 0.0

    if nrmse_denominator == "mean_abs":
        denominator = float(np.mean(np.abs(y_true)))
    elif nrmse_denominator == "range":
        denominator = float(np.max(y_true) - np.min(y_true))
    else:
        raise ValueError("nrmse_denominator must be 'mean_abs' or 'range'.")
    nrmse = float(np.sqrt(mse) / denominator * 100.0) if denominator > smape_eps else float("nan")

    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > smape_eps else float("nan")

    persistence_mse = float(np.mean((y_true - y_persistence) ** 2))
    forecast_skill = float((1.0 - mse / persistence_mse) * 100.0) if persistence_mse > smape_eps else float("nan")

    return {
        "MSE": mse,
        "MAE": mae,
        "sMAPE": smape,
        "nRMSE": nrmse,
        "R2": r2,
        "FS": forecast_skill,
        "Persistence_MSE": persistence_mse,
        "Target_MeanAbs": float(np.mean(np.abs(y_true))),
        "Target_Variance": float(np.var(y_true)),
    }
