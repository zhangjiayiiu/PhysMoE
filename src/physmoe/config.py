from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "experiment": {
        "name": "physmoe",
        "output_dir": "outputs",
        "seeds": [2024, 2025, 2026],
        "device": "auto",
        "deterministic": True,
    },
    "data": {
        "root": "data/site",
        "glob": "*.csv",
        "timestamp_col": "timestamp",
        "target_col": "power",
        "feature_cols": None,
        "sort_files_naturally": True,
        "drop_duplicate_timestamps": True,
        "missing": "interpolate",
        "train_ratio": 0.7,
        "val_ratio": 0.1,
        "test_ratio": 0.2,
        "window_step": 1,
        "night_start_hour": 18,
        "night_end_hour": 6,
        "cmax_quantile": 0.99,
        "cmax_group": "minute_of_day",
    },
    "model": {
        "seq_len": 96,
        "pred_len": 4,
        "d_model": 64,
        "router_hidden": 32,
        "patch_len": 1,
        "stride": 1,
        "trend_kernel": 3,
        "router_tau": 0.05,
        "revin_affine": True,
        "revin_eps": 1e-5,
    },
    "train": {
        "epochs": 40,
        "batch_size": 32,
        "learning_rate": 1e-4,
        "weight_decay": 0.0,
        "patience": 5,
        "num_workers": 0,
        "gradient_clip": 1.0,
        "amp": False,
        "shuffle_train": True,
        "lambda_cap": 0.0,
        "lambda_night": 0.0,
    },
    "evaluation": {
        "smape_eps": 1e-6,
        "nrmse_denominator": "mean_abs",
        "save_predictions": True,
    },
}


def _deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    config = _deep_update(deepcopy(DEFAULT_CONFIG), user_config)
    validate_config(config)
    config["_config_path"] = str(path.resolve())
    return config


def save_config(config: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in config.items() if not str(k).startswith("_")}
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)


def validate_config(config: Dict[str, Any]) -> None:
    data = config["data"]
    model = config["model"]
    train = config["train"]

    ratios = float(data["train_ratio"]) + float(data["val_ratio"]) + float(data["test_ratio"])
    if abs(ratios - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.")
    if int(model["seq_len"]) < int(model["patch_len"]):
        raise ValueError("seq_len must be greater than or equal to patch_len.")
    if int(model["pred_len"]) < 1:
        raise ValueError("pred_len must be positive.")
    if int(train["epochs"]) < 1 or int(train["batch_size"]) < 1:
        raise ValueError("epochs and batch_size must be positive.")
