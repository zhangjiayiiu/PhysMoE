from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def natural_key(path: Path) -> List[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def list_csv_files(root: str | Path, pattern: str = "*.csv", natural_sort: bool = True) -> List[Path]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    files = list(root.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} were found in {root}")
    return sorted(files, key=natural_key if natural_sort else lambda p: p.name)


def load_site_dataframe(data_cfg: Dict) -> Tuple[pd.DataFrame, List[Path]]:
    files = list_csv_files(
        data_cfg["root"],
        pattern=data_cfg.get("glob", "*.csv"),
        natural_sort=bool(data_cfg.get("sort_files_naturally", True)),
    )
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame["__source_file__"] = path.name
        frames.append(frame)
    frame = pd.concat(frames, axis=0, ignore_index=True)

    timestamp_col = data_cfg["timestamp_col"]
    target_col = data_cfg["target_col"]
    if timestamp_col not in frame.columns:
        raise KeyError(f"timestamp_col={timestamp_col!r} is not present in the CSV files.")
    if target_col not in frame.columns:
        raise KeyError(f"target_col={target_col!r} is not present in the CSV files.")

    frame[timestamp_col] = pd.to_datetime(frame[timestamp_col], errors="coerce")
    frame = frame.dropna(subset=[timestamp_col]).sort_values(timestamp_col).reset_index(drop=True)
    if data_cfg.get("drop_duplicate_timestamps", True):
        frame = frame.drop_duplicates(subset=[timestamp_col], keep="last").reset_index(drop=True)

    feature_cols = data_cfg.get("feature_cols")
    if feature_cols is None:
        excluded = {timestamp_col, "__source_file__"}
        feature_cols = [
            column for column in frame.columns
            if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
        ]
    feature_cols = list(feature_cols)
    if target_col not in feature_cols:
        feature_cols.insert(0, target_col)

    for column in feature_cols:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    missing = str(data_cfg.get("missing", "interpolate")).lower()
    if missing == "interpolate":
        frame[feature_cols] = frame[feature_cols].interpolate(method="linear", limit_direction="both")
    elif missing == "ffill":
        frame[feature_cols] = frame[feature_cols].ffill().bfill()
    elif missing == "drop":
        frame = frame.dropna(subset=feature_cols)
    elif missing == "none":
        pass
    else:
        raise ValueError(f"Unsupported missing-value strategy: {missing}")

    if frame[feature_cols].isna().any().any():
        missing_columns = frame[feature_cols].columns[frame[feature_cols].isna().any()].tolist()
        raise ValueError(f"Missing values remain after preprocessing in columns: {missing_columns}")

    frame.attrs["feature_cols"] = feature_cols
    return frame.reset_index(drop=True), files


def chronological_split(frame: pd.DataFrame, data_cfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(frame)
    train_end = int(n * float(data_cfg["train_ratio"]))
    val_end = train_end + int(n * float(data_cfg["val_ratio"]))
    if train_end <= 0 or val_end <= train_end or val_end >= n:
        raise ValueError("The configured split ratios produce an empty split.")
    return (
        frame.iloc[:train_end].copy(),
        frame.iloc[train_end:val_end].copy(),
        frame.iloc[val_end:].copy(),
    )


@dataclass
class PhysicalReferences:
    cmax_by_key: Dict[int, float]
    global_cmax: float
    quantile: float
    grouping: str
    night_start_hour: int
    night_end_hour: int

    @classmethod
    def fit(cls, train_frame: pd.DataFrame, data_cfg: Dict) -> "PhysicalReferences":
        timestamp_col = data_cfg["timestamp_col"]
        target_col = data_cfg["target_col"]
        quantile = float(data_cfg.get("cmax_quantile", 0.99))
        grouping = str(data_cfg.get("cmax_group", "minute_of_day"))

        timestamps = pd.to_datetime(train_frame[timestamp_col])
        if grouping == "minute_of_day":
            keys = timestamps.dt.hour * 60 + timestamps.dt.minute
        elif grouping == "hour":
            keys = timestamps.dt.hour
        else:
            raise ValueError("cmax_group must be 'minute_of_day' or 'hour'.")

        grouped = train_frame.assign(__key__=keys).groupby("__key__")[target_col].quantile(quantile)
        return cls(
            cmax_by_key={int(k): float(v) for k, v in grouped.items()},
            global_cmax=float(train_frame[target_col].quantile(quantile)),
            quantile=quantile,
            grouping=grouping,
            night_start_hour=int(data_cfg.get("night_start_hour", 18)),
            night_end_hour=int(data_cfg.get("night_end_hour", 6)),
        )

    def _key(self, timestamp: pd.Timestamp) -> int:
        if self.grouping == "minute_of_day":
            return int(timestamp.hour * 60 + timestamp.minute)
        return int(timestamp.hour)

    def cmax(self, timestamps: Sequence[pd.Timestamp]) -> np.ndarray:
        return np.asarray(
            [self.cmax_by_key.get(self._key(pd.Timestamp(ts)), self.global_cmax) for ts in timestamps],
            dtype=np.float32,
        )

    def night_mask(self, timestamps: Sequence[pd.Timestamp]) -> np.ndarray:
        values = []
        for ts in timestamps:
            hour = pd.Timestamp(ts).hour
            if self.night_start_hour > self.night_end_hour:
                is_night = hour >= self.night_start_hour or hour < self.night_end_hour
            else:
                is_night = self.night_start_hour <= hour < self.night_end_hour
            values.append(float(is_night))
        return np.asarray(values, dtype=np.float32)


class PVWindowDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        feature_cols: Sequence[str],
        timestamp_col: str,
        target_col: str,
        seq_len: int,
        pred_len: int,
        step: int,
        references: PhysicalReferences,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.feature_cols = list(feature_cols)
        self.timestamp_col = timestamp_col
        self.target_col = target_col
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.step = int(step)
        self.references = references

        self.values = self.frame[self.feature_cols].to_numpy(dtype=np.float32)
        self.target_idx = self.feature_cols.index(target_col)
        self.timestamps = pd.to_datetime(self.frame[timestamp_col]).to_numpy()
        max_start = len(self.frame) - self.seq_len - self.pred_len
        self.starts = list(range(0, max_start + 1, self.step)) if max_start >= 0 else []
        if not self.starts:
            raise ValueError(
                f"Split has {len(self.frame)} rows, which is insufficient for seq_len={seq_len} "
                f"and pred_len={pred_len}."
            )

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        start = self.starts[index]
        input_end = start + self.seq_len
        target_end = input_end + self.pred_len

        x = self.values[start:input_end]
        y = self.values[input_end:target_end, self.target_idx]
        future_timestamps = pd.to_datetime(self.timestamps[input_end:target_end])
        cmax = self.references.cmax(future_timestamps)
        night = self.references.night_mask(future_timestamps)
        persistence = np.repeat(x[-1, self.target_idx], self.pred_len).astype(np.float32)

        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "cmax": torch.from_numpy(cmax),
            "night": torch.from_numpy(night),
            "persistence": torch.from_numpy(persistence),
            "start_index": torch.tensor(start, dtype=torch.long),
        }


@dataclass
class DataBundle:
    train: PVWindowDataset
    val: PVWindowDataset
    test: PVWindowDataset
    feature_cols: List[str]
    target_idx: int
    references: PhysicalReferences
    source_files: List[Path]
    split_sizes: Dict[str, int]


def build_data_bundle(config: Dict) -> DataBundle:
    data_cfg = config["data"]
    model_cfg = config["model"]
    frame, files = load_site_dataframe(data_cfg)
    feature_cols = list(frame.attrs["feature_cols"])
    train_frame, val_frame, test_frame = chronological_split(frame, data_cfg)
    references = PhysicalReferences.fit(train_frame, data_cfg)

    kwargs = dict(
        feature_cols=feature_cols,
        timestamp_col=data_cfg["timestamp_col"],
        target_col=data_cfg["target_col"],
        seq_len=int(model_cfg["seq_len"]),
        pred_len=int(model_cfg["pred_len"]),
        step=int(data_cfg.get("window_step", 1)),
        references=references,
    )
    train = PVWindowDataset(train_frame, **kwargs)
    val = PVWindowDataset(val_frame, **kwargs)
    test = PVWindowDataset(test_frame, **kwargs)
    target_idx = feature_cols.index(data_cfg["target_col"])

    return DataBundle(
        train=train,
        val=val,
        test=test,
        feature_cols=feature_cols,
        target_idx=target_idx,
        references=references,
        source_files=files,
        split_sizes={"train_rows": len(train_frame), "val_rows": len(val_frame), "test_rows": len(test_frame)},
    )
