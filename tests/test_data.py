from pathlib import Path

import pandas as pd

from physmoe.config import load_config
from physmoe.data import build_data_bundle


def test_synthetic_data_bundle(tmp_path: Path):
    timestamps = pd.date_range("2024-01-01", periods=500, freq="15min")
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "power": range(500),
        "weather": range(500),
    })
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    frame.to_csv(data_dir / "part.csv", index=False)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(f"""
experiment:
  name: test
  seeds: [1]
data:
  root: {data_dir}
  timestamp_col: timestamp
  target_col: power
  feature_cols: [power, weather]
model:
  seq_len: 24
  pred_len: 4
train:
  epochs: 1
  batch_size: 8
""")
    config = load_config(config_path)
    bundle = build_data_bundle(config)
    sample = bundle.train[0]
    assert sample["x"].shape == (24, 2)
    assert sample["y"].shape == (4,)
