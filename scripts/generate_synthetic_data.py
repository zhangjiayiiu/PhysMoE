#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a small synthetic PV dataset for smoke tests.")
    parser.add_argument("--output", default="data/synthetic")
    parser.add_argument("--rows", type=int, default=3000)
    args = parser.parse_args()

    rng = np.random.default_rng(2026)
    timestamps = pd.date_range("2023-01-01", periods=args.rows, freq="15min")
    hour = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
    daylight = np.clip(np.sin(np.pi * (hour - 6.0) / 12.0), 0.0, None)
    cloud = np.clip(0.35 + 0.25 * np.sin(np.arange(args.rows) / 35.0) + 0.15 * rng.normal(size=args.rows), 0, 1)
    irradiance = np.clip(1000 * daylight * (1 - 0.75 * cloud) + 20 * rng.normal(size=args.rows), 0, None)
    temperature = 18 + 8 * np.sin(2 * np.pi * np.arange(args.rows) / 96 - 1.2) + rng.normal(size=args.rows)
    humidity = np.clip(65 + 20 * cloud + 5 * rng.normal(size=args.rows), 20, 100)
    power = np.clip(0.82 * irradiance / 1000 + 0.02 * rng.normal(size=args.rows), 0, None)

    frame = pd.DataFrame({
        "timestamp": timestamps,
        "power": power,
        "irradiance": irradiance,
        "temperature": temperature,
        "humidity": humidity,
        "cloud_coverage": cloud,
    })
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    midpoint = len(frame) // 2
    frame.iloc[:midpoint].to_csv(output / "part_001.csv", index=False)
    frame.iloc[midpoint:].to_csv(output / "part_002.csv", index=False)
    print(output)


if __name__ == "__main__":
    main()
