#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from physmoe.visualization import plot_prediction


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot predictions saved by evaluation/training.")
    parser.add_argument("--predictions", required=True, help="Path to predictions.npz")
    parser.add_argument("--output", default="trajectory.png")
    parser.add_argument("--max-points", type=int, default=200)
    args = parser.parse_args()
    payload = np.load(args.predictions)
    plot_prediction(payload["y_true"], payload["y_pred"], args.output, args.max_points)
    print(Path(args.output))


if __name__ == "__main__":
    main()
