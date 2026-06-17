#!/usr/bin/env python
from __future__ import annotations

import argparse
import json

import numpy as np

from physmoe.metrics import compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute all metrics from predictions.npz.")
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()
    payload = np.load(args.predictions)
    metrics = compute_metrics(payload["y_true"], payload["y_pred"], payload["y_persistence"])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
