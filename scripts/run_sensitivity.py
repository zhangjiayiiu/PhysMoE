#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

from physmoe.config import load_config
from physmoe.engine import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tau, K, or regularization sensitivity experiments.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--parameter", required=True, choices=["tau", "K", "lambda"])
    args = parser.parse_args()
    base = load_config(args.config)

    if args.parameter == "tau":
        settings = [(value, value) for value in [0.01, 0.05, 0.1, 0.5, 1.0]]
    elif args.parameter == "K":
        settings = [(value, value) for value in [3, 5, 7, 9, 11]]
    else:
        settings = [(value, value) for value in [0.0, 1e-4, 1e-3, 1e-2]]

    rows = []
    for label, value in settings:
        config = deepcopy(base)
        if args.parameter == "tau":
            config["model"]["router_tau"] = float(value)
        elif args.parameter == "K":
            config["model"]["trend_kernel"] = int(value)
        else:
            config["train"]["lambda_cap"] = float(value)
            config["train"]["lambda_night"] = float(value)
        config["experiment"]["name"] = f"{base['experiment']['name']}_{args.parameter}_{label}"
        summary = run_experiment(config)
        rows.append({"parameter": args.parameter, "value": value, **summary})

    output = Path(base["experiment"]["output_dir"]) / f"{base['experiment']['name']}_{args.parameter}_sensitivity.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
