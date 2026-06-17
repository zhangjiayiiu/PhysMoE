#!/usr/bin/env python
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from physmoe.config import load_config
from physmoe.engine import run_experiment
from physmoe.utils import save_json


HORIZONS = {"15min": 1, "30min": 2, "60min": 4, "2h": 8, "4h": 16, "8h": 32}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all six forecasting horizons.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    base = load_config(args.config)
    summaries = {}
    for label, pred_len in HORIZONS.items():
        config = deepcopy(base)
        config["model"]["pred_len"] = pred_len
        config["experiment"]["name"] = f"{base['experiment']['name']}_{label}"
        summaries[label] = run_experiment(config)
    output = Path(base["experiment"]["output_dir"]) / base["experiment"]["name"]
    save_json(summaries, output / "all_horizons_summary.json")


if __name__ == "__main__":
    main()
