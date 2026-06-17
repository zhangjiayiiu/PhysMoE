#!/usr/bin/env python
from __future__ import annotations

import argparse

from physmoe.config import load_config
from physmoe.engine import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate PhysMoE.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument("--ablation", default="none", help="Ablation mode; default: none.")
    args = parser.parse_args()
    config = load_config(args.config)
    summary = run_experiment(config, ablation_mode=args.ablation)
    print(summary)


if __name__ == "__main__":
    main()
