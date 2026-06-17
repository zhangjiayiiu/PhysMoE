#!/usr/bin/env python
from __future__ import annotations

import argparse

from physmoe.ablation import SUPPORTED_ABLATIONS
from physmoe.config import load_config
from physmoe.engine import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PhysMoE ablation experiments.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--modes", nargs="*", default=sorted(SUPPORTED_ABLATIONS - {"none"}))
    args = parser.parse_args()
    config = load_config(args.config)
    for mode in args.modes:
        print(mode, run_experiment(config, ablation_mode=mode))


if __name__ == "__main__":
    main()
