#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from physmoe.checkpoint import load_checkpoint
from physmoe.config import load_config
from physmoe.data import build_data_bundle
from physmoe.engine import evaluate_loader, make_loaders
from physmoe.model import PhysMoELoss
from physmoe.utils import resolve_device, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved PhysMoE checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ablation", default="none")
    parser.add_argument("--output", default="evaluation")
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(config["experiment"].get("device", "auto"))
    bundle = build_data_bundle(config)
    _, _, test_loader = make_loaders(bundle, config)
    model, _ = load_checkpoint(config, bundle, args.checkpoint, device, args.ablation)
    loss_fn = PhysMoELoss(config["train"].get("lambda_cap", 0.0), config["train"].get("lambda_night", 0.0))
    metrics, predictions = evaluate_loader(model, test_loader, device, config, loss_fn)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(metrics, output / "metrics.json")
    np.savez_compressed(output / "predictions.npz", **predictions)
    print(metrics)


if __name__ == "__main__":
    main()
