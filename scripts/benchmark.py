#!/usr/bin/env python
from __future__ import annotations

import argparse

import torch

from physmoe.config import load_config
from physmoe.data import build_data_bundle
from physmoe.engine import build_model
from physmoe.model import count_parameters
from physmoe.utils import resolve_device
from physmoe.visualization import benchmark_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure PhysMoE parameter count, latency, and FPS.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()

    config = load_config(args.config)
    bundle = build_data_bundle(config)
    device = resolve_device(config["experiment"].get("device", "auto"))
    model = build_model(config, bundle).to(device)
    example = torch.randn(
        args.batch_size,
        config["model"]["seq_len"],
        len(bundle.feature_cols),
        device=device,
    )
    result = benchmark_model(model, example, args.warmup, args.iterations)
    result["parameters"] = count_parameters(model)
    result["device"] = str(device)
    result["batch_size"] = args.batch_size
    print(result)


if __name__ == "__main__":
    main()
