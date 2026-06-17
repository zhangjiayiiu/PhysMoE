#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from physmoe.checkpoint import load_checkpoint
from physmoe.config import load_config
from physmoe.data import build_data_bundle
from physmoe.engine import make_loaders
from physmoe.utils import resolve_device
from physmoe.visualization import plot_attention, plot_routing


def main() -> None:
    parser = argparse.ArgumentParser(description="Export routing and attention visualizations.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="visualizations")
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(config["experiment"].get("device", "auto"))
    bundle = build_data_bundle(config)
    _, _, test_loader = make_loaders(bundle, config)
    model, _ = load_checkpoint(config, bundle, args.checkpoint, device)

    batch = next(iter(test_loader))
    x = batch["x"].to(device)
    with torch.no_grad():
        _, aux = model(x, return_aux=True)

    index = min(args.sample, x.shape[0] - 1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    plot_routing(aux["routing_weights"][index].cpu().numpy(), output / "routing.png")
    plot_attention(aux["sse_attention"][index].cpu().numpy(), output / "sse_attention.png", "SSE Self-Attention")
    plot_attention(aux["weather_self_attention"][index].cpu().numpy(), output / "weather_attention.png", "Meteorological Self-Attention")
    plot_attention(aux["weather_power_cross_attention"][index].cpu().numpy(), output / "cross_attention.png", "Weather-Guided Cross-Attention")


if __name__ == "__main__":
    main()
