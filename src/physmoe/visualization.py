from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_prediction(y_true: np.ndarray, y_pred: np.ndarray, output: str | Path, max_points: int = 200) -> None:
    y_true = np.asarray(y_true).reshape(-1)[:max_points]
    y_pred = np.asarray(y_pred).reshape(-1)[:max_points]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_true, label="Ground Truth")
    ax.plot(y_pred, label="PhysMoE")
    ax.set_xlabel("Forecasted Point")
    ax.set_ylabel("PV Power")
    ax.legend(frameon=False)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_routing(weights: np.ndarray, output: str | Path) -> None:
    weights = np.asarray(weights)
    if weights.ndim == 4:
        weights = weights.mean(axis=1)
    if weights.ndim == 3:
        weights = weights[0]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(weights[:, 0], label="Steady-State Expert")
    ax.plot(weights[:, 1], label="Meteorological Volatility Expert")
    ax.set_xlabel("Patch / Time-step Token")
    ax.set_ylabel("Routing Probability")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_attention(attention: np.ndarray, output: str | Path, title: str = "Attention") -> None:
    attention = np.asarray(attention)
    while attention.ndim > 2:
        attention = attention.mean(axis=0)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    image = ax.imshow(attention, aspect="auto", origin="lower")
    ax.set_xlabel("Key Token")
    ax.set_ylabel("Query Token")
    ax.set_title(title)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def benchmark_model(
    model: torch.nn.Module,
    example: torch.Tensor,
    warmup: int = 100,
    iterations: int = 1000,
) -> Dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    example = example.to(device)
    with torch.no_grad():
        for _ in range(warmup):
            model(example)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            model(example)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    latency_ms = elapsed / iterations * 1000.0
    return {"latency_ms": latency_ms, "fps": 1000.0 / latency_ms}
