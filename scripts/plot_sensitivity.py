#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a sensitivity CSV created by run_sensitivity.py.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", default="sensitivity.png")
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    x = frame["value"].astype(str)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, frame["MSE_mean"], marker="o", label="MSE")
    ax.plot(x, frame["MAE_mean"], marker="s", label="MAE")
    ax.set_xlabel(frame["parameter"].iloc[0])
    ax.set_ylabel("Metric")
    ax.legend(frameon=False)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(Path(args.output))


if __name__ == "__main__":
    main()
