#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate PhysMoE summary.json files into one CSV.")
    parser.add_argument("--root", default="outputs")
    parser.add_argument("--output", default="outputs/aggregated_results.csv")
    args = parser.parse_args()

    rows = []
    for path in Path(args.root).rglob("summary.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        summary = payload.get("summary", payload)
        rows.append({"path": str(path.parent), **summary})
    if not rows:
        raise FileNotFoundError(f"No summary.json files found below {args.root}")
    frame = pd.DataFrame(rows).sort_values("path")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(frame.to_string(index=False))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
