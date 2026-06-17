from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch

from .data import DataBundle
from .engine import build_model


def load_checkpoint(config: Dict, bundle: DataBundle, checkpoint_path: str | Path, device: torch.device, ablation_mode: str = "none"):
    model = build_model(config, bundle, ablation_mode=ablation_mode).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
