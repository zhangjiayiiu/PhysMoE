from __future__ import annotations

import csv
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .ablation import AblationPhysMoE
from .config import save_config
from .data import DataBundle, build_data_bundle
from .metrics import compute_metrics
from .model import PhysMoE, PhysMoEConfig, PhysMoELoss, count_parameters
from .utils import environment_manifest, save_json, set_seed, sha256_file, resolve_device


def build_model(config: Dict, bundle: DataBundle, ablation_mode: str = "none") -> torch.nn.Module:
    model_cfg = config["model"]
    cfg = PhysMoEConfig(
        seq_len=int(model_cfg["seq_len"]),
        pred_len=int(model_cfg["pred_len"]),
        num_features=len(bundle.feature_cols),
        target_idx=bundle.target_idx,
        d_model=int(model_cfg["d_model"]),
        router_hidden=int(model_cfg["router_hidden"]),
        patch_len=int(model_cfg["patch_len"]),
        stride=int(model_cfg["stride"]),
        trend_kernel=int(model_cfg["trend_kernel"]),
        router_tau=float(model_cfg["router_tau"]),
        revin_affine=bool(model_cfg["revin_affine"]),
        revin_eps=float(model_cfg["revin_eps"]),
    )
    return PhysMoE(cfg) if ablation_mode == "none" else AblationPhysMoE(cfg, mode=ablation_mode)


def make_loaders(bundle: DataBundle, config: Dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_cfg = config["train"]
    common = dict(
        batch_size=int(train_cfg["batch_size"]),
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    train_loader = DataLoader(bundle.train, shuffle=bool(train_cfg.get("shuffle_train", True)), **common)
    val_loader = DataLoader(bundle.val, shuffle=False, **common)
    test_loader = DataLoader(bundle.test, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def _move(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    config: Dict,
    loss_fn: Optional[PhysMoELoss] = None,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    model.eval()
    predictions, targets, persistence_values, starts = [], [], [], []
    loss_values = []
    with torch.no_grad():
        for batch in loader:
            batch = _move(batch, device)
            prediction = model(batch["x"])
            if loss_fn is not None:
                total_loss, _ = loss_fn(prediction, batch["y"], batch["cmax"], batch["night"])
                loss_values.append(float(total_loss.detach().cpu()))
            predictions.append(prediction.detach().cpu().numpy())
            targets.append(batch["y"].detach().cpu().numpy())
            persistence_values.append(batch["persistence"].detach().cpu().numpy())
            starts.append(batch["start_index"].detach().cpu().numpy())

    y_pred = np.concatenate(predictions, axis=0)
    y_true = np.concatenate(targets, axis=0)
    y_persistence = np.concatenate(persistence_values, axis=0)
    start_indices = np.concatenate(starts, axis=0)
    metrics = compute_metrics(
        y_true,
        y_pred,
        y_persistence,
        smape_eps=float(config["evaluation"].get("smape_eps", 1e-6)),
        nrmse_denominator=str(config["evaluation"].get("nrmse_denominator", "mean_abs")),
    )
    if loss_values:
        metrics["Objective"] = float(np.mean(loss_values))
    return metrics, {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_persistence": y_persistence,
        "start_indices": start_indices,
    }


def train_one_seed(
    config: Dict,
    seed: int,
    *,
    ablation_mode: str = "none",
) -> Dict[str, float]:
    set_seed(seed, deterministic=bool(config["experiment"].get("deterministic", True)))
    device = resolve_device(str(config["experiment"].get("device", "auto")))
    bundle = build_data_bundle(config)
    train_loader, val_loader, test_loader = make_loaders(bundle, config)
    model = build_model(config, bundle, ablation_mode=ablation_mode).to(device)

    train_cfg = config["train"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    loss_fn = PhysMoELoss(
        lambda_cap=float(train_cfg.get("lambda_cap", 0.0)),
        lambda_night=float(train_cfg.get("lambda_night", 0.0)),
    )
    amp_enabled = bool(train_cfg.get("amp", False)) and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except AttributeError:  # compatibility with older PyTorch releases
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    output_root = Path(config["experiment"]["output_dir"]) / config["experiment"]["name"]
    run_dir = output_root / f"seed_{seed}"
    if ablation_mode != "none":
        run_dir = output_root / f"ablation_{ablation_mode}" / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, run_dir / "config.yaml")

    manifest = environment_manifest()
    manifest.update({
        "seed": seed,
        "ablation_mode": ablation_mode,
        "feature_cols": bundle.feature_cols,
        "target_idx": bundle.target_idx,
        "parameter_count": count_parameters(model),
        "split_sizes": bundle.split_sizes,
        "source_files": [{"path": str(p), "sha256": sha256_file(p)} for p in bundle.source_files],
    })
    save_json(manifest, run_dir / "manifest.json")

    best_val = float("inf")
    patience_counter = 0
    history = []
    best_path = run_dir / "best.pt"

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        epoch_losses = []
        progress = tqdm(train_loader, desc=f"seed={seed} epoch={epoch}", leave=False)
        for batch in progress:
            batch = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = model(batch["x"])
                loss, components = loss_fn(prediction, batch["y"], batch["cmax"], batch["night"])
            scaler.scale(loss).backward()
            clip = float(train_cfg.get("gradient_clip", 0.0))
            if clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
            epoch_losses.append(float(loss.detach().cpu()))
            progress.set_postfix(loss=f"{epoch_losses[-1]:.6f}")

        val_metrics, _ = evaluate_loader(model, val_loader, device, config, loss_fn)
        record = {
            "epoch": epoch,
            "train_objective": float(np.mean(epoch_losses)),
            "val_objective": val_metrics.get("Objective", val_metrics["MSE"]),
            "val_MSE": val_metrics["MSE"],
            "val_MAE": val_metrics["MAE"],
        }
        history.append(record)

        monitor = record["val_objective"]
        if monitor < best_val:
            best_val = monitor
            patience_counter = 0
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "seed": seed,
                "feature_cols": bundle.feature_cols,
                "target_idx": bundle.target_idx,
                "ablation_mode": ablation_mode,
            }, best_path)
        else:
            patience_counter += 1
            if patience_counter >= int(train_cfg["patience"]):
                break

    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics, predictions = evaluate_loader(model, test_loader, device, config, loss_fn)
    test_metrics.update({
        "seed": seed,
        "best_epoch": int(checkpoint["epoch"]),
        "parameters": count_parameters(model),
        "ablation_mode": ablation_mode,
    })
    save_json(test_metrics, run_dir / "metrics.json")
    if bool(config["evaluation"].get("save_predictions", True)):
        np.savez_compressed(run_dir / "predictions.npz", **predictions)
    return test_metrics


def run_experiment(config: Dict, *, ablation_mode: str = "none") -> Dict[str, float]:
    results = [train_one_seed(config, int(seed), ablation_mode=ablation_mode) for seed in config["experiment"]["seeds"]]
    numeric_keys = [key for key, value in results[0].items() if isinstance(value, (int, float)) and key not in {"seed", "best_epoch"}]
    summary = {"runs": len(results), "ablation_mode": ablation_mode}
    for key in numeric_keys:
        values = np.asarray([float(result[key]) for result in results], dtype=np.float64)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0

    output_root = Path(config["experiment"]["output_dir"]) / config["experiment"]["name"]
    if ablation_mode != "none":
        output_root = output_root / f"ablation_{ablation_mode}"
    save_json({"summary": summary, "runs": results}, output_root / "summary.json")
    return summary
