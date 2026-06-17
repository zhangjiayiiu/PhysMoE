# PhysMoE

Official implementation of **PhysMoE: Physics-guided Dynamic Mixture-of-Experts for PV Forecasting under Meteorological Mutations**.

The repository is organized so that the model operations follow the paper Method equations one by one. It supports site-folder CSV loading, chronological splitting, six forecasting horizons, repeated-seed experiments, optional physical regularization, ablations, hyperparameter sensitivity analysis, routing/attention visualization, and efficiency benchmarking.

## Model overview

PhysMoE contains:

1. affine reversible instance normalization;
2. raw, first-difference, and moving-average meteorological features;
3. independent endogenous and exogenous projections;
4. patch encoding;
5. a weather-driven patch-level router;
6. a Steady-State Expert with endogenous self-attention;
7. a Meteorological Volatility Expert with meteorological self-attention followed by power-query/weather-key-value cross-attention;
8. routing-weighted expert fusion;
9. a flattened forecasting head and linear shortcut;
10. optional clear-sky capacity and nighttime regularization during training.

The paper setting uses `patch_len=1` and `stride=1`, so each time step is treated as one patch and `N_p=L`.

## Repository structure

```text
PhysMoE/
├── configs/                 # Site and experiment YAML files
├── data/                    # Local datasets are placed here; not tracked by Git
├── docs/                    # Method mapping, ablation definitions, reproducibility
├── scripts/                 # Training, evaluation, sensitivity, visualization
├── src/physmoe/             # Model and experiment package
├── tests/                   # Unit and consistency tests
├── outputs/                 # Generated checkpoints/results; not tracked by Git
├── pyproject.toml
└── README.md
```

## Installation

```bash
git clone https://github.com/zhangjiayiiu/PhysMoE.git
cd PhysMoE
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
pip install -e .
```

For development and tests:

```bash
pip install -e .[dev]
pytest -q
```

## Data preparation

The code supports one folder per PV site, with any number of chronologically ordered CSV files:

```text
data/
├── Nantong1.3/*.csv
├── Nantong1.6/*.csv
└── Tianchang/*.csv
```

Edit the following fields in each YAML file:

```yaml
data:
  timestamp_col: timestamp
  target_col: power
  feature_cols: [power, irradiance, temperature, humidity, cloud_coverage]
```

See [`data/README.md`](data/README.md) for details. `Cmax` and nighttime masks are estimated automatically from the **training split only**.

## Quick smoke test

```bash
python scripts/generate_synthetic_data.py
pip install -e .
python scripts/train.py --config configs/synthetic.yaml
```

## Train one site and horizon

```bash
python scripts/train.py --config configs/nantong13.yaml
```

The default `pred_len=4` corresponds to a 60-minute forecast at 15-minute sampling.

| Horizon | `pred_len` |
|---|---:|
| 15 min | 1 |
| 30 min | 2 |
| 60 min | 4 |
| 2 h | 8 |
| 4 h | 16 |
| 8 h | 32 |

Run all six horizons:

```bash
python scripts/run_horizons.py --config configs/nantong13.yaml
```

## Evaluate a checkpoint

```bash
python scripts/evaluate.py \
  --config configs/nantong13.yaml \
  --checkpoint outputs/nantong13_60min/seed_2024/best.pt \
  --output outputs/nantong13_eval
```

## Ablation experiments

```bash
python scripts/run_ablation.py --config configs/nantong13.yaml
```

To run selected variants:

```bash
python scripts/run_ablation.py \
  --config configs/nantong13.yaml \
  --modes wo_mutation_gradient static_router wo_mve wo_linear
```

The exact operational definition of every variant is frozen in [`docs/ABLATIONS.md`](docs/ABLATIONS.md).

## Sensitivity experiments

```bash
python scripts/run_sensitivity.py --config configs/nantong16.yaml --parameter tau
python scripts/run_sensitivity.py --config configs/nantong16.yaml --parameter K
python scripts/run_sensitivity.py --config configs/nantong16.yaml --parameter lambda
```

## Routing and attention visualizations

```bash
python scripts/visualize.py \
  --config configs/nantong16.yaml \
  --checkpoint outputs/nantong16_60min/seed_2024/best.pt \
  --output outputs/nantong16_visuals
```

This exports:

- patch/time-step routing weights;
- SSE self-attention;
- meteorological self-attention;
- weather-guided cross-attention.

## Efficiency benchmark

```bash
python scripts/benchmark.py \
  --config configs/nantong16.yaml \
  --batch-size 1 \
  --warmup 100 \
  --iterations 1000
```

The script synchronizes CUDA before and after timing and reports parameter count, latency, and FPS.

## Outputs and audit trail

Each run stores:

```text
outputs/<experiment>/seed_<seed>/
├── best.pt
├── config.yaml
├── history.csv
├── manifest.json
├── metrics.json
└── predictions.npz
```

`manifest.json` includes source-file hashes, environment information, Git commit, features, target index, and parameter count. Main-paper tables should be generated from the saved predictions rather than manually edited.

## Metrics

All metrics are calculated on inverse-normalized values in the original target scale:

- MSE
- MAE
- sMAPE, excluding points where both prediction and target are effectively zero
- mean-absolute-value normalized RMSE
- coefficient of determination, R²
- Forecast Skill relative to persistence

The persistence forecast repeats the latest observed PV power for all future steps.

## Paper-code consistency

See [`docs/METHOD_CODE_MAPPING.md`](docs/METHOD_CODE_MAPPING.md). The default code is intentionally conservative: operations that are not defined in the Method are not silently inserted into the base model.

## License

MIT. Dataset licenses and third-party baseline licenses remain governed by their original terms.

## Aggregate and audit results

Aggregate all completed experiments:

```bash
python scripts/aggregate_results.py --root outputs
```

Recompute every metric directly from one saved prediction file:

```bash
python scripts/audit_predictions.py \
  --predictions outputs/nantong13_60min/seed_2024/predictions.npz
```

Create trajectory and sensitivity figures:

```bash
python scripts/plot_predictions.py --predictions path/to/predictions.npz --output trajectory.png
python scripts/plot_sensitivity.py --csv outputs/your_sensitivity.csv --output sensitivity.png
```
