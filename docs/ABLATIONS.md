# Ablation Definitions

The project operationalizes each ablation explicitly so results can be audited.

- `early_concat`: concatenate normalized endogenous power with augmented meteorological features before a shared projection; the resulting mixed representation is supplied to both experts.
- `wo_physical_guidance`: use raw meteorological variables only; remove both difference and moving-average physical-prior branches.
- `wo_mutation_gradient`: remove the first-difference branch while retaining raw weather and moving-average trend.
- `static_router`: replace learned routing probabilities by `[0.5, 0.5]` at every token.
- `wo_sse`: use only the Meteorological Volatility Expert.
- `wo_mve`: use only the Steady-State Expert.
- `wo_linear`: remove the linear shortcut.
- `wo_sse_mve`: remove both expert transformations and pass `Z_en` directly to the forecasting head.
- `early_concat_static_router`: combine `early_concat` with `static_router`.
- `wo_mutation_gradient_mve`: remove the mutation-gradient branch and use only the Steady-State Expert.

Do not rename or reinterpret these variants after experiments have been run. Any alternative definition must be reported as a different ablation.
