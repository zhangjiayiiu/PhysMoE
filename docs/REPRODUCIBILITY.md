# Reproducibility Protocol

1. Each site is trained, validated, and tested independently.
2. Splits are chronological and never shuffled before splitting.
3. The clear-sky upper envelope is estimated only from the training split.
4. All metrics are computed on inverse-normalized predictions in the original target scale.
5. Each reported result should use the same seed set across models.
6. Every run stores:
   - the YAML configuration;
   - source-file SHA-256 hashes;
   - environment information and Git commit;
   - best checkpoint;
   - epoch history;
   - raw predictions, targets, persistence forecasts, and test indices;
   - final metrics.
7. Main tables should be generated from saved `predictions.npz` files, not manually typed values.

Recommended seed set: `2024, 2025, 2026, 2027, 2028`.
