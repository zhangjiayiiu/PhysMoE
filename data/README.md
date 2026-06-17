# Data Layout

The repository does not redistribute the PV datasets. Download the data from the source cited in the paper and organize them as:

```text
data/
├── Nantong1.3/
│   ├── part_001.csv
│   └── part_002.csv
├── Nantong1.6/
│   └── ...
└── Tianchang/
    └── ...
```

Each site folder may contain multiple time-ordered CSV files. The loader naturally sorts filenames, concatenates the files, parses timestamps, sorts rows chronologically, and removes duplicate timestamps.

Edit these config fields to match the real files:

```yaml
data:
  timestamp_col: your_timestamp_column
  target_col: your_pv_power_column
  feature_cols: [your_pv_power_column, weather_1, weather_2, ...]
```

`feature_cols: null` infers all numeric columns and inserts the target if necessary. Explicit feature ordering is recommended for final experiments.

`Cmax` and the nighttime mask do not need to be present in the CSV files. They are generated from the training timestamps and target values according to the YAML settings.
