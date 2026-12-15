# ML V1 - Step 4B.2 candidate export

**Status: PASS**

- Final dataset: D:\TLCN\ml\data\features\ml_v1_tide_2021_2025\train-validation\candidates
- Runtime: PySpark 4.1.1 / Python 3.12.12 / Java 21.0.9; local[2]; driver 1g.
- Export elapsed: 138.535 seconds.
- Independent validation elapsed: 148.953 seconds.
- Rows: 105192; candidate features: 223; columns: 252.
- Gold SHA-256 before/after: e298b8e48519d6bbc31c7cc1e10bad1c055c7b27bd1fd8d92e0193fa35edd51c
- Mixed source/Test rows could be physically decoded; filtering preceded all feature calculations.
- execution_ready=false. No Test lock, official splits, feature selection, training, baseline or Test evaluation.

## Actual command inside tlcn-airflow-scheduler-1

```text
/home/airflow/.local/bin/python -u -B /opt/project/ml/src/export_ml_features.py --project-root /opt/project --gold /opt/project/ml/data/gold/ml_hourly_parquet --output /tmp/tlcn_ml_v1_step4b2_20261106T153308_64fd1d96 --scope train-validation --prepare-development-export --shuffle-partitions 4 --output-partitions 4
```

## Target quality by business year and horizon

| Target year | Horizon | Rows | Valid | Invalid | Candidate missing cells (%) |
|---|---:|---:|---:|---:|---:|
| 2021 | +1h | 8760 | 4760 | 4000 | 9.988533 |
| 2021 | +3h | 8760 | 4760 | 4000 | 9.995905 |
| 2021 | +6h | 8760 | 4760 | 4000 | 10.006962 |
| 2022 | +1h | 8760 | 8751 | 9 | 0.0473 |
| 2022 | +3h | 8760 | 8751 | 9 | 0.0473 |
| 2022 | +6h | 8760 | 8751 | 9 | 0.0473 |
| 2023 | +1h | 8760 | 8623 | 137 | 0.353421 |
| 2023 | +3h | 8760 | 8623 | 137 | 0.353421 |
| 2023 | +6h | 8760 | 8623 | 137 | 0.353421 |
| 2024 | +1h | 8784 | 8512 | 272 | 2.388566 |
| 2024 | +3h | 8784 | 8512 | 272 | 2.387749 |
| 2024 | +6h | 8784 | 8512 | 272 | 2.385912 |

## Candidate missingness

| Group | Candidates | Missing cells (%) |
|---|---:|---:|
| discharge | 5 | 0.0 |
| rainfall | 20 | 0.0 |
| tide | 24 | 0.076051 |
| time | 6 | 0.0 |
| water_level | 32 | 15.880129 |
| water_level_quality | 16 | 12.6666 |
| weather | 120 | 0.0 |

## Validation

- Complete directory readback passed in Spark and Arrow, including hidden metadata sidecars.
- Origin and target sample keys are unique; target_time=forecast_origin+h and feature_cutoff=forecast_origin-1h.
- Invalid targets remain null. Counts match the Step 3 Gold Audit for all 12 year/horizon groups.
- 5575176 Tide provenance entries checked: no future/Test timestamps, correct lag/window alignment and strict rolling completeness.
- Discharge source_date is strictly earlier than the local origin date.
- Container/staging output checksums match. Same-filesystem rename published only the validated dataset.
- Original 76 tests passed locally. All 77 tests, including the new metadata-sidecar regression, passed in the export container.

## Tide lag-1h coverage in target year 2021

| Horizon | OBSERVED | RECOVERED | Missing |
|---|---:|---:|---:|
| +1h | 3770 | 4986 | 4 |
| +3h | 3768 | 4986 | 6 |
| +6h | 3765 | 4986 | 9 |

Source time for this feature is target_time-horizon-1h, so these counts differ from raw source-year totals.

## Exporter correction

- JSON metadata now uses _candidate_schema.json so Parquet readers ignore it. Export readback runs after writing metadata.
- Changed source: ml/src/export_ml_features.py. Added regression in test/test_ml_candidate_export.py.

## Remaining limits

- Tide/Discharge source publication availability and wind-speed units remain unverified.
- Missing features are retained. Minimal/Core/Extended selection remains pending and must use Train 2021-2023.
- Export timestamps represent business wall-clock values in a UTC Spark session; do not shift them a second time.

Detailed evidence: quality_report.json, year_horizon_quality.csv, candidate_missingness.csv, candidate_missingness_by_year_horizon.csv, tide_lag_coverage.csv, tide_rolling_coverage.csv, execution.json, export.log and regression_container.log.