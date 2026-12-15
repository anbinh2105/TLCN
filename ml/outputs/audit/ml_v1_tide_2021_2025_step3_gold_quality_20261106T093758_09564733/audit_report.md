# Gold Quality Audit - Step 3

- Experiment: ml_v1_tide_2021_2025
- Status: **REVIEW**
- Scope: train-validation
- Allowed business-time records: [2020-12-23T18:00:00+07:00, 2025-01-01T00:00:00+07:00)
- Decoded row groups: 1
- Mixed row groups may be physically decoded under the source-audit-only exception.
- All quality analysis and outputs exclude Test; no Test statistics/records are exported.
- No authorization for Test preprocessing, feature selection, training or evaluation.

## Target quality

| Year | Hours | Valid target | Invalid target | Longest invalid run |
|---|---:|---:|---:|---:|
| 2021 | 8760 | 4760 | 4000 | 1634 |
| 2022 | 8760 | 8751 | 9 | 6 |
| 2023 | 8760 | 8623 | 137 | 135 |
| 2024 | 8784 | 8512 | 272 | 2 |

## Strict 24-hour history (quality only)

target_year,horizon_hours,target_valid,history_hours,cutoff_rule,all24_water_level_valid,all24_water_level_and_tide_valid,water_level_coverage_pct
2021,1,4760,24,target_time - horizon - 1h,4490,4472,94.3277
2021,3,4760,24,target_time - horizon - 1h,4479,4461,94.0966
2021,6,4760,24,target_time - horizon - 1h,4464,4446,93.7815
2022,1,8751,24,target_time - horizon - 1h,8677,8677,99.1544
2022,3,8751,24,target_time - horizon - 1h,8675,8675,99.1315
2022,6,8751,24,target_time - horizon - 1h,8673,8673,99.1087
2023,1,8623,24,target_time - horizon - 1h,8573,8573,99.4202
2023,3,8623,24,target_time - horizon - 1h,8571,8571,99.397
2023,6,8623,24,target_time - horizon - 1h,8568,8568,99.3622
2024,1,8512,24,target_time - horizon - 1h,4397,4397,51.6565
2024,3,8512,24,target_time - horizon - 1h,4403,4403,51.727
2024,6,8512,24,target_time - horizon - 1h,4397,4397,51.6565

## Source quality

Full yearly source flags, numeric quality and recovery metadata are in audit_report.json.

## Findings

- Records are not ordered by timestamp in the scanned source
## Limits

- INT96 writer semantics require evidence; no automatic +7h guess.
- Usable Tide / complete lag history / proven source availability are distinct.
- No feature engineering, LSTM dataset, imputation policy or model selection is performed.
