# Gold Quality Audit - Step 3

- Experiment: ml_v1_tide_2021_2025
- Status: **PASS**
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

| Target year | Horizon | Valid targets | Complete WL history | Coverage (%) | Complete WL + Tide history |
|---|---:|---:|---:|---:|---:|
| 2021 | +1h | 4760 | 4490 | 94.3277 | 4472 |
| 2021 | +3h | 4760 | 4479 | 94.0966 | 4461 |
| 2021 | +6h | 4760 | 4464 | 93.7815 | 4446 |
| 2022 | +1h | 8751 | 8677 | 99.1544 | 8677 |
| 2022 | +3h | 8751 | 8675 | 99.1315 | 8675 |
| 2022 | +6h | 8751 | 8673 | 99.1087 | 8673 |
| 2023 | +1h | 8623 | 8573 | 99.4202 | 8573 |
| 2023 | +3h | 8623 | 8571 | 99.397 | 8571 |
| 2023 | +6h | 8623 | 8568 | 99.3622 | 8568 |
| 2024 | +1h | 8512 | 4397 | 51.6565 | 4397 |
| 2024 | +3h | 8512 | 4403 | 51.727 | 4403 |
| 2024 | +6h | 8512 | 4397 | 51.6565 | 4397 |

Coverage denominator is the valid targets of that year; this is not an LSTM dataset or policy.

## Source quality

| Year | Rain valid | Discharge valid | Weather valid | Tide OBSERVED | Tide RECOVERED | Tide invalid |
|---|---:|---:|---:|---:|---:|---:|
| 2021 | 8760 | 8760 | 8760 | 3772 | 4986 | 2 |
| 2022 | 8760 | 8760 | 8760 | 8760 | 0 | 0 |
| 2023 | 8760 | 8760 | 8760 | 8760 | 0 | 0 |
| 2024 | 8784 | 8784 | 8784 | 8784 | 0 | 0 |

## Timeline and historical context

```json
{
  "duplicate_location_hour": 0,
  "out_of_order_transitions": 2,
  "history_start": "2020-12-23T18:00:00+07:00",
  "audit_start": "2021-01-01T00:00:00+07:00",
  "audit_end_exclusive": "2025-01-01T00:00:00+07:00",
  "actual_allowed_time_min": "2020-12-23T18:00:00+07:00",
  "actual_allowed_time_max": "2024-12-31T23:00:00+07:00",
  "permitted_history_hours_read": 198,
  "history_water_level_valid_hours": 0,
  "history_tide_valid_hours": 0,
  "missing_history_clock_slots": 0,
  "raw_hour_start_preserved": true
}
```

## Availability and provenance limits

```json
{
  "tide_gold_usable_is_not_lag_window_completeness": true,
  "complete_history_is_not_proof_of_available_at": true,
  "tide_available_at": "not_verified",
  "tide_source_file": "not_present_in_current_Gold_export",
  "discharge_rule": "source_date_strictly_before_local_date_of_forecast_origin",
  "discharge_publication_time": "unverified; no rule change in this audit",
  "wind_speed_unit": "TO_BE_VERIFIED",
  "lstm_missingness_policy": "not_selected_by_this_audit"
}
```

Full yearly flags, null/non-finite counts, recovery metadata and missing-run lengths are in audit_report.json.

## Findings

- No quality metadata contradictions detected.
- WARNING: Physical rows are not timestamp-sorted; use timestamp ordering before sequence construction
## Limits

- INT96 writer semantics require evidence; no automatic +7h guess.
- Usable Tide / complete lag history / proven source availability are distinct.
- No feature engineering, LSTM dataset, imputation policy or model selection is performed.
