# Gold Quality Audit - Step 3

- Experiment: ml_v1_tide_2021_2025
- Status: **BLOCKED**
- Scope: train-validation
- Allowed business-time records: [2020-12-23T18:00:00+07:00, 2025-01-01T00:00:00+07:00)
- Decoded row groups: 0
- Test target records are not permitted in this audit.

## Blocked

Naive/INT96 encoding is ambiguous: no timezone annotation or explicit storage contract, and contract-matching footer endpoints are unavailable; no +7h guess is allowed; part-00000-a13ee301-60fd-4bb2-bd76-70d2f7724472-c000.snappy.parquet row group 0: cannot prove the group excludes Test records

No quality counts were inferred from old reports. Do not use row-level filters
as proof of physical Test isolation. Obtain a producer-prepared, timezone
documented Train/Validation export or safely separable row groups; do not modify Gold.

## Limits

- INT96 writer semantics require evidence; no automatic +7h guess.
- Usable Tide / complete lag history / proven source availability are distinct.
- No feature engineering, LSTM dataset, imputation policy or model selection is performed.
