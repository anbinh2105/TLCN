# TLCN ML V1 - Water Level Quality & Tide Recovery Audit

- Dataset: `D:\TLCN\ml\data\gold\ml_hourly_parquet`
- Files: 1; rows: **73,656**; columns: **44** (analysis helper columns excluded).
- Files scanned: part-00000-a13ee301-60fd-4bb2-bd76-70d2f7724472-c000.snappy.parquet
- `hour_start`: `datetime64[ns]`; timezone attached: **False**.
- Range: 2018-04-24T17:00:00 to 2026-09-18T16:00:00. Locations: 1 - CAN_THO_URBAN_CENTER
- No timezone conversion was performed. Stored year is used because Parquet timestamp uses legacy INT96 with no timezone annotation; the contract says Asia/Ho_Chi_Minh but the physical value does not prove an offset. The stored range is 7 hours earlier than the contract start/end wall-clock pattern, so timezone interpretation needs confirmation; no conversion was applied.
- Percentages use actual dataset rows (or actual subgroup rows). No expected-hour calendar was synthesized. Input Parquet was read-only.

## Dataset schema and related nulls

### Arrow schema types (preserves source Parquet types)

| Column | Arrow/Parquet logical dtype |
| --- | --- |
| `hour_start` | `timestamp[ns]` |
| `location_id` | `string` |
| `water_level_station_code` | `string` |
| `water_level_mean` | `double` |
| `water_level_min` | `double` |
| `water_level_max` | `double` |
| `water_level_last` | `double` |
| `water_level_obs_count` | `int64` |
| `water_level_expected_count` | `int32` |
| `water_level_completeness` | `double` |
| `water_level_quality_flag` | `string` |
| `water_level_present` | `bool` |
| `water_level_usable` | `bool` |
| `tide_height_m` | `double` |
| `tide_quality_flag` | `string` |
| `tide_is_recovered` | `bool` |
| `tide_recovery_method` | `string` |
| `tide_present` | `bool` |
| `tide_usable` | `bool` |

Parquet physical encoding for `hour_start`: `INT96`, with no Parquet logical/converted timestamp annotation. Spark metadata declares the field as `timestamp` without a timezone.

```text
                    column          dtype  null_rows  non_null_rows
                hour_start datetime64[ns]          0          73656
               location_id            str          0          73656
  water_level_station_code            str      18674          54982
          water_level_mean        float64      18674          54982
           water_level_min        float64      18674          54982
           water_level_max        float64      18674          54982
          water_level_last        float64      18674          54982
     water_level_obs_count        float64      18674          54982
water_level_expected_count        float64      18674          54982
  water_level_completeness        float64      18674          54982
  water_level_quality_flag            str      18674          54982
       water_level_present           bool          0          73656
        water_level_usable           bool          0          73656
             tide_height_m        float64      29834          43822
         tide_quality_flag            str      29834          43822
         tide_is_recovered         object      29834          43822
      tide_recovery_method            str      68670           4986
              tide_present           bool          0          73656
               tide_usable           bool          0          73656
```

Related Water Level columns: water_level_station_code, water_level_mean, water_level_min, water_level_max, water_level_last, water_level_obs_count, water_level_expected_count, water_level_completeness, water_level_quality_flag, water_level_present, water_level_usable.
Related Tide columns: tide_height_m, tide_quality_flag, tide_is_recovered, tide_recovery_method, tide_present, tide_usable.

## Boolean domains and runtime types

### `water_level_present`; non-null Python types: bool
```text
value  rows  pct_actual_rows
False 18674           25.353
 True 54982           74.647
```

### `water_level_usable`; non-null Python types: bool
```text
value  rows  pct_actual_rows
False 19171          26.0278
 True 54485          73.9722
```

### `tide_is_recovered`; non-null Python types: bool
```text
 value  rows  pct_actual_rows
<NULL> 29834          40.5045
 False 38836          52.7262
  True  4986           6.7693
```

### `tide_present`; non-null Python types: bool
```text
value  rows  pct_actual_rows
False 29834          40.5045
 True 43822          59.4955
```

### `tide_usable`; non-null Python types: bool
```text
value  rows  pct_actual_rows
False 29834          40.5045
 True 43822          59.4955
```

### All Parquet boolean columns (observed values and non-null Python types)

```text
                         column  value python_types_non_null  rows
            water_level_present   True                [bool] 54982
            water_level_present  False                [bool] 18674
             water_level_usable   True                [bool] 54485
             water_level_usable  False                [bool] 19171
               rainfall_present   True                [bool] 73656
                rainfall_usable   True                [bool] 73639
                rainfall_usable  False                [bool]    17
              tide_is_recovered  False                [bool] 38836
              tide_is_recovered <NULL>                [bool] 29834
              tide_is_recovered   True                [bool]  4986
                   tide_present   True                [bool] 43822
                   tide_present  False                [bool] 29834
                    tide_usable   True                [bool] 43822
                    tide_usable  False                [bool] 29834
discharge_is_hourly_observation  False                [bool] 73656
              discharge_present   True                [bool] 73656
               discharge_usable   True                [bool] 73656
                weather_present   True                [bool] 73656
                 weather_usable   True                [bool] 73639
                 weather_usable  False                [bool]    17
               all_five_present   True                [bool] 39571
               all_five_present  False                [bool] 34085
                all_five_usable   True                [bool] 39150
                all_five_usable  False                [bool] 34506
```

## Water Level quality distribution

```text
         quality_flag  rows  pct_rows  present_true  usable_true  mean_non_null            min_hour            max_hour
               <NULL> 18674   25.3530             0            0              0 2018-04-24T17:00:00 2026-09-18T16:00:00
             COMPLETE 54485   73.9722         54485        54485          54485 2018-04-25T08:00:00 2026-09-18T08:00:00
           INCOMPLETE   125    0.1697           125            0            125 2018-04-25T07:00:00 2026-09-13T18:00:00
OFF_GRID_OBSERVATIONS   372    0.5051           372            0            372 2024-05-25T19:00:00 2025-03-16T06:00:00
```

## Water Level completeness

```text
      statistic        value
          count 54982.000000
     null_count 18674.000000
            min     0.250000
            max     1.000000
           mean     0.999022
         median     1.000000
     std_sample     0.022571
unique_non_null     4.000000
       negative     0.000000
        above_1     0.000000
             P0     0.250000
             P1     1.000000
             P5     1.000000
            P10     1.000000
            P25     1.000000
            P50     1.000000
            P75     1.000000
            P90     1.000000
            P95     1.000000
            P99     1.000000
           P100     1.000000
```

### Most frequent values

```text
 value  rows  pct_actual_rows
<NULL> 18674          25.3530
  0.75    62           0.0842
     1 54857          74.4773
   0.5    36           0.0489
  0.25    27           0.0367
```

### Completeness buckets

```text
       bucket  rows  pct_rows  usable_true
         Null 18674   25.3530            0
           =0     0    0.0000            0
      (0,0.5)    27    0.0367            0
    [0.5,0.8)    98    0.1331            0
    [0.8,0.9)     0    0.0000            0
      [0.9,1)     0    0.0000            0
           =1 54857   74.4773        54485
Outside [0,1]     0    0.0000            0
```

## Water Level cross-tabs

### quality_flag x usable

```text
                  row  False  True
               <NULL>  18674     0
             COMPLETE      0 54485
           INCOMPLETE    125     0
OFF_GRID_OBSERVATIONS    372     0
```

### quality_flag x present

```text
                  row  False  True
               <NULL>  18674     0
             COMPLETE      0 54485
           INCOMPLETE      0   125
OFF_GRID_OBSERVATIONS      0   372
```

### quality_flag x completeness_bucket

```text
                  row  (0,0.5)    =1  Null  [0.5,0.8)
               <NULL>        0     0 18674          0
             COMPLETE        0 54485     0          0
           INCOMPLETE       27     0     0         98
OFF_GRID_OBSERVATIONS        0   372     0          0
```

### completeness_bucket x usable

```text
      row  False  True
  (0,0.5)     27     0
       =1    372 54485
     Null  18674     0
[0.5,0.8)     98     0
```

### present x usable

```text
  row  False  True
False  18674     0
 True    497 54485
```

## Tide recovery status

```text
recovered  rows  pct_rows  usable_true  height_non_null            min_hour            max_hour
   <NULL> 29834   40.5045            0                0 2018-04-24T17:00:00 2026-09-18T16:00:00
    False 38836   52.7262        38836            38836 2020-12-31T17:00:00 2025-12-31T16:00:00
     True  4986    6.7693         4986             4986 2021-03-31T17:00:00 2021-11-30T16:00:00
```

## Tide recovery method

```text
        method  rows  pct_rows  recovered_true  usable_true  height_non_null            min_hour            max_hour
        <NULL> 68670   93.2307               0        38836            38836 2018-04-24T17:00:00 2026-09-18T16:00:00
excel_date_d_m  4986    6.7693            4986         4986             4986 2021-03-31T17:00:00 2021-11-30T16:00:00
```

### Recovery method by stored year

```text
 hour_start   _tide_method  <NULL>  False  True
       2018         <NULL>    6031      0     0
       2018 excel_date_d_m       0      0     0
       2019         <NULL>    8760      0     0
       2019 excel_date_d_m       0      0     0
       2020         <NULL>    8777      7     0
       2020 excel_date_d_m       0      0     0
       2021         <NULL>       2   3772     0
       2021 excel_date_d_m       0      0  4986
       2022         <NULL>       0   8760     0
       2022 excel_date_d_m       0      0     0
       2023         <NULL>       0   8760     0
       2023 excel_date_d_m       0      0     0
       2024         <NULL>       0   8784     0
       2024 excel_date_d_m       0      0     0
       2025         <NULL>       7   8753     0
       2025 excel_date_d_m       0      0     0
       2026         <NULL>    6257      0     0
       2026 excel_date_d_m       0      0     0
```

## Tide cross-tabs

### recovered x recovery_method

```text
   row  <NULL>  excel_date_d_m
<NULL>   29834               0
 False   38836               0
  True       0            4986
```

### recovered x quality_flag

```text
   row  <NULL>  OBSERVED  RECOVERED
<NULL>   29834         0          0
 False       0     38836          0
  True       0         0       4986
```

### recovered x usable

```text
   row  False  True
<NULL>  29834     0
 False      0 38836
  True      0  4986
```

### method x usable

```text
           row  False  True
        <NULL>  29834 38836
excel_date_d_m      0  4986
```

### present x usable

```text
  row  False  True
False  29834     0
 True      0 43822
```

## Data quality anomaly indicators

Counts identify rows for review; they are not automatically all errors. Up to 10 examples per check.

### WL usable=true and mean null: 0 rows

No examples; count is zero.

### WL usable=true and present=false: 0 rows

No examples; count is zero.

### WL present=false and mean non-null: 0 rows

No examples; count is zero.

### WL completeness outside [0,1]: 0 rows

No examples; count is zero.

### WL min > mean: 0 rows

No examples; count is zero.

### WL mean > max: 0 rows

No examples; count is zero.

### WL obs_count > expected_count (both non-null): 372 rows

All 372 are `OFF_GRID_OBSERVATIONS` with `water_level_obs_count=5` and `water_level_expected_count=4`. The Gold code counts observed values independently from the four expected on-grid samples, so this is an indicator to interpret with the off-grid flag, not an automatic invalid-row conclusion.

```text
         hour_start          location_id water_level_quality_flag  water_level_completeness  water_level_present  water_level_usable  water_level_mean  water_level_min  water_level_max  water_level_obs_count  water_level_expected_count tide_is_recovered tide_recovery_method tide_quality_flag  tide_present  tide_usable  tide_height_m
2024-05-25 19:00:00 CAN_THO_URBAN_CENTER    OFF_GRID_OBSERVATIONS                       1.0                 True               False           -0.9346           -0.952           -0.896                    5.0                         4.0             False                  NaN          OBSERVED          True         True            2.3
2024-05-26 10:00:00 CAN_THO_URBAN_CENTER    OFF_GRID_OBSERVATIONS                       1.0                 True               False            1.3464            1.329            1.357                    5.0                         4.0             False                  NaN          OBSERVED          True         True            3.5
2024-05-26 20:00:00 CAN_THO_URBAN_CENTER    OFF_GRID_OBSERVATIONS                       1.0                 True               False           -0.9896           -1.003           -0.973                    5.0                         4.0             False                  NaN          OBSERVED          True         True            2.4
2024-05-27 21:00:00 CAN_THO_URBAN_CENTER    OFF_GRID_OBSERVATIONS                       1.0                 True               False           -0.9622           -0.988           -0.895                    5.0                         4.0             False                  NaN          OBSERVED          True         True            2.5
2024-05-28 11:00:00 CAN_THO_URBAN_CENTER    OFF_GRID_OBSERVATIONS                       1.0                 True               False            1.2338            1.220            1.242                    5.0                         4.0             False                  NaN          OBSERVED          True         True            3.5
2024-05-28 21:00:00 CAN_THO_URBAN_CENTER    OFF_GRID_OBSERVATIONS                       1.0                 True               False           -0.9914           -1.014           -0.950                    5.0                         4.0             False                  NaN          OBSERVED          True         True            2.0
2024-05-29 04:00:00 CAN_THO_URBAN_CENTER    OFF_GRID_OBSERVATIONS                       1.0                 True               False            1.0878            1.046            1.106                    5.0                         4.0             False                  NaN          OBSERVED          True         True            3.2
2024-05-29 22:00:00 CAN_THO_URBAN_CENTER    OFF_GRID_OBSERVATIONS                       1.0                 True               False           -1.0530           -1.064           -1.031                    5.0                         4.0             False                  NaN          OBSERVED          True         True            2.1
2024-05-30 23:00:00 CAN_THO_URBAN_CENTER    OFF_GRID_OBSERVATIONS                       1.0                 True               False           -1.0632           -1.077           -1.049                    5.0                         4.0             False                  NaN          OBSERVED          True         True            2.2
2024-05-31 05:00:00 CAN_THO_URBAN_CENTER    OFF_GRID_OBSERVATIONS                       1.0                 True               False            1.1618            1.117            1.187                    5.0                         4.0             False                  NaN          OBSERVED          True         True            3.2
```

### Tide usable=true and height null: 0 rows

No examples; count is zero.

### Tide usable=true and present=false: 0 rows

No examples; count is zero.

### Tide recovered=true and method null: 0 rows

No examples; count is zero.

### Tide recovered=false and method non-null: 0 rows

No examples; count is zero.

### Tide height non-null and present=false: 0 rows

No examples; count is zero.

## Yearly quality summary

Rows are actual records per stored year, not a generated expected calendar. Missing means present=false; null present is listed separately.

```text
 year  actual_rows  WL_present  WL_usable  WL_absent  WL_present_null  WL_usable_pct  Tide_present  Tide_usable  Tide_absent  Tide_present_null  Tide_recovered  Tide_usable_pct  Tide_recovered_pct
 2018         6031        4761       4729       1270                0        78.4115             0            0         6031                  0               0           0.0000              0.0000
 2019         8760        2960       2944       5800                0        33.6073             0            0         8760                  0               0           0.0000              0.0000
 2020         8784        1540       1528       7244                0        17.3953             7            7         8777                  0               0           0.0797              0.0000
 2021         8760        4778       4767       3982                0        54.4178          8758         8758            2                  0            4986          99.9772             56.9178
 2022         8760        8756       8751          4                0        99.8973          8760         8760            0                  0               0         100.0000              0.0000
 2023         8760        8625       8623        135                0        98.4361          8760         8760            0                  0               0         100.0000              0.0000
 2024         8784        8784       8511          0                0        96.8921          8784         8784            0                  0               0         100.0000              0.0000
 2025         8760        8637       8507        123                0        97.1119          8753         8753            7                  0               0          99.9201              0.0000
 2026         6257        6141       6125        116                0        97.8904             0            0         6257                  0               0           0.0000              0.0000
```

### ML primary, 2022-2026

```text
 actual_rows  WL_usable  WL_usable_pct  Tide_usable  Tide_usable_pct  Tide_recovered  Tide_recovered_pct
       41321      40517        98.0543        35057          84.8406               0                 0.0
```

### Tide comparison, 2022-2025

```text
 actual_rows  WL_usable  WL_usable_pct  Tide_usable  Tide_usable_pct  Tide_recovered  Tide_recovered_pct
       35064      34392        98.0835        35057            99.98               0                 0.0
```

### Water Level quality flags by stored year

```text
 _year  <NULL>  COMPLETE  INCOMPLETE  OFF_GRID_OBSERVATIONS
  2018    1270      4729          32                      0
  2019    5800      2944          16                      0
  2020    7244      1528          12                      0
  2021    3982      4767          11                      0
  2022       4      8751           5                      0
  2023     135      8623           2                      0
  2024       0      8511           5                    268
  2025     123      8507          26                    104
  2026     116      6125          16                      0
```

### Tide quality flags by stored year

```text
 _year  <NULL>  OBSERVED  RECOVERED
  2018    6031         0          0
  2019    8760         0          0
  2020    8777         7          0
  2021       2      3772       4986
  2022       0      8760          0
  2023       0      8760          0
  2024       0      8784          0
  2025       7      8753          0
  2026    6257         0          0
```

### By location

```text
            location  actual_rows            min_hour            max_hour  WL_usable  Tide_usable  Tide_recovered
CAN_THO_URBAN_CENTER        73656 2018-04-24T17:00:00 2026-09-18T16:00:00      54485        43822            4986
```

## Tide recovery source-code findings

- FACT - `transformation/silver/tide_to_silver.py`, `recover_excel_date_height` (170-239): numeric/numeric-string values are OBSERVED. XLSX date/datetime cells with number format containing d and m are decoded as day + month/10, rounded to one decimal, flagged RECOVERED, method `excel_date_d_m`. Blank is MISSING; other date/datetime formats are INVALID.
- FACT - `read_tide_xlsx` (243-300) supplies raw height and Excel number format. `read_tide_csv` (320-370) parses numeric height as OBSERVED, without recovery, and sets method null.
- FACT - `assign_quality_flag` (575-602) assigns RECOVERED after timestamp/invalid/missing checks. `transform_to_silver` (604-675) retains height, quality, method, and source metadata.
- FACT - `transformation/gold/tide_hourly.py`, `main` (61-105) truncates timestamp to hour, passes value/quality/method through, and derives recovered flag from quality == RECOVERED; count/value preservation validation is around 135-180.
- FACT - `transformation/gold/build_hourly_hydrology.py` derives usable from configured accepted quality flags AND non-null measure (about 205-225). Gold contract allows OBSERVED and RECOVERED Tide.
- FACT - `transformation/gold/water_level_hourly.py`, `build_hourly` (about 146-253): aggregates by station/hour, completeness = on-grid count / 4; latest valid observation for `water_level_last` is ordered by event timestamp.
- Leakage: inspected recovered code decodes a value stored in an XLSX cell and does not use neighboring future timestamps, interpolation, forward/backward fill, or a prediction model. Recovery is performed in Silver before `write_silver` writes the table (`transformation/silver/tide_to_silver.py`, `transform_to_silver` lines 604-675; `write_silver` lines 746-809); Gold later carries those values. No availability timestamp is in the dataset schema. Historical file availability at forecast origin remains UNKNOWN.

## Preliminary policy review

- FACT: current Gold usability derives from accepted quality flag plus non-null measurement; the ML contract requires usable future Water Level for target.
- PROPOSAL: targets require `water_level_usable=true` and non-null `water_level_mean`; preserve flag/completeness. Decide completeness threshold separately; code expects 4 grid samples and computes on-grid count / 4.
- PROPOSAL: start historical Water Level features at usable=true and non-null; compare stricter completeness as sensitivity analysis.
- PROPOSAL: OBSERVED Tide is lower-risk for initial candidate use, gated on usable and non-null. Evaluate RECOVERED separately, do not silently combine it with OBSERVED.
- RISK: `excel_date_d_m` depends on an Excel number format and forensic interpretation; no metadata proves recovered-value availability at forecast origin.
- UNKNOWN: physical/source meaning of all Tide values and source availability history need owner confirmation. No source semantics were inferred.
- No data was filtered, corrected, filled, or used for feature/model training.

## Checks and limits

- Completed: all discovered Parquet files read; schema/timezone inspected; distributions, cross-tabs, anomaly counts/examples, yearly/location tables computed; relevant Tide/Water Level code reviewed.
- Not done: expected-hour coverage (no synthetic calendar), external Tide datum validation, source-file historical availability, feature engineering or model training.

## SUMMARY FOR CHATGPT REVIEW

- Timestamp caution: stored min/max are exactly 7 hours earlier than the contract start/end wall-clock values; INT96 has no timezone annotation. This is a RISK requiring timezone/storage confirmation. No conversion was applied.
- Data: **73,656 rows - 44 columns**, 1 file(s), `2018-04-24T17:00:00` to `2026-09-18T16:00:00`, 1 location(s).
- Timestamp `datetime64[ns]` has no timezone metadata; year stats use stored year without conversion.
- WL usable **54,485/73,656**. Flags: COMPLETE=54485, <NULL>=18674, OFF_GRID_OBSERVATIONS=372, INCOMPLETE=125.
- Completeness min/median/max: 0.25/1/1; outside range: 0.
- Tide recovered true **4,986/73,656**. Methods: <NULL>=68670, excel_date_d_m=4986.
- Source code: RECOVERED is XLSX `excel_date_d_m` decoding, not time interpolation. Code does not use future neighboring times; operational availability remains UNKNOWN.
- Review decisions: start targets with usable + non-null Water Level; decide completeness threshold; decide whether Tide V1 uses OBSERVED only or separately evaluates RECOVERED.
- Important range fact: all 4,986 recovered Tide rows occur in stored year 2021. Both requested Tide scopes (2022-2026 and 2022-2025) contain **zero** recovered rows; those scopes cannot compare RECOVERED versus OBSERVED unless the requested date scope is changed.

- Report file: `ml/reports/audit/water_level_tide_quality_audit_v1.md`
