# TLCN ML V1 - Bước 5: Train/Validation/Test splits

Spark version: `4.1.1`. Múi giờ nghiệp vụ: `Asia/Ho_Chi_Minh`.
Timestamp trong Feature Dataset được dùng nguyên trạng; không chuyển đổi múi giờ lần nữa.
Chia theo năm của `target_time`; giữ mẫu target usable/non-null, không lọc theo missing feature.

## Số mẫu và thời gian theo split/horizon

| Nhánh | Split | Horizon | Target years | N mẫu | Target time min | Target time max | Forecast origin min | Forecast origin max |
|---|---|---:|---|---:|---|---|---|---|
| primary | train | +1h | [2022, 2023, 2024] | 25886 | 2022-01-01 00:00:00 | 2024-12-31 23:00:00 | 2021-12-31 23:00:00 | 2024-12-31 22:00:00 |
| primary | train | +3h | [2022, 2023, 2024] | 25886 | 2022-01-01 00:00:00 | 2024-12-31 23:00:00 | 2021-12-31 21:00:00 | 2024-12-31 20:00:00 |
| primary | train | +6h | [2022, 2023, 2024] | 25886 | 2022-01-01 00:00:00 | 2024-12-31 23:00:00 | 2021-12-31 18:00:00 | 2024-12-31 17:00:00 |
| primary | validation | +1h | [2025] | 8506 | 2025-01-01 00:00:00 | 2025-12-31 23:00:00 | 2024-12-31 23:00:00 | 2025-12-31 22:00:00 |
| primary | validation | +3h | [2025] | 8506 | 2025-01-01 00:00:00 | 2025-12-31 23:00:00 | 2024-12-31 21:00:00 | 2025-12-31 20:00:00 |
| primary | validation | +6h | [2025] | 8506 | 2025-01-01 00:00:00 | 2025-12-31 23:00:00 | 2024-12-31 18:00:00 | 2025-12-31 17:00:00 |
| primary | test | +1h | [2026] | 6132 | 2026-01-01 00:00:00 | 2026-09-18 15:00:00 | 2025-12-31 23:00:00 | 2026-09-18 14:00:00 |
| primary | test | +3h | [2026] | 6132 | 2026-01-01 00:00:00 | 2026-09-18 15:00:00 | 2025-12-31 21:00:00 | 2026-09-18 12:00:00 |
| primary | test | +6h | [2026] | 6132 | 2026-01-01 00:00:00 | 2026-09-18 15:00:00 | 2025-12-31 18:00:00 | 2026-09-18 09:00:00 |
| tide_comparison | train | +1h | [2022, 2023] | 17374 | 2022-01-01 00:00:00 | 2023-12-31 23:00:00 | 2021-12-31 23:00:00 | 2023-12-31 22:00:00 |
| tide_comparison | train | +3h | [2022, 2023] | 17374 | 2022-01-01 00:00:00 | 2023-12-31 23:00:00 | 2021-12-31 21:00:00 | 2023-12-31 20:00:00 |
| tide_comparison | train | +6h | [2022, 2023] | 17374 | 2022-01-01 00:00:00 | 2023-12-31 23:00:00 | 2021-12-31 18:00:00 | 2023-12-31 17:00:00 |
| tide_comparison | validation | +1h | [2024] | 8512 | 2024-01-01 00:00:00 | 2024-12-31 23:00:00 | 2023-12-31 23:00:00 | 2024-12-31 22:00:00 |
| tide_comparison | validation | +3h | [2024] | 8512 | 2024-01-01 00:00:00 | 2024-12-31 23:00:00 | 2023-12-31 21:00:00 | 2024-12-31 20:00:00 |
| tide_comparison | validation | +6h | [2024] | 8512 | 2024-01-01 00:00:00 | 2024-12-31 23:00:00 | 2023-12-31 18:00:00 | 2024-12-31 17:00:00 |
| tide_comparison | test | +1h | [2025] | 8506 | 2025-01-01 00:00:00 | 2025-12-31 23:00:00 | 2024-12-31 23:00:00 | 2025-12-31 22:00:00 |
| tide_comparison | test | +3h | [2025] | 8506 | 2025-01-01 00:00:00 | 2025-12-31 23:00:00 | 2024-12-31 21:00:00 | 2025-12-31 20:00:00 |
| tide_comparison | test | +6h | [2025] | 8506 | 2025-01-01 00:00:00 | 2025-12-31 23:00:00 | 2024-12-31 18:00:00 | 2025-12-31 17:00:00 |

## Kiểm tra đầu vào, leakage và missingness

- Mỗi nhánh được đọc riêng; `feature_branch` phải khớp tên nhánh. Không union hoặc trộn Primary/Tide.
- Mẫu đầu ra yêu cầu `target_is_valid=true`, `target_usable=true`, `target_water_level` non-null.
- Khóa `(location_id, forecast_origin, horizon_hours)` duy nhất; kiểm tra `feature_cutoff_time < forecast_origin < target_time` và target khớp chính xác forecast origin + horizon.
- Chia theo năm của target timestamp, nửa mở theo lịch năm; không random. Mẫu ngoài các năm cấu hình được đếm và bỏ khỏi ML V1.
- Missing feature được giữ nguyên null; không loại hàng theo feature missing, không impute hay fit preprocessing.
- Candidate counts: Primary 199; Tide comparison 223. Các cột quality/provenance và target metadata được giữ trong Parquet.

| Nhánh | Split | Horizon | Nhóm feature | Số feature | Mean feature missing (%) | Max feature missing (%) | Missing cells / total cells | Hàng có ít nhất một feature null |
|---|---|---:|---|---:|---:|---:|---:|---:|
| primary | train | +1h | Water Level | 48 | 3.7369 | 16.3756 | 46432 / 1242528 | 4352 |
| primary | train | +1h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 517720 | 4352 |
| primary | train | +1h | Weather | 120 | 0.0000 | 0.0000 | 0 / 3106320 | 4352 |
| primary | train | +1h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 129430 | 4352 |
| primary | train | +1h | Time | 6 | 0.0000 | 0.0000 | 0 / 155316 | 4352 |
| primary | train | +3h | Water Level | 48 | 3.7581 | 16.3679 | 46696 / 1242528 | 4364 |
| primary | train | +3h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 517720 | 4364 |
| primary | train | +3h | Weather | 120 | 0.0000 | 0.0000 | 0 / 3106320 | 4364 |
| primary | train | +3h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 129430 | 4364 |
| primary | train | +3h | Time | 6 | 0.0000 | 0.0000 | 0 / 155316 | 4364 |
| primary | train | +6h | Water Level | 48 | 3.7852 | 16.4104 | 47032 / 1242528 | 4370 |
| primary | train | +6h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 517720 | 4370 |
| primary | train | +6h | Weather | 120 | 0.0000 | 0.0000 | 0 / 3106320 | 4370 |
| primary | train | +6h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 129430 | 4370 |
| primary | train | +6h | Time | 6 | 0.0000 | 0.0000 | 0 / 155316 | 4370 |
| primary | validation | +1h | Water Level | 48 | 5.6137 | 23.1366 | 22920 / 408288 | 2161 |
| primary | validation | +1h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 170120 | 2161 |
| primary | validation | +1h | Weather | 120 | 0.0000 | 0.0000 | 0 / 1020720 | 2161 |
| primary | validation | +1h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 42530 | 2161 |
| primary | validation | +1h | Time | 6 | 0.0000 | 0.0000 | 0 / 51036 | 2161 |
| primary | validation | +3h | Water Level | 48 | 5.6930 | 23.2659 | 23244 / 408288 | 2173 |
| primary | validation | +3h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 170120 | 2173 |
| primary | validation | +3h | Weather | 120 | 0.0000 | 0.0000 | 0 / 1020720 | 2173 |
| primary | validation | +3h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 42530 | 2173 |
| primary | validation | +3h | Time | 6 | 0.0000 | 0.0000 | 0 / 51036 | 2173 |
| primary | validation | +6h | Water Level | 48 | 5.7538 | 23.3717 | 23492 / 408288 | 2183 |
| primary | validation | +6h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 170120 | 2183 |
| primary | validation | +6h | Weather | 120 | 0.0000 | 0.0000 | 0 / 1020720 | 2183 |
| primary | validation | +6h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 42530 | 2183 |
| primary | validation | +6h | Time | 6 | 0.0000 | 0.0000 | 0 / 51036 | 2183 |
| primary | test | +1h | Water Level | 48 | 1.3536 | 4.7619 | 3984 / 294336 | 434 |
| primary | test | +1h | Rainfall | 20 | 0.0848 | 0.1142 | 104 / 122640 | 434 |
| primary | test | +1h | Weather | 120 | 0.0848 | 0.1142 | 624 / 735840 | 434 |
| primary | test | +1h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 30660 | 434 |
| primary | test | +1h | Time | 6 | 0.0000 | 0.0000 | 0 / 36792 | 434 |
| primary | test | +3h | Water Level | 48 | 1.4310 | 4.8598 | 4212 / 294336 | 437 |
| primary | test | +3h | Rainfall | 20 | 0.0587 | 0.0815 | 72 / 122640 | 437 |
| primary | test | +3h | Weather | 120 | 0.0587 | 0.0815 | 432 / 735840 | 437 |
| primary | test | +3h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 30660 | 437 |
| primary | test | +3h | Time | 6 | 0.0000 | 0.0000 | 0 / 36792 | 437 |
| primary | test | +6h | Water Level | 48 | 1.5465 | 5.0065 | 4552 / 294336 | 443 |
| primary | test | +6h | Rainfall | 20 | 0.0220 | 0.0326 | 27 / 122640 | 443 |
| primary | test | +6h | Weather | 120 | 0.0220 | 0.0326 | 162 / 735840 | 443 |
| primary | test | +6h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 30660 | 443 |
| primary | test | +6h | Time | 6 | 0.0000 | 0.0000 | 0 / 36792 | 443 |
| tide_comparison | train | +1h | Water Level | 48 | 0.2379 | 0.7137 | 1984 / 833952 | 194 |
| tide_comparison | train | +1h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 347480 | 194 |
| tide_comparison | train | +1h | Weather | 120 | 0.0000 | 0.0000 | 0 / 2084880 | 194 |
| tide_comparison | train | +1h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 86870 | 194 |
| tide_comparison | train | +1h | Time | 6 | 0.0000 | 0.0000 | 0 / 104244 | 194 |
| tide_comparison | train | +1h | Tide | 24 | 0.0000 | 0.0000 | 0 / 416976 | 194 |
| tide_comparison | train | +3h | Water Level | 48 | 0.2561 | 0.7367 | 2136 / 833952 | 198 |
| tide_comparison | train | +3h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 347480 | 198 |
| tide_comparison | train | +3h | Weather | 120 | 0.0000 | 0.0000 | 0 / 2084880 | 198 |
| tide_comparison | train | +3h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 86870 | 198 |
| tide_comparison | train | +3h | Time | 6 | 0.0000 | 0.0000 | 0 / 104244 | 198 |
| tide_comparison | train | +3h | Tide | 24 | 0.0000 | 0.0000 | 0 / 416976 | 198 |
| tide_comparison | train | +6h | Water Level | 48 | 0.2787 | 0.7655 | 2324 / 833952 | 203 |
| tide_comparison | train | +6h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 347480 | 203 |
| tide_comparison | train | +6h | Weather | 120 | 0.0000 | 0.0000 | 0 / 2084880 | 203 |
| tide_comparison | train | +6h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 86870 | 203 |
| tide_comparison | train | +6h | Time | 6 | 0.0000 | 0.0000 | 0 / 104244 | 203 |
| tide_comparison | train | +6h | Tide | 24 | 0.0000 | 0.0000 | 0 / 416976 | 203 |
| tide_comparison | validation | +1h | Water Level | 48 | 10.8788 | 48.3435 | 44448 / 408576 | 4158 |
| tide_comparison | validation | +1h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 170240 | 4158 |
| tide_comparison | validation | +1h | Weather | 120 | 0.0000 | 0.0000 | 0 / 1021440 | 4158 |
| tide_comparison | validation | +1h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 42560 | 4158 |
| tide_comparison | validation | +1h | Time | 6 | 0.0000 | 0.0000 | 0 / 51072 | 4158 |
| tide_comparison | validation | +1h | Tide | 24 | 0.0000 | 0.0000 | 0 / 204288 | 4158 |
| tide_comparison | validation | +3h | Water Level | 48 | 10.9062 | 48.2730 | 44560 / 408576 | 4166 |
| tide_comparison | validation | +3h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 170240 | 4166 |
| tide_comparison | validation | +3h | Weather | 120 | 0.0000 | 0.0000 | 0 / 1021440 | 4166 |
| tide_comparison | validation | +3h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 42560 | 4166 |
| tide_comparison | validation | +3h | Time | 6 | 0.0000 | 0.0000 | 0 / 51072 | 4166 |
| tide_comparison | validation | +3h | Tide | 24 | 0.0000 | 0.0000 | 0 / 204288 | 4166 |
| tide_comparison | validation | +6h | Water Level | 48 | 10.9424 | 48.3435 | 44708 / 408576 | 4167 |
| tide_comparison | validation | +6h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 170240 | 4167 |
| tide_comparison | validation | +6h | Weather | 120 | 0.0000 | 0.0000 | 0 / 1021440 | 4167 |
| tide_comparison | validation | +6h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 42560 | 4167 |
| tide_comparison | validation | +6h | Time | 6 | 0.0000 | 0.0000 | 0 / 51072 | 4167 |
| tide_comparison | validation | +6h | Tide | 24 | 0.0000 | 0.0000 | 0 / 204288 | 4167 |
| tide_comparison | test | +1h | Water Level | 48 | 5.6137 | 23.1366 | 22920 / 408288 | 2161 |
| tide_comparison | test | +1h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 170120 | 2161 |
| tide_comparison | test | +1h | Weather | 120 | 0.0000 | 0.0000 | 0 / 1020720 | 2161 |
| tide_comparison | test | +1h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 42530 | 2161 |
| tide_comparison | test | +1h | Time | 6 | 0.0000 | 0.0000 | 0 / 51036 | 2161 |
| tide_comparison | test | +1h | Tide | 24 | 0.0000 | 0.0000 | 0 / 204144 | 2161 |
| tide_comparison | test | +3h | Water Level | 48 | 5.6930 | 23.2659 | 23244 / 408288 | 2173 |
| tide_comparison | test | +3h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 170120 | 2173 |
| tide_comparison | test | +3h | Weather | 120 | 0.0000 | 0.0000 | 0 / 1020720 | 2173 |
| tide_comparison | test | +3h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 42530 | 2173 |
| tide_comparison | test | +3h | Time | 6 | 0.0000 | 0.0000 | 0 / 51036 | 2173 |
| tide_comparison | test | +3h | Tide | 24 | 0.0000 | 0.0000 | 0 / 204144 | 2173 |
| tide_comparison | test | +6h | Water Level | 48 | 5.7538 | 23.3717 | 23492 / 408288 | 2183 |
| tide_comparison | test | +6h | Rainfall | 20 | 0.0000 | 0.0000 | 0 / 170120 | 2183 |
| tide_comparison | test | +6h | Weather | 120 | 0.0000 | 0.0000 | 0 / 1020720 | 2183 |
| tide_comparison | test | +6h | Discharge | 5 | 0.0000 | 0.0000 | 0 / 42530 | 2183 |
| tide_comparison | test | +6h | Time | 6 | 0.0000 | 0.0000 | 0 / 51036 | 2183 |
| tide_comparison | test | +6h | Tide | 24 | 0.0000 | 0.0000 | 0 / 204144 | 2183 |

## Đối chiếu với Bước 4 và paired Tide

- `primary`: 220968 đầu vào; 199 candidate; 57513 target invalid bị loại; 41883 target hợp lệ ngoài phạm vi split được ghi nhận.
- `tide_comparison`: 220968 đầu vào; 223 candidate; 57513 target invalid bị loại; 60279 target hợp lệ ngoài phạm vi split được ghi nhận.
- Core và Core+Tide phải được đánh giá trên cùng paired complete-case sample keys; số khóa khả dụng:
  - `train_plus_1h`: 17331
  - `train_plus_3h`: 17327
  - `train_plus_6h`: 17322
  - `validation_plus_1h`: 8056
  - `validation_plus_3h`: 7975
  - `validation_plus_6h`: 7998
  - `test_plus_1h`: 8218
  - `test_plus_3h`: 8172
  - `test_plus_6h`: 8173

Train count của mỗi horizon được đối chiếu với `selected_features.yaml` (Bước 4.4). Validation/Test count được tính trực tiếp từ Feature Dataset theo target year.

## Cấu trúc lưu

```text
ml/data/splits/primary/{train,validation,test}/horizon_hours={1,3,6}/
ml/data/splits/tide_comparison/{train,validation,test}/horizon_hours={1,3,6}/
```
