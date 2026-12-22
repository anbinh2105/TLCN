# TLCN ML V1 - Bước 4.4: Feature Analysis & Selection

## Nguồn và phạm vi Train

Nguồn là Gold Parquet TV1 bàn giao tại `ml/data/gold/ml_hourly_parquet/`. Builder `ml/src/build_features_spark.py` tạo feature candidates trong bộ nhớ bằng PySpark. Timestamp theo quy ước `Asia/Ho_Chi_Minh` của Notebook 01, không chuyển đổi lần hai. Target `water_level_mean` tại `forecast_origin + horizon` chỉ hợp lệ khi `water_level_usable=true` và target không null.

- Nhánh chính: Train theo target year 2022-2024; 199 candidate.
- Tide comparison: Train theo target year 2022-2023; 223 candidate gồm nhánh chính và 24 Tide OBSERVED-only.
- Không sử dụng Validation/Test để lựa chọn, không train và không ghi dataset.
- Pearson/Spearman với target dùng pairwise-complete data; `n_pairs` được lưu. Tương quan feature-feature là Pearson trên các cặp cùng có mặt; CSV lưu mọi cặp `|r| >= 0.98`.

## Số mẫu theo horizon

| branch          |   horizon_hours |   candidate_rows |   valid_target_samples | train_target_years   |
|:----------------|----------------:|-----------------:|-----------------------:|:---------------------|
| primary         |               1 |            26304 |                  25886 | 2022,2023,2024       |
| primary         |               3 |            26304 |                  25886 | 2022,2023,2024       |
| primary         |               6 |            26304 |                  25886 | 2022,2023,2024       |
| tide_comparison |               1 |            17520 |                  17374 | 2022,2023            |
| tide_comparison |               3 |            17520 |                  17374 | 2022,2023            |
| tide_comparison |               6 |            17520 |                  17374 | 2022,2023            |

`candidate_rows` là số forecast origins trong Train; `valid_target_samples` lọc usable/non-null target.

## Missingness và feature hằng số

Missingness trung bình và cao nhất theo nhóm, trên mẫu target hợp lệ:

| branch          |   horizon | group       |   mean_missing_pct |   max_missing_pct |
|:----------------|----------:|:------------|-------------------:|------------------:|
| primary         |         1 | Water Level |              3.737 |            16.376 |
| primary         |         1 | Rainfall    |              0.000 |             0.000 |
| primary         |         1 | Weather     |              0.000 |             0.000 |
| primary         |         1 | Discharge   |              0.000 |             0.000 |
| primary         |         1 | Time        |              0.000 |             0.000 |
| primary         |         3 | Water Level |              3.758 |            16.368 |
| primary         |         3 | Rainfall    |              0.000 |             0.000 |
| primary         |         3 | Weather     |              0.000 |             0.000 |
| primary         |         3 | Discharge   |              0.000 |             0.000 |
| primary         |         3 | Time        |              0.000 |             0.000 |
| primary         |         6 | Water Level |              3.785 |            16.410 |
| primary         |         6 | Rainfall    |              0.000 |             0.000 |
| primary         |         6 | Weather     |              0.000 |             0.000 |
| primary         |         6 | Discharge   |              0.000 |             0.000 |
| primary         |         6 | Time        |              0.000 |             0.000 |
| tide_comparison |         1 | Water Level |              0.238 |             0.714 |
| tide_comparison |         1 | Rainfall    |              0.000 |             0.000 |
| tide_comparison |         1 | Weather     |              0.000 |             0.000 |
| tide_comparison |         1 | Discharge   |              0.000 |             0.000 |
| tide_comparison |         1 | Time        |              0.000 |             0.000 |
| tide_comparison |         1 | Tide        |              0.000 |             0.000 |
| tide_comparison |         3 | Water Level |              0.256 |             0.737 |
| tide_comparison |         3 | Rainfall    |              0.000 |             0.000 |
| tide_comparison |         3 | Weather     |              0.000 |             0.000 |
| tide_comparison |         3 | Discharge   |              0.000 |             0.000 |
| tide_comparison |         3 | Time        |              0.000 |             0.000 |
| tide_comparison |         3 | Tide        |              0.000 |             0.000 |
| tide_comparison |         6 | Water Level |              0.279 |             0.766 |
| tide_comparison |         6 | Rainfall    |              0.000 |             0.000 |
| tide_comparison |         6 | Weather     |              0.000 |             0.000 |
| tide_comparison |         6 | Discharge   |              0.000 |             0.000 |
| tide_comparison |         6 | Time        |              0.000 |             0.000 |
| tide_comparison |         6 | Tide        |              0.000 |             0.000 |

Không có feature toàn null. Có 16 feature hằng số trong Train: các lag của `wl_completeness` và `wl_obs_count` tại 1, 2, 3, 6, 12, 24, 48, 72 giờ. Chúng bị loại khỏi danh sách Full đề xuất vì không phân biệt mẫu trong Train; không xóa khỏi builder và không kết luận hằng số ngoài Train. Thống kê từng feature nằm trong `feature_statistics.csv`.

## Pearson/Spearman với target

Ví dụ từ bảng đầy đủ đã tính trên Train, lưu trong `feature_correlations.csv`:

| Nhánh | Horizon | Feature | Pearson r | Spearman rho | n_pairs |
|---|---:|---|---:|---:|---:|
| primary | +1h | wl_mean_lag_24h | 0.9670 | 0.9624 | 25664 |
| primary | +1h | wl_mean_lag_48h | 0.9031 | 0.8959 | 25637 |
| primary | +1h | wl_mean_lag_72h | 0.7487 | 0.7392 | 25576 |
| primary | +1h | wl_mean_lag_1h | 0.7103 | 0.6904 | 25605 |
| primary | +1h | discharge_lag_7d | 0.2521 | 0.2198 | 25886 |
| primary | +1h | wl_mean_roll_mean_24h | 0.3903 | 0.3691 | 21647 |
| primary | +1h | doy_sin | -0.3013 | -0.2803 | 25886 |
| primary | +3h | wl_mean_lag_24h | 0.6134 | 0.5842 | 25577 |
| primary | +3h | wl_mean_lag_48h | 0.7316 | 0.7050 | 25560 |
| primary | +3h | wl_mean_lag_72h | 0.7695 | 0.7443 | 25553 |
| primary | +3h | wl_mean_lag_1h | 0.1716 | 0.1355 | 25605 |
| primary | +3h | discharge_lag_7d | 0.2530 | 0.2208 | 25886 |
| primary | +3h | wl_mean_roll_mean_24h | 0.4206 | 0.4008 | 21649 |
| primary | +3h | doy_sin | -0.3024 | -0.2813 | 25886 |
| primary | +6h | wl_mean_lag_24h | -0.1258 | -0.1652 | 25594 |
| primary | +6h | wl_mean_lag_48h | -0.0080 | -0.0533 | 25568 |
| primary | +6h | wl_mean_lag_72h | 0.1310 | 0.0853 | 25544 |
| primary | +6h | wl_mean_lag_1h | -0.2437 | -0.2578 | 25603 |
| primary | +6h | discharge_lag_7d | 0.2549 | 0.2226 | 25886 |
| primary | +6h | wl_mean_roll_mean_24h | 0.4570 | 0.4369 | 21638 |
| primary | +6h | doy_sin | -0.3036 | -0.2824 | 25886 |
| tide_comparison | +1h | tide_lag_1h | 0.8897 | 0.9085 | 17374 |
| tide_comparison | +1h | tide_lag_24h | 0.6104 | 0.6351 | 17374 |
| tide_comparison | +1h | tide_lag_48h | 0.4005 | 0.4188 | 17374 |
| tide_comparison | +1h | tide_lag_72h | 0.1844 | 0.1980 | 17374 |
| tide_comparison | +3h | tide_lag_1h | 0.6986 | 0.6633 | 17374 |
| tide_comparison | +3h | tide_lag_24h | 0.8777 | 0.8884 | 17374 |
| tide_comparison | +3h | tide_lag_48h | 0.7950 | 0.8167 | 17374 |
| tide_comparison | +3h | tide_lag_72h | 0.6316 | 0.6551 | 17374 |
| tide_comparison | +6h | tide_lag_1h | -0.1378 | -0.1744 | 17374 |
| tide_comparison | +6h | tide_lag_24h | 0.3364 | 0.2787 | 17374 |
| tide_comparison | +6h | tide_lag_48h | 0.5036 | 0.4497 | 17374 |
| tide_comparison | +6h | tide_lag_72h | 0.6072 | 0.5656 | 17374 |

Ở nhánh chính, Water Level lag nổi bật ở +1h/+3h; tại +6h rolling summary và yếu tố mùa như `doy_sin` có liên hệ đơn biến. Tide OBSERVED có tương quan đáng chú ý trong cohort 2022-2023. Đây là liên hệ thống kê, không chứng minh hiệu năng dự báo hoặc quan hệ nhân quả.

## Redundancy

Các cặp Pearson `|r| >= 0.98` theo nhánh/horizon nằm trong `high_correlation_pairs.csv`, cùng `n_pairs`. Ví dụ gồm `wl_mean_lag_2h` với `wl_mean_roll_mean_3h`, và các lag Discharge liền kề. Đây là redundancy tuyến tính tiềm năng; chưa tự động loại thêm feature.

## Feature sets đề xuất sau phân tích Train

- Baseline (1): `wl_mean_lag_1h`, làm mốc persistence.
- Core (14): Water Level lag 1h/24h; Rainfall lag 1h và rolling sum 6h; Discharge lag 1d/7d; Weather lag 1h gồm temperature, humidity, pressure, wind speed; chu kỳ giờ và ngày trong năm.
- Full (183): 199 candidate chính bỏ 16 quality-lag hằng số trên Train.
- Tide comparison (16 mỗi horizon): cùng 14 Core và hai Tide OBSERVED lag: +1h dùng lag 1h/24h; +3h lag 24h/48h; +6h lag 72h/48h.
- Full + Tide (207): 183 feature Full và 24 Tide OBSERVED candidates.

Danh sách chính xác nằm trong `selected_features.yaml`. Complete-case counts:

| branch          |   horizon_hours |   target_valid |   baseline |   core |   tide_comparison |
|:----------------|----------------:|---------------:|-----------:|-------:|------------------:|
| primary         |               1 |          25886 |      25605 |  25387 |               nan |
| primary         |               3 |          25886 |      25605 |  25302 |               nan |
| primary         |               6 |          25886 |      25603 |  25320 |               nan |
| tide_comparison |               1 |          17374 |      17365 |  17331 |             17331 |
| tide_comparison |               3 |          17374 |      17361 |  17327 |             17327 |
| tide_comparison |               6 |          17374 |      17356 |  17322 |             17322 |

Discharge được giữ trong Core/Full. Vì `DAILY_EXPANDED` không chứng minh thời điểm công bố, builder áp dụng giả định bảo thủ `source_date < local_date(forecast_origin)`; availability vẫn cần metadata nghiệp vụ xác minh.

## Giới hạn và quyết định chờ Validation

1. Đây là feature sets đề xuất sau Train, chưa phải danh sách cuối. So sánh trên Validation theo từng horizon; Test chỉ dùng đánh giá cuối.
2. Tương quan không đo năng lực dự báo, không chứng minh nhân quả; lag và rolling có thể đồng tuyến tính hoặc phản ánh mùa vụ.
3. Core là bộ thử gọn có đại diện nhóm dữ liệu, không phải tập tối ưu. Full có redundancy; cần so sánh trên Validation.
4. Discharge vẫn là candidate, nhưng availability của dữ liệu DAILY chưa có metadata chứng minh.
5. Tide chỉ OBSERVED; cohort Train ngắn hơn nhánh chính. So sánh phải dùng chung sample keys.
6. 16 cột hằng số được xác định trên Train này; xem lại nếu snapshot/phạm vi thay đổi.
7. Tuân thủ cutoff `t-1h`, timestamp alignment và quality gates của builder.

Trạng thái: artifact đã tạo; feature set cuối chờ đánh giá Validation.
