# TLCN ML V1 — Bước 5A: Train-only feature analysis

**Trạng thái: PASS — chỉ đề xuất, chưa phải manifest chính thức.**

Experiment: ml_v1_tide_2021_2025. Scope: Train 2021–2023; horizons 1/3/6, phân tích tách riêng.
Chưa đánh giá Validation 2024 hoặc Test 2025. Không fit model/preprocessing, không tạo ML splits; selected_features.yaml giữ nguyên.

## Nguồn, timezone và lọc dữ liệu

Đọc candidate Parquet đã được Bước 4B.2 kiểm tra. UTC annotation của output biểu diễn giờ Việt Nam dạng wall-clock trong session UTC; chỉ bỏ annotation, không cộng thêm 7 giờ.
Lọc target_time thuộc [2021-01-01, 2024-01-01), horizon 1/3/6 trước khi đưa vào các phép phân tích. Chỉ giữ target_usable=True và target_water_level hữu hạn; target_is_valid phải nhất quán.
Row group có thể giải mã vật lý cả Validation 2024, nhưng dữ liệu đó không đi vào thống kê hoặc đề xuất. Không mở Gold hoặc dataset Test.

| horizon_hours | candidate_train_rows | valid_target_rows |
|---|---|---|
| 1 | 26280 | 22134 |
| 3 | 26280 | 22134 |
| 6 | 26280 | 22134 |

Mỗi horizon dùng riêng cohort target. Không gộp 66.402 hàng từ ba horizon thành các quan sát độc lập. n_pairs dưới đây là số cặp hữu hạn, không phải effective sample size sau điều chỉnh tự tương quan.

## Inventory, missingness và hằng số

Có 223 predictors từ definitions; 29 cột identifiers/target/lineage được phân loại riêng và không trở thành predictors.
Inventory ghi source, lag/window, dtype, cutoff, provenance, missingness và availability risk. Thống kê chỉ trên Train có target hợp lệ; không drop mẫu vì feature missing.

| horizon_hours | group_or_feature | feature_count | target_valid_n | n | coverage_pct | mean_missing_pct |
|---|---|---|---|---|---|---|
| 1 | discharge | 5 | 22134 | 22134 | 100.000000 | 0.000000 |
| 1 | rainfall | 20 | 22134 | 22134 | 100.000000 | 0.000000 |
| 1 | tide | 24 | 22134 | 22106 | 99.873498 | 0.039155 |
| 1 | time | 6 | 22134 | 22134 | 100.000000 | 0.000000 |
| 1 | water_level | 32 | 22134 | 21414 | 96.747086 | 0.767484 |
| 1 | water_level_quality | 16 | 22134 | 21570 | 97.451884 | 0.676561 |
| 1 | weather | 120 | 22134 | 22134 | 100.000000 | 0.000000 |
| 1 | water_level_lags | 16 | 22134 | 21570 | 97.451884 | 0.676561 |
| 1 | tide_lags | 8 | 22134 | 22120 | 99.936749 | 0.009036 |
| 1 | tide_rolling | 16 | 22134 | 22110 | 99.891570 | 0.054215 |
| 1 | water_level_rolling_6h | 4 | 22134 | 22028 | 99.521099 | 0.478901 |
| 1 | water_level_rolling_12h | 4 | 22134 | 21932 | 99.087377 | 0.912623 |
| 1 | water_level_rolling_24h | 4 | 22134 | 21740 | 98.219933 | 1.780067 |
| 1 | all_candidates | 223 | 22134 | 21392 | 96.647691 | 0.162889 |
| 3 | discharge | 5 | 22134 | 22134 | 100.000000 | 0.000000 |
| 3 | rainfall | 20 | 22134 | 22134 | 100.000000 | 0.000000 |
| 3 | tide | 24 | 22134 | 22106 | 99.873498 | 0.039155 |
| 3 | time | 6 | 22134 | 22134 | 100.000000 | 0.000000 |
| 3 | water_level | 32 | 22134 | 21399 | 96.679317 | 0.830453 |
| 3 | water_level_quality | 16 | 22134 | 21555 | 97.384115 | 0.734729 |
| 3 | weather | 120 | 22134 | 22134 | 100.000000 | 0.000000 |
| 3 | water_level_lags | 16 | 22134 | 21555 | 97.384115 | 0.734729 |
| 3 | tide_lags | 8 | 22134 | 22120 | 99.936749 | 0.009036 |
| 3 | tide_rolling | 16 | 22134 | 22110 | 99.891570 | 0.054215 |
| 3 | water_level_rolling_6h | 4 | 22134 | 22013 | 99.453330 | 0.546670 |
| 3 | water_level_rolling_12h | 4 | 22134 | 21917 | 99.019608 | 0.980392 |
| 3 | water_level_rolling_24h | 4 | 22134 | 21725 | 98.152164 | 1.847836 |
| 3 | all_candidates | 223 | 22134 | 21377 | 96.579922 | 0.176098 |
| 6 | discharge | 5 | 22134 | 22134 | 100.000000 | 0.000000 |
| 6 | rainfall | 20 | 22134 | 22134 | 100.000000 | 0.000000 |
| 6 | tide | 24 | 22134 | 22106 | 99.873498 | 0.038214 |
| 6 | time | 6 | 22134 | 22134 | 100.000000 | 0.000000 |
| 6 | water_level | 32 | 22134 | 21381 | 96.597994 | 0.916576 |
| 6 | water_level_quality | 16 | 22134 | 21537 | 97.302792 | 0.816617 |
| 6 | weather | 120 | 22134 | 22134 | 100.000000 | 0.000000 |
| 6 | water_level_lags | 16 | 22134 | 21537 | 97.302792 | 0.816617 |
| 6 | tide_lags | 8 | 22134 | 22121 | 99.941267 | 0.008471 |
| 6 | tide_rolling | 16 | 22134 | 22110 | 99.891570 | 0.053086 |
| 6 | water_level_rolling_6h | 4 | 22134 | 21993 | 99.362971 | 0.637029 |
| 6 | water_level_rolling_12h | 4 | 22134 | 21897 | 98.929249 | 1.070751 |
| 6 | water_level_rolling_24h | 4 | 22134 | 21705 | 98.061805 | 1.938195 |
| 6 | all_candidates | 223 | 22134 | 21359 | 96.498599 | 0.194231 |

Constant non-null trên Train: 16. All-null: 0. Near-constant (dominant share >=99%, chỉ mô tả): 0.
wl_completeness_lag_12h, wl_completeness_lag_1h, wl_completeness_lag_24h, wl_completeness_lag_2h, wl_completeness_lag_3h, wl_completeness_lag_48h, wl_completeness_lag_6h, wl_completeness_lag_72h, wl_obs_count_lag_12h, wl_obs_count_lag_1h, wl_obs_count_lag_24h, wl_obs_count_lag_2h, wl_obs_count_lag_3h, wl_obs_count_lag_48h, wl_obs_count_lag_6h, wl_obs_count_lag_72h

Các quality-lag hằng số khi có giá trị không được đề xuất. Missingness của chúng vẫn có thể chứa thông tin; không suy ra chúng hằng số ngoài Train hoặc dùng target quality tại target_time làm feature.

## Feature–target association

Pearson/Spearman dùng đúng các cặp hữu hạn; không nội suy hoặc impute để tính r. Không báo p-value với giả định độc lập. Correlation chỉ mô tả, không chứng minh nhân quả hoặc khả năng dự báo ngoài mẫu.

### Horizon +1h

| feature | pearson_r | spearman_rho | n_pairs | pair_coverage_pct |
|---|---|---|---|---|
| wl_mean_lag_24h | 0.968425 | 0.964184 | 21965 | 99.236469 |
| wl_mean_lag_48h | 0.907037 | 0.899771 | 21821 | 98.585886 |
| tide_lag_1h | 0.885607 | 0.902200 | 22132 | 99.990964 |
| tide_roll_mean_3h | 0.860754 | 0.850776 | 22130 | 99.981928 |
| tide_lag_2h | 0.859652 | 0.849551 | 22132 | 99.990964 |
| tide_roll_max_3h | 0.858349 | 0.846155 | 22130 | 99.981928 |
| tide_roll_min_3h | 0.821294 | 0.814427 | 22130 | 99.981928 |
| wl_mean_lag_72h | 0.755481 | 0.744553 | 21677 | 97.935303 |

### Horizon +3h

| feature | pearson_r | spearman_rho | n_pairs | pair_coverage_pct |
|---|---|---|---|---|
| tide_lag_24h | 0.872888 | 0.881365 | 22132 | 99.990964 |
| tide_lag_48h | 0.788704 | 0.807942 | 22132 | 99.990964 |
| wl_mean_lag_72h | 0.779921 | 0.757458 | 21665 | 97.881088 |
| wl_mean_lag_48h | 0.736917 | 0.712994 | 21809 | 98.531671 |
| tide_lag_1h | 0.696533 | 0.658503 | 22132 | 99.990964 |
| tide_lag_72h | 0.624481 | 0.645304 | 22132 | 99.990964 |
| wl_mean_lag_24h | 0.611961 | 0.584676 | 21953 | 99.182254 |
| tide_roll_max_3h | 0.458701 | 0.402390 | 22130 | 99.981928 |

### Horizon +6h

| feature | pearson_r | spearman_rho | n_pairs | pair_coverage_pct |
|---|---|---|---|---|
| tide_lag_72h | 0.604923 | 0.562800 | 22132 | 99.990964 |
| tide_lag_48h | 0.501824 | 0.446397 | 22132 | 99.990964 |
| wl_mean_roll_mean_24h | 0.461063 | 0.439831 | 21705 | 98.061805 |
| tide_lag_3h | -0.437705 | -0.438355 | 22132 | 99.990964 |
| wl_mean_roll_std_12h | 0.420103 | 0.394279 | 21897 | 98.929249 |
| tide_roll_std_12h | 0.415724 | 0.407202 | 22122 | 99.945785 |
| wl_mean_roll_max_24h | 0.409252 | 0.389485 | 21705 | 98.061805 |
| tide_roll_min_12h | -0.385064 | -0.386421 | 22122 | 99.945785 |

## Redundancy

Có 57 bản ghi cặp/horizon đạt |Pearson| >= 0.98; đây là ngưỡng sàng lọc mô tả, không phải quy tắc tự động loại feature. Hằng số không được đưa vào ma trận correlation.

| horizon_hours | feature_a | feature_b | pearson_r | n_pairs | pair_coverage_pct |
|---|---|---|---|---|---|
| 3 | tide_lag_2h | tide_roll_mean_3h | 0.998870 | 22130 | 99.981928 |
| 1 | tide_lag_2h | tide_roll_mean_3h | 0.998870 | 22130 | 99.981928 |
| 6 | tide_lag_2h | tide_roll_mean_3h | 0.998870 | 22130 | 99.981928 |
| 6 | wl_mean_lag_2h | wl_mean_roll_mean_3h | 0.997706 | 22041 | 99.579832 |
| 3 | wl_mean_lag_2h | wl_mean_roll_mean_3h | 0.997705 | 22061 | 99.670191 |
| 1 | wl_mean_lag_2h | wl_mean_roll_mean_3h | 0.997704 | 22076 | 99.737960 |
| 6 | pressure_lag_2h | pressure_roll_mean_3h | 0.996549 | 22134 | 100.000000 |
| 1 | pressure_lag_2h | pressure_roll_mean_3h | 0.996548 | 22134 | 100.000000 |
| 3 | pressure_lag_2h | pressure_roll_mean_3h | 0.996545 | 22134 | 100.000000 |
| 6 | wind_sin_lag_2h | wind_sin_roll_mean_3h | 0.992755 | 22134 | 100.000000 |
| 3 | wind_sin_lag_2h | wind_sin_roll_mean_3h | 0.992752 | 22134 | 100.000000 |
| 1 | wind_sin_lag_2h | wind_sin_roll_mean_3h | 0.992733 | 22134 | 100.000000 |

Các lag gần nhau và rolling cửa sổ chồng lấn cần cân nhắc cùng nguồn/ý nghĩa. Không loại nguồn chỉ vì r với target thấp; chưa có bằng chứng conditional predictive gain trước thí nghiệm mô hình.

## Temporal stability 2021–2023

train_feature_statistics.csv có missingness, mean/std, min/max, quantiles và Pearson/Spearman từng năm; inventory có range mean chia Train std và khoảng r theo năm. Không dùng năm 2024 để xác định shift hay ngưỡng.
Cohort năm 2021 thiếu nhiều target, nên khác biệt phân phối có thể phản ánh phần mùa được quan sát; không tự quy cho climate shift hoặc RECOVERED sai số.

| period | feature | finite_n | missing_pct | mean | std | pearson_r |
|---|---|---|---|---|---|---|
| 2021 | temperature_lag_1h | 4760 | 0.000000 | 27.260168 | 2.065919 | -0.171435 |
| 2021 | tide_lag_1h | 4758 | 0.042017 | 2.781820 | 0.941195 | 0.870313 |
| 2021 | wl_mean_lag_24h | 4627 | 2.794118 | 0.666051 | 0.589301 | 0.968013 |
| 2021 | wl_mean_roll_mean_24h | 4490 | 5.672269 | 0.665948 | 0.238965 | 0.351994 |
| 2021 | discharge_lag_1d | 4760 | 0.000000 | 20670.587230 | 14140.960380 | 0.082362 |
| 2022 | temperature_lag_1h | 8751 | 0.000000 | 27.375249 | 2.147401 | -0.040456 |
| 2022 | tide_lag_1h | 8751 | 0.000000 | 2.734990 | 0.956738 | 0.876393 |
| 2022 | wl_mean_lag_24h | 8742 | 0.102845 | 0.663334 | 0.621685 | 0.968882 |
| 2022 | wl_mean_roll_mean_24h | 8677 | 0.845618 | 0.665680 | 0.287435 | 0.418066 |
| 2022 | discharge_lag_1d | 8751 | 0.000000 | 16468.997110 | 15346.163060 | 0.216732 |
| 2023 | temperature_lag_1h | 8623 | 0.000000 | 27.698063 | 2.355342 | 0.005644 |
| 2023 | tide_lag_1h | 8623 | 0.000000 | 2.739545 | 0.952949 | 0.905284 |
| 2023 | wl_mean_lag_24h | 8596 | 0.313116 | 0.604860 | 0.649561 | 0.968029 |
| 2023 | wl_mean_roll_mean_24h | 8573 | 0.579845 | 0.605055 | 0.283686 | 0.385933 |
| 2023 | discharge_lag_1d | 8623 | 0.000000 | 13911.390410 | 14376.668050 | 0.200793 |

### Tide RECOVERED

Train coverage/lineage table tách OBSERVED-only và RECOVERED-in-source/window theo năm/horizon. Không dùng recovered flag làm predictor. Hai cohort có thể khác về thời kỳ, mùa, biên độ và target coverage; chênh r không chứng minh tác động của phương pháp recovery.

| horizon_hours | cohort | n | coverage_pct | pearson_r | spearman_rho |
|---|---|---|---|---|---|
| 1 | OBSERVED_only | 1731 | 36.365546 | 0.925527 | 0.935917 |
| 1 | RECOVERED_in_source_or_window | 3027 | 63.592437 | 0.821768 | 0.836807 |
| 3 | OBSERVED_only | 1730 | 36.344538 | 0.759473 | 0.710807 |
| 3 | RECOVERED_in_source_or_window | 3028 | 63.613445 | 0.621559 | 0.594692 |
| 6 | OBSERVED_only | 1731 | 36.365546 | -0.172136 | -0.221669 |
| 6 | RECOVERED_in_source_or_window | 3027 | 63.592437 | -0.145368 | -0.197900 |

## Ba feature sets đề xuất

Dùng cùng cấu trúc cho cả ba horizon để so sánh có kiểm soát. Số lượng xuất phát từ vai trò nguồn/thang lịch sử đã xem trên Train, không phải giới hạn top-k. Thứ tự bên dưới chỉ để trình bày; official feature order chưa chốt.

### MINIMAL (9)

`wl_mean_lag_1h`, `wl_mean_lag_3h`, `wl_mean_lag_6h`, `wl_mean_lag_12h`, `wl_mean_lag_24h`, `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`

### CORE (19)

`wl_mean_lag_1h`, `wl_mean_lag_3h`, `wl_mean_lag_6h`, `wl_mean_lag_12h`, `wl_mean_lag_24h`, `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`, `rain_lag_1h`, `rain_sum_roll_6h`, `rain_sum_roll_24h`, `discharge_lag_1d`, `discharge_lag_7d`, `temperature_lag_1h`, `humidity_lag_1h`, `pressure_lag_1h`, `tide_lag_1h`, `tide_lag_24h`

### EXTENDED (26)

`wl_mean_lag_1h`, `wl_mean_lag_3h`, `wl_mean_lag_6h`, `wl_mean_lag_12h`, `wl_mean_lag_24h`, `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`, `rain_lag_1h`, `rain_sum_roll_6h`, `rain_sum_roll_24h`, `discharge_lag_1d`, `discharge_lag_7d`, `temperature_lag_1h`, `humidity_lag_1h`, `pressure_lag_1h`, `tide_lag_1h`, `tide_lag_24h`, `wl_mean_lag_48h`, `wl_mean_lag_72h`, `wl_mean_roll_mean_24h`, `wl_mean_roll_std_12h`, `tide_lag_48h`, `tide_lag_72h`, `tide_roll_std_12h`

### Lý do chọn

- recent_water_level: Mực nước tại 1/3/6h mô tả mức hiện tại và diễn biến gần. Không loại lag chỉ vì r đổi dấu theo horizon; không đồng thời chọn lag 2h và rolling mean 3h gần trùng nhau.
- half_day_and_day_history: Lag 12/24h biểu diễn lịch sử ở thang nửa ngày/ngày. Lag 24h có liên hệ mạnh, ổn định theo năm ở +1h; đây không phải khẳng định chu kỳ triều đúng bằng 24h.
- cycles: Giữ từng cặp sin/cos giờ và ngày trong năm để biểu diễn pha, biết trước tại origin. Không ưu tiên chu kỳ tuần vì thiếu cơ sở thủy văn trong bài toán này; r thấp không đủ để bác bỏ giá trị của chu kỳ giờ.
- rainfall: Ba thang mưa gần nhất, tích lũy 6h và 24h; coverage Train đầy đủ. Giữ nguồn mưa dù liên hệ đơn biến thấp vì cơ chế có thể phi tuyến và nhiệm vụ cần kiểm tra đa nguồn.
- discharge: Lag 1 ngày và 7 ngày đại diện mức gần nhất và lịch sử tuần, đầy đủ trên Train. Không nhân thêm lag 2/3 ngày vốn tương quan rất cao với lag liền kề. Availability công bố vẫn chỉ là giả định hindcast.
- weather: Giữ quan trắc mới nhất của nhiệt độ, độ ẩm, áp suất với đơn vị đã khai báo và coverage đầy đủ. Chưa đề xuất wind_speed vì đơn vị chưa xác minh; chưa nhân toàn bộ lag/rolling weather. Không khẳng định các weather candidates còn lại vô ích.
- core_tide: Tide lag 1h và 24h mô tả nguồn ngoại sinh gần nhất và lịch sử ngày; hữu ích khác nhau theo horizon. OBSERVED và RECOVERED đều được nhận; chỉ có giá trị cho hindcast khi availability chưa được chứng minh.
- extended_water_level: Thêm lag 48/72h và rolling mean 24h/std 12h. Lags nhiều ngày bổ sung bộ nhớ, mean/std mô tả nền và biến động; rolling 24h và std 12h có association nổi bật ở +6h với coverage Train còn cao.
- extended_tide: Thêm Tide lag 48/72h và std 12h để thử lợi ích của lịch sử dài hơn/biến động. Lag 72h nổi bật ở +6h; không suy ra đây là phương án dự báo tốt nhất trước kiểm chứng mô hình.

### Complete cases của các bộ đề xuất

| horizon_hours | group_or_feature | target_valid_n | n | coverage_pct |
|---|---|---|---|---|
| 1 | minimal | 22134 | 21902 | 98.951839 |
| 1 | core | 22134 | 21899 | 98.938285 |
| 1 | extended | 22134 | 21397 | 96.670281 |
| 3 | minimal | 22134 | 21887 | 98.884070 |
| 3 | core | 22134 | 21884 | 98.870516 |
| 3 | extended | 22134 | 21382 | 96.602512 |
| 6 | minimal | 22134 | 21867 | 98.793711 |
| 6 | core | 22134 | 21864 | 98.780157 |
| 6 | extended | 22134 | 21365 | 96.525707 |

Complete cases chỉ là mô tả; chưa loại các mẫu thiếu feature hoặc chốt imputation/LSTM mask.

## Availability và leakage

- Water Level: chỉ lịch sử <=t-1h; historical quality-lags khác target validity tại t+h. Không đưa current target/flags vào predictors.
- Tide: OBSERVED/RECOVERED hợp lệ có timestamp lag/window; available_at chưa có bằng chứng. Đề xuất chỉ mang điều kiện hindcast, không chứng minh khả dụng operational.
- Discharge: metadata Train kiểm tra source_date=local_date(origin)-lag_days, luôn trước origin day; thời điểm công bố thực tế chưa xác minh.
- Rainfall/Weather/Water Level: cutoff timestamp được xác minh bằng definitions và Bước 4B.2; publication latency chưa được chứng minh. Không đồng nhất giờ quan trắc với giờ nhận dữ liệu.
- Wind speed: đơn vị TO_BE_VERIFIED, đưa vào nhóm review-before-selection; không mặc định chọn. Source-file lineage chỉ có khi upstream cung cấp.
- Thông tin recovered là metadata kiểm tra cohort, không tự biến thành feature số.

## Pending cho Bước 5B

1. Review/chấp thuận hoặc chỉnh proposal và feature order chính thức bằng bằng chứng Train; selected_features.yaml chưa sửa.
2. Xác nhận điều kiện hindcast, đơn vị gió và publication/available_at trước khi tuyên bố triển khai thật.
3. Chốt imputation, missing indicators và chính sách sequence/LSTM/cohort bằng protocol riêng; không chọn theo complete-case coverage đơn thuần.
4. Khóa các feature sets ứng viên trước khi so sánh Validation 2024; baseline có thể thắng ML. Chưa chứng minh bộ nào tốt nhất theo horizon.
5. Quyết định có cần Train-only blocked/yearly resampling và ablation từng nguồn; không suy ra independent N từ các hàng giờ hoặc DAILY_EXPANDED.
6. Test 2025 không được dùng để sửa proposal; không mở khóa Test hoặc training trong bước này.

## Artifacts

candidate_inventory.csv; train_feature_statistics.csv; train_redundancy.csv; train_coverage_and_lineage.csv; feature_selection_proposal.json; feature_analysis_report.md.
Bằng chứng cũ ở thư mục cha được giữ nguyên; không tái dùng Core14 hoặc kết quả Primary/Tide comparison làm kết luận mới.

## Validation and tests

PASS: 223 inventory rows, 2676 feature-stat rows, Train-only cohorts, finite target gate and strict nested candidate-only proposals. 8 analysis tests + 19 Test Protection regression tests = 27 PASS. Candidate dataset, Gold file metadata, selected_features.yaml, YAML, builders and historical reports are unchanged.
