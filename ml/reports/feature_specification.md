# Feature Specification — ml_v1_tide_2021_2025

## 1. Phạm vi và trạng thái

Đây là đặc tả cho một experiment dự báo `water_level_mean` tại `CAN_THO_URBAN_CENTER`, horizon **+1h/+3h/+6h**, Train **2021–2023**, Validation **2024**, Test **2025** theo năm của target_time và timezone Asia/Ho_Chi_Minh.

**THIẾT KẾ ĐÃ CHỐT Ở BƯỚC 5B:** một nhánh có Tide; ba bộ MINIMAL **9** ⊊ CORE **19** ⊊ EXTENDED **26**. Danh sách và thứ tự chính thức nằm tại `ml/reports/feature_selection/selected_features.yaml`, dùng chung cho cả ba horizon.

**CURRENT IMPLEMENTATION:** Pandas/Spark builders đã migration ở Bước 4A, nhận Tide OBSERVED và RECOVERED hợp lệ. Controlled exporter đã tạo candidate dataset Train/Validation ở Bước 4B.2. Phân tích Train-only Bước 5A là bằng chứng cho manifest Bước 5B; bước này không chạy lại phân tích.

**Các runner downstream chưa tương thích — không được chạy trước migration.** `migration.execution_ready=false` được giữ nguyên. Chốt manifest không phải chọn phương pháp thắng trên Validation hoặc tạo khóa Test. Manifest legacy được lưu nguyên trạng trong `ml/reports/feature_selection/history/selected_features_legacy_before_ml_v1_step5b.yaml`, chỉ dùng truy vết.

## 2. Forecasting contract và source schema

Quan trắc mới nhất dùng được tại origin t là giờ t−1h; target riêng từng horizon là `water_level_mean(t+h)`. Ghép theo `(location_id, timestamp)`, không theo vị trí dòng. Target yêu cầu usable và số hữu hạn; không impute/nội suy. Calendar tại origin biết trước ở t.

Gold Parquet chính thức hiện có 44 cột theo audit/handoff đã có. Những cột liên quan:

| Nhóm | Cột nguồn hiện có |
|---|---|
| Water Level | water_level_mean/min/max/last, water_level_completeness, water_level_obs_count, water_level_usable, water_level_quality_flag |
| Rainfall | rainfall_mm, rainfall_usable, rainfall_quality_flag |
| Weather | temperature_c, humidity_pct, pressure_hpa, wind_speed, wind_direction, weather_usable, weather_quality_flag |
| Discharge | discharge_m3s, discharge_source_date, discharge_source_temporal_grain, discharge_alignment_method, discharge_is_hourly_observation, discharge_usable |
| Tide | tide_height_m, tide_quality_flag, tide_is_recovered, tide_recovery_method, tide_present, tide_usable |
| Thời gian/địa điểm | hour_start, location_id |

Các tên ghép mean/min/max/last trong bảng là viết gọn các cột `water_level_mean`, `water_level_min`, `water_level_max`, `water_level_last`. Bảng mô tả schema nguồn, không phải danh sách feature được chọn.

Gold hiện tại được diễn giải UTC-naive rồi chuyển Asia/Ho_Chi_Minh đúng một lần, theo bằng chứng Notebook 01/contract và Bước 3. Candidate export lưu giờ nghiệp vụ dưới dạng wall-clock trong Spark session UTC: nếu Arrow đọc timestamp có nhãn UTC, bỏ nhãn nhưng giữ nguyên giá trị giờ; không cộng thêm 7 giờ. Candidate hiện có chỉ chứa target_time 2021–2024; chưa tạo Test features. Lịch sử hợp lệ trước 2021 và qua ranh giới Train/Validation được phép làm context trước origin.

## 3. CURRENT IMPLEMENTATION — các candidate đã có

Lưới hiện có: lag giờ **1,2,3,6,12,24,48,72**; rolling **3,6,12,24** giờ; Discharge lag **1,2,3,7** ngày. Đây là lưới candidate trong source, không phải lựa chọn chính thức cho ba bộ mới.

| Nhóm | Tên cột feature đang được builder tạo |
|---|---|
| Mực nước | `wl_mean_lag_{L}h`, `wl_range_lag_{L}h`, `wl_completeness_lag_{L}h`, `wl_obs_count_lag_{L}h` |
| Rolling mực nước | `wl_mean_roll_{mean,std,min,max}_{W}h` |
| Mưa | `rain_lag_{L}h`, `rain_{sum,max,wet_hours}_roll_{W}h` |
| Thời tiết | `temperature_lag_{L}h`, `humidity_lag_{L}h`, `pressure_lag_{L}h`, `wind_speed_lag_{L}h`; rolling mean/std/min/max tương ứng |
| Hướng gió | `wind_sin_lag_{L}h`, `wind_cos_lag_{L}h` và rolling mean; chỉ biến đổi khi contract khai báo đơn vị góc phù hợp |
| Lưu lượng | `discharge_lag_{D}d`, `discharge_delta_1d`; kèm source_date/source_age_days không phải predictor |
| Tide | `tide_lag_{L}h`, `tide_roll_{mean,std,min,max}_{W}h`, có trong candidate experiment này |
| Chu kỳ | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos` |

Lag tra đúng t−L. Rolling hiện yêu cầu đủ W giá trị usable/non-null trong cửa sổ [t−W, t−1h]; thiếu giờ thì rolling null. Std dùng sample standard deviation. Giá trị không hợp lệ được mask trước tổng hợp; mưa thiếu không được coi như 0.

Experiment hiện có 223 candidate predictors và 29 cột sample/target/provenance, tổng 252 cột. Definitions trong `_make_feature_metadata()` và schema export là nguồn xác minh candidate; không hardcode số cột làm logic chọn feature. Pandas/Spark parity và quality gates đã được kiểm chứng ở Bước 4A/4B. Các cột target, target validity, identifiers và provenance không thuộc predictor allowlist.

## 4. Ba bộ feature chính thức — Bước 5B

| Bộ | Thành phần bắt buộc | Trạng thái |
|---|---|---|
| MINIMAL | Lịch sử mực nước + chu kỳ thời gian | confirmed, 9 cột |
| CORE | Toàn bộ MINIMAL + Rainfall + Discharge + Weather + Tide hợp lệ | confirmed, 19 cột |
| EXTENDED | Toàn bộ CORE + lag/rolling bổ sung của mực nước và Tide có cơ sở | confirmed, 26 cột |

Bắt buộc tập con **thực sự** ở cả hai bước mở rộng. `feature_sets.<set>.columns` trong manifest là thứ tự đầu vào chính thức; Core giữ nguyên prefix Minimal, Extended giữ nguyên prefix Core. Thứ tự trình bày của đề xuất Bước 5A được xác nhận thành thứ tự chính thức ở Bước 5B. Không dùng thứ tự cột Parquet hay manifest Core 14 cũ để suy ra thứ tự mới. Ánh xạ sequence/static tensor cho LSTM vẫn pending.

Danh sách lấy từ đề xuất Train-only **2021–2023** đã hoàn thành ở Bước 5A, không dùng Validation/Test để định nghĩa features. Minimal giữ lịch sử gần, nửa ngày/ngày và các cặp chu kỳ sin/cos; Core thêm đại diện các nguồn mưa, lưu lượng, thời tiết, Tide; Extended thêm lịch sử nhiều ngày và rolling mực nước/Tide. Không chọn wind_speed khi đơn vị chưa xác minh. Chi tiết bằng chứng và lý do từng nhóm giữ tại báo cáo Bước 5A đã có, không sao chép thống kê vào manifest.

Validation 2024 sẽ dùng chọn feature set/mô hình/hyperparameters sau migration runners. Chưa có kết luận bộ nào dự báo tốt nhất. Tương quan chỉ là mô tả trong dữ liệu tự tương quan, không chứng minh nhân quả hoặc hiệu năng ngoài mẫu. Không sửa các báo cáo/notebook lịch sử hoặc metadata snapshot của candidate export; trạng thái pending_selection trong snapshot mô tả thời điểm export.

## 5. TARGET DESIGN — quality, missingness và provenance

### Tide

Gate mới: `tide_quality_flag in {OBSERVED, RECOVERED}`, `tide_usable=True`, `tide_height_m` hữu hạn. Tide không hợp lệ/không khả dụng trở thành missing feature; không lọc mất target sample chỉ vì Tide thiếu.

Giữ quality flag, recovered status, recovery method, present/usable và timestamp nguồn của từng lag/window. Source-file lineage chỉ giữ khi có upstream; không khẳng định export Gold đã có cột file nguồn. Metadata là dữ liệu truy vết, không tự động trở thành predictor.

RECOVERED ghi nhận giải mã định dạng Excel, không tự đồng nghĩa với giá trị sai hoặc interpolation theo thời gian. Cách giải mã đang có không sử dụng quan trắc lân cận tương lai; vẫn chưa có available_at được xác minh đầy đủ. Không mặc định recovered hoặc OBSERVED chứng minh dữ liệu sẵn có tại origin thực tế.

Pandas build/validate và Spark builder đã nhận recovered nhất quán, metadata lag/window căn chỉnh theo timestamp nguồn. Preprocessing/LSTM source gate downstream vẫn cần migration riêng; chốt manifest không sửa các gate đó.

### Discharge

Giữ `source_date < local_date(forecast_origin)`: ngày nguồn D chỉ dùng từ ngày kế tiếp theo giả định hiện có. DAILY_EXPANDED không phải quan trắc giờ mới. Kiểm tra metadata DAILY/DAILY_EXPANDED, tính nhất quán các bản sao theo ngày và source_date/source_age cho feature; kiểm tra lại availability rule trong migration.

### Water Level, Rainfall và Weather

Nguồn phải usable và hữu hạn; target phải hợp lệ riêng. Không nội suy target hoặc thay missing nguồn bằng 0. Rolling missingness threshold của thiết kế mới chưa chốt; logic đủ W giờ hiện có là implementation cần đánh giá trên Train, không phải quyết định mới đã được xác nhận.

Năm 2021 có nhiều giờ mực nước không usable; báo mẫu còn lại theo năm/horizon và các khoảng thiếu. Không suy ra số sample từ số dòng Gold hoặc từ coverage Tide.

## 6. Preprocessing và LSTM

RF tái sử dụng median imputer fit Train và missing indicators; SVR/MLP dùng imputation và scaling fit Train. XGBoost có native-NaN preprocessor ứng viên nhưng chính sách cuối còn cần kiểm chứng. Không fit tham số bằng Validation/Test; không impute target.

CURRENT IMPLEMENTATION LSTM tạo khung 24 giờ kết thúc tại cutoff, có missing masks/normalizer và static features; chưa có mô hình LSTM được train. Đủ 24 timestamp không chứng minh đủ 24 giá trị hữu hạn.

TARGET DESIGN chưa chốt window length, ngưỡng missingness, chính sách loại/giữ sequence, cách ghép static inputs và cách bảo đảm thông tin tương đương với mô hình bảng. Các lag/rolling cùng nguồn hiện ánh xạ về cùng channel; nếu bỏ static inputs thì CORE và EXTENDED có thể không khác đầu vào LSTM. Cần giải quyết trước huấn luyện, báo cả paired coverage và coverage riêng.

## 7. Đánh giá và khóa

TLCN Final V1 đánh giá bốn thuật toán (Random Forest, XGBoost, SVR và MLP) × ba bộ feature × ba horizon = 36 cấu hình. LSTM được dành cho giai đoạn KLTN sau này. Validation 2024 so sánh các cấu hình ML trên cùng sample keys và target, báo MAE/RMSE/R², coverage và số mẫu; việc lựa chọn được xem xét riêng theo horizon.

Không dùng dữ liệu quan trắc sau t−1h cho features. Target_time xác định partition; lịch sử trước 2021/ranh split được dùng nếu đã available. Không dùng gold_processed_at, target values hoặc metadata target làm predictor.

Giữ Test protection Bước 1. Test 2025 chỉ sau lock hợp lệ; preprocessing checks chỉ Train/Validation. Ghi rõ 2025 từng được xem trong thí nghiệm cũ, không phải holdout hoàn toàn mới. Bước 5B không đọc Test, không tạo lock, Splits, predictions hoặc metrics; manifest feature được xác nhận không thay thế lock đánh giá Test.

## 8. Compatibility và dependency downstream

| File/hàm hiện có | Dependency cũ và migration cần làm sau |
|---|---|
| common.py: target_years/get_feature_names/validate_split_frame | Năm lấy từ experiments[branch]; feature resolver và feature_branch vẫn dùng primary/tide_comparison. Cần chọn experiment_id mới, ba bộ mới và metadata phù hợp |
| build_features.py / build_features_spark.py | Đã migration candidate engineering và Tide gate; không chạy trực tiếp trên Gold hỗn hợp bằng đường đọc không được cấp quyền |
| export_ml_features.py | Controlled development export yêu cầu opt-in riêng, chỉ Train/Validation; giữ execution_ready=false. Có thể giải mã vật lý row group hỗn hợp nhưng lọc nguồn sau chuẩn hóa, trước tính feature; không dùng/xuất Test hoặc provenance Test. Không tự chạy lại export ở Bước 5B |
| split_dataset.py: _feature_manifests/_split_interval_years/run_splits | BRANCHES cũ; assert Core14/Tide16 và counts; resolver còn đòi schema manifest cũ nên chưa dùng được selected_features.yaml mới; years từ experiments[branch] |
| preprocessing.py: run_checks và các source/sequence helper | Checks đã an toàn Train/Validation nhưng branch/set/path, Tide gate và sequence semantics vẫn cũ |
| train_models.py / final_training_runner.py | Final Training dùng frozen selection, cohort và preprocessing states; không tuning lại cấu hình |
| validation_v1/final_validation_runner.py / validation_batch.py | Đánh giá tuần tự 36 cấu hình trên Validation 2024, có xác minh artifact, membership và Test lock |
| reports/feature_selection/generate_artifacts.py | Đã migration phân tích Train-only ở Bước 5A; không phải writer manifest chính thức. Không sửa hoặc chạy lại để tạo báo cáo ở Bước 5B |

YAML chỉ có `experiments.ml_v1_tide_2021_2025`, không giữ entry/alias nhánh cũ. Không có cơ chế fallback năm cũ trong schema mới. Tuy nhiên một số entrypoint không đọc YAML hoặc đọc Gold trước khi gặp key không tương thích; trạng thái blocked trong tài liệu **không phải runtime guard áp dụng cho mọi entrypoint**.

Không chạy runner downstream thật trước migration source/manifest/path. Resolver legacy chưa đọc schema manifest mới; không thêm alias nhánh cũ để che dependency. Các báo cáo/notebook cũ và proposal Bước 5A được giữ như lịch sử.

## 9. Pending decisions

- Rolling completeness policy và LSTM window/missingness/static inputs.
- Availability của Tide/Discharge và metadata truy vết bổ sung.
- Missing handling cuối của XGBoost; môi trường thực thi năm thuật toán.
- Cohort paired, coverage policy, tuning budget, seeds và temporal-stability protocol.
- Danh sách cấu hình Test, chính sách refit trước lock và sản phẩm inference.

Bước tiếp theo chỉ được thực hiện khi có yêu cầu riêng. Đặc tả này không tạo feature dataset/split/model hoặc triển khai predict.py.
