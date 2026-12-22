# Machine Learning Final V1: Quy trình thực hiện và kết quả

## 1. Giới thiệu bài toán dự báo

Đề tài xây dựng mô hình hồi quy đa bước để dự báo mực nước trung bình (`water_level_mean`) tại khu vực `CAN_THO_URBAN_CENTER`. Một mẫu được xác định bởi địa điểm, thời điểm bắt đầu dự báo và khoảng dự báo: `(location_id, forecast_origin, horizon_hours)`. Tại thời điểm dự báo `t`, hệ thống ước lượng mực nước ở `t+1h`, `t+3h` hoặc `t+6h`.

Các quan trắc mới nhất được phép làm đầu vào kết thúc ở `t−1h`; thời điểm mục tiêu được tính theo `target_time = forecast_origin + horizon`. Cách đặt mốc này bảo đảm đầu vào là dữ liệu đã có trước thời điểm dự báo và mỗi horizon là một bài toán riêng.

## 2. Chuẩn bị dữ liệu

### Mục đích

Chuẩn hóa dữ liệu thủy văn theo thời gian, địa điểm và chất lượng quan trắc để tạo các mẫu dự báo có mục tiêu đáng tin cậy. Dữ liệu lịch sử trước giai đoạn Train được dùng làm ngữ cảnh cho lag/rolling khi nó đã xảy ra trước thời điểm dự báo; các mục tiêu trước năm 2021 không thuộc tập huấn luyện.

### Cách thực hiện

Nguồn là Gold Parquet tại `ml/data/gold/ml_hourly_parquet/`. Báo cáo kiểm tra chất lượng nguồn ghi nhận 73.656 dòng, 44 cột và một địa điểm, với thời gian lưu từ năm 2018 đến năm 2026. Các trường nguồn gồm mực nước, mưa, thời tiết, lưu lượng, thủy triều, cờ chất lượng và thời gian.

Mục tiêu là `water_level_mean`. Một target chỉ hợp lệ khi cờ `water_level_usable` đúng, giá trị không null và hữu hạn. Pipeline không nội suy hoặc điền target. Các cờ `present`, `usable`, quality flag và timestamp được dùng để phân biệt quan trắc hợp lệ với giá trị thiếu hoặc không đạt chất lượng.

### Kết quả

Dữ liệu Gold đã được dùng để tạo các split và các feature cohort theo đúng sample key. Mỗi horizon có tập mẫu riêng vì target time phụ thuộc vào horizon. Các thống kê nguồn nêu trên là thống kê toàn bộ snapshot Gold được audit, không phải số mẫu được đưa vào huấn luyện.

## 3. EDA và tiền xử lý

### Mục đích

Đánh giá khả năng sử dụng của các nguồn dữ liệu, nhận diện missingness và chất lượng quan trắc, đồng thời xác định cách tiền xử lý phù hợp mà không để Validation hoặc Test tham gia fit.

### Cách thực hiện

Báo cáo chất lượng Gold kiểm tra null, cờ usable/quality, completeness, kiểu dữ liệu, miền giá trị và các thời điểm ngoài lưới. Trong snapshot được audit, mực nước usable chiếm khoảng 73,97% số dòng; 18.674 dòng không có giá trị mực nước, 125 dòng được gắn `INCOMPLETE` và 372 dòng `OFF_GRID_OBSERVATIONS`. Completeness của các giá trị mực nước không null có trung vị 1, trung bình xấp xỉ 0,999 và khoảng quan sát 0,25–1,00.

Thủy triều có 43.822 dòng usable và 29.834 dòng thiếu/không usable trong snapshot; 4.986 dòng được ghi nhận là recovered. Việc recovered mô tả cách khôi phục giá trị, không tự chứng minh thời điểm giá trị đã sẵn có tại thời điểm dự báo. Tương tự, lưu lượng là dữ liệu theo ngày được mở rộng theo giờ; pipeline giữ quy tắc dùng ngày nguồn trước ngày địa phương của forecast origin. Thời điểm công bố thực tế của Tide và Discharge chưa được xác minh đầy đủ, nên các kết quả được hiểu là đánh giá hindcast theo dữ liệu và quy tắc hiện có.

Ở bước xây feature, lag được ghép theo đúng địa điểm và timestamp, không ghép theo vị trí dòng. Rolling chỉ dùng các timestamp lịch sử đến `t−1h`; cửa sổ thiếu giờ hoặc thiếu quan trắc hợp lệ được để missing. Calendar features tại forecast origin được xem là biết trước. Các giá trị predictor không hợp lệ được chuyển thành missing; hàng không bị loại chỉ vì predictor thiếu.

Trước khi ghi split, builder kiểm tra khóa mẫu `(location_id, forecast_origin, horizon_hours)` và khóa target theo timestamp/horizon để phát hiện trùng lặp. Điều kiện này là kiểm tra tính duy nhất của dữ liệu đầu vào cho mô hình; báo cáo không suy diễn một tỷ lệ bản ghi trùng nếu không có thống kê riêng.

Các trạng thái preprocessing cuối được fit độc lập trên effective Train của từng feature set và horizon. Quy trình dùng median imputation fit trên Train, missing indicators theo manifest và giữ nguyên target. Với SVR/MLP, StandardScaler cũng chỉ fit trên Train; RF/XGBoost nhận view chưa scale. Số predictor và chiều sau biến đổi lần lượt là Minimal 9+5 indicator=14, Core 19+7=26 và Extended 26+14=40. Không có bằng chứng cho thấy pipeline áp dụng winsorization hoặc cắt ngưỡng outlier số học; vì vậy báo cáo không khẳng định đã thực hiện các phương pháp đó.

### Kết quả

EDA đã cung cấp thống kê chất lượng và missingness phục vụ quyết định giữ missing predictor để xử lý bằng trạng thái fit trên Train. Các báo cáo phân tích feature cũng xem xét thống kê mô tả và tương quan; tương quan được dùng như thông tin khám phá, không được diễn giải là quan hệ nhân quả. Feature list chính thức được lấy từ manifest đã chốt, không suy ra từ các lưới candidate cũ.

## 4. Xây dựng đặc trưng

Ba bộ feature được lồng nhau theo manifest đã chốt: `Minimal ⊂ Core ⊂ Extended`. Thứ tự dưới đây là thứ tự predictor chính thức.

### Minimal — 9 predictors

`wl_mean_lag_1h`, `wl_mean_lag_3h`, `wl_mean_lag_6h`, `wl_mean_lag_12h`, `wl_mean_lag_24h`, `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`.

Bộ này mô tả lịch sử mực nước gần và chu kỳ giờ/ngày trong năm. Nó tạo mốc gọn để xem sức dự báo từ quán tính thủy văn và mùa vụ thời gian.

### Core — 19 predictors

Gồm toàn bộ Minimal, bổ sung: `rain_lag_1h`, `rain_sum_roll_6h`, `rain_sum_roll_24h`, `discharge_lag_1d`, `discharge_lag_7d`, `temperature_lag_1h`, `humidity_lag_1h`, `pressure_lag_1h`, `tide_lag_1h`, `tide_lag_24h`.

Core bổ sung thông tin mưa, lưu lượng, thời tiết và thủy triều, là bộ cân bằng giữa lịch sử mực nước và các yếu tố môi trường.

### Extended — 26 predictors

Gồm toàn bộ Core, bổ sung: `wl_mean_lag_48h`, `wl_mean_lag_72h`, `wl_mean_roll_mean_24h`, `wl_mean_roll_std_12h`, `tide_lag_48h`, `tide_lag_72h`, `tide_roll_std_12h`.

Extended thêm lịch sử nhiều ngày và thống kê rolling để biểu diễn biến động rộng hơn. Việc so sánh ba bộ trên cùng Validation giúp đánh giá lợi ích thực tế của độ phong phú đặc trưng, thay vì mặc định nhiều feature hơn luôn tốt hơn.

## 5. Chia Train, Validation và Test

### Mục đích và phương pháp

Dữ liệu được chia theo thời gian của **target_time**, với các khoảng nửa mở theo giờ nghiệp vụ: Train từ 2021 đến hết 2023; Validation từ đầu đến hết 2024; Test từ đầu đến hết 2025. Mẫu được gán split theo năm target, không theo năm forecast origin. Vì vậy forecast origin ở cuối năm trước có thể thuộc split mới nếu target rơi vào khoảng thời gian của split đó.

Chia theo thời gian mô phỏng việc dự báo tương lai từ quá khứ và tránh xáo trộn các quan sát tự tương quan giữa Train và đánh giá. Các khoảng `target_time` nửa mở theo giờ nghiệp vụ là: Train `[2021-01-01, 2024-01-01)`, Validation `[2024-01-01, 2025-01-01)`, Test `[2025-01-01, 2026-01-01)`. `split_dataset.py` tạo các tập phát triển Train/Validation; Test 2025 được tạo trong dataset riêng, không nằm trong manifest phát triển Train/Validation.

### Số mẫu thực tế

| Horizon | Train hợp lệ ban đầu | Train sau boundary purge | Train loại do boundary | Validation hợp lệ | Test tổng dòng | Test đủ điều kiện đánh giá |
|---|---:|---:|---:|---:|---:|---:|
| +1h | 22.134 | 22.133 | 1 | 8.512 | 8.760 | 8.506 |
| +3h | 22.134 | 22.131 | 3 | 8.512 | 8.760 | 8.506 |
| +6h | 22.134 | 22.128 | 6 | 8.512 | 8.760 | 8.506 |

Train sau purge là tập effective Train dùng cho fit cuối; purge tail giúp target của Train không vượt ranh giới thời gian cho phép trước Validation. Trong Test, 8.760 dòng là số dòng của một năm không nhuận; 8.506 target usable/non-null được đưa vào tính metrics, tương ứng coverage 97,10%. Vì vậy số dòng nguồn và số mẫu đánh giá không đồng nhất.

## 6. Huấn luyện mô hình

### Mục đích và thuật toán

Thí nghiệm TLCN Final V1 so sánh bốn thuật toán trên cùng ba feature sets và ba horizons, tổng cộng `4 × 3 × 3 = 36` cấu hình. LSTM không thuộc ma trận thực nghiệm Final V1 này.

- **Random Forest:** kết hợp nhiều cây quyết định được huấn luyện trên các mẫu/đặc trưng con; trung bình đầu ra giúp mô hình hóa quan hệ phi tuyến và giảm phụ thuộc vào một cây đơn lẻ.
- **XGBoost:** xây dựng cây tăng cường tuần tự, mỗi bước cải thiện sai số còn lại của các bước trước; phù hợp với tương tác phi tuyến giữa các biến bảng.
- **SVR:** tìm hàm dự báo có biên sai số epsilon; kernel RBF cho phép mô hình hóa quan hệ phi tuyến khi dữ liệu được chuẩn hóa.
- **MLP:** mạng truyền thẳng nhiều lớp học biểu diễn phi tuyến thông qua tối ưu hàm mất mát bằng lan truyền ngược.

### Quy trình và kết quả

Temporal CV được dùng để lựa chọn cấu hình/hyperparameters trên Train lịch sử; lựa chọn cuối cho mỗi cell được fit lại trên effective Train của đúng horizon và dùng preprocessing state tương ứng. Seed và hyperparameters giữ theo cấu hình đã chốt, không tuning trên Test. Checkpoint Training xác nhận **36/36 cell SUCCESS**.

Ba mô hình được chọn sau Validation sử dụng các cấu hình đã đóng băng: XGBoost/Core/+1h với candidate `xgb_regularized` (300 cây, depth 5, learning rate 0,03, subsample/colsample 0,8, regularization λ=5, seed 42); SVR/Core/+3h và SVR/Core/+6h với candidate `svr_regularized` (RBF, C=1, epsilon=0,05, gamma=`scale`, giới hạn 100.000 vòng lặp). Các con số này mô tả ba mô hình được chọn; những cấu hình còn lại vẫn thuộc ma trận 36 đã huấn luyện và đánh giá.

## 7. Đánh giá Validation 2024 và lựa chọn mô hình

### Chỉ số

- **MAE** là trung bình trị tuyệt đối của sai số; càng thấp thì sai lệch điển hình càng nhỏ và chỉ số ít bị chi phối bởi một số sai số rất lớn.
- **RMSE** là căn bậc hai của trung bình bình phương sai số; phạt mạnh hơn các dự báo sai lớn, nên được dùng làm tiêu chí xếp hạng chính.
- **R²** mô tả mức độ biến thiên của target được giải thích so với dự báo bằng trung bình; đây là chỉ số hỗ trợ, không thay tiêu chí RMSE.

Validation được đánh giá paired trên cùng sample keys và cùng target trong từng horizon. Checkpoint ghi nhận 36/36 SUCCESS, 8.512 mẫu mỗi cell và coverage 100%. Quy tắc lựa chọn được đóng băng là RMSE tăng dần ở độ chính xác đầy đủ; MAE chỉ phá hòa khi RMSE bằng nhau chính xác; R² hỗ trợ diễn giải. Temporal stability theo quý được dùng để nhận diện rủi ro, không tự động loại mô hình.

### Kết quả ba cấu hình được chọn

| Horizon | Mô hình | Validation MAE | Validation RMSE | Validation R² |
|---|---|---:|---:|---:|
| +1h | XGBoost / Core | 0,070603 | **0,101916** | 0,975393 |
| +3h | SVR / Core | 0,092152 | **0,130760** | 0,959494 |
| +6h | SVR / Core | 0,112929 | **0,161999** | 0,937828 |

XGBoost/Core có RMSE thấp nhất trong 12 cấu hình +1h. SVR/Core có MAE thấp hơn XGBoost/Core một lượng rất nhỏ, nhưng RMSE của SVR/Core cao hơn; theo quy tắc đã duyệt, RMSE quyết định nên XGBoost/Core được chọn. Với +3h, SVR/Core đứng đầu RMSE, thấp hơn XGBoost/Core kế tiếp (0,138412). Với +6h, SVR/Core cũng đứng đầu; RMSE của cấu hình kế tiếp là SVR/Minimal 0,200062. Vì vậy ba lựa chọn bám theo tiêu chí RMSE đã công bố, không được chọn lại từ kết quả Test.

Phân tích theo quý cho thấy SVR/Core/+3h có rủi ro ổn định: RMSE tăng ở Q3–Q4 và XGBoost/Core có RMSE thấp hơn trong hai quý đó. Tuy vậy, quyết định đã đóng băng dựa trên RMSE năm của Validation; quarterly stability là cảnh báo rủi ro, không phải quy tắc loại tự động. Với +1h, RMSE của XGBoost/Core cũng cao hơn ở Q3–Q4; với +6h, SVR/Core có RMSE Q4 cao hơn Q1–Q2. Các kết quả theo quý cho thấy hiệu năng thay đổi theo mùa.

## 8. Đánh giá cuối cùng trên Test 2025

### Phương pháp

Chỉ ba mô hình đã đóng băng được dùng để dự báo Test: XGBoost/Core/+1h, SVR/Core/+3h và SVR/Core/+6h. Mỗi mô hình dùng model artifact và preprocessing state tương ứng đã học từ Training; không fit lại preprocessing, không huấn luyện lại và không dùng Test để chọn mô hình hoặc điều chỉnh tham số.

Kết quả được đối chiếu từ cell SUCCESS của XGBoost trong `recovery_result.json` và hai `cell_result.json` riêng của SVR. Các receipt cho từng cell đều có checksum envelope hợp lệ và ghi đúng task cùng 8.506 mẫu. Trạng thái tổng thể `FAILED` còn lưu trong `recovery_result.json` là trạng thái của lượt trước bị ngắt; nó không thay thế hai receipt SVR thành công được tạo sau đó.

### Kết quả

| Horizon | Mô hình | Valid MAE | Valid RMSE | Valid R² | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|---:|---:|
| +1h | XGBoost / Core | 0,070603 | 0,101916 | 0,975393 | 0,072139 | 0,101560 | 0,975455 |
| +3h | SVR / Core | 0,092152 | 0,130760 | 0,959494 | 0,081596 | 0,115320 | 0,968353 |
| +6h | SVR / Core | 0,112929 | 0,161999 | 0,937828 | 0,111124 | 0,155127 | 0,942734 |

Mỗi horizon có 8.760 dòng Test và 8.506 mẫu hợp lệ được đánh giá (coverage 97,10%). MAE, RMSE và R² đều hữu hạn trong ba kết quả.

### So sánh và nhận xét

Ở +1h, Test RMSE thấp hơn Validation khoảng 0,35%, trong khi MAE cao hơn khoảng 2,18%; R² gần như không đổi. Đây là mức phù hợp khá sát giữa hai giai đoạn theo các chỉ số tổng hợp.

Ở +3h, Test MAE và RMSE thấp hơn Validation lần lượt khoảng 11,45% và 11,81%; R² tăng khoảng 0,0089. Ở +6h, Test MAE/RMSE thấp hơn khoảng 1,60%/4,24%, còn R² tăng khoảng 0,0049. Kết quả cho thấy ba cấu hình hoạt động tốt trên các mẫu Test đủ điều kiện trong năm 2025. Điểm số Test tốt hơn Validation không có nghĩa Test dễ hơn về bản chất; phân phối và mức biến động của hai giai đoạn có thể khác nhau.

Trong Test, MAE và RMSE tăng từ +1h đến +6h, còn R² giảm từ 0,975 xuống 0,943. Đây là xu hướng phù hợp với việc dự báo xa hơn làm tăng bất định. Tuy nhiên, không nên so sánh độ khó chỉ bằng trị số lỗi giữa các horizon vì từng horizon có target và trạng thái dự báo riêng.

Các kết quả trên là metrics tổng hợp trên toàn bộ mẫu target hợp lệ. Đặc tả dự án cũng ghi nhận năm 2025 từng xuất hiện trong EDA và các phân tích trước đó; vì vậy Test này không nên được mô tả là holdout chưa từng được xem. Chưa có chỉ số chuyên biệt như sai số tại đỉnh lũ, khả năng phát hiện vượt ngưỡng cảnh báo, thời gian báo trước đỉnh hoặc mức độ bỏ sót sự kiện. Do đó, không kết luận mô hình đã dự báo đỉnh lũ tốt chỉ từ MAE/RMSE/R².

## 9. Tổng kết và hướng phát triển

### Kết quả đã hoàn thành

- Chuẩn bị dữ liệu dự báo từ Gold Parquet và xác định target, forecast origin cùng ba horizons.
- Xây dựng ba feature sets theo manifest và áp dụng preprocessing fit trên Train.
- Hoàn thành 36/36 cấu hình Training.
- Hoàn thành 36/36 cấu hình Validation 2024, 8.512 mẫu mỗi cấu hình.
- Đóng băng lựa chọn XGBoost/Core cho +1h và SVR/Core cho +3h, +6h theo RMSE Validation.
- Hoàn thành inference và đánh giá Test 2025 cho cả ba cấu hình; mỗi horizon có 8.506 mẫu đánh giá.

### Hạn chế và hướng phát triển

Kết quả phản ánh một địa điểm và các năm dữ liệu được nêu; khả năng áp dụng sang trạm khác cần được kiểm chứng riêng. Một số nguồn, đặc biệt thời điểm khả dụng của Tide và Discharge, chưa có metadata công bố đầy đủ. Timestamp Gold dùng INT96 không mang thông tin timezone vật lý; dự án áp dụng quy ước giờ nghiệp vụ theo hợp đồng nhưng chưa xác minh độc lập semantics của writer. Ngoài ra, tài liệu EDA ghi nhận năm 2025 từng xuất hiện trong phân tích trước đây, vì vậy Test 2025 không nên được mô tả là holdout chưa từng được xem. Kết quả Test hiện tại vẫn được dùng đúng vai trò đánh giá cuối sau khi model selection đã đóng băng, không dùng để chọn lại mô hình.

Các bước dưới đây mới là đề xuất, chưa được ghi nhận là đã triển khai: tích hợp inference vào hệ thống vận hành; lưu và theo dõi dự báo định kỳ; xây dashboard hiển thị mực nước dự báo và độ bất định; bổ sung đánh giá chuyên biệt cho đỉnh lũ/ngưỡng cảnh báo; và đánh giá lại khi có thêm dữ liệu hoặc xác minh được thời điểm công bố của các nguồn.

## Nguồn bằng chứng trong dự án

- Cấu hình và giao thức: `ml/config/experiment.yaml`, `ml/config/tabular_protocol.yaml`.
- Đặc tả feature, thời gian và giới hạn dữ liệu: `ml/reports/feature_specification.md`.
- Tạo feature và split: `ml/src/build_features.py`, `ml/src/split_dataset.py`, `ml/data/splits/_split_manifest.json`.
- Chất lượng nguồn và EDA: `ml/reports/audit/water_level_tide_quality_audit_v1.md`, `ml/reports/feature_selection/feature_analysis_report.md`.
- Feature order chính thức: `ml/reports/feature_selection/selected_features.yaml`.
- Effective Train: `ml/models/final_runs/final_v1_cohorts_002/cohorts/horizon_{1h,3h,6h}/final_cohort_manifest.json`.
- Training: `ml/models/final_runs/final_v1_train_001/checkpoint.sqlite3`.
- Validation: `ml/models/validation_runs/final_v1_validation_2024_001/validation_checkpoint.json`, các `metrics.json`, và `paired_evaluation_2024_20261122.md`.
- Quyết định chọn mô hình: `ml/models/model_selections/final_v1_model_selection_2024_001/model_selection_manifest.json` và `model_selection_report.md`.
- Test 2025: `ml/models/final_test_runs/final_v1_test_2025_002/recovery_001/recovery_result.json` và `cells/svr__core__3/attempt_0001/cell_result.json`, `cells/svr__core__6/attempt_0001/cell_result.json`.
