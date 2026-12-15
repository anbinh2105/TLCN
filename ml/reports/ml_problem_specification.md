# Đặc tả bài toán ML — TLCN ML V1

## 1. Thiết kế chính thức và trạng thái triển khai

Experiment duy nhất đang được đặc tả là **ml_v1_tide_2021_2025**, schema cấu hình v2 tại `ml/config/experiment.yaml`. Đề tài nghiên cứu nguy cơ ngập lụt tại trung tâm Cần Thơ; nhiệm vụ ML hiện tại là **dự báo mực nước**, chưa phải mô hình phân loại ngập hoặc cảnh báo ngập chính thức.

Thiết kế hiện hành của TLCN Final V1 gồm một nhánh dữ liệu có Tide, ba bộ feature lồng nhau và bốn thuật toán: Random Forest, XGBoost, SVR và MLP. LSTM được dành cho giai đoạn KLTN sau này, ngoài phạm vi TLCN hiện tại. Thiết kế hai nhánh Primary/Tide Comparison trước đây chỉ còn ý nghĩa lịch sử.

**Trạng thái: đặc tả đã cập nhật; runner chưa tương thích — không được chạy.** `execution_ready: false` là trạng thái khai báo, không phải guard runtime mới. Bước này không sửa source, chọn feature, tạo dataset/split hoặc huấn luyện.

## 2. Nguồn dữ liệu và quy ước thời gian

Nguồn chính thức là Gold Parquet tại `ml/data/gold/ml_hourly_parquet/`, được TV1 bàn giao là bản export từ Gold. Handoff hiện có 73.656 dòng, 44 cột và snapshot nguồn `2528388719354325991`, theo contract trong `contracts/ml_hourly/`. Đây là thông tin bàn giao/audit đã có; không phải dữ liệu được đọc hoặc tái xuất trong Bước 2.

Timezone nghiệp vụ là **Asia/Ho_Chi_Minh**. Giữ quy ước chuẩn hóa Gold đúng một lần bằng cách đối chiếu hai đầu phạm vi với contract; timestamp feature/split đã chuẩn hóa không được chuyển đổi lần hai. INT96 không có annotation múi giờ; cách đối chiếu contract chưa xác minh độc lập cách writer mã hóa vật lý.

Gold chứa lịch sử ngoài thời gian thí nghiệm. Dữ liệu trước 2021 có thể cung cấp lịch sử lag/rolling hợp lệ; không đưa target trước 2021 vào Train. Không sử dụng target năm 2026 trong experiment mới.

## 3. Forecasting contract

- Location: `CAN_THO_URBAN_CENTER`.
- Target: `water_level_mean`.
- Forecast origin `t` là đầu giờ; horizons là **+1h, +3h, +6h**.
- Target của từng mẫu là mực nước tại `target_time = forecast_origin + horizon`.
- Feature quan trắc mới nhất không muộn hơn **t−1h**, tức giờ đã hoàn tất.
- Calendar features tại origin là thông tin xác định, biết trước tại `t`.
- Sample key: `(location_id, forecast_origin, horizon_hours)`.

Lag phải tra đúng timestamp nguồn và location. Rolling chỉ chứa các giờ lịch sử, kết thúc không muộn hơn t−1h; không centered rolling, không nối qua khoảng mất bằng dịch vị trí dòng. Không dùng target hoặc quan trắc tương lai làm feature của chính mẫu đang dự báo. Quan trắc ở giai đoạn Validation/Test chỉ có thể làm lịch sử cho origin về sau khi đã khả dụng, trong phạm vi đánh giá được phép.

## 4. Temporal split

Các khoảng dưới đây là nửa mở, theo giờ Việt Nam:

| Split | Năm target | Khoảng target_time |
|---|---|---|
| Train | 2021–2023 | [2021-01-01 00:00, 2024-01-01 00:00) |
| Validation | 2024 | [2024-01-01 00:00, 2025-01-01 00:00) |
| Test | 2025 | [2025-01-01 00:00, 2026-01-01 00:00) |

Gán split theo **target_time**, riêng cho từng horizon. Ví dụ origin 31/12/2023 23:00, horizon +3h có target 01/01/2024 02:00, nên thuộc Validation. Target không được gán vào partition của origin nếu nằm ngoài interval đó. Mỗi mẫu thuộc tối đa một split; lịch sử feature có thể đi qua ranh giới split khi đã khả dụng.

Năm 2021 thiếu nhiều mực nước theo audit đã có. Phải đếm lại target hợp lệ và sample coverage theo năm, horizon, nhóm feature và LSTM window; không coi ba năm Train là ba năm đầy đủ quan trắc. Chưa chốt số mẫu mới ở bước này.

## 5. Data quality và availability

### Water Level

Target chỉ hợp lệ khi `water_level_usable=True`, `water_level_mean` khác null và là số hữu hạn. Không impute, nội suy hoặc tự tạo target. Lịch sử mực nước cũng phải được quality gate trước khi tạo feature; giá trị nguồn không hợp lệ trở thành missing.

### Tide

Chính sách đang hoạt động trong đặc tả mới nhận cả **OBSERVED và RECOVERED**, với `tide_usable=True` và `tide_height_m` là số hữu hạn. Giá trị thiếu, không usable, không hữu hạn hoặc ngoài cờ được chấp nhận trở thành **missing feature**; không tự động loại toàn bộ target sample vì thiếu Tide.

Giữ quality flag, recovered status, recovery method và timestamp nguồn tương ứng với lag/rolling; giữ nguồn file nếu lineage upstream có. Gold hiện có metadata chất lượng/recovery, nhưng chưa có `available_at` được xác minh đầy đủ hoặc source-file column cho từng giá trị Tide trong export này.

RECOVERED mô tả việc khôi phục giá trị từ định dạng Excel. Không mặc định đây là dữ liệu sai, cũng không suy ra giá trị đã có sẵn tại origin thực tế. Quy tắc giải mã đang có không dùng quan trắc lân cận tương lai; **thời điểm công bố/khả dụng của nguồn vẫn là giới hạn cần ghi nhận**. Cờ OBSERVED trong pipeline cũng không tự chứng minh bản chất nguồn là phép đo thực tế.

### Discharge và các nguồn khác

Discharge có grain DAILY, được DAILY_EXPANDED sang giờ; các dòng giờ không phải quan trắc độc lập. Giữ giả định bảo thủ đang dùng: `source_date < local_date(forecast_origin)`, giá trị ngày D không được dùng sớm hơn ngày địa phương kế tiếp. Lưu source_date/source age; kiểm tra lại quy tắc này khi migration builder. Giả định không thay thế metadata publication/availability.

Rainfall, Weather và các giá trị Discharge đưa vào phải qua cờ usable và kiểm tra giá trị hữu hạn. Mưa bằng 0 hợp lệ khác với missing. Availability thực tế của các nguồn phải được mô tả; không suy ra từ timestamp hoặc usable flag đơn thuần.

## 6. Ba bộ feature

| Bộ | Thành phần |
|---|---|
| MINIMAL | Lịch sử mực nước và biến chu kỳ thời gian |
| CORE | Toàn bộ MINIMAL, thêm Rainfall, River Discharge, Weather và Tide hợp lệ |
| EXTENDED | Toàn bộ CORE, thêm lag/rolling mực nước và Tide có cơ sở lựa chọn |

Bắt buộc **MINIMAL ⊊ CORE ⊊ EXTENDED**. Trạng thái lựa chọn là **pending_selection**: chưa chốt tên cột, số lượng hoặc feature order. Phân tích **Train 2021–2023** để đề xuất danh sách ứng viên ban đầu; không dùng Validation 2024/Test 2025 cho công việc này. Sau khi cố định các bộ, dùng Validation để chọn bộ phù hợp trong thí nghiệm.

`selected_features.yaml` hiện vẫn là manifest cũ, chưa phải nguồn danh sách chính thức cho experiment mới. Không mặc định Core 14 cũ là CORE mới. Việc có phân tích tương quan trong notebook cũ không có nghĩa feature đã được chọn trên Train mới.

## 7. Algorithms và preprocessing

TLCN Final V1 sử dụng **Random Forest, XGBoost, SVR và MLP**. Ba horizon × ba bộ feature × bốn thuật toán = **36 cấu hình**. LSTM thuộc giai đoạn KLTN sau này, không nằm trong phạm vi thực nghiệm TLCN này.

| Thuật toán | Preprocessing theo thiết kế |
|---|---|
| RF | Median imputation fit trên Train và missing indicators theo pipeline đã kiểm chứng; fit lại bằng Train mới |
| XGBoost | Missing handling phù hợp; native NaN + indicators hiện có là implementation ứng viên, chưa chốt kiểm chứng |
| SVR / MLP | Imputation, missing indicators và scaling fit trên Train |
| LSTM (giai đoạn KLTN) | Ngoài phạm vi TLCN Final V1 |

Không fit preprocessing trên Validation hoặc Test. LSTM window length, chính sách missingness, static inputs và cách căn chỉnh thông tin với mô hình bảng còn mở. Đủ timestamp không đồng nghĩa đủ quan trắc usable; phải báo coverage thực tế.

## 8. Evaluation và Test protection

Validation **2024** được dùng để đánh giá 36 cấu hình ML đã đóng băng và hỗ trợ Model Selection trong phạm vi bốn thuật toán hiện hành. Báo MAE, RMSE, R², prediction coverage và số mẫu. So sánh paired giữa các cấu hình phải dùng cùng sample keys và cùng target; lựa chọn được xem xét riêng theo từng horizon.

Test **2025** chỉ đánh giá sau khi khóa cấu hình. Giữ nguyên `require_split_access()` của Bước 1: Test evaluation cần lock JSON schema v1 có status locked, UTC timestamp hợp lệ và SHA-256 khớp experiment.yaml, selected_features.yaml, toàn bộ ml/src/*.py. Không tạo lock ở bước này; không có lock hợp lệ thì fail closed. Preprocessing checks chỉ nhận Train/Validation. Schema v2 của experiment YAML độc lập với schema v1 của lock manifest.

**Giới hạn Test exposure:** năm 2025 từng được khảo sát trong EDA, dùng làm Validation Primary và Test Tide Comparison cũ. Không trình bày đây là holdout chưa từng được xem. Ghi rõ lịch sử, khóa thiết kế mới trước final evaluation và không tiếp tục tuning theo kết quả Test 2025. Lock chứng minh file còn khớp, không chứng minh Test chưa từng được xem.

Ngân sách tuning, seed, quy tắc ổn định theo thời gian, danh sách cấu hình sẽ đánh giá Test và chính sách refit cuối phải được xác định trước lock.

## 9. Inference và sản phẩm

Lưu model, preprocessing, feature manifest/order và metadata/configuration; xuất Validation predictions, Test predictions sau lock, metrics và paired comparisons. `predict.py` phải dùng đúng định nghĩa feature và preprocessing đã fit khi train, không cần target tương lai để tạo dự báo.

Hiện `predict.py` vẫn rỗng; Bước 2 không triển khai inference hoặc khẳng định các thuật toán đã có model mới.

## 10. Dependency và điều kiện chạy tiếp

Xem bảng CURRENT IMPLEMENTATION / TARGET DESIGN trong `feature_specification.md`. YAML mới chỉ có entry `experiments.ml_v1_tide_2021_2025`, không có alias `primary` hoặc `tide_comparison`. Các reader còn yêu cầu tên nhánh cũ sẽ không lấy được split cũ từ cấu hình mới.

Một số Spark entrypoint bỏ qua experiment YAML hoặc có hardcode riêng; không được chạy chúng cho đến khi migration. Trạng thái YAML chưa được các runner cũ kiểm tra tự động. Cần cập nhật config readers, Tide/finite gate, manifest resolver, paths, splitter, preprocessing runner, training và evaluation ở bước sau.

Bước 2 chỉ hoàn thành đồng bộ config/specification. Các notebook, báo cáo cũ và selected_features.yaml giữ nguyên để phân biệt lịch sử với thiết kế mới.
