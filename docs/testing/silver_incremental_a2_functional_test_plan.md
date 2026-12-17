# Kế hoạch Functional TEST A2 cho Silver Incremental TLCN

Trạng thái: chỉ lập kế hoạch. Tài liệu này không cho phép thực thi runtime.

## 1. Giả định môi trường kiểm thử

Kế hoạch giả định stack TLCN đã xác minh sẽ sẵn sàng ở thời điểm thực thi sau
này: Spark 4.x, Iceberg, Hive Metastore, MinIO và catalog `lakehouse` đã cấu
hình. Không dịch vụ nào trong số đó được sử dụng khi soạn tài liệu này.

Năm adapter chỉ được gọi qua TEST path và chỉ dùng các target cố định sau:

| Nguồn | Bảng TEST của adapter | Grain gốc | Business key | Business columns |
|---|---|---|---|---|
| Weather | `lakehouse.silver.weather_incremental_test` | hourly observations | `(timestamp, latitude, longitude)` | `temperature_c`, `humidity_pct`, `pressure_hpa`, `wind_speed`, `wind_direction`, `quality_flag` |
| Water Level | `lakehouse.silver.water_level_incremental_test` | 15-minute observations | `(station_code, timestamp)` | `country_code`, `parameter`, `label`, `water_level_m`, `unit`, `observation_type`, `approval_level`, `grade`, `quality_flag` |
| Rainfall | `lakehouse.silver.rainfall_incremental_test` | hourly observations | `(timestamp, latitude, longitude)` | `rainfall_mm`, `quality_flag` |
| River Discharge | `lakehouse.silver.river_discharge_incremental_test` | daily | `(timestamp, station)` | `discharge_m3s`, `quality_flag` |
| Tide | `lakehouse.silver.tide_incremental_test` | hourly | `(timestamp)` | `tide_height_m`, `quality_flag`, `recovery_method` |

Canonical output/merge schema theo code hiện tại:

- Weather: `timestamp`, `temperature_c`, `humidity_pct`, `pressure_hpa`,
  `wind_speed`, `wind_direction`, `latitude`, `longitude`, `quality_flag`,
  `source`, `source_file`, `silver_processed_at`.
- Water Level: `timestamp`, `station_code`, `water_level_m`, `country_code`,
  `parameter`, `label`, `unit`, `observation_type`, `approval_level`, `grade`,
  `quality_flag`, `source`, `source_file`, `silver_processed_at`.
- Rainfall: `timestamp`, `rainfall_mm`, `latitude`, `longitude`,
  `quality_flag`, `source`, `source_file`, `silver_processed_at`.
- River Discharge: `timestamp`, `station`, `discharge_m3s`, `quality_flag`,
  `source`, `source_file`, `silver_processed_at`.
- Tide: `timestamp`, `tide_height_m`, `quality_flag`, `recovery_method`,
  `source`, `source_file`, `silver_processed_at`.

Các cột `source`, `source_file` và `silver_processed_at` là metadata lineage
hoặc xử lý. Chúng không phải business-change columns, ngoại trừ việc adapter
đưa chúng vào target schema. Không được dùng `silver_processed_at` để tạo giả
một test UPDATE.

### Contract timestamp

- Timestamp raw CSV của Weather là naive, dạng `yyyy-MM-dd HH:mm:ss`. Manifest
  mode yêu cầu `--timestamp-timezone` tường minh, nhưng timezone của Regular
  Batch chưa được xác minh độc lập. Không diễn giải các giá trị đề xuất là UTC.
- Timestamp raw CSV của Rainfall cũng được parse bằng `yyyy-MM-dd HH:mm:ss`;
  Manifest mode yêu cầu timezone contract tường minh. Provenance timezone của
  Regular Batch vẫn chưa được giải quyết.
- Timestamp XLSX của Water Level được adapter normalize về
  `Asia/Ho_Chi_Minh`; giá trị naive được hiểu là giờ Việt Nam và giá trị aware
  được chuyển về timezone này.
- Date raw của River Discharge là `yyyy-MM-dd`; transformation tạo timestamp
  tại `00:00:00` theo Spark session timezone. Grain vẫn là DAILY, không được
  mở rộng thành hourly.
- Tide tạo timestamp hourly từ các trường date/time trong transformation hiện
  có. Phải xác nhận provenance timezone nguồn và session timezone runtime trước
  khi thực thi.

Các mục timezone của Weather, Rainfall và Tide là `REVIEW_REQUIRED` rõ ràng.
Không test operator nào được tự cộng hoặc trừ bảy giờ.

## 2. Contract rút ra từ code hiện tại

Các incremental adapter validate business keys trước MERGE và chỉ so sánh các
business columns đã khai báo để phát hiện thay đổi. Vì vậy UPDATE thành công là
cùng business key nhưng có ít nhất một business value thay đổi. NO_OP là cùng
key và business values bằng nhau theo null-safe comparison; khi đó adapter bỏ
qua MERGE.

Contract validation hiện tại:

- Weather reject location null/invalid và duplicate key
  `(timestamp, latitude, longitude)`. Dữ liệu test location cố định là
  `latitude=10.0`, `longitude=105.75`.
- Water Level reject station hoặc timestamp null/blank và duplicate key
  `(station_code, timestamp)`. Manifest-side validation cũng normalize
  whitespace của station code trước khi tìm duplicate.
- Rainfall reject coordinate null/NaN/nằm ngoài phạm vi và duplicate key
  `(timestamp, latitude, longitude)`.
- River Discharge reject station hoặc timestamp null/blank và duplicate key
  `(timestamp, station)`.
- Tide reject timestamp null/duplicate, quality flag invalid và quality metadata
  không nhất quán. `OBSERVED` và `RECOVERED` phải có height; `MISSING` phải có
  height null; `RECOVERED` phải có `recovery_method` không rỗng.

Cả năm adapter dùng null-safe comparison cho business changes. Các mô tả
snapshot bên dưới chỉ là kỳ vọng “có snapshot mới nếu MERGE commit”; snapshot
ID, timestamp và summary chính xác phải được ghi nhận ở runtime, không được giả
định trước.

MERGE predicate chính xác là các business key trong matrix: Weather và Rainfall
join theo timestamp cộng latitude/longitude; Water Level join theo station_code
cộng timestamp; River Discharge join theo timestamp cộng station; Tide chỉ join
theo timestamp. Không được dùng source-file hoặc processing-time để tạo key
duy nhất.

## 3. Dữ liệu test tổng hợp và quy ước tên

Dùng một execution token, ví dụ `A2FUNC_20261107_01`, và object names theo
TEST/Manifest input mechanism đã validate. Không upload các object này trong
giai đoạn lập kế hoạch. Các mẫu dưới đây chỉ là logical rows, không phải chỉ
thị ghi MinIO.

Dùng các key không giao với các row hiện có sau read-only preflight. Nếu key đã
tồn tại, chọn date/time khác hoặc dừng; không overwrite.

Logical seed rows đề xuất:

- Weather: `2026-11-07 01:00:00`, `(10.0, 105.75)`, values
  `(28.0, 80.0, 1008.0, 2.0, 90.0, OBSERVED)`.
- Water Level: station `A2FUNC_WL`, `2026-11-07 01:00:00` và
  `01:15:00` theo giờ Việt Nam, heights `1.20` và `1.25`.
- Rainfall: `2026-11-07 02:00:00`, `(10.0, 105.75)`, `rainfall_mm=4.0`,
  `OBSERVED`.
- River Discharge: station `A2FUNC_RD`, dates `2026-11-07` và
  `2026-11-08`, discharge `12.0` và `12.5`.
- Tide: `2026-11-07 03:00:00` và `04:00:00` theo timezone contract runtime đã
  được xác nhận, heights `0.80` và `0.90`, `OBSERVED` với recovery method null.
  Excel recovery rows chỉ được thêm trong recovery check riêng sau khi
  provenance và fixture format được xác nhận.

Các giá trị được giữ nhỏ để kiểm tra row count, key uniqueness, business-column
changes, lineage và snapshot behavior mà không tạo historical batch lớn.

### Các lớp fixture (không được trộn lẫn)

Mỗi scenario có bốn artifact riêng:

1. **Logical rows**: các giá trị mô tả ở trên và trong bảng scenario.
2. **Physical fixture**: byte CSV hoặc XLSX thực tế mà source reader chấp nhận.
   Manifest record cũng phải có các trường V1 hiện tại, gồm `batch_id`,
   `source`, `status`, `object_path` và checksum không rỗng.
3. **Manifest membership**: chính xác các SUCCESS object names được chọn cho
   một `batch_id`; membership, không phải filename glob, quyết định input batch.
4. **Runtime result**: Spark parsing, transformation, validation, MERGE và
   Iceberg metadata. Không thể suy ra chỉ từ logical rows.

Yêu cầu physical fixture theo reader hiện tại:

- Weather CSV: header gồm `timestamp`, `temperature`, `humidity`,
  `pressure`, `wind_speed`, `wind_direction`, `latitude`, `longitude`; text
  timestamp phải khớp `yyyy-MM-dd HH:mm:ss`.
- Water Level XLSX: sheet `Data`, header row và ít nhất mười source column theo
  thứ tự adapter hiện tại; timestamp cell value phải tương thích Python
  `datetime`. Áp dụng Vietnam-time normalization của adapter.
- Rainfall CSV: header gồm `timestamp`, `rainfall_mm`, `latitude`,
  `longitude`; timestamp text dùng `yyyy-MM-dd HH:mm:ss`.
- River Discharge CSV: header gồm `timestamp`, `station`, `discharge_m3s`; date
  text dùng `yyyy-MM-dd` và đại diện cho một daily row.
- Tide CSV/XLSX: dùng format của Tide reader hiện có, giữ date/time/raw height
  cells. Với XLSX, giữ `height_cell.number_format` để test recovery
  `excel_date_d_m`. Không tự tạo recovery metadata trong CSV rows.

Fixture chỉ được tạo và cung cấp trong runtime phase được phê duyệt riêng; lần
review này không tạo fixture.

## 4. Ba mươi functional scenarios

Với mọi scenario, ghi lại row count trước/sau, các business-key row bị ảnh
hưởng, key uniqueness, `source_file`, cùng Iceberg snapshot ID/timestamp trước
và sau. “Snapshot không đổi” nghĩa là không quan sát thấy snapshot mới; phải
xác minh bằng catalog/metadata ở runtime.

### 4.1 Scenario Weather

| ID | Case và input | Table state và assertion kỳ vọng |
|---|---|---|
| W-1 | INSERT một hourly key mới `(2026-11-07 01:00, 10.0, 105.75)` | Row count `N -> N+1`; đúng một key; business values bằng seed; ghi nhận snapshot commit nếu có, không giả định số lượng snapshot. |
| W-2 | UPDATE key W-1 với temperature `29.0`, các business values khác giữ nguyên | Row count vẫn `N+1`; một row cho key; temperature thành `29.0`; ghi nhận snapshot nếu có, không giả định số lượng. |
| W-3 | Sau W-2, submit đúng business values của W-2 cho cùng key (`temperature_c=29.0`, các giá trị W-2 khác không đổi) | Row count không đổi; mọi business column null-safe equal với row mới nhất; `count_merge_changes()` bằng zero và adapter bỏ qua MERGE. Không tạo snapshot là assertion runtime, không phải đảm bảo chỉ từ code. |
| W-4 | INSERT late key tại `2026-11-01 23:00` với fixed coordinates hợp lệ | Manifest mode truyền trực tiếp concrete object list vào `batch_df` và không filter `batch-start/end`; nếu key không giao, row count thành `N+2`. Phải xác minh code path ở runtime; snapshot commit chỉ là điều kiện khi MERGE thành công. |
| W-5 | Submit timestamp null, coordinate invalid hoặc Weather key duplicate | Validation fail trước MERGE; row count và snapshot không đổi; không partial write. |
| W-6 | Rerun latest successful W-2 batch byte-for-byte, sau đó trong check có kiểm soát riêng rerun older W-1 INSERT batch | Rerun W-2 là content-idempotent và NO_OP. Rerun W-1 **không bảo đảm** NO_OP: có thể đảo temperature về giá trị W-1 cũ vì adapter so sánh content hiện tại, không so lịch sử batch. Ghi nhận row/value và snapshot, không gắn nhãn cả hai rerun là idempotent. |

### 4.2 Scenario Water Level

| ID | Case và input | Table state và assertion kỳ vọng |
|---|---|---|
| WL-1 | INSERT station `A2FUNC_WL` tại `01:00` local time | Row count `N -> N+1`; timestamp là instant đã normalize theo Vietnam; một key; ghi nhận snapshot commit nếu có, không giả định số lượng. |
| WL-2 | UPDATE cùng station/timestamp với `water_level_m=1.30` | Row count không đổi; chỉ business value thay đổi; ghi nhận snapshot nếu có, không giả định số lượng. |
| WL-3 | Submit lại row đã normalize với giá trị giống hệt | Row count và business columns không đổi; NO_OP; việc không có snapshot mới phải kiểm tra runtime. |
| WL-4 | INSERT late row `2026-11-01 12:15` cho station/time không giao | Row giữ grain 15 phút; không filter theo ingestion time; snapshot chỉ ghi nhận sau khi runtime xác minh. |
| WL-5 | Submit station blank, timestamp null hoặc duplicate station/timestamp | Validation fail trước MERGE; row/snapshot không đổi; không deduplicate. |
| WL-6 | Rerun latest successful WL-2 batch byte-for-byte, sau đó rerun riêng older WL-1 batch | WL-2 rerun là NO_OP vì bằng business values mới nhất. WL-1 rerun có thể đảo `water_level_m` về giá trị cũ và không phải batch-history idempotency; phải kiểm tra update và snapshot thực tế. |

### 4.3 Scenario Rainfall

| ID | Case và input | Table state và assertion kỳ vọng |
|---|---|---|
| RF-1 | INSERT hourly key mới tại `2026-11-07 02:00`, coordinates cố định | Row count `N -> N+1`; `rainfall_mm=4.0`, quality `OBSERVED`; ghi nhận snapshot nếu có, không giả định số lượng. |
| RF-2 | UPDATE cùng key thành `rainfall_mm=6.5` | Row count không đổi; business value được update; coordinate/timestamp không đổi; ghi nhận snapshot nếu có. |
| RF-3 | Submit lại cùng rainfall và quality values | Business values bằng nhau theo null-safe comparison; NO_OP; row count không đổi; snapshot phải kiểm tra runtime. |
| RF-4 | INSERT late key hợp lệ tại `2026-11-01 02:00` | Late row được giữ qua concrete-object Manifest path; code không có time-window path; snapshot chỉ ghi nhận sau runtime. |
| RF-5 | Submit latitude/longitude null, NaN, ngoài phạm vi hoặc duplicate key | Validation fail trước MERGE; không partial write; snapshot không đổi. |
| RF-6 | Rerun latest successful RF-2 batch byte-for-byte, sau đó rerun riêng older RF-1 batch với cùng explicit timezone contract | RF-2 rerun là NO_OP. RF-1 rerun có thể đảo `rainfall_mm` về `4.0`; đây là content comparison, không phải batch-history idempotency. Snapshot phải quan sát thực tế. |

Rainfall execution không được tuyên bố explicit timezone đã được provenance-
verify cho tới khi mục review này được giải quyết.

### 4.4 Scenario River Discharge

| ID | Case và input | Table state và assertion kỳ vọng |
|---|---|---|
| RD-1 | INSERT station `A2FUNC_RD`, date `2026-11-07`, discharge `12.0` | Row count `N -> N+1`; timestamp là `2026-11-07 00:00:00` theo session timezone; ghi nhận snapshot nếu có, không giả định số lượng. |
| RD-2 | UPDATE cùng daily key thành discharge `13.0` | Row count không đổi; station/date không đổi; business value được update; ghi nhận snapshot nếu có. |
| RD-3 | Submit lại daily row giống hệt | NO_OP; không có row duplication; việc không có snapshot mới phải kiểm tra runtime. |
| RD-4 | INSERT late date `2026-10-31` cho cùng station | Row giữ thành một DAILY row tại midnight; không hourly resampling hoặc window filter. |
| RD-5 | Submit station null/blank, date null hoặc duplicate `(timestamp,station)` | Validation fail trước MERGE; state và snapshot không đổi. |
| RD-6 | Rerun latest successful RD-2 batch byte-for-byte, sau đó rerun riêng older RD-1 batch | RD-2 rerun là NO_OP. RD-1 rerun có thể đảo `discharge_m3s` về `12.0`; không gọi replay batch cũ là NO_OP. Kiểm tra row count, value và snapshot. |

Diễn giải date thành midnight phải được kiểm tra theo Spark session timezone đã
cấu hình; không áp dụng UTC offset thủ công.

### 4.5 Scenario Tide

| ID | Case và input | Table state và assertion kỳ vọng |
|---|---|---|
| T-1 | INSERT hourly tide timestamp mới tại `03:00` với height `OBSERVED` | Row count `N -> N+1`; một timestamp key; height và quality đúng; ghi nhận snapshot nếu có, không giả định số lượng. |
| T-2 | UPDATE height cùng timestamp từ `0.80` thành `0.85` | Row count không đổi; `tide_height_m` được update; ghi nhận snapshot nếu có. |
| T-3 | Submit lại height, quality và recovery method giống hệt | NO_OP; row count và business columns không đổi; việc không có snapshot mới phải kiểm tra runtime. |
| T-4 | INSERT hourly timestamp late hợp lệ tại `2026-11-01 03:00` | Late row được giữ qua concrete Manifest membership; code không có time-window path; ghi nhận snapshot sau runtime. |
| T-5 | Submit timestamp duplicate hoặc quality metadata không nhất quán (`MISSING` có height, hoặc `RECOVERED` thiếu method) | Validation fail trước MERGE; không partial write hoặc snapshot mới. |
| T-6 | Rerun latest successful T-2 batch byte-for-byte, sau đó rerun riêng older T-1 batch, kể cả Excel recovery fixture đã được duyệt | T-2 rerun là NO_OP. T-1 rerun có thể đảo `tide_height_m` hoặc recovery metadata về content cũ và không phải batch-history idempotency. Với Excel row đã duyệt, xác nhận `recovery_method=excel_date_d_m`; kiểm tra snapshot ở runtime. |

Tide timezone provenance và cách diễn giải hourly của source vẫn là
`REVIEW_REQUIRED` trước khi các scenario này được phép thực thi.

### Bằng chứng từ code về late arrival

Các implementation hiện tại không áp dụng batch observation-window filter trong
Manifest mode: Weather gán `batch_df = silver_df` khi chọn Manifest objects,
còn các nhánh Manifest của Rainfall, River Discharge và Tide truyền concrete
object list trực tiếp vào reader. Water Level cũng đọc và kết hợp Manifest
objects đã validate mà không có time-window filter. Đây là cơ sở từ code để
giữ các case late-arrival; runtime vẫn phải kiểm tra object membership và row
kết quả.

## 5. Assertion kỳ vọng và bằng chứng snapshot

Với mọi case INSERT, UPDATE hoặc late-arrival thành công:

1. Đọc target trước khi thực thi và ghi row count, key liên quan, business
   values, schema cùng Iceberg snapshot metadata hiện tại.
2. Chạy đúng một adapter invocation ở `merge-test` mode sau khi xác nhận rõ
   test target.
3. Đọc target lần nữa và assert count delta, key uniqueness, business values
   null-safe, quality flags và lineage.
4. Xác nhận không đụng production table và ghi mọi snapshot ID mới, committed
   timestamp, operation summary, added/updated row count nếu Iceberg metadata
   cung cấp. Không assert một MERGE luôn tạo đúng một snapshot trước khi quan
   sát behavior của Iceberg deployed.

Với NO_OP và rerun, chỉ assert không có snapshot mới sau khi xác nhận input bằng
business values mới nhất và `count_merge_changes()` trả zero. Khi đó adapter bỏ
qua MERGE code path. Việc không tạo snapshot vẫn là runtime metadata assertion.
Nếu catalog cho thấy commit dù code đã skip path, ghi nhận discrepancy đó như
runtime finding, không tự sửa adapter.

Có hai câu hỏi idempotency khác nhau:

- **Content-based idempotency**: replay latest successful UPDATE với business
  values giống hệt phải là NO_OP.
- **Batch-history idempotency**: replay older INSERT sau UPDATE mới hơn không
  bảo đảm NO_OP và có thể hợp lệ update row về business values cũ. W-6, WL-6,
  RF-6, RD-6 và T-6 kiểm tra riêng hai behavior này.

Với invalid-key cases, assert failure trước mọi MERGE SQL và so sánh table
content cùng snapshot metadata với preflight baseline.

## 6. Chiến lược cô lập và an toàn

Các TEST table cố định là shared mutable state. Việc table tồn tại không chứng
minh table rỗng hoặc an toàn để mutate. Kế hoạch mặc định là:

- Không `TRUNCATE`, `DROP`, overwrite hoặc recreate bất kỳ table nào.
- Không giả định có quyền rollback Iceberg snapshot.
- Read-only preflight phải xác nhận schema, target identity, snapshot hiện tại
  và business keys đã tồn tại.
- Chọn synthetic keys/timestamps không giao với TEST data hiện có. Nếu không
  đảm bảo được, dừng với `REVIEW_REQUIRED`.
- Dùng một execution token duy nhất trong object names và Manifest được operator
  duyệt. Token chỉ để traceability, không phải schema column hay quyền xóa row.
- Không bao giờ trỏ adapter vào production table
  `lakehouse.silver.<source>`.
- Không gọi historical `write_silver()`/`write_*_silver()` functions.

Vì adapter không có run-id column, test rows thành công có thể còn lại trong
TEST table. Do đó cleanup cần owner decision tường minh và một key-scoped
Iceberg operation được review riêng. Kế hoạch không đề xuất cleanup tự động.

### Quyết định chủ dự án phải phê duyệt trước runtime

- Có cho phép ghi synthetic data vào các TEST table cố định hay không?
- Có chấp nhận test data còn lưu lại sau kiểm thử hay không?
- Có cần một phương án cô lập riêng (table/schema/catalog hoặc snapshot
  strategy được duyệt) trước khi chạy hay không?
- Nếu cần cleanup/rollback, ai là owner phê duyệt và quy trình nào được phép?

Kế hoạch không tự chọn câu trả lời thay chủ dự án.

## 7. Preflight checklist

Trước mọi runtime test, operator phải xác nhận:

- [ ] Test table đúng là fixed TEST table của source.
- [ ] Table tồn tại và schema khớp `MERGE_COLUMNS` của adapter.
- [ ] Iceberg snapshot ID/timestamp hiện tại và row count đã được ghi.
- [ ] Existing keys không giao synthetic test keys.
- [ ] Manifest chỉ có SUCCESS objects dự kiến cho batch yêu cầu và không có
      backfill objects.
- [ ] Mọi source object là concrete và checksum/lineage đã được ghi.
- [ ] Weather và Rainfall timezone contract đã cung cấp tường minh và được
      review độc lập.
- [ ] Tide source timezone và hourly interpretation đã được giải quyết.
- [ ] Operator đã duyệt việc test rows còn lại sau kiểm thử.
- [ ] Command không có production target, Airflow DAG, historical writer hoặc
      broad Bronze scan.
- [ ] Dry-run/precheck result đã được review trước `merge-test`.

## 8. Thứ tự thực thi

Thứ tự đề xuất có tính bảo thủ:

1. Giải quyết các mục timezone `REVIEW_REQUIRED` và nhận owner approval.
2. Chạy read-only environment, catalog, schema, snapshot và key preflight.
3. Validate Manifest và concrete objects đã chọn mà không đọc broad Bronze
   prefix.
4. Chạy từng source một, bắt đầu bằng River Discharge vì DAILY contract ít mơ
   hồ nhất; sau đó Water Level, Rainfall, Weather và Tide sau timezone review.
5. Với mỗi source chạy INSERT, UPDATE, NO_OP, late arrival, invalid key và
   rerun theo thứ tự trên. Ghi evidence sau mỗi case.
6. Dừng khi có row count, key collision, quality result, snapshot, lineage hoặc
   target-table observation bất ngờ. Không chuyển source tiếp theo trước khi
   discrepancy được review.

Không đề xuất chạy song song vì cả năm TEST table đều mutable và catalog/
warehouse dùng chung làm chẩn đoán concurrent khó rõ ràng hơn.

## 9. Chiến lược cleanup và rollback

Kế hoạch này không ủy quyền cleanup command. Cuối mỗi source, ghi final row
count, keys do test insert, snapshots và lineage.

Nếu cần rollback, owner phải duyệt riêng key-scoped delete hoặc Iceberg snapshot
rollback sau khi kiểm tra không có TEST data hợp lệ mới hơn phụ thuộc snapshot.
Action phải được review, log và verify bằng post-rollback snapshot/schema check.
Production table không bao giờ là rollback target của kế hoạch này.

## 10. Contract inconsistency và quyết định runtime

- Weather có explicit Manifest timezone argument nhưng Regular Batch timezone
  chưa confirm; không được tự chọn UTC hay `Asia/Ho_Chi_Minh`.
- Rainfall cũng yêu cầu explicit timezone argument, nhưng provenance Regular
  Batch vẫn chưa verify.
- Tide hiện dựa vào transformation/session behavior và incremental CLI chưa có
  explicit timezone contract tương đương. Phải quyết định source timezone và
  hourly interpretation trước runtime.
- Năm TEST table cố định không tự cô lập theo từng run. Cần quyết định có chấp
  nhận residual synthetic rows hay dùng cleanup/rollback được owner duyệt.
- Snapshot summary fields và NO_OP snapshot behavior chính xác phải verify theo
  Iceberg catalog version deployed; kế hoạch không giả định metadata table shape.
- Cơ chế cung cấp CSV/XLSX fixture, đặc biệt Tide Excel recovery rows, cần được
  phê duyệt riêng. Kế hoạch này không tạo hoặc upload fixture.

## 11. Phạm vi và kết quả an toàn

Đây chỉ là planning artifact. Không thực hiện Spark, Airflow, MinIO, Trino,
Iceberg catalog, MERGE, table creation, table modification, fixture upload hoặc
cleanup operation.

