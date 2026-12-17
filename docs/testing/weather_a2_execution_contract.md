# Weather A2 Execution Contract — Step 2.6A

## Final status

`WEATHER_A2_EXECUTION_CONTRACT_READY_FOR_OWNER_REVIEW`

Đây là contract và fixture inventory ở chế độ offline. Không có fixture CSV, Manifest instance, runtime execution hoặc data write nào được thực hiện.

## 1. Scope and confirmed evidence

Sources đã rà soát:

- `diagnostics/weather/p2e_f7r/weather_owner_decision_register.json`
- `diagnostics/weather/a2_fixture_allocation_plan.md`
- `diagnostics/weather/a2_preflight_02g/weather_a2_preflight_report.json`
- `ingestion/batch/batch_manifest.py`
- `transformation/silver/weather_incremental.py`
- `transformation/silver/weather_environment.py`
- `transformation/silver/weather_to_silver.py`
- `docs/testing/silver_incremental_a2_functional_test_plan.md`

Confirmed runtime read-only evidence từ Step 2.4G:

- TEST target: `lakehouse.silver.weather_incremental_test`.
- Snapshot before/after: `4310022027312891536` / `4310022027312891536`.
- Snapshot read: `versionAsOf`; consistency `PASS`.
- Schema: `timestamp` TimestampType, `latitude` DoubleType, `longitude` DoubleType.
- Exact counts tại pinned snapshot: `WX_A2_INSERT_02 = 0`, `WX_A2_LATE_02 = 0`.
- Bronze run prefix: `PREFIX_EMPTY_AT_CHECK_TIME`.

Các facts này là baseline tại thời điểm preflight; không phải ownership proof, không cấp quyền ghi và không chứng minh Late Arrival semantics.

## 2. Manifest V1 compatibility findings

### 2.1 Core Manifest V1 — compatible

`weather_environment.py` xác định required Weather Manifest fields gồm:

`batch_id`, `source`, `source_file`, `object_path`, `ingestion_timestamp`, `file_size`, `checksum`, `record_count`, `status`.

Implementation kiểm tra:

- `batch_id` đúng pattern `YYYYMMDD_HHMMSS` và khớp batch đang chạy.
- `source == "weather"`.
- `status == "SUCCESS"`.
- `source_file` và `ingestion_timestamp` là non-empty strings.
- `checksum` là SHA-256 hex 64 ký tự.
- `record_count` là integer không âm.
- Object path nằm trong allowed Weather TEST prefix, không có traversal/wildcard và kết thúc bằng `.csv`.
- Object path không bị duplicate.
- `batch_manifest.py` còn đối chiếu checksum, file size và record count với object thực tế.

Kết luận: **core Manifest V1 compatibility = `PASS_FOR_REQUIRED_SOURCE_FIELDS`**.

### 2.2 Weather routing

`weather_incremental.py` nhận Manifest qua `--batch-id` trong TEST environment, load Manifest từ TEST manifest path, validate schema rồi resolve concrete object paths. `validate_weather_manifest_records()` yêu cầu từng record có đúng batch/source/status và path phải chứa `/batch_id=<batch_id>/`.

Weather đọc các concrete Manifest objects trực tiếp; không dùng filename glob và không áp dụng observation-window filter cho Manifest mode. `--timestamp-timezone` là bắt buộc trong Manifest mode và phải là timezone hợp lệ; kế hoạch giữ `Asia/Ho_Chi_Minh`.

Implementation hỗ trợ nhiều record cho một batch dưới dạng danh sách Weather records, sau đó sort các object paths. Không có bằng chứng cho phép một object path duplicate.

### 2.3 Audit fields — not part of verified V1 core

Các trường sau thuộc allocation/design audit proposal, không được `validate_manifest_schema()` xác nhận là V1 fields:

`test_run_id`, `scenario_id`, `candidate_id`, `owner_approval_id`, `expected_pre_state`, `expected_post_state`, `snapshot_before`, `snapshot_after`, `ownership_verification_status`, `cleanup_policy`.

Không được tự thêm chúng vào Manifest V1 record. Nếu cần lưu, phải dùng cấu trúc/sidecar được owner phê duyệt và implementation hỗ trợ; Step 2.6A không tạo sidecar.

Trạng thái:

- Core V1 compatibility: `VERIFIED_BY_SOURCE_REVIEW`.
- Audit-field storage compatibility: `NOT_VERIFIED`.
- Manifest contract compatibility tổng thể: `CONDITIONAL_ON_CORE_V1_ONLY`.
- Manifest instance available: `FALSE`.
- Manifest instance creation authorized: `FALSE`.

## 3. Fixed allocation

| Field | Proposed value | Status |
|---|---|---|
| Run ID | `WX_A2_RUN_PROPOSAL_20261110_01` | Design allocation only |
| TEST table | `lakehouse.silver.weather_incremental_test` | Target verified; write safety not verified |
| Bronze prefix | `s3a://flood-lakehouse/bronze-test/weather/run_id=WX_A2_RUN_PROPOSAL_20261110_01/` | Prefix was empty at preflight; ownership not verified |
| Business key | `(timestamp, latitude, longitude)` | Source contract verified |
| Timezone | `Asia/Ho_Chi_Minh` | Preflight mapping verified for two candidates |
| Fixture creation | Not authorized | `FALSE` |
| Manifest instance | Not created | `FAIL_MISSING` |

Candidate 2099 and candidate 2020 remain excluded under DEC-WX-001/002. Protected residual object remains excluded under DEC-WX-012.

## 4. Proposed exact fixture inventory

All object paths below are proposals only. No path exists by virtue of being listed here.

### Required Weather columns

Every valid Weather fixture row must contain:

`timestamp, temperature, humidity, pressure, wind_speed, wind_direction, latitude, longitude`

Timestamp text format is `yyyy-MM-dd HH:mm:ss`. Measurement fields are expected to be numeric-compatible; Silver casts them to DoubleType. Source lineage fields are added by the transformation and are not fixture columns.

| Scenario | Candidate | Exact business key | Proposed batch ID | Proposed object path | Record count | Expected state | Manifest membership | Validation/approval |
|---|---|---|---|---|---:|---|---|---|
| INSERT | `WX_A2_INSERT_02` | `2026-11-07 01:00:00` local = `2026-11-06T18:00:00Z`, `10.0`, `105.75` | `20261110_010000` | `.../scenario=INSERT/batch_id=20261110_010000/weather_insert_02.csv` | 1 | pre `0`, post `1` | One V1 `weather` record, `SUCCESS`, concrete path, checksum/file size/count | Fresh collision recheck; DEC-WX-009 still deferred |
| UPDATE | Same INSERT key | Same key; temperature changes to `29.0` and other measurements retain approved seed values | `20261110_020000` | `.../scenario=UPDATE/batch_id=20261110_020000/weather_update_02.csv` | 1 | pre `1`, post `1` | Separate V1 `SUCCESS` record | Requires successful owned INSERT state and runtime authorization |
| NO_OP | Same INSERT key | Same key and exactly same business values as UPDATE | `20261110_020001` | `.../scenario=NO_OP/batch_id=20261110_020001/weather_noop_02.csv` | 1 | pre `1`, post `1`, values unchanged | V1 `SUCCESS` record or approved exact replay policy | Requires UPDATE evidence; merge-change count must be zero |
| Late Arrival | `WX_A2_LATE_02` | `2026-11-01 23:00:00` local = `2026-11-01T16:00:00Z`, `10.0`, `105.75` | `20261110_030000` | `.../scenario=LATE_ARRIVAL/batch_id=20261110_030000/weather_late_02.csv` | 1 proposed | pre `0`, post `1` only if provenance passes | V1 `SUCCESS` record plus separately retained provenance evidence | Measurement values `NOT_SELECTED`; processed-window proof required |
| Invalid Keys | Dedicated invalid-key cases | Null timestamp, invalid coordinate, or duplicate exact key, as separate approved case | `20261110_040000` | `.../scenario=INVALID_KEYS/batch_id=20261110_040000/weather_invalid_keys_02.csv` | Case-specific | target unchanged; validation before MERGE | V1 record only if exact invalid-case object is approved | No mixed valid row; no partial write |
| Rerun | Reuse latest approved UPDATE fixture/Manifest | Same exact key and byte-for-byte/content-identical input | Existing approved batch | Reuse exact approved object; no new object by default | Existing | `1 -> 1`, no duplicate; latest replay is content-idempotent | Reuse exact approved V1 membership | Separate authorization; older INSERT replay is not automatically NO_OP |

The `...` prefix in the table expands to the fixed run prefix above; it is shorthand only and not an alternative path.

### Proposed measurement inventory

- INSERT seed: temperature `28.5`, humidity `78.0`, pressure `1010.0`, wind_speed `3.0`, wind_direction `120.0`.
- UPDATE: temperature `29.0`; all other measurements equal the approved INSERT seed.
- NO_OP: exactly equal to the approved UPDATE business values.
- Late Arrival: no measurement values are selected because owner approval/provenance is conditional.
- Invalid Keys: exact invalid payload values remain case-specific and require approval; no payload is created here.

## 5. Six-scenario expected assertions

| Scenario | Expected assertion | Required runtime evidence | Status |
|---|---|---|---|
| INSERT | New key, exactly one row, `N -> N+1` | Pre/post row count, exact key uniqueness, values, source file, snapshots | `BLOCKED` |
| UPDATE | Same key, changed temperature, no duplicate, `1 -> 1` | Pre-existing owned row, null-safe business comparison, post values, snapshot | `BLOCKED` |
| NO_OP | Same values, no unintended change, `1 -> 1` | `count_merge_changes() == 0`, unchanged values and row count, snapshot observation | `BLOCKED` |
| Late Arrival | Historical event ingested in later valid batch, `0 -> 1` | Event/ingestion/batch provenance, processed-window evidence, pre/post state, rerun | `BLOCKED` |
| Invalid Keys | Reject before MERGE, target unchanged | Failure classification, unchanged row count/snapshot, no partial write | `BLOCKED` |
| Rerun | Latest approved replay has no duplicate and is content-idempotent | Byte/content identity, exact key count, values and snapshot; distinguish older replay | `BLOCKED` |

## 6. Isolation and provenance requirements

Owner-selected design remains `SHARED_TEST_TABLE_WITH_RUN_SCOPED_PREFIX`, but source code provides no concurrent-writer lock or ownership mechanism. `load_batch_manifest()` and Weather routing validate records and paths; they do not establish exclusive writer isolation for the shared Iceberg table.

Therefore:

- `TEST_ISOLATION_VERIFIED = NOT_VERIFIED`.
- `CONCURRENT_WRITER_SAFETY_VERIFIED = NOT_VERIFIED`.
- Owner coordination is policy evidence only, not runtime enforcement.
- A fresh pre-write snapshot, row count and exact-key collision check is mandatory.
- Scenarios must run serially inside the confirmed exclusive window.
- No broad Bronze scan, table overwrite, DROP, TRUNCATE or automatic rollback.
- The protected residual object is not read, reused, overwritten, deleted or cleaned.

### Late Arrival

Weather implementation has event timestamp and Manifest `ingestion_timestamp`, plus batch/source/Manifest membership. It does not expose a verified watermark/checkpoint or historical processed-window contract in the reviewed sources. The source also does not infer Late Arrival solely from an old timestamp.

Required additional evidence:

1. Event timestamp from the Weather payload with explicit timezone.
2. Concrete `ingestion_timestamp` from a V1 Manifest record.
3. Batch ID, source identity and concrete Manifest membership.
4. Evidence that the event period was processed before this later batch arrived.
5. Exact-key pre-state `0`, post-state `1`, and same-batch rerun without duplicate.
6. Snapshot/lineage links connecting fixture, Manifest and target observations.

Current status: `LATE_ARRIVAL_RUNTIME_SEMANTICS = NOT_VERIFIED`.

## 7. Remaining blockers and future authorization scope

Before any fixture creation authorization, owner/operator must resolve:

- DEC-WX-009: exact fixture/Manifest creation authorization remains `DEFER`.
- Fresh pre-write snapshot and collision recheck for both candidates.
- Candidate ownership/runtime allocation evidence; collision-free does not prove ownership.
- V1 Manifest record values, concrete object existence, checksum, file size and record count.
- Audit-field storage approach; do not add unsupported fields to V1.
- Late Arrival measurement values and processed-window/provenance evidence.
- Exclusive writer window enforcement at runtime.
- Exact invalid-key case and no-partial-write acceptance.
- Separate per-scenario runtime authorization under DEC-WX-010 policy.

Future fixture creation scope must be limited to the approved run prefix, approved scenario paths, approved candidate keys, approved object count and V1-compatible records. It must not include the protected residual object, candidate 2099, candidate 2020 or any unapproved parent-prefix object.

## 8. Safety counters and terminal summary

```text
FINAL_STATUS: WEATHER_A2_EXECUTION_CONTRACT_READY_FOR_OWNER_REVIEW
EXECUTION_CONTRACT_PATH: docs/testing/weather_a2_execution_contract.md
MANIFEST_V1_COMPATIBILITY: PASS_FOR_REQUIRED_SOURCE_FIELDS; AUDIT_STORAGE_NOT_VERIFIED
WEATHER_INCREMENTAL_ROUTING: VERIFIED_BY_SOURCE_REVIEW; TEST_MANIFEST_MODE_REQUIRES_BATCH_ID_AND_TIMESTAMP_TIMEZONE
FIXTURE_INVENTORY: COMPLETE_AS_PROPOSAL; NO_FIXTURES_CREATED
INSERT_UPDATE_NOOP: INVENTORIED; BLOCKED_PENDING_CREATION/RUNTIME AUTHORIZATION
LATE_ARRIVAL_PROVENANCE: NOT_VERIFIED; PROCESSED_WINDOW EVIDENCE MISSING
INVALID_KEYS_CASES: DESIGN_ONLY; EXACT PAYLOAD NOT APPROVED
RERUN_IDEMPOTENCY: DESIGN_ONLY; LATEST CONTENT REPLAY REQUIRED
TEST_ISOLATION: SHARED_RUN_SCOPED_DESIGN; NOT_VERIFIED
REMAINING_BLOCKERS: DEC-WX-009 DEFERRED; MANIFEST INSTANCE MISSING; OWNERSHIP/CONCURRENCY/PROVENANCE/RUNTIME GATES OPEN
DOCKER_SPARK_ATTEMPTS: 0
RUNTIME_WRITES: 0
FIXTURE_MANIFEST_CREATED: 0
SCENARIOS_EXECUTED: 0
```

Không chuyển sang Step 2.6B và không thực hiện scenario trong scope này.
