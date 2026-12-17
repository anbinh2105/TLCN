# Weather A2 INSERT Runtime Preparation Plan — Step 2.6C

## Final status

`WEATHER_A2_SAFE_UPLOAD_MANIFEST_IMPLEMENTATION_GAP`

Đây là kế hoạch offline. Không có Docker/Spark runtime, remote connection, upload, Manifest runtime creation, TEST write hoặc scenario execution nào được thực hiện.

## 1. Local INSERT fixture verification

Đã kiểm tra local artifacts:

- CSV: `diagnostics/weather/a2_local_insert_02/weather_insert_02.csv`.
- Manifest draft: `diagnostics/weather/a2_local_insert_02/weather_insert_02_manifest_draft.json`.
- Candidate: `WX_A2_INSERT_02`.
- Run ID: `WX_A2_RUN_PROPOSAL_20261110_01`.
- Batch ID: `20261110_010000`.
- CSV record count: `1`.
- CSV size: `144` bytes.
- SHA-256: `6d254d3c79b6d75b0b6561ba7c39cd6785bcba6215165af2c814826866361445`.
- CSV is UTF-8 without BOM and contains exactly the approved 8-column header and one row.
- Timestamp is `2026-11-07 01:00:00`; intended timezone is `Asia/Ho_Chi_Minh`.

The local Manifest draft uses the V1 wrapper `{ "weather": [ ... ] }` and the nine source fields. Its `ingestion_timestamp` is `NOT_YET_INGESTED_DRAFT`; this is not runtime ingestion evidence and must be replaced only after a real ingestion event is performed and recorded.

## 2. Exact TEST routing and object path

Confirmed by `transformation/silver/weather_environment.py`:

| Item | Value | Evidence status |
|---|---|---|
| TEST manifest path in container | `/opt/project/data/metadata/testing/weather_ingestion_log.jsonl` | Source-defined path; instance is missing |
| Repository-relative manifest path | `data/metadata/testing/weather_ingestion_log.jsonl` | Source-defined |
| TEST Bronze root | `s3a://flood-lakehouse/bronze-test/weather/` | Source-defined |
| TEST target | `lakehouse.silver.weather_incremental_test` | Source-defined |
| Production target | `lakehouse.silver.weather` | Explicitly forbidden |
| Proposed S3A object | `s3a://flood-lakehouse/bronze-test/weather/run_id=WX_A2_RUN_PROPOSAL_20261110_01/scenario=INSERT/batch_id=20261110_010000/weather_insert_02.csv` | Design only; not uploaded |
| S3A bucket/key mapping | bucket `flood-lakehouse`; key `bronze-test/weather/run_id=WX_A2_RUN_PROPOSAL_20261110_01/scenario=INSERT/batch_id=20261110_010000/weather_insert_02.csv` | Derived from the source URI contract; no remote access performed |

`manifest_object_uri()` maps a Manifest path beginning with `bronze-test/weather/` to the TEST Bronze root. `validate_manifest_schema()` and `validate_weather_manifest_records()` require the exact batch ID, source `weather`, status `SUCCESS`, concrete CSV path, non-duplicate object, checksum, file size and record count. The Weather batch path must also contain `/batch_id=20261110_010000/`.

## 3. Runtime Manifest creation findings

The source identifies the runtime Manifest location and validation contract, but the repository review did not identify an approved, safe runtime writer for appending a record to `data/metadata/testing/weather_ingestion_log.jsonl` after upload.

Therefore:

- Runtime Manifest instance: `NOT_CREATED`.
- Manifest draft: local only.
- `ingestion_timestamp`: must be a real ingestion-event value, not the local placeholder.
- Existing Manifest collision/non-overwrite check: `NOT_VERIFIED`.
- Safe append/atomic update procedure: `NOT_VERIFIED`.
- Phase C cannot receive an executable command without a separately approved writer procedure and a current Manifest preflight.

No command is proposed to write the Manifest because that would require inventing a writer and could overwrite or corrupt existing TEST ownership records.

## 4. Five runtime phases

All commands below are review artifacts only and were **not executed**.

### Phase A — Fresh read-only preflight

Required checks:

- TEST target and schema.
- Current snapshot, row count and exact key count for `2026-11-06T18:00:00Z, 10.0, 105.75`.
- Destination object non-existence without broad listing.
- Current Manifest status for batch `20261110_010000`, if readable within an explicitly approved read-only operation.
- Exclusive writer window and ownership evidence.

The verified Spark-submit bootstrap pattern is:

```text
docker run ... --network tlcn_default --read-only --tmpfs /tmp:rw,exec,nosuid,nodev,size=512m \
  --env-file <project-root>/.env \
  -e SPARK_MODE=docker -e MINIO_ENDPOINT=minio:9000 \
  -e HIVE_METASTORE_URI=thrift://hive-metastore:9083 \
  -e PYSPARK_PYTHON=/usr/local/bin/python3 \
  -e PYSPARK_DRIVER_PYTHON=/usr/local/bin/python3 \
  -v <project-root>:/opt/project:ro \
  --entrypoint /opt/spark/bin/spark-submit tlcn-spark:4.1.1-py312-test \
  --master spark://spark-master:7077 --deploy-mode client \
  --conf spark.sql.session.timeZone=Asia/Ho_Chi_Minh \
  /opt/project/<approved-read-only-preflight-application>.py
```

This is not an executable Phase A command: the approved application path and exact read-only object-existence check are not supplied by Step 2.6C. A new read-only preflight authorization is required.

### Phase B — Single-object upload

Required policy:

- Destination is exactly the proposed object path above.
- Refuse overwrite if the object exists.
- Upload exactly the local CSV, with no wildcard or parent-prefix scan.
- Verify remote size and SHA-256 after upload.

No command is proposed. Repository evidence does not identify an approved MinIO/S3 writer invocation, credential-safe upload helper, or atomic no-overwrite procedure for this exact scope. Phase B is `BLOCKED_BY_MISSING_APPROVED_UPLOAD_PROCEDURE`.

### Phase C — Runtime Manifest creation

Required V1 record after a verified upload:

```text
batch_id=20261110_010000
source=weather
source_file=weather_insert_02.csv
object_path=<exact proposed S3A object path>
ingestion_timestamp=<actual ingestion event timestamp; placeholder forbidden>
file_size=144
checksum=6d254d3c79b6d75b0b6561ba7c39cd6785bcba6215165af2c814826866361445
record_count=1
status=SUCCESS
```

The record must be appended to the TEST Manifest path only through an approved writer that preserves existing records and does not overwrite unknown-owner entries. No such safe writer is verified in this review. Phase C is `BLOCKED_BY_MISSING_APPROVED_MANIFEST_WRITER`.

### Phase D — INSERT scenario command

Static command shape from the verified Weather/Spark contracts:

```text
/opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --deploy-mode client \
  --conf spark.sql.session.timeZone=Asia/Ho_Chi_Minh \
  /opt/project/transformation/silver/weather_incremental.py \
  --environment test \
  --mode merge-test \
  --batch-id 20261110_010000 \
  --timestamp-timezone Asia/Ho_Chi_Minh \
  --target-table lakehouse.silver.weather_incremental_test
```

The entrypoint accepts these arguments and resolves the TEST Manifest, TEST Bronze root and TEST target as one environment-bound triple. The command is **NOT_EXECUTED** and is not authorized for execution by Step 2.6C. It must not be used until Phases A–C pass and a separate per-scenario runtime/write authorization is granted.

### Phase E — Post-run read-only verification

Required checks, using a separately approved read-only verifier:

- Exact key count changes from `0` to `1`.
- Exactly one `(timestamp, latitude, longitude)` key.
- Measurements equal `28.5`, `78.0`, `1010.0`, `3.0`, `120.0`.
- Source lineage identifies the uploaded object.
- Row count delta is exactly `+1`.
- Snapshot before/after and observed commit metadata are recorded.
- Spark application ID and exit code are recorded.
- Production target and protected residual object were not accessed.

No post-run verification was executed.

## 5. Ownership and isolation evidence requirements

The owner policy provides `PROJECT_OWNER`, run-scoped allocation and an exclusive writer coordination window. It does not prove runtime ownership or enforce a lock.

Before any write, evidence must include:

1. Fresh TEST snapshot, row count, schema and exact-key collision result.
2. Current object/Manifest existence check limited to the exact destination and batch.
3. Explicit confirmation that the exclusive writer window is active at execution time.
4. Exact object path and no-overwrite result.
5. Manifest membership and checksum/size/count validation.
6. Per-scenario write authorization and zero-retry policy.

Required gates remain:

```text
runtime_ownership_verified = NOT_VERIFIED
test_isolation_verified = NOT_VERIFIED
exclusive_window_runtime_enforced = NOT_VERIFIED
fixture_creation_authorized = FALSE
scenario_runtime_authorized = FALSE
cleanup_authorized = FALSE
```

Collision-free at Step 2.4G is not ownership proof. The protected residual object remains excluded and is not read, reused, overwritten, deleted or cleaned.

## 6. Stop conditions and failure handling

Stop before any phase if:

- Current Manifest path or destination object state cannot be checked within the approved scope.
- The destination exists or no-overwrite cannot be enforced.
- The Manifest writer would overwrite or rewrite existing records.
- `ingestion_timestamp` cannot be tied to a real ingestion event.
- Current schema, target or exact key differs from the contract.
- Exclusive writer window cannot be enforced/verified.
- Any command would touch Production, the protected object, a parent Bronze scan, or a different table.
- Any retry, fallback, cleanup or broad rollback would be required.

Failure is fail-closed. Do not upload first and resolve Manifest ambiguity later; do not create a runtime `SUCCESS` record for an unverified object; do not run `merge-test` before the Manifest and preflight gates pass.

## 7. Remaining blockers

- `DEC-WX-009 = DEFER`: no fixture or runtime Manifest creation authorization.
- No approved MinIO/S3 single-object upload procedure is verified for Phase B.
- No approved non-destructive TEST Manifest writer is verified for Phase C.
- `ingestion_timestamp` is still a local draft placeholder.
- Fresh current snapshot/key/object/Manifest preflight has not been executed.
- Runtime ownership, isolation and exclusive-window enforcement remain `NOT_VERIFIED`.
- Separate per-scenario runtime/write authorization is required under DEC-WX-010 policy.
- Cleanup remains unauthorized.

## 8. Step 2.6D procedure resolution

### Phase B — existing upload implementation assessment

`ingestion/backfill/ingest_backfill_to_bronze.py` contains a potentially relevant S3 client pattern:

- `object_exists()` uses `head_object()` before a planned upload.
- The upload call uses `put_object(..., IfNoneMatch="*")`, which is a create-only/no-overwrite condition when supported by the configured S3-compatible API.
- It verifies the object after upload and checks stored `Metadata["sha256"]` against the local SHA-256.
- It supplies `ContentLength` and does not treat ETag as SHA-256.

This is **not safe for direct reuse** for Weather INSERT:

- The helper is a backfill workflow, with its own production-style `bronze/{source}/ingestion_date=.../batch_id=...` key construction.
- It reads/writes the production-oriented `data/metadata/ingestion_log.jsonl`, not the Weather TEST path `data/metadata/testing/weather_ingestion_log.jsonl`.
- Its `make_record()` creates a runtime timestamp and `ingestion_type`, which is outside the verified Weather V1 contract and does not establish the required TEST allocation policy.
- The repository does not provide a Weather TEST-specific wrapper that applies the same conditional create to the exact run/scenario key without modifying source or introducing a new script.

Conclusion:

```text
PHASE_B_UPLOAD_PROCEDURE = EXISTING_PATTERN_FOUND_BUT_NOT_REUSABLE_AS_IS
PHASE_B_CREATE_ONLY_GUARANTEE = AVAILABLE_IN_BACKFILL_PATTERN_ONLY; TEST_PATH NOT VERIFIED
PHASE_B_POST_UPLOAD_VERIFICATION = SHA256_METADATA_PATTERN AVAILABLE; exact Weather TEST procedure NOT VERIFIED
```

Minimum separately approved change would be a reviewed TEST-only upload procedure or helper that uses the exact allowlisted key, `IfNoneMatch="*"`/equivalent conditional-create semantics, and post-upload `head_object` size plus explicit SHA-256 metadata verification. No such change is implemented here.

### Phase C — existing Manifest writer assessment

`ingestion/batch/ingest_to_bronze.py` provides `write_ingestion_log()` using append mode (`open(..., "a")`). `ingestion/backfill/ingest_backfill_to_bronze.py` provides `append_log()` using append plus flush/fsync. These are useful evidence of the record shape, but neither provides a create-only, compare-and-append or atomic conditional update for the Weather TEST Manifest path.

The reviewed loaders/validators are read/validation paths:

- `load_batch_manifest()` reads JSONL and groups records by source.
- `validate_manifest_schema()` checks the nine V1 fields, checksum format, file size/record count types and object-path safety.
- `validate_weather_manifest_records()` checks batch/source/status, TEST prefix, `/batch_id=20261110_010000/`, CSV suffix and duplicate object paths.

They do not create a Manifest and do not protect a concurrent append. A pre-check that the batch is absent is insufficient to prevent a race. The local placeholder `NOT_YET_INGESTED_DRAFT` cannot be used at runtime.

Conclusion:

```text
PHASE_C_MANIFEST_WRITER = SAFE_WRITER_NOT_AVAILABLE
PHASE_C_CREATE_ONLY_GUARANTEE = NOT_AVAILABLE
PHASE_C_INGESTION_TIMESTAMP = MUST COME FROM ACTUAL INGESTION EVENT; DRAFT PLACEHOLDER FORBIDDEN
```

Minimum separately approved change would be an atomic/create-only TEST Manifest writer, or an owner-approved serialized append protocol with a verified exclusive lock and no-overwrite handling. A normal append is not sufficient evidence of create-only safety. No writer is implemented here.

### Proposed commands — not executed

The following are procedure shapes only and are deliberately not executable commands in this review:

```text
# Phase B — requires an approved TEST-only conditional-create helper
<approved-test-upload-helper> \
  --source diagnostics/weather/a2_local_insert_02/weather_insert_02.csv \
  --destination s3a://flood-lakehouse/bronze-test/weather/run_id=WX_A2_RUN_PROPOSAL_20261110_01/scenario=INSERT/batch_id=20261110_010000/weather_insert_02.csv \
  --expected-size 144 \
  --expected-sha256 6d254d3c79b6d75b0b6561ba7c39cd6785bcba6215165af2c814826866361445 \
  --if-absent-only

# Phase C — requires an approved atomic TEST Manifest writer
<approved-test-manifest-writer> \
  --manifest /opt/project/data/metadata/testing/weather_ingestion_log.jsonl \
  --record-file <validated-v1-record-with-real-ingestion-timestamp> \
  --create-only
```

Placeholders are intentional. No executable helper/path is invented, and neither command was run.

## Terminal summary

```text
FINAL_STATUS: WEATHER_A2_SAFE_UPLOAD_MANIFEST_IMPLEMENTATION_GAP
PLAN_PATH: docs/testing/weather_a2_insert_runtime_preparation.md
LOCAL_CSV_VERIFICATION: PASS (1 row, 144 bytes, SHA-256 verified)
MANIFEST_DRAFT_VERIFICATION: PASS_STRUCTURE_ONLY; INGESTION_TIMESTAMP_PLACEHOLDER
BRONZE_BUCKET_KEY: flood-lakehouse / bronze-test/weather/run_id=WX_A2_RUN_PROPOSAL_20261110_01/scenario=INSERT/batch_id=20261110_010000/weather_insert_02.csv
TEST_MANIFEST_RUNTIME_PATH: /opt/project/data/metadata/testing/weather_ingestion_log.jsonl (source-defined; instance/writer not verified)
SPARK_SUBMIT_COMMAND_STATUS: PHASE_D_STATIC_SHAPE_IDENTIFIED; NOT_EXECUTED
PHASE_A_READ_ONLY_PREFLIGHT: NOT_EXECUTED; NEW AUTHORIZATION REQUIRED
PHASE_B_UPLOAD: EXISTING_BACKFILL_CONDITIONAL_PATTERN_NOT_REUSABLE_AS_IS; TEST_ONLY_PROCEDURE_MISSING
PHASE_B_CREATE_ONLY_GUARANTEE: NOT_VERIFIED_FOR_WEATHER_TEST
PHASE_B_POST_UPLOAD_VERIFICATION: SHA256_METADATA_PATTERN_ONLY; TEST_PROCEDURE_NOT_VERIFIED
PHASE_C_RUNTIME_MANIFEST: SAFE_WRITER_NOT_AVAILABLE
PHASE_C_CREATE_ONLY_GUARANTEE: NOT_AVAILABLE
PHASE_C_INGESTION_TIMESTAMP: ACTUAL_EVENT_REQUIRED; DRAFT_PLACEHOLDER_FORBIDDEN
PHASE_D_INSERT: NOT_AUTHORIZED; NOT_EXECUTED
PHASE_E_VERIFICATION: NOT_EXECUTED
OWNERSHIP_EVIDENCE: NOT_VERIFIED
ISOLATION_EVIDENCE: NOT_VERIFIED
REMAINING_BLOCKERS: DEC-WX-009 DEFER; TEST conditional upload procedure; atomic/create-only Manifest writer; fresh preflight; runtime authorization
FILES_CREATED_OR_MODIFIED: docs/testing/weather_a2_insert_runtime_preparation.md
DOCKER_SPARK_ATTEMPTS: 0
REMOTE_CONNECTIONS: 0
RUNTIME_READS_WRITES: 0
MINIO_UPLOADS: 0
RUNTIME_MANIFEST_CREATED: 0
SCENARIOS_EXECUTED: 0
CLEANUP: 0
```

Dừng tại Step 2.6C; không chuyển sang Phase A hoặc bất kỳ runtime phase nào.
