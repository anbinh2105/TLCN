"""S3.7 bounded Kafka read and finite availableNow Structured Streaming TEST."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from uuid import UUID
from pathlib import Path
from typing import Any, Dict, List, Optional

from s37_kafka_test_contract import (
    EXPECTED_CANONICAL_SHA256,
    PRODUCER_BOOTSTRAP,
    SPARK_BOOTSTRAP,
    TEST_PARTITION,
    TEST_TOPIC,
    ContractError,
    canonical_sha256,
    validate_complete_dataset,
    validate_records,
)

CHECKPOINT_URI = "file:///tmp/tlcn-s37-checkpoint"
CHECKPOINT_PATH = "/tmp/tlcn-s37-checkpoint"
STREAMING_TIMEOUT_SECONDS = 120
MAX_OFFSETS_PER_TRIGGER = 2


class StreamingLifecycleFailure(ContractError):
    def __init__(self, primary_failure: Optional[Exception], cleanup_failures: List[str], evidence: Optional[Dict[str, Any]] = None) -> None:
        self.primary_failure = primary_failure
        self.cleanup_failures = cleanup_failures
        self.evidence = evidence or {}
        super().__init__("STREAMING_LIFECYCLE_FAILURE")


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TLCN S3.7 Kafka integration verification")
    parser.add_argument("--mode", choices=("bounded", "streaming"), required=True)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--bootstrap-server", required=True)
    return parser.parse_args(argv)


def _validate_runtime_args(args: argparse.Namespace) -> None:
    if args.topic != TEST_TOPIC or args.bootstrap_server != SPARK_BOOTSTRAP:
        raise ContractError("SPARK_KAFKA_ENDPOINT_NOT_ALLOWED")
    if args.mode not in ("bounded", "streaming"):
        raise ContractError("MODE_NOT_ALLOWED")


def _row_to_record(row: Any) -> Dict[str, Any]:
    key = row["key"]
    value = row["value"]
    if isinstance(key, bytearray):
        key = bytes(key)
    if isinstance(value, bytearray):
        value = bytes(value)
    return {"topic": row["topic"], "partition": row["partition"], "offset": row["offset"], "key": key, "value": value}


def _validate_python_driver_identity() -> None:
    if os.environ.get("PYSPARK_PYTHON") != "/usr/local/bin/python3":
        raise ContractError("PYTHON_EXECUTABLE_MISMATCH")
    expected_python = "/usr/local/bin/python3"
    if os.path.realpath(sys.executable) != os.path.realpath(expected_python):
        raise ContractError("PYTHON_DRIVER_EXECUTABLE_MISMATCH")
    if tuple(sys.version_info[:3]) != (3, 12, 15):
        raise ContractError("PYTHON_DRIVER_VERSION_MISMATCH")


def _validate_runtime_versions(spark: Any) -> None:
    if str(spark.version) != "4.1.1" or str(spark.sparkContext.master) != "spark://spark-master:7077":
        raise ContractError("SPARK_RUNTIME_MISMATCH")
    if str(spark.conf.get("spark.api.mode", "")) != "classic":
        raise ContractError("SPARK_API_MODE_MISMATCH")
    _validate_python_driver_identity()


def _pre_context_master_gate() -> Any:
    try:
        from verify_kafka_driver import _pre_context_gate
        gate = _pre_context_gate("distributed")
    except Exception as exc:
        raise ContractError("PRE_CONTEXT_MASTER_GATE_UNAVAILABLE") from exc
    if gate.get("status") != "PASS" or "verified_conf" not in gate:
        diagnostic = gate.get("diagnostic_code", "FAILED")
        raise ContractError("PRE_CONTEXT_MASTER_GATE_" + str(diagnostic))
    return gate["verified_conf"]


def _build_spark() -> Any:
    from pyspark.sql import SparkSession
    verified_conf = _pre_context_master_gate()
    return (SparkSession.builder.config(conf=verified_conf)
            .config("spark.api.mode", "classic")
            .appName("tlcn-s37-kafka-integration")
            .getOrCreate())


def _checkpoint_evidence(expected_data_bearing_batch_ids: Optional[List[int]] = None) -> Dict[str, Any]:
    root = Path(CHECKPOINT_PATH)
    metadata = root / "metadata"
    offsets = root / "offsets"
    commits = root / "commits"
    expected = sorted(expected_data_bearing_batch_ids or [])
    offset_ids = sorted(int(item.name) for item in offsets.iterdir() if item.is_file() and re.fullmatch(r"[0-9]+", item.name)) if offsets.is_dir() else []
    commit_ids = sorted(int(item.name) for item in commits.iterdir() if item.is_file() and re.fullmatch(r"[0-9]+", item.name)) if commits.is_dir() else []
    offset_nonempty = all((offsets / str(item)).stat().st_size > 0 for item in offset_ids)
    commit_nonempty = all((commits / str(item)).stat().st_size > 0 for item in commit_ids)
    missing_offsets = sorted(set(expected) - set(offset_ids))
    missing_commits = sorted(set(expected) - set(commit_ids))
    valid = root.is_dir() and metadata.is_file() and metadata.stat().st_size > 0 and offsets.is_dir() and commits.is_dir() and bool(offset_ids) and bool(commit_ids) and offset_nonempty and commit_nonempty and not missing_offsets and not missing_commits
    return {"checkpoint_directory_present": root.is_dir(), "checkpoint_metadata_present": metadata.is_file() and metadata.stat().st_size > 0 if metadata.exists() else False, "checkpoint_offset_logs_present": offsets.is_dir() and bool(offset_ids) and offset_nonempty, "checkpoint_commit_logs_present": commits.is_dir() and bool(commit_ids) and commit_nonempty, "offset_log_batch_ids": offset_ids, "commit_log_batch_ids": commit_ids, "expected_data_bearing_batch_ids": expected, "missing_offset_batch_ids": missing_offsets, "missing_commit_batch_ids": missing_commits, "checkpoint_validation_status": "PASS" if valid else "FAIL", "status": "PASS" if valid else "FAIL"}


def _bounded_options(reader: Any) -> Any:
    return (reader.format("kafka").option("kafka.bootstrap.servers", SPARK_BOOTSTRAP).option("subscribe", TEST_TOPIC).option("startingOffsets", '{"tlcn.test.s37.kafka.integration":{"0":0}}').option("endingOffsets", '{"tlcn.test.s37.kafka.integration":{"0":6}}').option("failOnDataLoss", "true"))


def run_bounded(spark: Any, topic: str = TEST_TOPIC) -> Dict[str, Any]:
    if topic != TEST_TOPIC:
        raise ContractError("TOPIC_NOT_ALLOWED")
    rows = _bounded_options(spark.read).load().limit(7).collect()
    records = [_row_to_record(row) for row in rows]
    result = validate_complete_dataset(records)
    return {"mode": "bounded", "topic": topic, "expected_record_count": 6, "actual_record_count": len(result["records"]), "distinct_event_id_count": len({item["event_id"] for item in result["records"]}), "distinct_offset_count": len({item["offset"] for item in result["records"]}), "actual_offset_set": sorted(item["offset"] for item in result["records"]), "source_distribution": result["source_distribution"], "expected_canonical_sha256": EXPECTED_CANONICAL_SHA256, "actual_canonical_sha256": result["digest"], "digest_match": result["digest"] == EXPECTED_CANONICAL_SHA256, "message_validation_status": "PASS", "overall_status": "PASS"}


def _progress_dict(progress: Any) -> Optional[Dict[str, Any]]:
    if progress is None:
        return None
    raw_json = getattr(progress, "json", None)
    if type(raw_json) is str:
        parsed = json.loads(raw_json, object_pairs_hook=_reject_duplicate_progress_keys)
        if type(parsed) is dict:
            return parsed
    if isinstance(progress, dict):
        return progress
    raise ContractError("STREAMING_PROGRESS_UNSERIALIZABLE")


def _progress_entries(query: Any) -> tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    last = _progress_dict(query.lastProgress)
    recent = [_progress_dict(item) for item in query.recentProgress]
    return last, [item for item in recent if item is not None]


def _reject_duplicate_progress_keys(pairs: list[tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("STREAMING_PROGRESS_DUPLICATE_KEY")
        result[key] = value
    return result


def _parse_progress_offset(raw_value: Any) -> int:
    if type(raw_value) is str:
        try:
            parsed = json.loads(raw_value, object_pairs_hook=_reject_duplicate_progress_keys)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ContractError("STREAMING_PROGRESS_OFFSETS_INVALID") from exc
    elif type(raw_value) is dict:
        parsed = raw_value
    else:
        raise ContractError("STREAMING_PROGRESS_OFFSETS_INVALID")
    if type(parsed) is not dict or set(parsed) != {TEST_TOPIC}:
        raise ContractError("STREAMING_PROGRESS_TOPIC_MISMATCH")
    partitions = parsed[TEST_TOPIC]
    if type(partitions) is not dict or set(partitions) != {"0"}:
        raise ContractError("STREAMING_PROGRESS_PARTITION_MISMATCH")
    offset = partitions["0"]
    if type(offset) is not int or offset < 0:
        raise ContractError("STREAMING_PROGRESS_OFFSET_INVALID")
    return offset


def _initial_source_checkpoint_evidence(expected_starting_offset: int = 0) -> Dict[str, Any]:
    path = Path(CHECKPOINT_PATH) / "sources" / "0" / "0"
    evidence: Dict[str, Any] = {
        "path": str(path),
        "format_version": None,
        "checkpoint_file_present": path.is_file(),
        "checkpoint_file_readable": False,
        "checkpoint_file_size_bytes": None,
        "checkpoint_header_hex": None,
        "checkpoint_file_sha256": None,
        "binary_read_status": "NOT_READ",
        "format_validation_status": "NOT_TESTED",
        "topic": TEST_TOPIC,
        "partition": TEST_PARTITION,
        "effective_start_offset": None,
        "expected_start_offset": expected_starting_offset,
        "validation_status": "FAIL",
        "diagnostic_code": None,
    }
    if not path.is_file():
        evidence["diagnostic_code"] = "INITIAL_SOURCE_CHECKPOINT_MISSING"
        return evidence
    try:
        raw = path.read_bytes()
        evidence.update({
            "checkpoint_file_readable": True,
            "checkpoint_file_size_bytes": len(raw),
            "checkpoint_header_hex": raw[:4].hex(),
            "checkpoint_file_sha256": hashlib.sha256(raw).hexdigest(),
            "binary_read_status": "PASS",
            "format_validation_status": "FAIL",
        })
        if not raw:
            raise ContractError("INITIAL_SOURCE_CHECKPOINT_EMPTY")
        expected_prefix = b"\x00v1\n"
        if not raw.startswith(expected_prefix):
            raise ContractError("INITIAL_SOURCE_CHECKPOINT_VERSION_INVALID")
        payload = raw[len(expected_prefix):]
        if not payload:
            raise ContractError("INITIAL_SOURCE_CHECKPOINT_PAYLOAD_MISSING")
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ContractError("INITIAL_SOURCE_CHECKPOINT_UTF8_INVALID") from exc
        if not text.strip():
            raise ContractError("INITIAL_SOURCE_CHECKPOINT_PAYLOAD_MISSING")
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_progress_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ContractError("INITIAL_SOURCE_CHECKPOINT_NONFINITE_NUMBER")
            ),
        )
        offset = _parse_progress_offset(parsed)
        if offset != expected_starting_offset:
            raise ContractError("INITIAL_SOURCE_CHECKPOINT_OFFSET_MISMATCH")
        evidence.update({"format_version": "v1", "format_validation_status": "PASS", "effective_start_offset": offset, "validation_status": "PASS"})
        return evidence
    except ContractError as exc:
        evidence["diagnostic_code"] = str(exc)
    except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        evidence["diagnostic_code"] = "INITIAL_SOURCE_CHECKPOINT_READ_INVALID:" + type(exc).__name__
    return evidence


def _progress_offsets(progress: Dict[str, Any], allow_null_start: bool = False) -> tuple[Optional[int], int]:
    sources = progress.get("sources")
    if type(sources) is not list or len(sources) != 1:
        raise ContractError("STREAMING_PROGRESS_SOURCE_COUNT_INVALID")
    source = sources[0]
    if type(source) is not dict or "startOffset" not in source or "endOffset" not in source:
        raise ContractError("STREAMING_PROGRESS_OFFSETS_MISSING")
    if source["startOffset"] is None:
        if not allow_null_start:
            raise ContractError("STREAMING_PROGRESS_START_OFFSET_NULL")
        start = None
    else:
        if type(source["startOffset"]) not in (str, dict):
            raise ContractError("STREAMING_PROGRESS_OFFSETS_INVALID")
        start = _parse_progress_offset(source["startOffset"])
    if source["endOffset"] is None or type(source["endOffset"]) not in (str, dict):
        raise ContractError("STREAMING_PROGRESS_END_OFFSET_INVALID")
    end = _parse_progress_offset(source["endOffset"])
    if start is not None and end < start:
        raise ContractError("STREAMING_PROGRESS_OFFSET_RANGE_INVALID")
    return start, end


def _reconcile_progress(progresses: List[Dict[str, Any]], batch_results: List[Dict[str, Any]], records: List[Dict[str, Any]], initial_checkpoint: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not progresses:
        raise ContractError("PROGRESS_RECONCILIATION_REQUIRED")
    progress_ids = [item.get("batchId") for item in progresses]
    if any(type(batch_id) is not int or batch_id < 0 for batch_id in progress_ids):
        raise ContractError("PROGRESS_BATCH_ID_INVALID")
    if len(set(progress_ids)) != len(progress_ids):
        raise ContractError("PROGRESS_BATCH_ID_DUPLICATE")
    callback_ids = [item.get("batch_id") for item in batch_results]
    if any(type(batch_id) is not int or batch_id < 0 for batch_id in callback_ids):
        raise ContractError("CALLBACK_BATCH_ID_INVALID")
    if len(set(callback_ids)) != len(callback_ids):
        raise ContractError("CALLBACK_BATCH_ID_DUPLICATE")
    by_batch = dict(zip(progress_ids, progresses))
    first_batch_id = min(callback_ids) if callback_ids else None
    reconciliation_batches: List[Dict[str, Any]] = []
    previous_end: Optional[int] = None
    for batch in batch_results:
        progress = by_batch.get(batch["batch_id"])
        if progress is None or progress.get("numInputRows") != batch["num_input_rows"]:
            raise ContractError("PROGRESS_BATCH_MISMATCH")
        start, end = _progress_offsets(progress, allow_null_start=batch["batch_id"] == first_batch_id)
        if start is None:
            if batch["batch_id"] != first_batch_id or initial_checkpoint is None or initial_checkpoint.get("validation_status") != "PASS":
                raise ContractError("INITIAL_SOURCE_CHECKPOINT_REQUIRED")
            start = initial_checkpoint.get("effective_start_offset")
            if type(start) is not int:
                raise ContractError("INITIAL_SOURCE_CHECKPOINT_OFFSET_INVALID")
        if previous_end is not None and start != previous_end:
            raise ContractError("PROGRESS_OFFSET_DISCONTINUITY")
        offsets = batch["actual_offset_set"]
        if offsets and (start != min(offsets) or end != max(offsets) + 1):
            raise ContractError("PROGRESS_OFFSET_RANGE_MISMATCH")
        reconciliation_batches.append({"batch_id": batch["batch_id"], "effective_start_offset": start, "reported_start_offset": progress.get("sources", [{}])[0].get("startOffset"), "end_offset": end, "num_input_rows": batch["num_input_rows"]})
        previous_end = end
    if not records or min(item["offset"] for item in records) != 0 or max(item["offset"] for item in records) != 5:
        raise ContractError("PROGRESS_FINAL_OFFSET_RANGE_MISMATCH")
    final_ends = [item["end_offset"] for item in reconciliation_batches]
    if not final_ends or max(final_ends) != 6:
        raise ContractError("PROGRESS_FINAL_END_OFFSET_MISMATCH")
    return {"status": "PASS", "batches": reconciliation_batches, "effective_final_end_offset": max(final_ends), "initial_source_checkpoint": initial_checkpoint}


def _runtime_report_fields(spark: Any, topic: str, bootstrap_server: str) -> Dict[str, Any]:
    context = spark.sparkContext
    return {"application_id": str(getattr(context, "applicationId", "UNKNOWN")), "spark_master": str(context.master), "spark_version": str(spark.version), "python_version": ".".join(map(str, sys.version_info[:3])), "python_executable": os.path.realpath(sys.executable), "topic": topic, "bootstrap_server": bootstrap_server}


def _failure_stage_for_exception(exc: Exception, mode: Optional[str]) -> str:
    code = str(exc)
    if code in ("MODE_NOT_ALLOWED", "SPARK_KAFKA_ENDPOINT_NOT_ALLOWED"):
        return "CONFIGURATION"
    if (code.startswith("PYTHON_") or code.startswith("SPARK_RUNTIME")
            or code.startswith("SPARK_API") or code.startswith("PRE_CONTEXT")):
        return "RUNTIME_COMPATIBILITY"
    if code.startswith("PROGRESS_") or code.startswith("INITIAL_SOURCE_CHECKPOINT"):
        return "PROGRESS_RECONCILIATION"
    if code.startswith("CHECKPOINT_"):
        return "CHECKPOINT_VALIDATION"
    if code.startswith(("CROSS_BATCH", "EXTRA_STREAMING", "MESSAGE_")):
        return "MESSAGE_VALIDATION"
    if code.startswith("STREAMING_QUERY") or code.startswith("MICROBATCH"):
        return "STREAMING_QUERY"
    if mode == "streaming":
        return "STREAMING_QUERY"
    if mode == "bounded":
        return "BOUNDED_KAFKA_READ"
    return "RUNTIME_INITIALIZATION"


def _diagnostic_code(exc: Exception) -> str:
    return "S37_" + (str(exc).upper() if isinstance(exc, ContractError) else type(exc).__name__.upper())


def _report_json_default(value: Any) -> str:
    if isinstance(value, UUID):
        return str(value)
    raise TypeError("Unsupported report type: " + type(value).__name__)


def _fallback_report_value(value: Any) -> Any:
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, list):
        return [_fallback_report_value(item) for item in value]
    return type(value).__name__


def _serialize_report(result: Dict[str, Any], exit_code: int) -> tuple[str, int]:
    try:
        return json.dumps(result, sort_keys=True, default=_report_json_default), exit_code
    except TypeError as exc:
        fallback = {
            "overall_status": "FAIL",
            "failure_stage": "REPORT_SERIALIZATION",
            "diagnostic_code": "S37_REPORT_SERIALIZATION_FAILURE",
            "serialization_error": type(exc).__name__,
            "primary_failure": _fallback_report_value(result.get("primary_failure")),
            "primary_failure_type": _fallback_report_value(result.get("primary_failure_type")),
            "cleanup_failures": _fallback_report_value(result.get("cleanup_failures", [])),
            "application_id": _fallback_report_value(result.get("application_id")),
            "query_id": _fallback_report_value(result.get("query_id")),
            "query_run_id": _fallback_report_value(result.get("query_run_id")),
        }
        return json.dumps(fallback, sort_keys=True), 1


def run_streaming(spark: Any, topic: str = TEST_TOPIC) -> Dict[str, Any]:
    if topic != TEST_TOPIC:
        raise ContractError("TOPIC_NOT_ALLOWED")
    if os.path.exists(CHECKPOINT_PATH):
        raise ContractError("CHECKPOINT_ALREADY_EXISTS")
    raw_records: List[Dict[str, Any]] = []
    normalized: List[Dict[str, Any]] = []
    batch_results: List[Dict[str, Any]] = []
    total_callback_batch_count = 0
    empty_batch_count = 0

    def foreach_batch(batch_df: Any, batch_id: int) -> None:
        nonlocal total_callback_batch_count, empty_batch_count
        total_callback_batch_count += 1
        rows = batch_df.limit(7).collect()
        records = [_row_to_record(row) for row in rows]
        if not records:
            empty_batch_count += 1
            return
        batch_normalized = validate_records(records, complete=False)
        if len(normalized) + len(batch_normalized) > 6:
            raise ContractError("EXTRA_STREAMING_RECORDS")
        existing_offsets = {item["offset"] for item in normalized}
        existing_ids = {item["event_id"] for item in normalized}
        if existing_offsets.intersection(item["offset"] for item in batch_normalized) or existing_ids.intersection(item["event_id"] for item in batch_normalized):
            raise ContractError("CROSS_BATCH_DUPLICATE")
        raw_records.extend(records)
        normalized.extend(batch_normalized)
        batch_results.append({"batch_id": batch_id, "num_input_rows": len(batch_normalized), "actual_offset_set": sorted(item["offset"] for item in batch_normalized), "actual_event_ids": sorted(item["event_id"] for item in batch_normalized), "batch_validation_status": "PASS"})

    query: Any = None
    result: Optional[Dict[str, Any]] = None
    primary_failure: Optional[Exception] = None
    query_cleanup_failures: List[str] = []
    last_progress: Optional[Dict[str, Any]] = None
    recent_progress: List[Dict[str, Any]] = []
    checkpoint: Optional[Dict[str, Any]] = None
    initial_source_checkpoint: Optional[Dict[str, Any]] = None
    progress_reconciliation: Optional[Dict[str, Any]] = None
    message_validation_status = "NOT_TESTED"
    message_validation_evidence: Dict[str, Any] = {}
    query_exception: Optional[str] = None
    try:
        stream = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", SPARK_BOOTSTRAP).option("subscribe", TEST_TOPIC).option("startingOffsets", '{"tlcn.test.s37.kafka.integration":{"0":0}}').option("failOnDataLoss", "true").option("maxOffsetsPerTrigger", str(MAX_OFFSETS_PER_TRIGGER)))
        query = (stream.load().writeStream.foreachBatch(foreach_batch).option("checkpointLocation", CHECKPOINT_URI).trigger(availableNow=True).start())
        if not query.awaitTermination(STREAMING_TIMEOUT_SECONDS):
            raise ContractError("STREAMING_QUERY_TIMEOUT")
        if query.isActive:
            raise ContractError("STREAMING_QUERY_STILL_ACTIVE")
        query_error = query.exception()
        if query_error is not None:
            query_exception = type(query_error).__name__ + ":" + str(query_error)
            raise ContractError("STREAMING_QUERY_EXCEPTION")
        final = validate_complete_dataset(raw_records)
        message_validation_status = "PASS"
        message_validation_evidence = {
            "expected_canonical_sha256": EXPECTED_CANONICAL_SHA256,
            "actual_canonical_sha256": final["digest"],
            "digest_match": final["digest"] == EXPECTED_CANONICAL_SHA256,
            "distinct_event_id_count": len({item["event_id"] for item in final["records"]}),
            "distinct_offset_count": len({item["offset"] for item in final["records"]}),
            "source_distribution": final["source_distribution"],
        }
        if len(batch_results) != 3 or any(item["num_input_rows"] != 2 for item in batch_results):
            raise ContractError("MICROBATCH_DISTRIBUTION_REVIEW_REQUIRED")
        last_progress, recent_progress = _progress_entries(query)
        if batch_results:
            first_progress = next((item for item in recent_progress if item.get("batchId") == min(batch["batch_id"] for batch in batch_results)), None)
            first_sources = first_progress.get("sources") if first_progress is not None else None
            first_start = first_sources[0].get("startOffset") if type(first_sources) is list and len(first_sources) == 1 else "MISSING"
            if first_start is None:
                initial_source_checkpoint = _initial_source_checkpoint_evidence(0)
        progress_reconciliation = _reconcile_progress(recent_progress, batch_results, raw_records, initial_source_checkpoint)
        checkpoint = _checkpoint_evidence([item["batch_id"] for item in batch_results])
        if checkpoint["status"] != "PASS":
            raise ContractError("CHECKPOINT_EVIDENCE_MISSING")
        result = {"mode": "streaming", "topic": topic, "expected_record_count": 6, "actual_record_count": len(final["records"]), "distinct_event_id_count": len({item["event_id"] for item in final["records"]}), "distinct_offset_count": len({item["offset"] for item in final["records"]}), "actual_offset_set": sorted(item["offset"] for item in final["records"]), "source_distribution": final["source_distribution"], "expected_canonical_sha256": EXPECTED_CANONICAL_SHA256, "actual_canonical_sha256": final["digest"], "digest_match": final["digest"] == EXPECTED_CANONICAL_SHA256, "message_validation_status": message_validation_status, "data_bearing_batch_count": len(batch_results), "total_callback_batch_count": total_callback_batch_count, "empty_batch_count": empty_batch_count, "data_bearing_batch_ids": [item["batch_id"] for item in batch_results], "batch_results": batch_results, "last_progress": last_progress, "recent_progress": recent_progress, "progress_reconciliation_status": progress_reconciliation["status"], "effective_offset_reconciliation": progress_reconciliation, "initial_source_checkpoint_evidence": initial_source_checkpoint or {"validation_status": "NOT_REQUIRED"}, "checkpoint_evidence": checkpoint, "query_id": str(query.id), "query_run_id": str(query.runId), "available_now_enabled": True, "max_offsets_per_trigger": MAX_OFFSETS_PER_TRIGGER, "query_exception": query_exception, "query_terminated": not query.isActive, "query_timeout": False, "overall_status": "PASS"}
    except Exception as exc:
        primary_failure = exc
    finally:
        try:
            if query is not None and query.isActive:
                query.stop()
        except Exception as exc:
            query_cleanup_failures.append("QUERY_CLEANUP:" + type(exc).__name__)
    if primary_failure is not None:
        failure_evidence = {"mode": "streaming", "topic": topic, "bootstrap_server": SPARK_BOOTSTRAP, "expected_record_count": 6, "actual_record_count": len(raw_records), "raw_record_count": len(raw_records), "raw_record_offsets": sorted(item.get("offset") for item in raw_records if type(item.get("offset")) is int), "actual_offset_set": sorted(item.get("offset") for item in raw_records if type(item.get("offset")) is int), "message_validation_status": message_validation_status, "batch_results": batch_results, "data_bearing_batch_count": len(batch_results), "total_callback_batch_count": total_callback_batch_count, "empty_batch_count": empty_batch_count, "last_progress": last_progress, "recent_progress": recent_progress, "effective_offset_reconciliation": progress_reconciliation, "initial_source_checkpoint_evidence": initial_source_checkpoint, "checkpoint_evidence": checkpoint, "query_id": str(getattr(query, "id", None)) if query is not None else None, "query_run_id": str(getattr(query, "runId", None)) if query is not None else None, "query_exception": query_exception, "query_terminated": (not query.isActive) if query is not None else None, "query_timeout": str(primary_failure) == "STREAMING_QUERY_TIMEOUT", "overall_status": "FAIL"}
        failure_evidence.update(message_validation_evidence)
        raise StreamingLifecycleFailure(primary_failure, query_cleanup_failures, failure_evidence) from primary_failure
    if query_cleanup_failures:
        raise StreamingLifecycleFailure(None, query_cleanup_failures)
    assert result is not None
    return result


def main(argv: Optional[list[str]] = None) -> int:
    spark = None
    runtime_snapshot: Optional[Dict[str, Any]] = None
    result: Dict[str, Any] = {"overall_status": "FAIL", "cleanup_status": "NOT_REQUIRED", "failure_stage": "NOT_STARTED"}
    primary_failure: Optional[Exception] = None
    spark_cleanup_failures: List[str] = []
    exit_code = 1
    try:
        args = _parse_args(argv)
        _validate_runtime_args(args)
        _validate_python_driver_identity()
        spark = _build_spark()
        _validate_runtime_versions(spark)
        runtime_snapshot = _runtime_report_fields(spark, args.topic, args.bootstrap_server)
        result = run_bounded(spark, args.topic) if args.mode == "bounded" else run_streaming(spark, args.topic)
        result.update(runtime_snapshot)
        result["failure_stage"] = None
        exit_code = 0
    except SystemExit:
        raise
    except StreamingLifecycleFailure as exc:
        primary_failure = exc.primary_failure or exc
        result.update(exc.evidence)
        if runtime_snapshot is not None:
            result.update(runtime_snapshot)
        mode = getattr(locals().get("args"), "mode", None)
        failure_stage = _failure_stage_for_exception(exc.primary_failure or exc, mode)
        result.update({"mode": mode, "failure_stage": failure_stage, "primary_failure": str(exc.primary_failure) if exc.primary_failure is not None else None, "primary_failure_type": type(exc.primary_failure).__name__ if exc.primary_failure is not None else None, "diagnostic_code": _diagnostic_code(exc.primary_failure or exc), "cleanup_failures": list(exc.cleanup_failures), "overall_status": "FAIL", "query_timeout": str(exc.primary_failure) == "STREAMING_QUERY_TIMEOUT"})
        exit_code = 1
    except Exception as exc:
        primary_failure = exc
        mode = getattr(locals().get("args"), "mode", None)
        if runtime_snapshot is not None:
            result.update(runtime_snapshot)
        failure_stage = _failure_stage_for_exception(exc, mode)
        result.update({"mode": mode, "failure_stage": failure_stage, "primary_failure": str(exc) if isinstance(exc, ContractError) else type(exc).__name__, "primary_failure_type": type(exc).__name__, "diagnostic_code": _diagnostic_code(exc), "overall_status": "FAIL"})
        exit_code = 2 if failure_stage in ("CONFIGURATION", "RUNTIME_COMPATIBILITY") else 1
    finally:
        if spark is not None:
            try:
                spark.stop()
                result["cleanup_status"] = "PASS"
            except Exception as exc:
                 spark_cleanup_failures.append("SPARK_CLEANUP:" + type(exc).__name__)
                 result["cleanup_status"] = "FAIL"
                 exit_code = 1
        if runtime_snapshot is not None:
            result.update(runtime_snapshot)
        cleanup_failures = list(result.get("cleanup_failures", [])) + spark_cleanup_failures
        result["cleanup_failures"] = cleanup_failures
        if cleanup_failures:
            result["cleanup_status"] = "FAIL"
            result["overall_status"] = "FAIL"
            if primary_failure is not None:
                result["primary_failure_preserved"] = type(primary_failure).__name__
    serialized, final_exit_code = _serialize_report(result, exit_code)
    print(serialized)
    return final_exit_code


if __name__ == "__main__":
    raise SystemExit(main())
