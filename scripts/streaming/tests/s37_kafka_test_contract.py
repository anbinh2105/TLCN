"""Pure, deterministic S3.7 Kafka integration TEST contract."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any, Dict, Iterable, List, Mapping, Sequence

TEST_TOPIC = "tlcn.test.s37.kafka.integration"
PRODUCER_BOOTSTRAP = "127.0.0.1:9092"
SPARK_BOOTSTRAP = "kafka:29092"
TEST_PARTITION = 0
EXPECTED_START_OFFSET = 0
EXPECTED_END_OFFSET_EXCLUSIVE = 6
EXPECTED_CANONICAL_SHA256 = "b6b9a8b76c7bbf8e094e67d30738e0116383cf0224bc513d4523a8962ab6bac0"
REQUIRED_FIELDS = ("event_id", "test_run_id", "source_type", "location_id", "event_time", "metric_name", "metric_value", "metric_unit", "is_test")
REJECTED_TOPICS = frozenset({"hydrology.weather.raw", "hydrology.rainfall.raw", "hydrology.river_discharge.raw", "hydrology.water_level.raw"})

_FIXTURE = (
    {"event_id": "TEST-001", "test_run_id": "S37_INTEGRATION_TEST", "source_type": "weather", "location_id": "CAN_THO_URBAN_CENTER", "event_time": "2026-12-06T00:00:00Z", "metric_name": "temperature", "metric_value": 28.5, "metric_unit": "celsius", "is_test": True},
    {"event_id": "TEST-002", "test_run_id": "S37_INTEGRATION_TEST", "source_type": "weather", "location_id": "CAN_THO_URBAN_CENTER", "event_time": "2026-12-06T01:00:00Z", "metric_name": "temperature", "metric_value": 29.1, "metric_unit": "celsius", "is_test": True},
    {"event_id": "TEST-003", "test_run_id": "S37_INTEGRATION_TEST", "source_type": "rainfall", "location_id": "CAN_THO_URBAN_CENTER", "event_time": "2026-12-06T00:00:00Z", "metric_name": "rain", "metric_value": 0.0, "metric_unit": "mm", "is_test": True},
    {"event_id": "TEST-004", "test_run_id": "S37_INTEGRATION_TEST", "source_type": "rainfall", "location_id": "CAN_THO_URBAN_CENTER", "event_time": "2026-12-06T01:00:00Z", "metric_name": "rain", "metric_value": 5.2, "metric_unit": "mm", "is_test": True},
    {"event_id": "TEST-005", "test_run_id": "S37_INTEGRATION_TEST", "source_type": "river_discharge", "location_id": "CAN_THO_URBAN_CENTER", "event_time": "2026-12-06T00:00:00Z", "metric_name": "river_discharge", "metric_value": 6500.0, "metric_unit": "m3/s", "is_test": True},
    {"event_id": "TEST-006", "test_run_id": "S37_INTEGRATION_TEST", "source_type": "river_discharge", "location_id": "CAN_THO_URBAN_CENTER", "event_time": "2026-12-07T00:00:00Z", "metric_name": "river_discharge", "metric_value": 6700.0, "metric_unit": "m3/s", "is_test": True},
)
_BY_ID = {item["event_id"]: item for item in _FIXTURE}
EXPECTED_EVENT_IDS = frozenset(_BY_ID)
EXPECTED_OFFSET_TO_EVENT = {offset: event_id for offset, event_id in enumerate(_BY_ID)}
EXPECTED_SOURCE_DISTRIBUTION = {"weather": 2, "rainfall": 2, "river_discharge": 2}


class ContractError(ValueError):
    """Raised for a TEST contract violation."""


def fixture() -> List[Dict[str, Any]]:
    return copy.deepcopy(list(_FIXTURE))


def validate_topic(topic: str, bootstrap: str) -> None:
    if type(topic) is not str or topic != TEST_TOPIC or topic in REJECTED_TOPICS:
        raise ContractError("TOPIC_NOT_ALLOWED")
    if type(bootstrap) is not str or bootstrap not in (PRODUCER_BOOTSTRAP, SPARK_BOOTSTRAP):
        raise ContractError("BOOTSTRAP_NOT_ALLOWED")


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def parse_json_value(value: Any) -> Dict[str, Any]:
    if value is None:
        raise ContractError("NULL_VALUE")
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ContractError("INVALID_UTF8") from exc
    if type(value) is not str:
        raise ContractError("VALUE_NOT_TEXT")
    try:
        parsed = json.loads(value, object_pairs_hook=_reject_duplicate_keys, parse_constant=lambda _: (_ for _ in ()).throw(ContractError("NON_FINITE_JSON")))
    except (json.JSONDecodeError, TypeError) as exc:
        raise ContractError("INVALID_JSON") from exc
    if type(parsed) is not dict:
        raise ContractError("JSON_NOT_OBJECT")
    return parsed


def validate_payload(payload: Mapping[str, Any]) -> Dict[str, Any]:
    if type(payload) is not dict or set(payload) != set(REQUIRED_FIELDS):
        raise ContractError("FIELD_SET_MISMATCH")
    for key in ("event_id", "test_run_id", "source_type", "location_id", "event_time", "metric_name", "metric_unit"):
        if type(payload[key]) is not str:
            raise ContractError("FIELD_TYPE_MISMATCH")
    if type(payload["metric_value"]) not in (int, float) or type(payload["metric_value"]) is bool or not math.isfinite(float(payload["metric_value"])):
        raise ContractError("METRIC_VALUE_INVALID")
    if type(payload["is_test"]) is not bool or payload["is_test"] is not True:
        raise ContractError("TEST_FLAG_INVALID")
    event_id = payload["event_id"]
    expected = _BY_ID.get(event_id)
    if expected is None or dict(payload) != expected:
        raise ContractError("PAYLOAD_MISMATCH")
    return copy.deepcopy(expected)


def validate_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    if type(record) is not dict:
        raise ContractError("RECORD_NOT_OBJECT")
    topic, partition, offset = record.get("topic"), record.get("partition"), record.get("offset")
    key = record.get("key")
    if type(topic) is not str or topic != TEST_TOPIC or type(partition) is not int or type(partition) is bool or partition != TEST_PARTITION or type(offset) is not int or type(offset) is bool or offset < 0:
        raise ContractError("KAFKA_METADATA_INVALID")
    if isinstance(key, bytes):
        try:
            key = key.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ContractError("KEY_INVALID_UTF8") from exc
    if type(key) is not str or not key:
        raise ContractError("KEY_INVALID")
    payload = validate_payload(parse_json_value(record.get("value")))
    if key != payload["event_id"] or EXPECTED_OFFSET_TO_EVENT.get(offset) != payload["event_id"]:
        raise ContractError("KEY_OFFSET_MAPPING_MISMATCH")
    normalized = {"topic": topic, "partition": partition, "offset": offset, "key": key}
    normalized.update(payload)
    return normalized


def validate_records(records: Iterable[Mapping[str, Any]], complete: bool) -> List[Dict[str, Any]]:
    normalized = [validate_record(record) for record in records]
    offsets = [item["offset"] for item in normalized]
    event_ids = [item["event_id"] for item in normalized]
    if len(offsets) != len(set(offsets)) or len(event_ids) != len(set(event_ids)):
        raise ContractError("DUPLICATE_RECORD")
    if complete:
        if len(normalized) != len(_FIXTURE) or set(offsets) != set(EXPECTED_OFFSET_TO_EVENT) or set(event_ids) != EXPECTED_EVENT_IDS:
            raise ContractError("COMPLETE_DATASET_MISMATCH")
    counts: Dict[str, int] = {}
    for item in normalized:
        counts[item["source_type"]] = counts.get(item["source_type"], 0) + 1
    if complete and counts != EXPECTED_SOURCE_DISTRIBUTION:
        raise ContractError("SOURCE_DISTRIBUTION_MISMATCH")
    return sorted(normalized, key=lambda item: (item["topic"], item["partition"], item["offset"]))


def canonical_bytes(records: Iterable[Mapping[str, Any]]) -> bytes:
    normalized = sorted((dict(record) for record in records), key=lambda item: (item["topic"], item["partition"], item["offset"]))
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_sha256(records: Iterable[Mapping[str, Any]]) -> str:
    return hashlib.sha256(canonical_bytes(records)).hexdigest()


def validate_complete_dataset(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    normalized = validate_records(records, complete=True)
    digest = canonical_sha256(normalized)
    if digest != EXPECTED_CANONICAL_SHA256:
        raise ContractError("CANONICAL_DIGEST_MISMATCH")
    return {"records": normalized, "digest": digest, "record_count": len(normalized), "source_distribution": dict(EXPECTED_SOURCE_DISTRIBUTION)}


if __name__ == "__main__":
    raise SystemExit("CONTRACT_MODULE_ONLY")
