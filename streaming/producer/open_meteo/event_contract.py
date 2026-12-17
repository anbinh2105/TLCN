"""Pure, strict event contract for Open-Meteo streaming events.

This module deliberately has no HTTP, Kafka, Spark, filesystem, clock, or
database side effects.  Callers provide all identity timestamps explicitly.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from datetime import datetime
from typing import Any, Mapping
from uuid import UUID

import rfc8785


SCHEMA_VERSION = 1
PROVIDER = "OPEN_METEO"
DATA_TYPE = "FORECAST"
LOCATION_ID = "CAN_THO_URBAN_CENTER"
REQUESTED_LATITUDE = 10.027
REQUESTED_LONGITUDE = 105.769
GRID_SELECTION = "nearest"
MAPPING_STATUSES = frozenset({"PENDING_VERIFICATION", "VERIFIED", "MAPPING_MISMATCH"})
SOURCE_TYPES = frozenset({"WEATHER", "RAINFALL", "RIVER_DISCHARGE"})
GRANULARITIES = frozenset({"HOURLY", "DAILY"})
UTC_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DEFAULT_REQUESTED_MODEL = object()
MAX_SAFE_INTEGER = 9007199254740991

EVENT_FIELDS = (
    "schema_version", "logical_event_id", "fetch_id", "event_id", "payload_hash",
    "provider", "source_type", "data_type", "source_granularity", "location_id",
    "requested_latitude", "requested_longitude", "grid_latitude", "grid_longitude",
    "grid_selection", "mapping_status", "event_time", "model_date", "fetched_at",
    "model_run_time", "published_at", "source_timezone", "requested_model", "payload",
    "units",
)
EVENT_FIELD_SET = frozenset(EVENT_FIELDS)
TOPIC_BY_SOURCE = {
    "WEATHER": "hydrology.weather.raw",
    "RAINFALL": "hydrology.rainfall.raw",
    "RIVER_DISCHARGE": "hydrology.river_discharge.raw",
}
PAYLOAD_FIELDS = {
    "WEATHER": ("temperature", "humidity", "pressure", "wind_speed", "wind_direction"),
    "RAINFALL": ("rain",),
    "RIVER_DISCHARGE": ("river_discharge",),
}
EXPECTED_UNITS = {
    "WEATHER": {"temperature": "°C", "humidity": "%", "pressure": "hPa", "wind_speed": "m/s", "wind_direction": "°"},
    "RAINFALL": {"rain": "mm"},
    "RIVER_DISCHARGE": {"river_discharge": "m³/s"},
}


class EventContractError(ValueError):
    """Raised when an event violates the approved contract."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EventContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise EventContractError(f"non-finite JSON number: {value}")


def _validate_json_tree(value: Any, path: str = "$", *, reject_unsafe_int: bool = True) -> None:
    if value is None or type(value) in (str, bool):
        if isinstance(value, str):
            try:
                value.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise EventContractError(f"invalid Unicode at {path}") from exc
        return
    if type(value) is int:
        if reject_unsafe_int and abs(value) > MAX_SAFE_INTEGER:
            raise EventContractError(f"unsafe integer at {path}")
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise EventContractError(f"non-finite number at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _validate_json_tree(item, f"{path}[{index}]", reject_unsafe_int=reject_unsafe_int)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise EventContractError(f"non-string object key at {path}")
            _validate_json_tree(key, f"{path}.<key>", reject_unsafe_int=reject_unsafe_int)
            _validate_json_tree(item, f"{path}.{key}", reject_unsafe_int=reject_unsafe_int)
        return
    raise EventContractError(f"unsupported JSON type at {path}: {type(value).__name__}")


def strict_json_loads(raw: bytes | str) -> Any:
    """Decode strict UTF-8/JSON and reject duplicate keys and unsafe values."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise EventContractError("invalid UTF-8") from exc
    elif type(raw) is str:
        text = raw
    else:
        raise EventContractError("JSON input must be bytes or str")
    if text.startswith("\ufeff"):
        raise EventContractError("UTF-8 BOM is not allowed")
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
    except EventContractError:
        raise
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise EventContractError("invalid JSON") from exc
    _validate_json_tree(value)
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Return RFC 8785 canonical UTF-8 bytes for a JSON-compatible value."""
    _validate_json_tree(value)
    try:
        return rfc8785.dumps(value)
    except (TypeError, ValueError, OverflowError, UnicodeError) as exc:
        raise EventContractError("RFC 8785 canonicalization failed") from exc


def sha256_hex(raw_bytes: bytes) -> str:
    if type(raw_bytes) is not bytes:
        raise EventContractError("SHA256 input must be bytes")
    return hashlib.sha256(raw_bytes).hexdigest()


def generate_fetch_id() -> str:
    """Create a canonical RFC 4122 UUID version 4 string."""
    return str(uuid.uuid4())


def _canonical_uuid(value: Any, field: str) -> str:
    if type(value) is not str:
        raise EventContractError(f"{field} must be a string UUID")
    try:
        parsed = UUID(value)
    except (ValueError, AttributeError) as exc:
        raise EventContractError(f"{field} is not a valid UUID") from exc
    if parsed.version != 4 or parsed.variant != uuid.RFC_4122 or str(parsed) != value:
        raise EventContractError(f"{field} must be canonical UUID v4")
    return value


def _finite_number(value: Any, field: str, *, integer: bool = False) -> int | float:
    if type(value) is bool or type(value) not in (int, float):
        raise EventContractError(f"{field} must be a JSON number")
    if integer and type(value) is not int:
        raise EventContractError(f"{field} must be an integer")
    if type(value) is float and not math.isfinite(value):
        raise EventContractError(f"{field} must be finite")
    if type(value) is int and abs(value) > MAX_SAFE_INTEGER:
        raise EventContractError(f"{field} exceeds safe integer range")
    return value


def _timestamp(value: Any, field: str) -> str:
    if type(value) is not str or not UTC_TIMESTAMP_RE.fullmatch(value):
        raise EventContractError(f"{field} must be UTC ISO timestamp with milliseconds")
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError as exc:
        raise EventContractError(f"{field} is not a valid timestamp") from exc
    return value


def _date(value: Any, field: str) -> str:
    if type(value) is not str or not DATE_RE.fullmatch(value):
        raise EventContractError(f"{field} must be YYYY-MM-DD")
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise EventContractError(f"{field} is not a valid date") from exc
    return value


def _validate_measurement(value: Any, field: str) -> None:
    if value is None:
        return
    _finite_number(value, field)


def _identity_sha256(value: Any) -> str:
    return sha256_hex(canonical_json_bytes(value))


def compute_logical_event_id(provider: str, source_type: str, data_type: str, source_granularity: str, location_id: str, temporal_key: str) -> str:
    """Compute logical identity from the exact S4 canonical input array."""
    return _identity_sha256(["TLCN_LOGICAL_EVENT_V1", provider, source_type, data_type, source_granularity, location_id, temporal_key])


def compute_payload_hash(schema_version: int, logical_event_id: str, requested_latitude: float, requested_longitude: float, grid_latitude: float, grid_longitude: float, grid_selection: str, source_timezone: str, requested_model: str | None, model_run_time: str | None, payload: Mapping[str, Any], units: Mapping[str, str]) -> str:
    """Compute payload identity from the exact S4 canonical input object."""
    return _identity_sha256({
        "hash_domain": "TLCN_PAYLOAD_V1",
        "schema_version": schema_version,
        "logical_event_id": logical_event_id,
        "requested_latitude": requested_latitude,
        "requested_longitude": requested_longitude,
        "grid_latitude": grid_latitude,
        "grid_longitude": grid_longitude,
        "grid_selection": grid_selection,
        "source_timezone": source_timezone,
        "requested_model": requested_model,
        "model_run_time": model_run_time,
        "payload": dict(payload),
        "units": dict(units),
    })


def compute_event_id(logical_event_id: str, fetch_id: str, payload_hash: str) -> str:
    """Compute collection-event identity from the exact S4 canonical array."""
    return _identity_sha256(["TLCN_EVENT_V1", logical_event_id, fetch_id, payload_hash])


def _validate_source_fields(event: Mapping[str, Any]) -> None:
    source = event["source_type"]
    if source == "WEATHER":
        expected = {"source_granularity": "HOURLY", "source_timezone": "Asia/Ho_Chi_Minh"}
    elif source == "RAINFALL":
        expected = {"source_granularity": "HOURLY", "source_timezone": "Asia/Ho_Chi_Minh"}
    else:
        expected = {"source_granularity": "DAILY", "source_timezone": "GMT", "requested_model": None}
    for field, value in expected.items():
        if event[field] != value:
            raise EventContractError(f"{field} is inconsistent with {source}")
    if source in ("WEATHER", "RAINFALL"):
        if type(event["requested_model"]) is not str or event["requested_model"] not in ("auto", "best_match"):
            raise EventContractError(f"requested_model is unsupported for {source}")
    elif event["requested_model"] is not None:
        raise EventContractError("requested_model must be null for RIVER_DISCHARGE")
    if source in ("WEATHER", "RAINFALL"):
        if event["model_date"] is not None:
            raise EventContractError("hourly model_date must be null")
        if not event["event_time"].endswith(".000Z") or event["event_time"][11:16] == "":
            raise EventContractError("invalid hourly event_time")
        if event["event_time"][14:19] != "00:00":
            raise EventContractError("hourly event_time must be aligned to an hour")
    else:
        model_date = _date(event["model_date"], "model_date")
        if event["event_time"] != f"{model_date}T00:00:00.000Z":
            raise EventContractError("daily event_time must match model_date midnight")

    payload = event["payload"]
    units = event["units"]
    expected_payload = set(PAYLOAD_FIELDS[source])
    if type(payload) is not dict or set(payload) != expected_payload:
        raise EventContractError(f"payload fields mismatch for {source}")
    if type(units) is not dict or units != EXPECTED_UNITS[source]:
        raise EventContractError(f"units mismatch for {source}")
    for field in PAYLOAD_FIELDS[source]:
        _validate_measurement(payload[field], f"payload.{field}")


def validate_event(event: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a shallow copy of a complete event envelope."""
    if type(event) is not dict:
        raise EventContractError("event must be a dict")
    if set(event) != EVENT_FIELD_SET:
        raise EventContractError("event fields do not exactly match the 25-field envelope")
    _validate_json_tree(event)
    if event["schema_version"] != SCHEMA_VERSION or type(event["schema_version"]) is not int:
        raise EventContractError("schema_version must be integer 1")
    if event["provider"] != PROVIDER or event["data_type"] != DATA_TYPE or event["location_id"] != LOCATION_ID:
        raise EventContractError("fixed event identity fields mismatch")
    if event["source_type"] not in SOURCE_TYPES or event["source_granularity"] not in GRANULARITIES:
        raise EventContractError("source enum mismatch")
    if event["grid_selection"] != GRID_SELECTION or event["mapping_status"] not in MAPPING_STATUSES:
        raise EventContractError("mapping fields mismatch")
    _finite_number(event["requested_latitude"], "requested_latitude")
    _finite_number(event["requested_longitude"], "requested_longitude")
    _finite_number(event["grid_latitude"], "grid_latitude")
    _finite_number(event["grid_longitude"], "grid_longitude")
    if not -90 <= event["requested_latitude"] <= 90 or not -180 <= event["requested_longitude"] <= 180:
        raise EventContractError("requested coordinates out of range")
    if not -90 <= event["grid_latitude"] <= 90 or not -180 <= event["grid_longitude"] <= 180:
        raise EventContractError("grid coordinates out of range")
    _canonical_uuid(event["fetch_id"], "fetch_id")
    _timestamp(event["event_time"], "event_time")
    _timestamp(event["fetched_at"], "fetched_at")
    _timestamp(event["published_at"], "published_at")
    if event["model_run_time"] is not None:
        _timestamp(event["model_run_time"], "model_run_time")
        if event["model_run_time"] > event["fetched_at"]:
            raise EventContractError("model_run_time must not be after fetched_at")
    if event["published_at"] < event["fetched_at"]:
        raise EventContractError("published_at must not precede fetched_at")
    _validate_source_fields(event)
    for field in ("logical_event_id", "payload_hash", "event_id"):
        if type(event[field]) is not str or not SHA256_RE.fullmatch(event[field]):
            raise EventContractError(f"{field} must be lowercase SHA256")
    logical_temporal_key = event["model_date"] if event["source_granularity"] == "DAILY" else event["event_time"]
    expected_logical = compute_logical_event_id(event["provider"], event["source_type"], event["data_type"], event["source_granularity"], event["location_id"], logical_temporal_key)
    if event["logical_event_id"] != expected_logical:
        raise EventContractError("logical_event_id mismatch")
    expected_payload = compute_payload_hash(event["schema_version"], event["logical_event_id"], event["requested_latitude"], event["requested_longitude"], event["grid_latitude"], event["grid_longitude"], event["grid_selection"], event["source_timezone"], event["requested_model"], event["model_run_time"], event["payload"], event["units"])
    if event["payload_hash"] != expected_payload:
        raise EventContractError("payload_hash mismatch")
    expected_event = compute_event_id(event["logical_event_id"], event["fetch_id"], event["payload_hash"])
    if event["event_id"] != expected_event:
        raise EventContractError("event_id mismatch")
    return dict(event)


def build_event(*, source_type: str, event_time: str, model_date: str | None, fetched_at: str, published_at: str, fetch_id: str, grid_latitude: float, grid_longitude: float, payload: Mapping[str, Any], units: Mapping[str, str], model_run_time: str | None = None, mapping_status: str = "PENDING_VERIFICATION", requested_model: str | None | object = _DEFAULT_REQUESTED_MODEL) -> dict[str, Any]:
    """Build and validate one complete event without generating implicit values."""
    if source_type not in SOURCE_TYPES:
        raise EventContractError("unknown source_type")
    granularity = "DAILY" if source_type == "RIVER_DISCHARGE" else "HOURLY"
    timezone = "GMT" if granularity == "DAILY" else "Asia/Ho_Chi_Minh"
    if granularity == "DAILY":
        if requested_model is _DEFAULT_REQUESTED_MODEL:
            requested_model = None
        elif requested_model is not None:
            raise EventContractError("requested_model must be null for RIVER_DISCHARGE")
    else:
        if requested_model is _DEFAULT_REQUESTED_MODEL:
            requested_model = "auto"
        if type(requested_model) is not str or requested_model not in ("auto", "best_match"):
            raise EventContractError("requested_model is unsupported for hourly events")
    temporal_key = model_date if granularity == "DAILY" else event_time
    logical_id = compute_logical_event_id(PROVIDER, source_type, DATA_TYPE, granularity, LOCATION_ID, temporal_key)
    payload_hash = compute_payload_hash(SCHEMA_VERSION, logical_id, REQUESTED_LATITUDE, REQUESTED_LONGITUDE, grid_latitude, grid_longitude, GRID_SELECTION, timezone, requested_model, model_run_time, payload, units)
    event_id = compute_event_id(logical_id, fetch_id, payload_hash)
    event = {
        "schema_version": SCHEMA_VERSION, "logical_event_id": logical_id, "fetch_id": fetch_id, "event_id": event_id, "payload_hash": payload_hash,
        "provider": PROVIDER, "source_type": source_type, "data_type": DATA_TYPE, "source_granularity": granularity, "location_id": LOCATION_ID,
        "requested_latitude": REQUESTED_LATITUDE, "requested_longitude": REQUESTED_LONGITUDE, "grid_latitude": grid_latitude, "grid_longitude": grid_longitude,
        "grid_selection": GRID_SELECTION, "mapping_status": mapping_status, "event_time": event_time, "model_date": model_date, "fetched_at": fetched_at,
        "model_run_time": model_run_time, "published_at": published_at, "source_timezone": timezone, "requested_model": requested_model,
        "payload": dict(payload), "units": dict(units),
    }
    return validate_event(event)


def serialize_event(event: Mapping[str, Any]) -> bytes:
    """Validate and serialize an event as deterministic RFC 8785 bytes."""
    return canonical_json_bytes(validate_event(event))


def validate_event_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Strictly decode, parse, and validate canonical event bytes."""
    return validate_event(strict_json_loads(raw_bytes))


def kafka_message_key(event: Mapping[str, Any]) -> bytes:
    """Return the UTF-8 logical event ID Kafka key."""
    validated = validate_event(event)
    return validated["logical_event_id"].encode("utf-8")


def kafka_message_value(event: Mapping[str, Any]) -> bytes:
    """Return the deterministic Kafka value bytes."""
    return serialize_event(event)


def topic_for_source(source_type: str) -> str:
    """Map an approved source enum to its Kafka topic."""
    try:
        return TOPIC_BY_SOURCE[source_type]
    except KeyError as exc:
        raise EventContractError(f"unknown source_type: {source_type}") from exc
