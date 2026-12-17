"""Pure shared contract primitives for Open-Meteo streaming events."""

from .event_contract import (
    EVENT_FIELDS,
    EXPECTED_UNITS,
    TOPIC_BY_SOURCE,
    build_event,
    canonical_json_bytes,
    compute_event_id,
    compute_logical_event_id,
    compute_payload_hash,
    generate_fetch_id,
    kafka_message_key,
    kafka_message_value,
    serialize_event,
    strict_json_loads,
    topic_for_source,
    validate_event,
    validate_event_bytes,
)

__all__ = [
    "EVENT_FIELDS",
    "EXPECTED_UNITS",
    "TOPIC_BY_SOURCE",
    "build_event",
    "canonical_json_bytes",
    "compute_event_id",
    "compute_logical_event_id",
    "compute_payload_hash",
    "generate_fetch_id",
    "kafka_message_key",
    "kafka_message_value",
    "serialize_event",
    "strict_json_loads",
    "topic_for_source",
    "validate_event",
    "validate_event_bytes",
]
