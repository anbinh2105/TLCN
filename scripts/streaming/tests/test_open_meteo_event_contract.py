"""Offline acceptance tests for the S5.2B Open-Meteo event contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from streaming.producer.open_meteo import event_contract as ec


FETCH_A = "123e4567-e89b-42d3-a456-426614174000"
FETCH_B = "123e4567-e89b-42d3-a456-426614174001"
FETCH_C = "123e4567-e89b-42d3-a456-426614174002"
FETCH_NOT_V4 = "123e4567-e89b-12d3-a456-426614174000"
FETCHED = "2026-12-06T02:00:00.000Z"
PUBLISHED = "2026-12-06T02:01:00.000Z"
MODEL_RUN = "2026-12-06T00:00:00.000Z"


def event_for(source: str, fetch_id: str = FETCH_A, **overrides):
    if source == "WEATHER":
        values = {
            "source_type": source,
            "event_time": "2026-12-06T01:00:00.000Z",
            "model_date": None,
            "payload": {"temperature": 28.5, "humidity": None, "pressure": 1008.2, "wind_speed": 2.5, "wind_direction": 180.0},
            "units": {"temperature": "°C", "humidity": "%", "pressure": "hPa", "wind_speed": "m/s", "wind_direction": "°"},
        }
    elif source == "RAINFALL":
        values = {
            "source_type": source,
            "event_time": "2026-12-06T01:00:00.000Z",
            "model_date": None,
            "payload": {"rain": 5.2},
            "units": {"rain": "mm"},
        }
    else:
        values = {
            "source_type": source,
            "event_time": "2026-12-06T00:00:00.000Z",
            "model_date": "2026-12-06",
            "payload": {"river_discharge": 6500.0},
            "units": {"river_discharge": "m³/s"},
        }
    values.update({"fetch_id": fetch_id, "fetched_at": FETCHED, "published_at": PUBLISHED, "grid_latitude": 10.03, "grid_longitude": 105.77, "model_run_time": MODEL_RUN})
    values.update(overrides)
    return ec.build_event(**values)


def test_ec_t01_exact_envelope():
    event = event_for("WEATHER")
    assert len(event) == 25
    assert set(event) == set(ec.EVENT_FIELDS)
    for field in ec.EVENT_FIELDS:
        assert field in event
    with pytest.raises(ec.EventContractError):
        ec.validate_event({k: v for k, v in event.items() if k != "model_date"})
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event, "unknown": 1})
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event, "schema_version": True})
    with pytest.raises(ec.EventContractError):
        ec.validate_event([])


def test_ec_t02_weather_contract():
    event = event_for("WEATHER")
    assert set(event["payload"]) == {"temperature", "humidity", "pressure", "wind_speed", "wind_direction"}
    assert event["units"] == ec.EXPECTED_UNITS["WEATHER"]
    assert event["model_date"] is None and event["requested_model"] == "auto"
    for bad in ({"humidity": "%"}, {"temperature": "°F", "humidity": "%", "pressure": "hPa", "wind_speed": "m/s", "wind_direction": "°"}):
        with pytest.raises(ec.EventContractError):
            ec.validate_event({**event, "units": bad})


def test_ec_t03_rainfall_contract():
    for value in (0, 5.2, None):
        event = event_for("RAINFALL", payload={"rain": value})
        assert event["payload"]["rain"] == value
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event_for("RAINFALL"), "payload": {"precipitation": 5.2}})


def test_ec_t04_river_discharge_contract():
    event = event_for("RIVER_DISCHARGE")
    assert event["source_granularity"] == "DAILY"
    assert event["source_timezone"] == "GMT"
    assert event["requested_model"] is None
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event, "event_time": "2026-12-06T01:00:00.000Z"})
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event, "units": {"river_discharge": "m3/s"}})


def test_ec_t05_strict_json_and_utf8():
    bad_inputs = [b"{", b"\xff", '{"a":1,"a":2}', '{"a": NaN}', '{"a":1} trailing', '"\ud800"']
    for raw in bad_inputs:
        with pytest.raises(ec.EventContractError):
            ec.strict_json_loads(raw)
    nested_duplicate = b'{"payload":{"a":1,"a":2}}'
    with pytest.raises(ec.EventContractError):
        ec.strict_json_loads(nested_duplicate)
    with pytest.raises(ec.EventContractError):
        ec.validate_event_bytes(b"[1]")


def test_ec_t06_numeric_and_structural_validation():
    event = event_for("RAINFALL")
    for value in (float("nan"), float("inf"), -float("inf"), "5.2", True, [], {"x": 1}, 9007199254740992):
        with pytest.raises(ec.EventContractError):
            ec.validate_event({**event, "payload": {"rain": value}})
    assert event_for("RAINFALL", payload={"rain": -1})["payload"]["rain"] == -1
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event, "grid_latitude": True})


def test_ec_t07_nullability():
    assert event_for("WEATHER", model_run_time=None)["model_run_time"] is None
    assert event_for("RAINFALL", payload={"rain": None})["payload"]["rain"] is None
    assert event_for("RIVER_DISCHARGE", model_run_time=None)["model_run_time"] is None
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event_for("WEATHER"), "provider": None})


def test_ec_t08_temporal_semantics():
    assert event_for("WEATHER")["event_time"].endswith(".000Z")
    assert event_for("RIVER_DISCHARGE")["event_time"] == "2026-12-06T00:00:00.000Z"
    for value in ("2026-12-06T01:00:00Z", "2026-12-06T01:00:00.00Z", "2026-02-30T01:00:00.000Z"):
        with pytest.raises(ec.EventContractError):
            ec.validate_event({**event_for("WEATHER"), "event_time": value})
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event_for("WEATHER"), "published_at": "2026-12-06T01:00:00.000Z"})


def test_ec_t09_application_golden_vectors():
    vectors = {
        "WEATHER": {"logical": "7f476251eae2d326e85a1f78eca8e91635d5efaa588f044c0f1404e8aed97a45", "payload": "fa618135b82ae8d1f5cfe59994bca9a43e709423b4394c8464cc1a47af794848", "event": "5db94e24a1fe2edcb0ea6699c3a91ece2d356eb40c3ed7c7c7b8ed382f0b7a11"},
        "RAINFALL": {"logical": "8413edcf3b2926aa153bc67fca0234b03accfad4cbd1c517ba62f7d4c3fdff71", "payload": "5004bd9e43be48cacad1871c96aef4b162ae727d3ddcdea7f5d3ef9a725795f2", "event": "bde3bd64651db23bad920c26618154c261e0c94d8a46c8804703f16c222e0233"},
        "RIVER_DISCHARGE": {"logical": "8b67834469253d0777d028f36f6e10de15e3d2967132d3c55275048203d1d064", "payload": "5df0b455913d49343c215080fd5a8649327cda33d381634b8f25e768ffe36bad", "event": "52152ba04f0f2e87b2498360aa81dd05bc005ecfbf4cf7c4d01011a46e65232c"},
    }
    for value in vectors.values():
        assert all(len(item) == 64 for item in value.values())
    assert ec.compute_logical_event_id("OPEN_METEO", "WEATHER", "FORECAST", "HOURLY", "CAN_THO_URBAN_CENTER", "2026-12-06T01:00:00.000Z") == vectors["WEATHER"]["logical"]
    assert ec.compute_logical_event_id("OPEN_METEO", "RAINFALL", "FORECAST", "HOURLY", "CAN_THO_URBAN_CENTER", "2026-12-06T01:00:00.000Z") == vectors["RAINFALL"]["logical"]
    assert ec.compute_logical_event_id("OPEN_METEO", "RIVER_DISCHARGE", "FORECAST", "DAILY", "CAN_THO_URBAN_CENTER", "2026-12-06") == vectors["RIVER_DISCHARGE"]["logical"]
    for source in vectors:
        event = event_for(source)
        assert event["payload_hash"] == vectors[source]["payload"]
        assert event["event_id"] == vectors[source]["event"]


def test_ec_t10_logical_identity():
    a = event_for("WEATHER", FETCH_A)
    b = event_for("WEATHER", FETCH_B)
    assert a["logical_event_id"] == b["logical_event_id"]
    assert a["event_id"] != b["event_id"]
    assert a["logical_event_id"] != event_for("RAINFALL", FETCH_A)["logical_event_id"]
    assert a["logical_event_id"] != event_for("WEATHER", FETCH_A, event_time="2026-12-06T02:00:00.000Z")["logical_event_id"]


def test_ec_t11_payload_hash():
    event = event_for("RAINFALL")
    assert event["payload_hash"] == event_for("RAINFALL", FETCH_B)["payload_hash"]
    assert event["payload_hash"] != event_for("RAINFALL", payload={"rain": 0})["payload_hash"]
    assert event["payload_hash"] != event_for("RAINFALL", grid_latitude=10.04)["payload_hash"]
    assert event["payload_hash"] == event_for("RAINFALL", fetched_at="2026-12-07T01:00:00.000Z", published_at="2026-12-07T01:01:00.000Z")["payload_hash"]


def test_ec_t12_event_identity_and_integrity():
    event = event_for("WEATHER")
    assert ec.validate_event(event) == event
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event, "logical_event_id": "0" * 64})
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event, "fetch_id": FETCH_NOT_V4})
    with pytest.raises(ec.EventContractError):
        ec.validate_event({**event, "payload_hash": "A" * 64})


def test_ec_t13_retry_identity_preservation():
    event = event_for("WEATHER")
    first = ec.serialize_event(event)
    reordered = {key: event[key] for key in reversed(list(event))}
    assert first == ec.serialize_event(reordered)
    assert event["fetch_id"] == FETCH_A
    assert ec.kafka_message_key(event) == event["logical_event_id"].encode()
    assert ec.kafka_message_value(event) == first
    assert ec.validate_event_bytes(first) == event


def test_ec_t14_new_fetch_unchanged_content():
    a = event_for("RAINFALL", FETCH_A)
    b = event_for("RAINFALL", FETCH_B)
    assert a["logical_event_id"] == b["logical_event_id"]
    assert a["payload_hash"] == b["payload_hash"]
    assert a["event_id"] != b["event_id"]


def test_ec_t15_a_b_a_revision_semantics():
    a1 = event_for("RAINFALL", FETCH_A, payload={"rain": 1.0})
    b = event_for("RAINFALL", FETCH_B, payload={"rain": 5.0})
    a2 = event_for("RAINFALL", FETCH_C, payload={"rain": 1.0})
    assert len({a1["logical_event_id"], b["logical_event_id"], a2["logical_event_id"]}) == 1
    assert len({a1["payload_hash"], b["payload_hash"], a2["payload_hash"]}) == 2
    assert len({a1["event_id"], b["event_id"], a2["event_id"]}) == 3
    assert a1["payload_hash"] == a2["payload_hash"]
    assert a1["event_id"] != a2["event_id"]


def test_ec_t16_isolation_and_configuration_consistency():
    config_path = Path(__file__).parents[3] / "config" / "open_meteo_streaming.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["schema_version"] == 1
    assert config["location"]["location_id"] == ec.LOCATION_ID
    assert config["kafka"]["topics"] == {"weather": ec.TOPIC_BY_SOURCE["WEATHER"], "rainfall": ec.TOPIC_BY_SOURCE["RAINFALL"], "river_discharge": ec.TOPIC_BY_SOURCE["RIVER_DISCHARGE"]}
    assert config["forecast"]["parameters"]["hourly"][-1] == "rain"
    assert config["forecast"]["parameters"]["models"] == "best_match"
    assert config["flood"]["parameters"]["timezone"] == "GMT"
    requirements = (Path(__file__).parents[3] / "streaming" / "producer" / "open_meteo" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert requirements == ["requests==2.34.2", "kafka-python==3.0.11", "PyYAML==6.0.3", "rfc8785==0.1.4"]
    assert ec.topic_for_source("WEATHER") == "hydrology.weather.raw"
    with pytest.raises(ec.EventContractError):
        ec.topic_for_source("WATER_LEVEL")


def test_rl1_t07_t08_legacy_and_corrected_selectors_are_validated():
    legacy = event_for("WEATHER", requested_model="auto")
    corrected = event_for("WEATHER", requested_model="best_match")
    assert ec.validate_event(legacy)["requested_model"] == "auto"
    assert ec.validate_event(corrected)["requested_model"] == "best_match"
    for value in ("", None, True, 1, [], {}, " BEST_MATCH ", "BEST_MATCH", "other"):
        with pytest.raises(ec.EventContractError):
            event_for("RAINFALL", requested_model=value)


def test_rl1_t09_selector_change_preserves_logical_identity_but_changes_payload_identity():
    legacy = event_for("WEATHER", fetch_id=FETCH_B, requested_model="auto")
    corrected = event_for("WEATHER", fetch_id=FETCH_B, requested_model="best_match")
    assert legacy["logical_event_id"] == corrected["logical_event_id"]
    assert ec.kafka_message_key(legacy) == ec.kafka_message_key(corrected)
    assert legacy["requested_model"] != corrected["requested_model"]
    assert legacy["payload_hash"] != corrected["payload_hash"]
    assert legacy["event_id"] != corrected["event_id"]
    assert ec.validate_event(corrected) == corrected
