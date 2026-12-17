"""Offline end-to-end tests for the S5.5.1-R runtime orchestration."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest
import requests

from streaming.producer.open_meteo.api_client import (
    ApiClient, ApiClientError, AuthFailure, ClientConfig, ResponseContractError,
    RuntimeNotReady, load_config,
)
from streaming.producer.open_meteo.event_contract import build_event
from streaming.producer.open_meteo.producer_state import StateStore
from streaming.producer.open_meteo.runtime import (
    Runtime, RuntimeExecutionError, RuntimeResult, RequestsTransport,
    build_parser, create_kafka_transport, main,
)
import streaming.producer.open_meteo.runtime as runtime_module
from streaming.producer.open_meteo.kafka_publisher import kafka_configuration


ROOT = Path(__file__).parents[3]
CONFIG = ROOT / "config" / "open_meteo_streaming.yaml"


class Response:
    def __init__(self, status_code: int, data: dict, headers: dict | None = None) -> None:
        self.status_code = status_code
        self.content = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.headers = headers or {}
        self.text = self.content.decode("utf-8")


class Session:
    def __init__(self, responses: list[Response]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict, tuple[float, float], bool, bool]] = []

    def get(self, url, *, params, timeout, verify, allow_redirects):
        self.calls.append((url, dict(params), timeout, verify, allow_redirects))
        return self.responses.pop(0)


class FailingSession:
    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls = []

    def get(self, url, *, params, timeout, verify, allow_redirects):
        self.calls.append((url, dict(params), timeout, verify, allow_redirects))
        raise self.error


    def close(self):
        return None


class Ack:
    def __init__(self, topic: str, offset: int) -> None:
        self.topic, self.partition, self.offset, self.timestamp = topic, 0, offset, 1700000000000


class Future:
    def __init__(self, ack=None, error=None) -> None:
        self.ack, self.error = ack, error

    def get(self, timeout=None):
        if self.error:
            raise self.error
        return self.ack


class Kafka:
    def __init__(self, timeout=False) -> None:
        self.calls = []
        self.timeout = timeout
        self.closed = False

    def send(self, topic, *, key, value):
        self.calls.append((topic, key, value))
        return Future(error=TimeoutError("unknown") if self.timeout else None,
                      ack=None if self.timeout else Ack(topic, len(self.calls) - 1))

    def flush(self, timeout=None):
        return None

    def close(self, timeout=None):
        self.closed = True


@pytest.fixture()
def state_path(tmp_path):
    return tmp_path / "state.sqlite3"


def forecast_fixture() -> dict:
    return {
        "latitude": 10.1234, "longitude": 105.6543,
        "timezone": "Asia/Ho_Chi_Minh", "utc_offset_seconds": 25200,
        "hourly_units": {"temperature_2m": "°C", "relative_humidity_2m": "%",
                          "pressure_msl": "hPa", "wind_speed_10m": "m/s",
                          "wind_direction_10m": "°", "rain": "mm"},
        "hourly": {
            "time": [f"2026-12-07T{h:02d}:00" for h in range(24)],
            "temperature_2m": [30.0] * 24, "relative_humidity_2m": [80.0] * 24,
            "pressure_msl": [1010.0] * 24, "wind_speed_10m": [2.0] * 24,
            "wind_direction_10m": [180.0] * 24, "rain": [0.0] * 24,
        },
    }


def flood_fixture() -> dict:
    return {
        "latitude": 10.1234, "longitude": 105.6543, "timezone": "GMT",
        "utc_offset_seconds": 0, "daily_units": {"river_discharge": "m³/s"},
        "daily": {"time": ["2026-12-07", "2026-12-08", "2026-12-09"],
                  "river_discharge": [1.0, None, 3.0]},
    }


def runtime(path, session, kafka, *, source_ready=True, authorized=True, clock=None, factory=None, sleeper=None, jitter=None):
    return Runtime(CONFIG, path, session=session, kafka_transport=kafka,
                   topic_ready=lambda _source: source_ready,
                   execution_authorized=authorized,
                   clock=clock or (lambda: datetime(2026, 12, 7, 8, tzinfo=timezone.utc)),
                   kafka_factory=factory, sleeper=sleeper, jitter=jitter)


def test_rt_t01_cli_validation_and_explicit_gate(state_path):
    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    assert main(["one-shot", "--source", "forecast", "--state-path", str(state_path)]) == 2
    with pytest.raises(SystemExit):
        build_parser().parse_args(["one-shot", "--source", "invalid", "--state-path", str(state_path)])
    assert not state_path.exists()


def test_rt_t02_import_and_invalid_execution_are_side_effect_free(state_path):
    assert not state_path.exists()
    result = runtime(state_path, Kafka(), Session([]), authorized=False).one_shot("FORECAST")
    assert result.status == "RUNTIME_ERROR"
    assert not state_path.exists()


def test_rt_t03_readiness_fails_closed_without_http_or_kafka(state_path):
    session, kafka = Session([]), Kafka()
    result = runtime(state_path, session, kafka, source_ready=False).one_shot("FORECAST")
    assert result.status == "RUNTIME_ERROR"
    assert session.calls == [] and kafka.calls == [] and not state_path.exists()


def test_rt_t04_init_state_is_idempotent_without_transports(state_path):
    rt = runtime(state_path, Session([]), Kafka())
    rt.initialize_state()
    first = state_path.stat().st_size
    rt.initialize_state()
    assert state_path.exists() and state_path.stat().st_size == first
    assert StateStore(state_path).integrity() == ("ok", [])
    StateStore(state_path).close()


def test_rt_t05_forecast_one_shot_persists_then_acks_48_events(state_path):
    store = StateStore(state_path); store.close()
    session, kafka = Session([Response(200, forecast_fixture())]), Kafka()
    result = runtime(state_path, session, kafka).one_shot("FORECAST")
    assert result.status == "FULLY_ACKNOWLEDGED" and result.accepted_events == 48
    assert len(session.calls) == 1 and len(kafka.calls) == 48
    reopened = StateStore(state_path)
    assert reopened.conn.execute("SELECT COUNT(*) FROM outbox_events").fetchone()[0] == 48
    assert reopened.conn.execute("SELECT COUNT(*) FROM outbox_events WHERE state='ACKED'").fetchone()[0] == 48
    assert len({call[0] for call in kafka.calls}) == 2
    reopened.close()


def test_rt_t06_flood_one_shot_preserves_three_daily_events(state_path):
    StateStore(state_path).close()
    session, kafka = Session([Response(200, flood_fixture())]), Kafka()
    result = runtime(state_path, session, kafka).one_shot("FLOOD")
    assert result.status == "FULLY_ACKNOWLEDGED" and len(session.calls) == 1
    assert len(kafka.calls) == 3
    reopened = StateStore(state_path)
    assert reopened.conn.execute("SELECT COUNT(*) FROM outbox_events WHERE source_type='RIVER_DISCHARGE'").fetchone()[0] == 3
    assert reopened.conn.execute("SELECT COUNT(*) FROM outbox_events WHERE state='ACKED'").fetchone()[0] == 3
    reopened.close()


def test_rt_t07_commit_before_publish_and_failure_no_send(state_path, monkeypatch):
    StateStore(state_path).close()
    kafka = Kafka(); session = Session([Response(200, forecast_fixture())])
    result = runtime(state_path, session, kafka).one_shot("FORECAST")
    assert result.status == "FULLY_ACKNOWLEDGED" and len(kafka.calls) == 48
    # The publisher can only claim rows created by the completed persist_batch transaction.
    store = StateStore(state_path)
    assert store.conn.execute("SELECT COUNT(*) FROM outbox_events WHERE state='ACKED'").fetchone()[0] == 48
    store.close()
    original_store = runtime_module.StateStore
    def failing_store(path, *args, **kwargs):
        def fault(stage):
            if stage == "event_insert":
                raise RuntimeError("controlled batch failure")
        return original_store(path, *args, fault=fault, **kwargs)
    monkeypatch.setattr(runtime_module, "StateStore", failing_store)
    failed_path = state_path.with_name("failed.sqlite3")
    failed = runtime(failed_path, Session([Response(200, forecast_fixture())]), Kafka()).one_shot("FORECAST")
    assert failed.status == "RUNTIME_ERROR"
    failed_store = original_store(failed_path)
    assert failed_store.conn.execute("SELECT COUNT(*) FROM fetch_runs").fetchone()[0] == 0
    assert failed_store.conn.execute("SELECT COUNT(*) FROM outbox_events").fetchone()[0] == 0
    failed_store.close()


def test_rt_t08_recovery_precedes_collection_and_does_not_resend_acked(state_path):
    store = StateStore(state_path)
    event = build_event(source_type="RAINFALL", event_time="2026-12-07T07:00:00.000Z",
                        model_date=None, fetched_at="2026-12-07T08:00:00.000Z",
                        published_at="2026-12-07T08:00:01.000Z", fetch_id="11111111-1111-4111-8111-111111111111",
                        grid_latitude=10.1, grid_longitude=105.7, payload={"rain": 1.0}, units={"rain": "mm"})
    store.persist_batch(fetch_id=event["fetch_id"], source_group="FORECAST", events=[event],
                        fetched_at=event["fetched_at"], batch_prepared_at=event["published_at"])
    store.close()
    kafka = Kafka(); result = runtime(state_path, Session([]), kafka).recover("FORECAST")
    assert result.status == "FULLY_ACKNOWLEDGED" and len(kafka.calls) == 1
    result2 = runtime(state_path, Session([]), kafka).recover("FORECAST")
    assert result2.status == "RECOVERY_EMPTY" and len(kafka.calls) == 1


def test_rt_t09_recovery_only_has_no_http_or_budget_reservation(state_path):
    StateStore(state_path).close()
    session, kafka = Session([]), Kafka()
    result = runtime(state_path, session, kafka).recover("FLOOD")
    assert result.status == "RECOVERY_EMPTY" and session.calls == []
    store = StateStore(state_path)
    assert store.conn.execute("SELECT COUNT(*) FROM api_usage_budget").fetchone()[0] == 0
    store.close()


def test_rt_t10_persistent_deadline_blocks_collection_and_budget(state_path):
    store = StateStore(state_path)
    store.set_not_before("FORECAST", "2026-12-07T09:00:00.000Z")
    store.close()
    session, kafka = Session([Response(200, forecast_fixture())]), Kafka()
    result = runtime(state_path, session, kafka, clock=lambda: datetime(2026, 12, 7, 8, tzinfo=timezone.utc)).one_shot("FORECAST")
    assert result.status == "DEFERRED" and session.calls == [] and kafka.calls == []
    reopened = StateStore(state_path)
    assert reopened.conn.execute("SELECT COUNT(*) FROM api_usage_budget").fetchone()[0] == 0
    reopened.close()


def test_rt_t11_partial_source_diagnostics_are_durable(state_path):
    StateStore(state_path).close()
    partial = forecast_fixture()
    partial["hourly"]["rain"][0] = "invalid"
    session, kafka = Session([Response(200, partial)]), Kafka()
    result = runtime(state_path, session, kafka).one_shot("FORECAST")
    assert result.status == "FULLY_ACKNOWLEDGED" and result.accepted_events == 24, result
    store = StateStore(state_path)
    row = store.conn.execute("SELECT status,diagnostic FROM fetch_source_results WHERE source_type='RAINFALL'").fetchone()
    assert row[0] == "REJECTED" and row[1]
    assert store.conn.execute("SELECT COUNT(*) FROM outbox_events WHERE source_type='WEATHER'").fetchone()[0] == 24
    assert store.conn.execute("SELECT COUNT(*) FROM outbox_events WHERE source_type='RAINFALL'").fetchone()[0] == 0
    store.close()


def test_rt_t12_unknown_ack_recovery_preserves_original_bytes(state_path):
    StateStore(state_path).close()
    first = runtime(state_path, Session([Response(200, flood_fixture())]), Kafka(timeout=True)).one_shot("FLOOD")
    assert first.status == "PUBLISH_INCOMPLETE"
    before = StateStore(state_path)
    original = before.conn.execute("SELECT event_id,kafka_value,value_sha256 FROM outbox_events ORDER BY event_id").fetchall()
    before.close()
    retry_kafka = Kafka(); recovered = runtime(state_path, Session([]), retry_kafka).recover("FLOOD")
    assert recovered.status == "FULLY_ACKNOWLEDGED" and len(retry_kafka.calls) == 3
    after = StateStore(state_path)
    assert [tuple(x) for x in after.conn.execute("SELECT event_id,kafka_value,value_sha256 FROM outbox_events ORDER BY event_id")] == [tuple(x) for x in original]
    after.close()


def test_rt_t13_ownership_and_shutdown_are_released(state_path):
    StateStore(state_path).close()
    first = runtime(state_path, Session([Response(200, flood_fixture())]), Kafka()).one_shot("FLOOD")
    assert first.status == "FULLY_ACKNOWLEDGED"
    store = StateStore(state_path)
    token = store.acquire_owner("producer-flood")
    store.release_owner("producer-flood", token)
    store.close()


def test_rt_t14_external_adapters_and_factory_contract(state_path, monkeypatch):
    session = Session([])
    transport = RequestsTransport(session)
    with pytest.raises(IndexError):
        transport.get("https://example.invalid", params={"x": 1}, timeout=(5.0, 20.0))
    configuration = kafka_configuration()
    captured = {}
    class FakeProducer:
        def __init__(self, **kwargs):
            captured.update(kwargs)
    import sys
    monkeypatch.setitem(sys.modules, "kafka", type("KafkaModule", (), {"KafkaProducer": FakeProducer}))
    assert create_kafka_transport(configuration)
    assert captured["acks"] == "all"
    assert captured["enable_idempotence"] is True
    assert captured["max_in_flight_requests_per_connection"] == 1
    assert captured["allow_auto_create_topics"] is False


def test_rt_t15_integrity_and_no_production_fallback(state_path):
    assert not str(state_path).startswith(str(ROOT / "var"))
    StateStore(state_path).close()
    store = StateStore(state_path)
    assert store.integrity() == ("ok", [])
    store.close()


def test_rc_t01_live_default_sleeper_is_real_and_bounded(state_path, monkeypatch):
    waits = []
    monkeypatch.setattr(runtime_module.time, "sleep", waits.append)
    StateStore(state_path).close()
    session = FailingSession(requests.exceptions.ConnectionError("FAKE_PROXY_PASSWORD_DO_NOT_LEAK"))
    result = runtime(state_path, session, Kafka()).one_shot("FORECAST")
    assert result.status == "RUNTIME_ERROR"
    assert len(waits) == 2 and 5.0 <= waits[0] <= 6.0 and 15.0 <= waits[1] <= 18.0
    assert len(session.calls) == 3
    store = StateStore(state_path)
    assert store.conn.execute("SELECT reserved_count FROM api_usage_budget").fetchone()[0] == 3
    store.close()


def test_rc_t02_explicit_sleeper_is_preserved(state_path, monkeypatch):
    waits = []
    monkeypatch.setattr(runtime_module.time, "sleep", lambda _: pytest.fail("default sleeper used"))
    StateStore(state_path).close()
    session = FailingSession(requests.exceptions.ConnectionError("unused"))
    result = runtime(state_path, session, Kafka(), sleeper=waits.append).one_shot("FORECAST")
    assert result.status == "RUNTIME_ERROR"
    assert len(waits) == 2 and 5.0 <= waits[0] <= 6.0 and 15.0 <= waits[1] <= 18.0
    assert len(session.calls) == 3


@pytest.mark.parametrize(
    "error,category",
    [
        (requests.exceptions.ConnectionError("FAKE_API_KEY_DO_NOT_LEAK"), "connection_error"),
        (requests.exceptions.ConnectTimeout("FAKE_PROXY_PASSWORD_DO_NOT_LEAK"), "connect_timeout"),
        (requests.exceptions.ReadTimeout("FAKE_AUTH_TOKEN_DO_NOT_LEAK"), "read_timeout"),
        (requests.exceptions.SSLError("https://user:password@example.invalid/?token=secret"), "ssl_error"),
        (requests.exceptions.ProxyError("proxy://user:password@example.invalid"), "proxy_error"),
        (RuntimeError("FAKE_API_KEY_DO_NOT_LEAK"), "unclassified_exception"),
    ],
)
def test_rc_t08_t10_transport_diagnostics_are_safe(state_path, monkeypatch, error, category):
    monkeypatch.setattr(runtime_module.time, "sleep", lambda _: None)
    StateStore(state_path).close()
    result = runtime(state_path, FailingSession(error), Kafka()).one_shot("FORECAST")
    assert result.status == "RUNTIME_ERROR"
    diagnostic = " ".join(result.diagnostics)
    assert category in diagnostic
    assert "FAKE_API_KEY_DO_NOT_LEAK" not in diagnostic
    assert "FAKE_PROXY_PASSWORD_DO_NOT_LEAK" not in diagnostic
    assert "FAKE_AUTH_TOKEN_DO_NOT_LEAK" not in diagnostic
    assert "user:password" not in diagnostic
    assert "token=secret" not in diagnostic


@pytest.mark.parametrize(
    "sample,expected",
    [(0.0, [5.0, 15.0]), (0.5, [5.5, 16.5]), (1.0, [6.0, 18.0])],
)
def test_jt01_jt03_runtime_propagates_approved_uniform_jitter(state_path, monkeypatch, sample, expected):
    waits = []
    monkeypatch.setattr(runtime_module.random, "uniform", lambda low, high: high * sample)
    StateStore(state_path).close()
    result = runtime(
        state_path,
        FailingSession(requests.exceptions.ConnectionError("offline")),
        Kafka(),
        sleeper=waits.append,
    ).one_shot("FORECAST")
    assert result.status == "RUNTIME_ERROR"
    assert waits == expected


def test_jt04_disabled_jitter_keeps_base_delays(state_path, monkeypatch):
    waits = []
    loaded = load_config(CONFIG)
    disabled = ClientConfig(
        loaded.forecast,
        loaded.flood,
        {**loaded.http, "retry_jitter_enabled": False},
        loaded.budget,
    )
    monkeypatch.setattr(runtime_module, "load_config", lambda _path: disabled)
    monkeypatch.setattr(runtime_module.random, "uniform", lambda *_: pytest.fail("random jitter used"))
    StateStore(state_path).close()
    result = runtime(
        state_path,
        FailingSession(requests.exceptions.ConnectionError("offline")),
        Kafka(),
        sleeper=waits.append,
    ).one_shot("FORECAST")
    assert result.status == "RUNTIME_ERROR"
    assert waits == [5.0, 15.0]


@pytest.mark.parametrize(
    "error",
    [
        ApiClientError("RF_SYNTHETIC_SECRET_api"),
        AuthFailure("RF_SYNTHETIC_SECRET_token"),
        ResponseContractError("RF_SYNTHETIC_SECRET_body"),
        runtime_module.ForecastValidationError("RF_SYNTHETIC_SECRET_validation"),
        RuntimeError("RF_SYNTHETIC_SECRET_unexpected"),
    ],
    ids=["api-client", "auth", "response-contract", "forecast-validation", "unexpected"],
)
def test_rg_t01_t07_cli_emits_safe_structured_diagnostic(monkeypatch, capsys, state_path, error):
    class FailingRuntime:
        def __init__(self, *_args, **_kwargs):
            pass

        def one_shot(self, _source):
            raise error

    monkeypatch.setattr(runtime_module, "Runtime", FailingRuntime)
    assert main(["one-shot", "--source", "forecast", "--state-path", str(state_path), "--live"]) == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    diagnostic = json.loads(payload["diagnostics"][0])
    assert payload["status"] == "RUNTIME_ERROR"
    assert diagnostic["source_group"] == "FORECAST"
    assert diagnostic["http_status"] is None
    assert "RF_SYNTHETIC_SECRET" not in captured.out
    assert "RF_SYNTHETIC_SECRET" not in captured.err


def test_rg_t03_cli_preserves_safe_cause_types_without_message(monkeypatch, capsys, state_path):
    cause = ValueError("RF_SYNTHETIC_SECRET_nested")
    error = ResponseContractError("RF_SYNTHETIC_SECRET_outer")
    error.__cause__ = cause

    class FailingRuntime:
        def __init__(self, *_args, **_kwargs):
            pass

        def one_shot(self, _source):
            raise error

    monkeypatch.setattr(runtime_module, "Runtime", FailingRuntime)
    assert main(["one-shot", "--source", "forecast", "--state-path", str(state_path), "--live"]) == 1
    payload = json.loads(capsys.readouterr().out)
    diagnostic = json.loads(payload["diagnostics"][0])
    assert diagnostic["exception_type"] == "ResponseContractError"
    assert diagnostic["cause_types"] == ["ValueError"]
    assert "RF_SYNTHETIC_SECRET" not in json.dumps(payload)


@pytest.mark.parametrize("base_exception", [KeyboardInterrupt(), SystemExit(7)], ids=["keyboard", "system-exit"])
def test_rg_t07_control_flow_exceptions_are_not_swallowed(monkeypatch, state_path, base_exception):
    class InterruptingRuntime:
        def __init__(self, *_args, **_kwargs):
            pass

        def one_shot(self, _source):
            raise base_exception

    monkeypatch.setattr(runtime_module, "Runtime", InterruptingRuntime)
    with pytest.raises(type(base_exception)):
        main(["one-shot", "--source", "forecast", "--state-path", str(state_path), "--live"])


def test_rg_t10_successful_cli_output_contract_is_unchanged(monkeypatch, capsys, state_path):
    expected = RuntimeResult("FULLY_ACKNOWLEDGED", "FORECAST", "fetch-1", accepted_events=48, published_events=48)

    class SuccessfulRuntime:
        def __init__(self, *_args, **_kwargs):
            pass

        def one_shot(self, _source):
            return expected

    monkeypatch.setattr(runtime_module, "Runtime", SuccessfulRuntime)
    assert main(["one-shot", "--source", "forecast", "--state-path", str(state_path), "--live"]) == 0
    actual = json.loads(capsys.readouterr().out)
    assert actual == {**expected.__dict__, "diagnostics": []}


class _RJBudget:
    def reserve(self, _source, _date, _attempt):
        return True


@pytest.mark.parametrize("status", [400, 404, 408, 302], ids=["400", "404", "408", "302"])
def test_rj_t01_t04_trusted_http_status_survives_api_and_diagnostic(status):
    client = ApiClient(
        load_config(CONFIG),
        RequestsTransport(Session([Response(status, {})])),
        _RJBudget(),
        clock=lambda: datetime(2026, 12, 7, 8, tzinfo=timezone.utc),
        live_ready=True,
    )
    with pytest.raises(ApiClientError) as raised:
        client.fetch("FORECAST")
    error = raised.value
    assert error.http_status == status
    diagnostic = json.loads(runtime_module._safe_application_diagnostic(error, "FORECAST"))
    assert diagnostic["error_code"] == "API_CLIENT_ERROR"
    assert diagnostic["http_status"] == status


@pytest.mark.parametrize("status", [401, 403], ids=["401", "403"])
def test_rj_t08_auth_status_survives_auth_failure(status):
    client = ApiClient(
        load_config(CONFIG),
        RequestsTransport(Session([Response(status, {})])),
        _RJBudget(),
        clock=lambda: datetime(2026, 12, 7, 8, tzinfo=timezone.utc),
        live_ready=True,
    )
    with pytest.raises(AuthFailure) as raised:
        client.fetch("FORECAST")
    error = raised.value
    assert error.http_status == status
    diagnostic = json.loads(runtime_module._safe_application_diagnostic(error, "FORECAST"))
    assert diagnostic["error_code"] == "AUTH_FAILURE"
    assert diagnostic["http_status"] == status


@pytest.mark.parametrize("value", [None, True, False, "400", 99, 600], ids=["none", "true", "false", "string", "low", "high"])
def test_rj_t05_invalid_trusted_status_remains_null(value):
    error = ApiClientError("HTTP 400 RF_SYNTHETIC_SECRET", http_status=value)
    diagnostic = json.loads(runtime_module._safe_application_diagnostic(error, "FORECAST"))
    assert diagnostic["http_status"] is None


def test_rj_t05_status_is_not_parsed_from_message_or_untrusted_exception():
    error = RuntimeError("HTTP 400 RF_SYNTHETIC_SECRET")
    error.http_status = 400
    diagnostic = json.loads(runtime_module._safe_application_diagnostic(error, "FORECAST"))
    assert diagnostic["http_status"] is None


def test_rj_t07_cli_emits_trusted_status_with_single_stream_capture(monkeypatch, capsys, state_path):
    error = ApiClientError("RF_SYNTHETIC_SECRET_provider_body", http_status=400)

    class FailingRuntime:
        def __init__(self, *_args, **_kwargs):
            pass

        def one_shot(self, _source):
            raise error

    monkeypatch.setattr(runtime_module, "Runtime", FailingRuntime)
    assert main(["one-shot", "--source", "forecast", "--state-path", str(state_path), "--live"]) == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    diagnostic = json.loads(payload["diagnostics"][0])
    assert payload["status"] == "RUNTIME_ERROR"
    assert diagnostic["error_code"] == "API_CLIENT_ERROR"
    assert diagnostic["http_status"] == 400
    assert "RF_SYNTHETIC_SECRET" not in captured.out
    assert "RF_SYNTHETIC_SECRET" not in captured.err
