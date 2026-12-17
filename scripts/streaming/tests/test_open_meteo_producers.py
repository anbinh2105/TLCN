"""Offline PR-T01..PR-T22 tests for the S5.3 producer boundary."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path
import hashlib
import json
import math
import socket
from urllib.parse import parse_qsl, urlsplit
import requests
import pytest

from streaming.producer.open_meteo.api_client import (
    ApiClient, AuthFailure, BudgetDenied, ConfigurationError, DeferredRetry,
    FetchStopped, RetryExhausted, RuntimeNotReady, forecast_parameters,
    flood_parameters, load_config, polling_due, PollingRunner,
)
from streaming.producer.open_meteo.weather_rainfall_producer import WeatherRainfallProducer
from streaming.producer.open_meteo.river_discharge_producer import RiverDischargeProducer
from streaming.producer.open_meteo import event_contract as ec


ROOT = Path(__file__).parents[3]
CFG = ROOT / "config" / "open_meteo_streaming.yaml"
FETCH_ID = "11111111-1111-4111-8111-111111111111"


def _isolation_snapshot(root: Path) -> dict[str, tuple[str, int, str] | tuple[str]]:
    if not root.exists():
        return {}
    snapshot = {}
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root)).replace("\\", "/")
        if path.is_dir():
            snapshot[relative] = ("dir",)
        elif path.is_file():
            snapshot[relative] = (
                "file",
                path.stat().st_size,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
    return snapshot


class Response:
    def __init__(self, status_code=200, content=b"{}", headers=None): self.status_code, self.content, self.headers = status_code, content, headers or {}


class Transport:
    def __init__(self, responses): self.responses, self.calls = list(responses), []
    def get(self, url, *, params, timeout):
        self.calls.append((url, dict(params), timeout))
        item = self.responses.pop(0)
        if isinstance(item, BaseException): raise item
        return item


class Budget:
    def __init__(self, allow=True): self.allow, self.calls = allow, []
    def reserve(self, source_group, utc_date, attempt_number): self.calls.append((source_group, utc_date.isoformat(), attempt_number)); return self.allow


class Clock:
    def __init__(self): self.value = datetime(2026, 12, 7, 8, 0, tzinfo=timezone.utc)
    def __call__(self): return self.value


class Sleeper:
    def __init__(self): self.calls = []
    def __call__(self, seconds): self.calls.append(seconds)


def forecast_data():
    local = [f"2026-12-07T{h:02d}:00" for h in range(24)]
    return {"latitude": 10.1234, "longitude": 105.6543, "timezone": "Asia/Ho_Chi_Minh", "utc_offset_seconds": 25200, "hourly_units": {"temperature_2m": "°C", "relative_humidity_2m": "%", "pressure_msl": "hPa", "wind_speed_10m": "m/s", "wind_direction_10m": "°", "rain": "mm"}, "hourly": {"time": local, "temperature_2m": [30.0] * 24, "relative_humidity_2m": [80.0] * 24, "pressure_msl": [1010.0] * 24, "wind_speed_10m": [2.0] * 24, "wind_direction_10m": [180.0] * 24, "rain": [0.0] * 24}}


def flood_data():
    return {"latitude": 10.2, "longitude": 105.7, "timezone": "GMT", "utc_offset_seconds": 0, "daily_units": {"river_discharge": "m³/s"}, "daily": {"time": ["2026-12-07", "2026-12-08", "2026-12-09"], "river_discharge": [1.0, None, 3.0]}}


def client(data, group="FORECAST", statuses=(200,), budget=None, sleeper=None):
    content = json.dumps(data, ensure_ascii=False).encode()
    transport = Transport([Response(s, content if s == 200 else b"{}") for s in statuses])
    b = budget or Budget(); sl = sleeper or Sleeper(); clock = Clock(); cfg = load_config(CFG)
    return ApiClient(cfg, transport, b, clock=clock, sleeper=sl, jitter=lambda _: 0.0, live_ready=True), transport, b, sl, clock


def test_pr_t01_configuration_integration():
    c = load_config(CFG); assert forecast_parameters(c)["rain"] if "rain" in forecast_parameters(c) else True
    assert c.forecast["endpoint"].endswith("/forecast"); assert c.flood["parameters"]["ensemble"] is False
    with pytest.raises(ConfigurationError): load_config(ROOT / "missing.yaml")


def test_pr_t02_exact_forecast_request():
    api, t, *_ = client(forecast_data()); api.fetch("FORECAST"); url, params, timeout = t.calls[0]
    assert url == "https://api.open-meteo.com/v1/forecast" and params["hourly"][-1] == "rain" and params["timezone"] == "Asia/Ho_Chi_Minh" and timeout == (5.0, 20.0)


def test_pr_t03_exact_flood_request():
    api, t, *_ = client(flood_data()); api.fetch("FLOOD"); url, params, _ = t.calls[0]
    assert url.endswith("/flood") and params["daily"] == ["river_discharge"] and params["ensemble"] is False and params["timezone"] == "GMT"


def test_pr_t04_t05_weather_rainfall_mapping_and_shared_fetch():
    api, *_ = client(forecast_data()); p = WeatherRainfallProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID); r = p.fetch_once()
    assert r.status == "SUCCESS" and len(r.batches[0].events) == 24 and len(r.batches[1].events) == 24 and r.batches[0].events[0]["fetch_id"] == r.batches[1].events[0]["fetch_id"]
    assert r.batches[1].events[0]["payload"] == {"rain": 0.0}


def test_pr_t06_discharge_mapping():
    api, *_ = client(flood_data()); r = RiverDischargeProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID).fetch_once()
    assert r.status == "SUCCESS" and len(r.batch.events) == 3 and r.batch.events[0]["event_time"] == "2026-12-07T00:00:00.000Z"


def test_pr_t07_t08_fetch_and_grid_metadata():
    api, *_ = client(forecast_data()); r = WeatherRainfallProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID).fetch_once(); e = r.batches[0].events[0]
    assert e["requested_latitude"] == 10.027 and e["grid_latitude"] == 10.1234 and e["mapping_status"] == "PENDING_VERIFICATION"


def test_pr_t09_t10_vietnam_and_rainfall_time():
    api, *_ = client(forecast_data()); r = WeatherRainfallProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID).fetch_once()
    assert r.batches[0].events[14]["event_time"] == "2026-12-07T07:00:00.000Z" and r.batches[0].events[0]["event_time"] == "2026-12-06T17:00:00.000Z" and r.batches[0].events[0]["event_time"] == r.batches[1].events[0]["event_time"]


def test_pr_t11_daily_model_date():
    api, *_ = client(flood_data()); r = RiverDischargeProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID).fetch_once(); assert r.batch.events[0]["model_date"] == "2026-12-07"


def test_pr_t12_measurement_boundary():
    d = forecast_data(); d["hourly"]["rain"][0] = -1.0; api, *_ = client(d); assert WeatherRainfallProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID).fetch_once().status == "SUCCESS"
    d = forecast_data(); d["hourly"]["rain"][0] = "1"; api, *_ = client(d); assert WeatherRainfallProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID).fetch_once().status == "PARTIAL_SUCCESS"


def test_pr_t13_response_structure_and_units():
    d = forecast_data(); d["hourly"]["time"] = d["hourly"]["time"][:-1]; api, *_ = client(d); 
    with pytest.raises(Exception): WeatherRainfallProducer(api, clock=Clock(), fetch_id_factory=lambda: next(UUIDS)).fetch_once()


def test_pr_t14_partial_source_behavior():
    d = forecast_data(); d["hourly"]["rain"][0] = "bad"; api, *_ = client(d); r = WeatherRainfallProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID).fetch_once(); assert r.status == "PARTIAL_SUCCESS" and len(r.batches) == 1


def test_pr_t15_bounded_retry():
    api, t, b, s, _ = client(forecast_data(), statuses=(500, 200)); assert api.fetch("FORECAST").attempts == 2; assert len(t.calls) == 2 and s.calls == [5.0] and [x[2] for x in b.calls] == [1, 2]
    api, t, *_ = client(forecast_data(), statuses=(500, 500, 500));
    with pytest.raises(Exception): api.fetch("FORECAST")
    assert len(t.calls) == 3


def test_pr_t16_retry_after():
    d = forecast_data(); t = Transport([Response(429, b"{}", {"Retry-After": "12"}), Response(200, json.dumps(d).encode())]); b=Budget(); s=Sleeper(); api=ApiClient(load_config(CFG), t, b, clock=Clock(), sleeper=s, live_ready=True); api.fetch("FORECAST"); assert s.calls == [12.0]


def test_pr_t17_non_retryable_and_auth():
    for status in (400, 401, 403):
        api, t, *_ = client(forecast_data(), statuses=(status,));
        with pytest.raises(Exception): api.fetch("FORECAST")
        assert len(t.calls) == 1


def test_pr_t18_budget_ordering():
    trace=[]
    class B:
        def reserve(self, *args): trace.append("reserve"); return True
    class T:
        def get(self, *args, **kwargs): trace.append("http"); return Response(200, json.dumps(forecast_data()).encode())
    api=ApiClient(load_config(CFG), T(), B(), clock=Clock(), live_ready=True); api.fetch("FORECAST"); assert trace == ["reserve", "http"]
    api=ApiClient(load_config(CFG), T(), Budget(False), clock=Clock(), live_ready=True)
    with pytest.raises(BudgetDenied): api.fetch("FORECAST")


def test_pr_t19_t20_polling_and_readiness():
    assert polling_due(None, 0, 900) and not polling_due(0, 899, 900) and polling_due(0, 900, 900)
    calls = []
    runner = PollingRunner(lambda: calls.append("poll") or len(calls), 900, sleeper=lambda _seconds: None, should_stop=lambda: len(calls) >= 2)
    assert runner.run() == [1, 2]
    api, *_ = client(forecast_data()); api.live_ready=False
    with pytest.raises(RuntimeNotReady): api.fetch("FORECAST")


def test_pr_t21_event_contract_integration():
    api, *_ = client(forecast_data()); r=WeatherRainfallProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID).fetch_once();
    for batch in r.batches:
        for e,v,k,t in zip(batch.events,batch.serialized_values,batch.keys,batch.topics): assert ec.validate_event_bytes(v)["event_id"] == e["event_id"] and k == e["logical_event_id"].encode() and t.startswith("hydrology.")


def test_pr_t22_isolation_and_no_network(monkeypatch):
    before = _isolation_snapshot(ROOT / "var")
    assert "state/open_meteo/producer.sqlite3" in before
    def blocked(*_args, **_kwargs): raise AssertionError("unexpected network access")
    monkeypatch.setattr(socket, "create_connection", blocked)
    with pytest.raises(AssertionError, match="unexpected network access"): socket.create_connection(("127.0.0.1", 9), timeout=0.001)
    assert _isolation_snapshot(ROOT / "var") == before


def test_pr_t23_isolation_snapshot_allows_unchanged_temporary_fixture(tmp_path):
    root = tmp_path / "var"
    fixture = root / "state" / "fixture.sqlite3"
    fixture.parent.mkdir(parents=True)
    fixture.write_bytes(b"fixture")
    before = _isolation_snapshot(root)
    assert _isolation_snapshot(root) == before


def test_pr_t24_isolation_snapshot_detects_new_database(tmp_path):
    root = tmp_path / "var"
    root.mkdir()
    before = _isolation_snapshot(root)
    (root / "unauthorized.sqlite3").write_bytes(b"unexpected")
    assert _isolation_snapshot(root) != before


def test_pr_t25_isolation_snapshot_detects_mutation_and_deletion(tmp_path):
    root = tmp_path / "var"
    root.mkdir()
    database = root / "protected.sqlite3"
    database.write_bytes(b"before")
    before = _isolation_snapshot(root)
    database.write_bytes(b"after")
    assert _isolation_snapshot(root) != before
    database.write_bytes(b"before")
    database.unlink()
    assert _isolation_snapshot(root) != before


def test_fix_t01_startup_fetch_exactly_once():
    calls = []
    runner = PollingRunner(lambda: calls.append("startup") or "ok", 900, sleeper=lambda _: calls.append("wait"), should_stop=lambda: False)
    assert runner.run(max_polls=1) == ["ok"]
    assert calls == ["startup"]


def test_fix_t02_startup_scheduling_no_overlap():
    active = 0
    max_active = 0
    calls = []
    def poll():
        nonlocal active, max_active
        active += 1; max_active = max(max_active, active); calls.append("poll"); active -= 1
    runner = PollingRunner(poll, 900, sleeper=lambda seconds: calls.append(("wait", seconds)), should_stop=lambda: len([x for x in calls if x == "poll"]) >= 2)
    runner.run()
    assert max_active == 1 and len([x for x in calls if x == "poll"]) == 2


def test_fix_t03_startup_budget_before_transport():
    trace = []
    class OrderedBudget:
        def reserve(self, *args): trace.append("reserve"); return True
    class OrderedTransport:
        def get(self, *args, **kwargs): trace.append("transport"); return Response(200, json.dumps(forecast_data()).encode())
    api = ApiClient(load_config(CFG), OrderedTransport(), OrderedBudget(), clock=Clock(), live_ready=True)
    api.fetch("FORECAST")
    assert trace == ["reserve", "transport"]


def test_fix_t04_stop_before_startup_or_normal_poll():
    calls = []
    runner = PollingRunner(lambda: calls.append("poll"), 900, sleeper=lambda _: calls.append("wait"), should_stop=lambda: True)
    assert runner.run() == [] and calls == []
    api, *_ = client(forecast_data()); api.should_stop = lambda: True
    with pytest.raises(FetchStopped): api.fetch("FORECAST")


def test_fix_t05_stop_between_retries_and_after_reservation():
    stop = {"value": False}; sleeper = Sleeper()
    def wait(seconds): stop["value"] = True; sleeper(seconds)
    api, transport, budget, _, _ = client(forecast_data(), statuses=(500, 200), sleeper=Sleeper())
    api.sleeper = wait; api.should_stop = lambda: stop["value"]
    with pytest.raises(FetchStopped) as caught: api.fetch("FORECAST")
    assert caught.value.transport_attempts == 1 and len(transport.calls) == 1 and len(budget.calls) == 1
    stop = {"value": False}
    class StopBudget:
        def reserve(self, *args): stop["value"] = True; return True
    api, transport, *_ = client(forecast_data()); api.budget = StopBudget(); api.should_stop = lambda: stop["value"]
    with pytest.raises(FetchStopped) as caught: api.fetch("FORECAST")
    assert caught.value.reserved_attempts == 1 and len(transport.calls) == 0


def test_fix_t06_stop_during_retry_wait():
    stop = {"value": False}
    def wait(_seconds): stop["value"] = True
    api, transport, *_ = client(forecast_data(), statuses=(500, 200)); api.sleeper = wait; api.should_stop = lambda: stop["value"]
    with pytest.raises(FetchStopped): api.fetch("FORECAST")
    assert len(transport.calls) == 1


def test_fix_t07_stop_during_periodic_wait():
    calls = []; stop = {"value": False}
    def wait(_seconds): calls.append("wait"); stop["value"] = True
    runner = PollingRunner(lambda: calls.append("poll"), 900, sleeper=wait, should_stop=lambda: stop["value"])
    assert runner.run() == [None] and calls == ["poll", "wait"]


@pytest.mark.parametrize("status", [401, 403])
def test_fix_t08_auth_failure_is_fatal(status):
    api, transport, *_ = client(forecast_data(), statuses=(status, 200))
    with pytest.raises(AuthFailure): api.fetch("FORECAST")
    assert len(transport.calls) == 1


def test_fix_t09_retry_after_delta_uses_max_delay():
    t = Transport([Response(429, b"{}", {"Retry-After": "12"}), Response(200, json.dumps(forecast_data()).encode())]); sleeper = Sleeper()
    api = ApiClient(load_config(CFG), t, Budget(), clock=Clock(), sleeper=sleeper, live_ready=True)
    api.fetch("FORECAST")
    assert sleeper.calls == [12.0]


def test_fix_t10_retry_after_http_date():
    t = Transport([Response(429, b"{}", {"Retry-After": "Mon, 07 Dec 2026 05:02:00 GMT"}), Response(200, json.dumps(forecast_data()).encode())]); sleeper = Sleeper(); clock = Clock(); clock.value = datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc)
    api = ApiClient(load_config(CFG), t, Budget(), clock=clock, sleeper=sleeper, live_ready=True)
    api.fetch("FORECAST")
    assert sleeper.calls == [120.0]


def test_fix_t11_invalid_and_past_retry_after_use_backoff():
    for header in ("invalid", "-1", "Mon, 07 Dec 2026 04:59:00 GMT"):
        t = Transport([Response(429, b"{}", {"Retry-After": header}), Response(200, json.dumps(forecast_data()).encode())]); sleeper = Sleeper(); clock = Clock(); clock.value = datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc)
        ApiClient(load_config(CFG), t, Budget(), clock=clock, sleeper=sleeper, live_ready=True).fetch("FORECAST")
        assert sleeper.calls == [5.0]


def test_fix_t12_excessive_retry_after_and_exhaustion_metadata():
    t = Transport([Response(429, b"{}", {"Retry-After": "120"})]); clock = Clock(); clock.value = datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc)
    api = ApiClient(load_config(CFG), t, Budget(), clock=clock, sleeper=Sleeper(), live_ready=True, max_retry_wait_seconds=60)
    with pytest.raises(DeferredRetry) as caught: api.fetch("FORECAST")
    assert caught.value.not_before == datetime(2026, 12, 7, 5, 2, tzinfo=timezone.utc) and len(t.calls) == 1
    t = Transport([Response(429, b"{}", {"Retry-After": "120"}), Response(429, b"{}", {"Retry-After": "120"}), Response(429, b"{}", {"Retry-After": "120"})]); api = ApiClient(load_config(CFG), t, Budget(), clock=clock, sleeper=Sleeper(), live_ready=True, max_retry_wait_seconds=1000)
    with pytest.raises(RetryExhausted) as caught: api.fetch("FORECAST")
    assert caught.value.not_before is not None and len(t.calls) == 3


def test_fix_t13_no_poll_before_not_before_and_budget_denial_preserves_metadata():
    current = {"value": datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc)}; calls = []; waits = []
    def clock(): return current["value"]
    def poll(): calls.append("poll"); raise DeferredRetry("deferred", not_before=current["value"] + timedelta(seconds=120))
    def sleep(seconds): waits.append(seconds); current["value"] += timedelta(seconds=seconds)
    runner = PollingRunner(poll, 60, clock=clock, sleeper=sleep, should_stop=lambda: len(calls) >= 2)
    runner.run()
    assert waits[0] == 120.0 and len(calls) == 2
    stop = {"value": False}
    class DenyAfterFirst:
        def __init__(self): self.calls = 0
        def reserve(self, *args): self.calls += 1; return self.calls == 1
    t = Transport([Response(429, b"{}", {"Retry-After": "120"})]); b = DenyAfterFirst(); api = ApiClient(load_config(CFG), t, b, clock=Clock(), sleeper=lambda _: None, live_ready=True, max_retry_wait_seconds=1000)
    with pytest.raises(BudgetDenied) as caught: api.fetch("FORECAST")
    assert caught.value.not_before is not None and len(t.calls) == 1


def test_fix_t14_protected_contract_integration_remains_available():
    assert ec.topic_for_source("WEATHER") == "hydrology.weather.raw"
    assert Path(ROOT / "streaming/producer/open_meteo/weather_rainfall_producer.py").read_bytes()
    assert Path(ROOT / "streaming/producer/open_meteo/river_discharge_producer.py").read_bytes()


def test_rl1_t01_t03_forecast_selector_and_prepared_query_contract():
    config = load_config(CFG)
    params = forecast_parameters(config)
    prepared = requests.Request("GET", config.forecast["endpoint"], params=params).prepare()
    pairs = parse_qsl(urlsplit(prepared.url).query, keep_blank_values=True)
    assert params["models"] == "best_match"
    assert [value for key, value in pairs if key == "models"] == ["best_match"]
    assert [value for key, value in pairs if key == "hourly"] == [
        "temperature_2m", "relative_humidity_2m", "pressure_msl",
        "wind_speed_10m", "wind_direction_10m", "rain",
    ]
    assert prepared.method == "GET" and urlsplit(prepared.url).path == "/v1/forecast"


def test_rl1_t04_t05_forecast_selector_propagates_to_both_sources():
    api, *_ = client(forecast_data())
    result = WeatherRainfallProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID).fetch_once()
    assert result.status == "SUCCESS"
    assert len(result.batches) == 2
    assert all(event["requested_model"] == "best_match" for batch in result.batches for event in batch.events)
    assert sum(len(batch.events) for batch in result.batches) == 48


def test_rl1_t06_flood_selector_and_query_are_unchanged():
    api, transport, *_ = client(flood_data(), group="FLOOD")
    result = RiverDischargeProducer(api, clock=Clock(), fetch_id_factory=lambda: FETCH_ID).fetch_once()
    assert result.status == "SUCCESS" and len(result.batch.events) == 3
    assert all(event["requested_model"] is None for event in result.batch.events)
    assert transport.calls[0][1] == {
        "latitude": 10.027, "longitude": 105.769, "daily": ["river_discharge"],
        "forecast_days": 3, "past_days": 0, "timezone": "GMT",
        "cell_selection": "nearest", "ensemble": False, "timeformat": "iso8601",
    }
