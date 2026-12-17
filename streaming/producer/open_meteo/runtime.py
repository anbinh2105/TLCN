"""Explicit runtime orchestration for the Open-Meteo producers.

The module is deliberately dependency-injected: importing it performs no I/O,
and the CLI requires an explicit ``--live`` gate for collection or recovery.
Offline tests can therefore exercise the complete durable path with fake HTTP
and Kafka boundaries.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import requests

from .api_client import (
    ApiClient, ApiClientError, AuthFailure, BudgetDenied, ClientConfig,
    DeferredRetry, FetchStopped, ResponseContractError, RetryExhausted,
    RuntimeNotReady, load_config,
)
from .kafka_publisher import KafkaPublisher, PublisherConfig, PublishReport, kafka_configuration
from .producer_state import StateError, StateStore
from .river_discharge_producer import RiverDischargeProducer
from .weather_rainfall_producer import ForecastValidationError, WeatherRainfallProducer


class RuntimeExecutionError(RuntimeError):
    """The durable runtime cannot safely continue."""


def _safe_transport_category(error: BaseException) -> str:
    """Return an allowlisted transport category without exposing exception text."""
    if isinstance(error, requests.exceptions.ProxyError):
        return "proxy_error"
    if isinstance(error, requests.exceptions.ConnectTimeout):
        return "connect_timeout"
    if isinstance(error, requests.exceptions.ReadTimeout):
        return "read_timeout"
    if isinstance(error, requests.exceptions.SSLError):
        return "ssl_error"
    if isinstance(error, requests.exceptions.ConnectionError):
        return "connection_error"
    if isinstance(error, requests.exceptions.Timeout):
        return "timeout"
    return "unclassified_exception"


def _safe_retry_diagnostic(error: RetryExhausted) -> str:
    """Serialize bounded, non-sensitive retry diagnostics for CLI output."""
    attempts = max(0, int(getattr(error, "transport_attempts", 0)))
    categories: list[str] = []
    current: BaseException | None = error.__cause__ or error.__context__
    seen: set[int] = set()
    for _ in range(4):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        categories.append(_safe_transport_category(current))
        current = current.__cause__ or current.__context__
    cause = ",".join(categories) if categories else "unavailable"
    return f"retryable transport failures exhausted; attempts={attempts}; cause={cause}"


_SAFE_EXCEPTION_TYPES = {
    "ApiClientError", "AuthFailure", "ResponseContractError",
    "ForecastValidationError", "RuntimeError", "TypeError", "ValueError",
    "OSError", "TimeoutError", "ConnectionError",
}


def _safe_exception_type(error: BaseException) -> str:
    name = type(error).__name__
    return name if name in _SAFE_EXCEPTION_TYPES else "UnexpectedException"


def _safe_cause_types(error: BaseException) -> list[str]:
    types: list[str] = []
    current: BaseException | None = error.__cause__ or error.__context__
    seen: set[int] = set()
    for _ in range(4):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        types.append(_safe_exception_type(current))
        current = current.__cause__ or current.__context__
    return types


def _safe_application_diagnostic(error: BaseException, source: str) -> str:
    if isinstance(error, AuthFailure):
        code, stage = "AUTH_FAILURE", "API_FETCH"
    elif isinstance(error, ResponseContractError):
        code, stage = "RESPONSE_CONTRACT_ERROR", "API_FETCH"
    elif isinstance(error, ForecastValidationError):
        code, stage = "FORECAST_VALIDATION_ERROR", "RESPONSE_VALIDATION"
    elif isinstance(error, ApiClientError):
        code, stage = "API_CLIENT_ERROR", "API_FETCH"
    else:
        code, stage = "UNEXPECTED_APPLICATION_ERROR", "RUNTIME"
    http_status = None
    if isinstance(error, ApiClientError):
        candidate = getattr(error, "http_status", None)
        if type(candidate) is int and 100 <= candidate <= 599:
            http_status = candidate
    return json.dumps({
        "stage": stage,
        "error_code": code,
        "exception_type": _safe_exception_type(error),
        "cause_types": _safe_cause_types(error),
        "source_group": source,
        "http_status": http_status,
    }, sort_keys=True, separators=(",", ":"))


def _configured_jitter(config: ClientConfig) -> Callable[[float], float]:
    """Build the approved additive jitter callback from validated config."""
    if config.http.get("retry_jitter_enabled") is not True:
        return lambda _base: 0.0
    return lambda base: random.uniform(0.0, 0.2 * float(base))


class KafkaFactory(Protocol):
    def __call__(self, configuration: Mapping[str, Any]) -> Any: ...


class TopicReadiness(Protocol):
    def __call__(self, source_group: str) -> bool: ...


TOPICS = {
    "FORECAST": ("hydrology.weather.raw", "hydrology.rainfall.raw"),
    "FLOOD": ("hydrology.river_discharge.raw",),
}


class RequestsTransport:
    """requests adapter matching the existing ApiClient Transport protocol."""

    def __init__(self, session: Any | None = None) -> None:
        self.session = session or requests.Session()
        self._owns_session = session is None

    def get(self, url: str, *, params: Mapping[str, Any], timeout: tuple[float, float]) -> Any:
        return self.session.get(
            url, params=dict(params), timeout=timeout, verify=True,
            allow_redirects=False,
        )

    def close(self) -> None:
        if self._owns_session:
            self.session.close()


def create_kafka_transport(configuration: Mapping[str, Any]) -> Any:
    """Construct KafkaProducer only when an authorized live run requests it."""
    from kafka import KafkaProducer

    kwargs = dict(configuration)
    kwargs["allow_auto_create_topics"] = False
    return KafkaProducer(**kwargs)


def verify_topics(source_group: str, bootstrap_servers: str = "127.0.0.1:9092") -> bool:
    """Read topic metadata without creating topics or consumer groups."""
    from kafka import KafkaAdminClient

    admin = KafkaAdminClient(bootstrap_servers=bootstrap_servers, client_id="open-meteo-readiness")
    try:
        available = set(admin.list_topics())
        return set(TOPICS[source_group]).issubset(available)
    finally:
        admin.close()


@dataclass(frozen=True)
class RuntimeResult:
    status: str
    source_group: str | None
    fetch_id: str | None = None
    accepted_events: int = 0
    published_events: int = 0
    retryable_events: int = 0
    unknown_events: int = 0
    blocked_events: int = 0
    diagnostics: tuple[str, ...] = ()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _default_fetch_id() -> str:
    return str(uuid.uuid4())


def _state_path(config_path: str | Path, explicit: str | Path | None) -> Path:
    if explicit is not None:
        value = Path(explicit)
        if str(value) in ("", ":memory:"):
            raise RuntimeExecutionError("an explicit persistent state path is required")
        return value
    config = load_config(config_path)
    # The YAML path is only a candidate for init-state. Collection/recovery
    # requires --state-path to prevent an accidental production fallback.
    return Path("var/state/open_meteo/producer.sqlite3")


def _batch_rows(result: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    source_results: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    if hasattr(result, "batches"):
        for batch in result.batches:
            for event, value, topic, key in zip(batch.events, batch.serialized_values, batch.topics, batch.keys):
                rows.append({"event": event, "value": value, "topic": topic, "key": key})
            times = [event["event_time"] for event in batch.events]
            source_results.append({"source_type": batch.source_type, "expected_count": result.expected_count,
                                  "accepted_count": len(batch.events), "status": "ACCEPTED"})
            windows.append({"source_type": batch.source_type, "expected_start": times[0] if times else None,
                            "expected_end": times[-1] if times else None, "actual_start": times[0] if times else None,
                            "actual_end": times[-1] if times else None, "expected_count": result.expected_count,
                            "accepted_count": len(batch.events), "status": "ACCEPTED"})
        present = {item["source_type"] for item in source_results}
        for source_type in ("WEATHER", "RAINFALL"):
            if source_type not in present:
                source_results.append({"source_type": source_type, "expected_count": result.expected_count,
                                       "accepted_count": 0, "status": "REJECTED",
                                       "diagnostic": result.source_diagnostics.get(source_type)})
                windows.append({"source_type": source_type, "expected_count": result.expected_count,
                                "accepted_count": 0, "status": "REJECTED"})
    elif getattr(result, "batch", None) is not None:
        batch = result.batch
        for event, value, topic, key in zip(batch.events, batch.serialized_values, batch.topics, batch.keys):
            rows.append({"event": event, "value": value, "topic": topic, "key": key})
        times = [event["event_time"] for event in batch.events]
        source_results.append({"source_type": "RIVER_DISCHARGE", "expected_count": 3,
                               "accepted_count": len(batch.events), "status": "ACCEPTED"})
        windows.append({"source_type": "RIVER_DISCHARGE", "expected_count": 3,
                        "accepted_count": len(batch.events), "actual_start": times[0] if times else None,
                        "actual_end": times[-1] if times else None, "status": "ACCEPTED"})
    return rows, source_results, windows


def _report_result(source: str, report: PublishReport, fetch_id: str | None, accepted_events: int = 0) -> RuntimeResult:
    if report.unknown or report.retryable or report.fatal:
        status = "PUBLISH_INCOMPLETE"
    else:
        status = "FULLY_ACKNOWLEDGED"
    return RuntimeResult(status, source, fetch_id, accepted_events=accepted_events,
                         published_events=report.acked,
                         retryable_events=report.retryable, unknown_events=report.unknown,
                         blocked_events=report.fatal)


class Runtime:
    """One-shot and recovery orchestration around the approved components."""

    def __init__(self, config_path: str | Path, state_path: str | Path,
                 *, session: Any | None = None, kafka_transport: Any | None = None,
                 kafka_factory: KafkaFactory | None = None,
                 topic_ready: TopicReadiness | None = None,
                 clock: Callable[[], datetime] = _utc_now,
                 sleeper: Callable[[float], None] | None = None,
                  jitter: Callable[[float], float] | None = None,
                 execution_authorized: bool = False,
                 should_stop: Callable[[], bool] = lambda: False) -> None:
        self.config_path = Path(config_path)
        self.state_path = Path(state_path)
        self.session = session
        self.kafka_transport = kafka_transport
        self.kafka_factory = kafka_factory or create_kafka_transport
        self.topic_ready = topic_ready
        self.clock = clock
        self.sleeper = sleeper
        self.jitter = jitter
        self.execution_authorized = execution_authorized
        self.should_stop = should_stop
        self.store: StateStore | None = None
        self.http: RequestsTransport | None = None
        self.kafka: Any | None = None

    def initialize_state(self) -> None:
        store = StateStore(self.state_path)
        store.close()

    def _open(self, source: str, *, for_collection: bool) -> tuple[ClientConfig, StateStore, str, KafkaPublisher]:
        if not self.execution_authorized:
            raise RuntimeExecutionError("explicit runtime execution authorization is required")
        if source not in ("FORECAST", "FLOOD"):
            raise RuntimeExecutionError("source must be FORECAST or FLOOD")
        config = load_config(self.config_path)
        if for_collection and not (self.topic_ready(source) if self.topic_ready is not None else verify_topics(source)):
            raise RuntimeExecutionError("required Kafka topics are not ready")
        if not self.state_path.exists():
            raise RuntimeExecutionError("initialized durable state does not exist")
        store = StateStore(self.state_path)
        self.store = store
        owner = store.acquire_owner("producer-" + source.lower())
        publisher_owner = store.acquire_owner("publisher-" + source.lower(), owner)
        if publisher_owner != owner:
            raise RuntimeExecutionError("publisher ownership token mismatch")
        if self.kafka_transport is None:
            self.kafka = self.kafka_factory(kafka_configuration())
        else:
            self.kafka = self.kafka_transport
        publisher = KafkaPublisher(store, self.kafka, owner, should_stop=self.should_stop)
        return config, store, owner, publisher

    def _close(self, publisher: KafkaPublisher | None = None) -> None:
        try:
            if publisher is not None and self.kafka_transport is None and self.kafka is not None:
                publisher.close(timeout=5.0)
        finally:
            if self.http is not None:
                self.http.close()
            if self.store is not None:
                self.store.close()
            self.http = None
            self.kafka = None
            self.store = None

    def recover(self, source: str) -> RuntimeResult:
        publisher: KafkaPublisher | None = None
        try:
            _config, store, _owner, publisher = self._open(source, for_collection=False)
            recovered = store.recover_in_flight()
            report = publisher.drain(limit=100)
            result = _report_result(source, report, None)
            if recovered and report.attempted == 0:
                return RuntimeResult("RECOVERY_INCOMPLETE", source, diagnostics=("in-flight records were not drained",))
            return result if report.attempted or recovered else RuntimeResult("RECOVERY_EMPTY", source)
        except (StateError, RuntimeExecutionError) as exc:
            return RuntimeResult("RUNTIME_ERROR", source, diagnostics=(str(exc),))
        finally:
            self._close(publisher)

    def one_shot(self, source: str) -> RuntimeResult:
        publisher: KafkaPublisher | None = None
        try:
            config, store, owner, publisher = self._open(source, for_collection=True)
            recovered = store.recover_in_flight()
            recovery = publisher.drain(limit=100)
            if recovered and recovery.unknown + recovery.retryable + recovery.fatal:
                return RuntimeResult("RECOVERY_INCOMPLETE", source, diagnostics=("outbox recovery did not complete",))
            if recovery.retryable or recovery.unknown or recovery.fatal:
                return RuntimeResult("RECOVERY_INCOMPLETE", source)
            self.http = RequestsTransport(self.session)
            api = ApiClient(config, self.http, store.budget_reservation(source), clock=self.clock,
                            sleeper=self.sleeper if self.sleeper is not None else time.sleep, live_ready=True,
                            jitter=self.jitter if self.jitter is not None else _configured_jitter(config),
                            should_stop=self.should_stop, durable_state=store)
            factory = _default_fetch_id
            if source == "FORECAST":
                result = WeatherRainfallProducer(api, clock=self.clock, fetch_id_factory=factory).fetch_once()
            else:
                result = RiverDischargeProducer(api, clock=self.clock, fetch_id_factory=factory).fetch_once()
            rows, source_results, windows = _batch_rows(result)
            if not rows:
                return RuntimeResult("PARTIAL_SOURCE" if result.status == "PARTIAL_SUCCESS" else "FAILED_VALIDATION",
                                     source, result.fetch_id, diagnostics=tuple(str(x) for x in getattr(result, "source_diagnostics", {}) or ()))
            store.persist_batch(fetch_id=result.fetch_id, source_group=source, events=rows,
                                fetched_at=result.fetched_at, batch_prepared_at=result.published_at,
                                status=result.status, rejected_count=sum(1 for x in source_results if x["accepted_count"] == 0),
                                source_results=source_results, forecast_windows=windows)
            report = publisher.drain(limit=max(100, len(rows)))
            return _report_result(source, report, result.fetch_id, len(rows))
        except DeferredRetry as exc:
            return RuntimeResult("DEFERRED", source, diagnostics=(str(exc), exc.not_before.isoformat()))
        except BudgetDenied as exc:
            return RuntimeResult("BUDGET_DENIED", source, diagnostics=(str(exc),))
        except RetryExhausted as exc:
            return RuntimeResult("RUNTIME_ERROR", source, diagnostics=(_safe_retry_diagnostic(exc),))
        except (FetchStopped, RuntimeNotReady, StateError, RuntimeExecutionError) as exc:
            return RuntimeResult("RUNTIME_ERROR", source, diagnostics=(str(exc),))
        finally:
            self._close(publisher)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m streaming.producer.open_meteo.runtime")
    parser.add_argument("--config", default="config/open_meteo_streaming.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init-state")
    init.add_argument("--state-path")
    for name in ("one-shot", "recover"):
        command = sub.add_parser(name)
        command.add_argument("--source", choices=("forecast", "flood"), required=True)
        command.add_argument("--state-path", required=True)
        command.add_argument("--live", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    state = _state_path(args.config, getattr(args, "state_path", None))
    if args.command == "init-state":
        Runtime(args.config, state).initialize_state()
        return 0
    if not args.live:
        print("--live is required for one-shot/recover", file=sys.stderr)
        return 2
    source = args.source.upper()
    try:
        runtime = Runtime(args.config, state, execution_authorized=True)
        result = runtime.one_shot(source) if args.command == "one-shot" else runtime.recover(source)
    except Exception as exc:
        result = RuntimeResult("RUNTIME_ERROR", source,
                               diagnostics=(_safe_application_diagnostic(exc, source),))
    print(json.dumps(result.__dict__, sort_keys=True))
    return 0 if result.status in {"FULLY_ACKNOWLEDGED", "RECOVERY_EMPTY", "RECOVERY_INCOMPLETE", "DEFERRED", "PARTIAL_SOURCE"} else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
