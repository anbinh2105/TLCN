"""Offline-first Open-Meteo HTTP client primitives for S5.3.

The client has no import-time I/O. Live execution requires explicit injected
transport, budget reservation, and a readiness flag; durable readiness belongs
to S5.4.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol
import json
import time

import yaml

from .event_contract import strict_json_loads


FORECAST = "FORECAST"
FLOOD = "FLOOD"
APPROVED_ENDPOINTS = {
    FORECAST: "https://api.open-meteo.com/v1/forecast",
    FLOOD: "https://flood-api.open-meteo.com/v1/flood",
}


class ApiClientError(RuntimeError):
    """Base class for controlled producer-client failures."""

    def __init__(self, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.http_status = http_status


class ConfigurationError(ApiClientError):
    """Configuration is missing, malformed, or outside the approved contract."""


class BudgetDenied(ApiClientError):
    """A budget reservation denied an HTTP attempt."""

    def __init__(self, message: str, *, not_before: datetime | None = None, reserved_attempts: int = 0) -> None:
        super().__init__(message)
        self.not_before = not_before
        self.reserved_attempts = reserved_attempts


class RuntimeNotReady(ApiClientError):
    """Live execution was attempted without explicit runtime readiness."""


class AuthFailure(ApiClientError):
    """The API returned an authentication/authorization failure."""


class RetryExhausted(ApiClientError):
    """Retryable failures exhausted the bounded attempt budget."""

    def __init__(self, message: str, *, not_before: datetime | None = None, transport_attempts: int = 0) -> None:
        super().__init__(message)
        self.not_before = not_before
        self.transport_attempts = transport_attempts


class FetchStopped(ApiClientError):
    """A stop signal prevented a new HTTP attempt or retry."""

    def __init__(self, message: str, *, reserved_attempts: int = 0, transport_attempts: int = 0) -> None:
        super().__init__(message)
        self.reserved_attempts = reserved_attempts
        self.transport_attempts = transport_attempts


class DeferredRetry(ApiClientError):
    """A server Retry-After is deferred beyond the current poll allowance."""

    def __init__(self, message: str, *, not_before: datetime, transport_attempts: int = 0) -> None:
        super().__init__(message)
        self.not_before = not_before
        self.transport_attempts = transport_attempts


class ResponseContractError(ApiClientError):
    """The HTTP response was not valid strict JSON."""


class HandoffError(ApiClientError):
    """The downstream batch handoff rejected a validated batch."""


class Transport(Protocol):
    def get(self, url: str, *, params: Mapping[str, Any], timeout: tuple[float, float]) -> Any:
        ...


class BudgetReservation(Protocol):
    def reserve(self, source_group: str, utc_date: date, attempt_number: int) -> bool:
        ...


class Sleeper(Protocol):
    def __call__(self, seconds: float) -> None:
        ...


class Clock(Protocol):
    def __call__(self) -> datetime:
        ...


@dataclass(frozen=True)
class ClientConfig:
    forecast: Mapping[str, Any]
    flood: Mapping[str, Any]
    http: Mapping[str, Any]
    budget: Mapping[str, Any]


@dataclass(frozen=True)
class FetchResponse:
    source_group: str
    data: Mapping[str, Any]
    fetched_at: datetime
    attempts: int
    final_status: int
    request_params: Mapping[str, Any]
    not_before: datetime | None = None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigurationError(message)


def load_config(path: str | Path) -> ClientConfig:
    """Load and validate the approved YAML producer configuration."""
    try:
        raw = Path(path).read_bytes()
        config = yaml.safe_load(raw)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError("unable to load producer configuration") from exc
    _require(type(config) is dict, "configuration root must be an object")
    for key in ("schema_version", "provider", "data_type", "location", "forecast", "flood", "http", "budget"):
        _require(key in config, f"missing configuration section: {key}")
    _require(config["schema_version"] == 1 and type(config["schema_version"]) is int, "schema_version must be 1")
    _require(config["provider"] == "OPEN_METEO" and config["data_type"] == "FORECAST", "fixed contract values mismatch")
    location = config["location"]
    _require(isinstance(location, dict), "location must be an object")
    _require(location.get("requested_latitude") == 10.027 and location.get("requested_longitude") == 105.769, "requested coordinates mismatch")
    for group, endpoint in APPROVED_ENDPOINTS.items():
        section = config["forecast" if group == FORECAST else "flood"]
        _require(isinstance(section, dict) and section.get("endpoint") == endpoint, f"{group} endpoint mismatch")
        _require(type(section.get("parameters")) is dict, f"{group} parameters missing")
        _require(type(section.get("polling_interval_seconds")) is int and section["polling_interval_seconds"] > 0, f"{group} polling interval invalid")
        _require(section.get("startup_fetch") is True and section.get("manual_one_shot") is True, f"{group} execution flags invalid")
    http = config["http"]
    _require(type(http) is dict, "http must be an object")
    _require(http.get("connect_timeout_seconds") == 5 and http.get("read_timeout_seconds") == 20, "HTTP timeout mismatch")
    _require(http.get("max_attempts_per_poll") == 3 and http.get("retry_delays_seconds") == [5, 15], "retry contract mismatch")
    budget = config["budget"]
    _require(type(budget) is dict and budget.get("timezone") == "UTC", "budget configuration mismatch")
    _require(budget.get("forecast_daily_attempt_limit") == 150 and budget.get("flood_daily_attempt_limit") == 20, "budget limits mismatch")
    _require(budget.get("combined_daily_attempt_limit") == 170, "combined budget limit mismatch")
    return ClientConfig(config["forecast"], config["flood"], http, budget)


def forecast_parameters(config: ClientConfig) -> dict[str, Any]:
    """Return a copy of the exact Forecast API query parameters."""
    return dict(config.forecast["parameters"])


def flood_parameters(config: ClientConfig) -> dict[str, Any]:
    """Return a copy of the exact Flood API query parameters."""
    return dict(config.flood["parameters"])


def parse_response_json(content: bytes | str) -> Mapping[str, Any]:
    """Strictly decode one API JSON object without duplicate-key loss."""
    try:
        value = strict_json_loads(content)
    except Exception as exc:
        raise ResponseContractError("API response is not strict JSON") from exc
    if type(value) is not dict:
        raise ResponseContractError("API response root must be an object")
    return value


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_deadline(value: Any) -> datetime | None:
    """Normalize durable and in-memory deadlines to aware UTC datetimes."""
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise RuntimeNotReady("deadline must be timezone-aware")
        return value.astimezone(timezone.utc)
    if type(value) is str:
        try:
            parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeNotReady("durable deadline is not valid ISO-8601") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise RuntimeNotReady("durable deadline must include a timezone")
        return parsed.astimezone(timezone.utc)
    raise RuntimeNotReady("unsupported durable deadline type")


def _parse_retry_after(value: Any, now: datetime) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.isdigit():
        return max(0.0, float(text))
    try:
        parsed = parsedate_to_datetime(text)
        if parsed.tzinfo is None:
            return None
        return max(0.0, (parsed.astimezone(timezone.utc) - now).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


class ApiClient:
    """Bounded, injectable HTTP execution for mocked producer tests."""

    def __init__(self, config: ClientConfig, transport: Transport, budget: BudgetReservation,
                 *, clock: Clock = _default_clock, sleeper: Sleeper = time.sleep,
                 jitter: Callable[[float], float] | None = None,
                 live_ready: bool = False, should_stop: Callable[[], bool] = lambda: False,
                 max_retry_wait_seconds: float = 300.0, durable_state: Any | None = None) -> None:
        self.config = config
        self.transport = transport
        self.budget = budget
        self.clock = clock
        self.sleeper = sleeper
        self.jitter = jitter or (lambda _seconds: 0.0)
        self.live_ready = live_ready
        self.should_stop = should_stop
        self.max_retry_wait_seconds = float(max_retry_wait_seconds)
        self.durable_state = durable_state

    def _persist_not_before(self, source_group: str, value: datetime | None) -> None:
        if value is None or self.durable_state is None: return
        try:
            self.durable_state.set_not_before(source_group, value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"))
        except Exception as exc:
            raise RuntimeNotReady("durable not_before persistence failed closed") from exc

    def _stored_not_before(self, source_group: str, now: datetime) -> None:
        if self.durable_state is None: return
        try: stored = self.durable_state.latest_not_before(source_group)
        except Exception as exc: raise RuntimeNotReady("durable not_before read failed closed") from exc
        if stored:
            deadline = datetime.fromisoformat(stored.replace("Z", "+00:00")).astimezone(timezone.utc)
            if deadline > now: raise DeferredRetry("durable not_before is active", not_before=deadline)

    def fetch(self, source_group: str) -> FetchResponse:
        """Fetch one source response with at most three budgeted attempts."""
        if not self.live_ready:
            raise RuntimeNotReady("live producer execution is not runtime-ready")
        if self.should_stop():
            raise FetchStopped("stop requested before logical poll")
        if source_group not in (FORECAST, FLOOD):
            raise ConfigurationError("unknown source group")
        self._stored_not_before(source_group, self.clock().astimezone(timezone.utc))
        section = self.config.forecast if source_group == FORECAST else self.config.flood
        params = forecast_parameters(self.config) if source_group == FORECAST else flood_parameters(self.config)
        url = str(section["endpoint"])
        max_attempts = int(self.config.http["max_attempts_per_poll"])
        delays = list(self.config.http["retry_delays_seconds"])
        timeout = (float(self.config.http["connect_timeout_seconds"]), float(self.config.http["read_timeout_seconds"]))
        last_error: Exception | None = None
        pending_not_before: datetime | None = None
        reserved_attempts = 0
        transport_attempts = 0
        for attempt in range(1, max_attempts + 1):
            now = self.clock().astimezone(timezone.utc)
            if self.should_stop():
                raise FetchStopped("stop requested before budget reservation", reserved_attempts=reserved_attempts, transport_attempts=transport_attempts)
            try:
                reserved = self.budget.reserve(source_group, now.date(), attempt)
            except Exception as exc:
                self._persist_not_before(source_group, pending_not_before)
                raise BudgetDenied("budget reservation failed closed", not_before=pending_not_before, reserved_attempts=reserved_attempts) from exc
            if reserved is not True:
                raise BudgetDenied(f"budget denied {source_group} attempt {attempt}", not_before=pending_not_before, reserved_attempts=reserved_attempts)
            reserved_attempts += 1
            if self.should_stop():
                raise FetchStopped("stop requested after budget reservation", reserved_attempts=reserved_attempts, transport_attempts=transport_attempts)
            try:
                response = self.transport.get(url, params=params, timeout=timeout)
                status = int(response.status_code)
            except Exception as exc:
                last_error = exc
                transport_attempts += 1
                if attempt == max_attempts:
                    self._persist_not_before(source_group, pending_not_before)
                    raise RetryExhausted("retryable transport failures exhausted", not_before=pending_not_before, transport_attempts=transport_attempts) from exc
                if self.should_stop():
                    raise FetchStopped("stop requested after HTTP attempt", reserved_attempts=reserved_attempts, transport_attempts=transport_attempts) from exc
                self._wait(delays, attempt)
                if self.should_stop():
                    raise FetchStopped("stop requested during retry wait", reserved_attempts=reserved_attempts, transport_attempts=transport_attempts) from exc
                continue
            transport_attempts += 1
            headers = getattr(response, "headers", {}) or {}
            if status in (401, 403):
                raise AuthFailure(f"HTTP {status} authentication failure", http_status=status)
            if status == 429 or 500 <= status <= 599:
                retry_after = _parse_retry_after(headers.get("Retry-After"), now) if status == 429 else None
                requested_delay = retry_after if retry_after is not None else 0.0
                backoff = self._backoff(delays, attempt)
                effective_delay = max(backoff, requested_delay)
                pending_not_before = now + timedelta(seconds=effective_delay)
                self._persist_not_before(source_group, pending_not_before)
                if attempt == max_attempts:
                    raise RetryExhausted(f"HTTP {status} retry budget exhausted", not_before=pending_not_before, transport_attempts=transport_attempts)
                if effective_delay > self.max_retry_wait_seconds:
                    raise DeferredRetry(f"HTTP {status} deferred by Retry-After", not_before=pending_not_before, transport_attempts=transport_attempts)
                self._wait_seconds(effective_delay)
                if self.should_stop():
                    raise FetchStopped("stop requested during retry wait", reserved_attempts=reserved_attempts, transport_attempts=transport_attempts)
                continue
            if status != 200:
                raise ApiClientError(f"non-retryable HTTP status {status}", http_status=status)
            content = getattr(response, "content", None)
            if content is None:
                content = response.text
            data = parse_response_json(content)
            return FetchResponse(source_group, data, self.clock().astimezone(timezone.utc), attempt, status, params, pending_not_before)
        raise RetryExhausted("retryable failures exhausted", not_before=pending_not_before, transport_attempts=transport_attempts) from last_error

    def _backoff(self, delays: list[int], attempt: int) -> float:
        base = float(delays[min(attempt - 1, len(delays) - 1)])
        extra = float(self.jitter(base))
        if extra < 0:
            raise ApiClientError("jitter must be nonnegative")
        return base + extra

    def _wait(self, delays: list[int], attempt: int) -> None:
        self._wait_seconds(self._backoff(delays, attempt))

    def _wait_seconds(self, seconds: float) -> None:
        if self.should_stop():
            return
        self.sleeper(seconds)


def one_shot(producer_call: Callable[[], Any]) -> Any:
    """Execute exactly one logical poll; orchestration owns the call."""
    return producer_call()


def polling_due(last_poll_monotonic: float | None, now_monotonic: float, interval_seconds: int) -> bool:
    """Return whether a current poll is due without catch-up arithmetic."""
    return last_poll_monotonic is None or now_monotonic - last_poll_monotonic >= interval_seconds


class PollingRunner:
    """Single-runner scheduler with bounded, non-catch-up polling."""

    def __init__(self, poll: Callable[[], Any], interval_seconds: int, *, monotonic: Callable[[], float] = time.monotonic, clock: Clock = _default_clock, sleeper: Sleeper = time.sleep, should_stop: Callable[[], bool] = lambda: False, not_before: Callable[[], datetime | None] = lambda: None) -> None:
        if type(interval_seconds) is not int or interval_seconds <= 0:
            raise ConfigurationError("polling interval must be a positive integer")
        self.poll, self.interval_seconds, self.monotonic, self.clock, self.sleeper, self.should_stop, self.not_before = poll, interval_seconds, monotonic, clock, sleeper, should_stop, not_before
        self._active = False

    def run(self, *, max_polls: int | None = None) -> list[Any]:
        """Run startup/current polls only; missed slots are never replayed."""
        if self._active:
            raise ApiClientError("overlapping poll runner invocation")
        self._active = True
        results: list[Any] = []
        try:
            while not self.should_stop() and (max_polls is None or len(results) < max_polls):
                try:
                    results.append(self.poll())
                except (DeferredRetry, RetryExhausted, BudgetDenied) as exc:
                    deferred_until = _normalize_deadline(getattr(exc, "not_before", None))
                    if deferred_until is None:
                        raise
                    results.append(exc)
                if self.should_stop() or (max_polls is not None and len(results) >= max_polls):
                    break
                current = self.clock().astimezone(timezone.utc)
                gate = _normalize_deadline(self.not_before()) or current
                if 'deferred_until' in locals() and deferred_until is not None and deferred_until > gate:
                    gate = deferred_until
                wait_seconds = max(float(self.interval_seconds), (gate - current).total_seconds())
                deferred_until = None
                if not self.should_stop():
                    self.sleeper(wait_seconds)
            return results
        finally:
            self._active = False
