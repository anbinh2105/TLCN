"""Forecast API mapping into shared Weather and Rainfall event envelopes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Any, Callable, Mapping
import math

from .api_client import ApiClient, FetchResponse, HandoffError
from .event_contract import build_event, kafka_message_key, kafka_message_value, topic_for_source


UTC_PLUS_7 = timezone(timedelta(hours=7))
WEATHER_UNITS = {"temperature": "°C", "humidity": "%", "pressure": "hPa", "wind_speed": "m/s", "wind_direction": "°"}
RAINFALL_UNITS = {"rain": "mm"}
WEATHER_FIELDS = {"temperature_2m": "temperature", "relative_humidity_2m": "humidity", "pressure_msl": "pressure", "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_direction"}


class ForecastValidationError(ValueError):
    """Forecast response violates its source contract."""


@dataclass(frozen=True)
class EventBatch:
    source_type: str
    events: tuple[dict[str, Any], ...]
    serialized_values: tuple[bytes, ...]
    topics: tuple[str, ...]
    keys: tuple[bytes, ...]


@dataclass(frozen=True)
class ForecastPollResult:
    status: str
    fetch_id: str
    fetched_at: str
    published_at: str
    batches: tuple[EventBatch, ...]
    source_diagnostics: Mapping[str, str]
    first_event_time: str | None
    last_event_time: str | None
    expected_count: int


def _utc_timestamp(value: str) -> str:
    if not isinstance(value, str):
        raise ForecastValidationError("hourly timestamp must be a string")
    try:
        local = datetime.strptime(value, "%Y-%m-%dT%H:%M").replace(tzinfo=UTC_PLUS_7)
    except ValueError as exc:
        raise ForecastValidationError("invalid Asia/Ho_Chi_Minh hourly timestamp") from exc
    return local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _iso_now(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


def _number_or_null(value: Any, field: str) -> None:
    if value is None:
        return
    if type(value) not in (int, float) or isinstance(value, bool) or (isinstance(value, float) and not math.isfinite(value)):
        raise ForecastValidationError(f"{field} must be finite number or null")


def _shared_hourly(data: Mapping[str, Any]) -> tuple[Mapping[str, Any], list[str], list[str]]:
    if type(data.get("latitude")) not in (int, float) or isinstance(data.get("latitude"), bool) or not math.isfinite(float(data["latitude"])) or not -90 <= data["latitude"] <= 90:
        raise ForecastValidationError("forecast latitude invalid")
    if type(data.get("longitude")) not in (int, float) or isinstance(data.get("longitude"), bool) or not math.isfinite(float(data["longitude"])) or not -180 <= data["longitude"] <= 180:
        raise ForecastValidationError("forecast longitude invalid")
    if data.get("timezone") != "Asia/Ho_Chi_Minh" or data.get("utc_offset_seconds") not in (None, 25200):
        raise ForecastValidationError("forecast timezone/offset mismatch")
    hourly_units = data.get("hourly_units")
    hourly = data.get("hourly")
    if type(hourly_units) is not dict or type(hourly) is not dict:
        raise ForecastValidationError("forecast hourly metadata missing")
    times = hourly.get("time")
    if type(times) is not list or len(times) != 24 or not times:
        raise ForecastValidationError("forecast requires exactly 24 hourly timestamps")
    utc_times = [_utc_timestamp(x) for x in times]
    if len(set(utc_times)) != len(utc_times) or any(datetime.fromisoformat(utc_times[i].replace("Z", "+00:00")) + timedelta(hours=1) != datetime.fromisoformat(utc_times[i + 1].replace("Z", "+00:00")) for i in range(23)):
        raise ForecastValidationError("hourly timestamps are not unique and consecutive")
    if hourly_units.get("temperature_2m") != "°C" or hourly_units.get("relative_humidity_2m") != "%" or hourly_units.get("pressure_msl") != "hPa" or hourly_units.get("wind_speed_10m") != "m/s" or hourly_units.get("wind_direction_10m") != "°" or hourly_units.get("rain") != "mm":
        raise ForecastValidationError("forecast units mismatch")
    for name in tuple(WEATHER_FIELDS) + ("rain",):
        if type(hourly.get(name)) is not list or len(hourly[name]) != 24:
            raise ForecastValidationError(f"invalid forecast array: {name}")
    return hourly, utc_times, ["temperature_2m", "relative_humidity_2m", "pressure_msl", "wind_speed_10m", "wind_direction_10m", "rain"]


class WeatherRainfallProducer:
    """Create two independently validated batches from one Forecast response."""

    def __init__(self, client: ApiClient, *, clock: Callable[[], datetime], fetch_id_factory: Callable[[], str], handoff: Callable[[EventBatch], None] | None = None) -> None:
        self.client, self.clock, self.fetch_id_factory, self.handoff = client, clock, fetch_id_factory, handoff
        if not isinstance(client, ApiClient):
            requested_model = "auto"
        else:
            try:
                requested_model = client.config.forecast["parameters"]["models"]
            except (AttributeError, KeyError, TypeError) as exc:
                raise ForecastValidationError("forecast model selector is missing") from exc
        if type(requested_model) is not str or requested_model not in ("auto", "best_match"):
            raise ForecastValidationError("forecast model selector is unsupported")
        self.requested_model = requested_model

    def fetch_once(self) -> ForecastPollResult:
        response = self.client.fetch("FORECAST")
        fetch_id = self.fetch_id_factory()
        fetched_at = _iso_now(response.fetched_at)
        published_at = _iso_now(max(self.clock(), response.fetched_at))
        try:
            hourly, times, _ = _shared_hourly(response.data)
        except ForecastValidationError:
            raise
        batches: list[EventBatch] = []
        diagnostics: dict[str, str] = {}
        for source, fields, units in (("WEATHER", tuple(WEATHER_FIELDS), WEATHER_UNITS), ("RAINFALL", ("rain",), RAINFALL_UNITS)):
            try:
                events = []
                for index, event_time in enumerate(times):
                    payload = {WEATHER_FIELDS[name]: hourly[name][index] for name in fields} if source == "WEATHER" else {"rain": hourly["rain"][index]}
                    for key, value in payload.items(): _number_or_null(value, f"{source}.{key}")
                    event = build_event(source_type=source, event_time=event_time, model_date=None, fetched_at=fetched_at, published_at=published_at, fetch_id=fetch_id, grid_latitude=float(response.data["latitude"]), grid_longitude=float(response.data["longitude"]), payload=payload, units=units, requested_model=self.requested_model)
                    events.append(event)
                batch = EventBatch(source, tuple(events), tuple(kafka_message_value(e) for e in events), tuple(topic_for_source(source) for _ in events), tuple(kafka_message_key(e) for e in events))
                if self.handoff:
                    try: self.handoff(batch)
                    except Exception as exc: raise HandoffError(f"{source} batch handoff failed") from exc
                batches.append(batch)
            except (KeyError, TypeError, ValueError) as exc:
                diagnostics[source] = str(exc)
        status = "SUCCESS" if len(batches) == 2 else ("PARTIAL_SUCCESS" if batches else "FAILED_VALIDATION")
        return ForecastPollResult(status, fetch_id, fetched_at, published_at, tuple(batches), diagnostics, times[0], times[-1], 24)

