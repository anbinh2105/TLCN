"""Flood API mapping into shared daily River Discharge event envelopes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping
import math

from .api_client import ApiClient, HandoffError
from .event_contract import build_event, kafka_message_key, kafka_message_value, topic_for_source


class FloodValidationError(ValueError):
    """Flood response violates the approved daily contract."""


@dataclass(frozen=True)
class DischargeBatch:
    events: tuple[dict[str, Any], ...]
    serialized_values: tuple[bytes, ...]
    topics: tuple[str, ...]
    keys: tuple[bytes, ...]


@dataclass(frozen=True)
class DischargePollResult:
    status: str
    fetch_id: str
    fetched_at: str
    published_at: str
    batch: DischargeBatch | None
    diagnostic: str | None


def _iso_now(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


def _validate_number(value: Any) -> None:
    if value is not None and (type(value) not in (int, float) or isinstance(value, bool) or isinstance(value, float) and not math.isfinite(value)):
        raise FloodValidationError("river_discharge must be finite number or null")


class RiverDischargeProducer:
    """Create a validated three-event daily batch from one Flood response."""

    def __init__(self, client: ApiClient, *, clock: Callable[[], datetime], fetch_id_factory: Callable[[], str], handoff: Callable[[DischargeBatch], None] | None = None) -> None:
        self.client, self.clock, self.fetch_id_factory, self.handoff = client, clock, fetch_id_factory, handoff

    def fetch_once(self) -> DischargePollResult:
        response = self.client.fetch("FLOOD")
        fetch_id = self.fetch_id_factory()
        fetched_at = _iso_now(response.fetched_at)
        published_at = _iso_now(max(self.clock(), response.fetched_at))
        data = response.data
        try:
            if type(data.get("latitude")) not in (int, float) or isinstance(data.get("latitude"), bool) or not math.isfinite(float(data["latitude"])) or not -90 <= data["latitude"] <= 90: raise FloodValidationError("flood latitude invalid")
            if type(data.get("longitude")) not in (int, float) or isinstance(data.get("longitude"), bool) or not math.isfinite(float(data["longitude"])) or not -180 <= data["longitude"] <= 180: raise FloodValidationError("flood longitude invalid")
            if data.get("timezone") != "GMT" or data.get("utc_offset_seconds") not in (None, 0): raise FloodValidationError("flood timezone/offset mismatch")
            units, daily = data["daily_units"], data["daily"]
            dates, values = daily["time"], daily["river_discharge"]
            if units.get("river_discharge") != "m³/s" or type(dates) is not list or len(dates) != 3 or type(values) is not list or len(values) != 3: raise FloodValidationError("flood arrays or units invalid")
            parsed = [datetime.strptime(x, "%Y-%m-%d").date() for x in dates]
            if any((parsed[i + 1] - parsed[i]).days != 1 for i in range(2)): raise FloodValidationError("flood dates are not consecutive")
            events = []
            for model_date, value in zip(dates, values):
                _validate_number(value)
                events.append(build_event(source_type="RIVER_DISCHARGE", event_time=f"{model_date}T00:00:00.000Z", model_date=model_date, fetched_at=fetched_at, published_at=published_at, fetch_id=fetch_id, grid_latitude=float(data["latitude"]), grid_longitude=float(data["longitude"]), payload={"river_discharge": value}, units={"river_discharge": "m³/s"}))
            batch = DischargeBatch(tuple(events), tuple(kafka_message_value(e) for e in events), tuple(topic_for_source("RIVER_DISCHARGE") for _ in events), tuple(kafka_message_key(e) for e in events))
            if self.handoff:
                try: self.handoff(batch)
                except Exception as exc: raise HandoffError("RIVER_DISCHARGE batch handoff failed") from exc
            return DischargePollResult("SUCCESS", fetch_id, fetched_at, published_at, batch, None)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return DischargePollResult("FAILED_VALIDATION", fetch_id, fetched_at, published_at, None, str(exc))

