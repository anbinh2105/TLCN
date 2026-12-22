"""Shared time contract for Final V1 Historical Replay inference."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


BUSINESS_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
BUSINESS_OFFSET = timedelta(hours=7)
REPLAY_START = datetime(2021, 1, 1, 0, 0, tzinfo=BUSINESS_TZ)
REPLAY_END = datetime(2026, 1, 1, 0, 0, tzinfo=BUSINESS_TZ)  # exclusive
REPLAY_HORIZONS = (1, 3, 6)


class ReplayScopeError(ValueError):
    """Forecast origin or target lies outside the Historical Replay contract."""


def validate_replay_origin(value: str | datetime) -> datetime:
    """Return an hour-aligned Ho Chi Minh timestamp whose targets stay in range.

    Naive timestamps and offsets other than +07:00 are rejected so callers
    cannot silently reinterpret an instant in a different timezone.
    """
    if isinstance(value, str):
        try:
            origin = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ReplayScopeError("forecast_origin must be a valid ISO-8601 timestamp") from exc
    elif isinstance(value, datetime):
        origin = value
    else:
        raise ReplayScopeError("forecast_origin must be a timezone-aware timestamp")

    if origin.tzinfo is None or origin.utcoffset() != BUSINESS_OFFSET:
        raise ReplayScopeError("forecast_origin must use Asia/Ho_Chi_Minh timezone (+07:00)")
    origin = origin.astimezone(BUSINESS_TZ)
    if origin.minute or origin.second or origin.microsecond:
        raise ReplayScopeError("forecast_origin must be aligned exactly to an hour")
    if not REPLAY_START <= origin < REPLAY_END:
        raise ReplayScopeError("forecast_origin must be in Historical Replay [2021-01-01, 2026-01-01)")
    if any(not REPLAY_START <= origin + timedelta(hours=h) < REPLAY_END
           for h in REPLAY_HORIZONS):
        raise ReplayScopeError("Every target_time must remain inside Historical Replay [2021-01-01, 2026-01-01)")
    return origin


def validate_target_time(value: str | datetime) -> datetime:
    """Validate a single response target timestamp without shifting its zone."""
    if isinstance(value, str):
        try:
            target = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ReplayScopeError("target_time must be a valid ISO-8601 timestamp") from exc
    elif isinstance(value, datetime):
        target = value
    else:
        raise ReplayScopeError("target_time must be a timezone-aware timestamp")
    if target.tzinfo is None or target.utcoffset() != BUSINESS_OFFSET:
        raise ReplayScopeError("target_time must use Asia/Ho_Chi_Minh timezone (+07:00)")
    target = target.astimezone(BUSINESS_TZ)
    if target.minute or target.second or target.microsecond:
        raise ReplayScopeError("target_time must be aligned exactly to an hour")
    if not REPLAY_START <= target < REPLAY_END:
        raise ReplayScopeError("target_time must be inside Historical Replay [2021-01-01, 2026-01-01)")
    return target
