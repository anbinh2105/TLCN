"""Durable SQLite state and outbox primitives for the Open-Meteo producers."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping
import hashlib
import os
import sqlite3
import uuid

from .event_contract import (
    kafka_message_key, kafka_message_value, serialize_event, topic_for_source,
    validate_event,
)

SCHEMA_VERSION = 1
SOURCE_LIMITS = {"FORECAST": 150, "FLOOD": 20}
COMBINED_LIMIT = 170
STATES = {"PENDING", "IN_FLIGHT", "RETRYABLE", "ACKED", "BLOCKED"}
TRANSITIONS = {
    "PENDING": {"IN_FLIGHT"}, "RETRYABLE": {"IN_FLIGHT"},
    "IN_FLIGHT": {"ACKED", "RETRYABLE", "BLOCKED"},
    "ACKED": set(), "BLOCKED": set(),
}


class StateError(RuntimeError): pass
class SchemaVersionError(StateError): pass
class IntegrityConflict(StateError): pass
class OwnershipError(StateError): pass
class InvalidTransition(StateError): pass
class BudgetExceeded(StateError): pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _timestamp(value: str | datetime | None) -> str:
    if value is None: return utc_now()
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    if type(value) is str: return value
    raise StateError("timestamp must be string or datetime")


@dataclass(frozen=True)
class OutboxItem:
    event_id: str
    logical_event_id: str
    fetch_id: str
    source_type: str
    topic: str
    key: bytes
    value: bytes
    value_sha256: str
    state: str
    attempt_count: int
    not_before: str | None


@dataclass(frozen=True)
class AckMetadata:
    topic: str
    partition: int
    offset: int
    timestamp: int | None = None


class _OwnerFile:
    def __init__(self, path: Path):
        self.path, self.handle = path, None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "a+b")
        self.handle.seek(0)
        self.handle.write(b"0")
        self.handle.flush()
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0); msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, IOError) as exc:
            self.handle.close(); self.handle = None
            raise OwnershipError("ownership is held by another process") from exc

    def release(self) -> None:
        if self.handle is None: return
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0); msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close(); self.handle = None


class StateStore:
    """Explicit-path SQLite store; it never opens a production path implicitly."""

    def __init__(self, db_path: str | Path, *, busy_timeout_ms: int = 5000,
                 source_limits: Mapping[str, int] | None = None,
                 combined_limit: int = COMBINED_LIMIT,
                 fault: Callable[[str], None] | None = None):
        if not db_path or str(db_path) == ":memory:":
            raise StateError("a persistent explicit SQLite path is required")
        self.path = Path(db_path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=busy_timeout_ms / 1000, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.busy_timeout_ms = busy_timeout_ms
        self.source_limits = dict(source_limits or SOURCE_LIMITS)
        self.combined_limit = int(combined_limit)
        self.fault = fault
        self._owners: dict[str, _OwnerFile] = {}
        self._configure()
        self.initialize()

    def _configure(self) -> None:
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_ms)}")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")

    def initialize(self) -> None:
        version = int(self.conn.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION: raise SchemaVersionError(f"unsupported schema version: {version}")
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS fetch_runs (
          fetch_id TEXT PRIMARY KEY, source_group TEXT NOT NULL, poll_id TEXT,
          fetched_at TEXT NOT NULL, batch_prepared_at TEXT NOT NULL, status TEXT NOT NULL,
          accepted_count INTEGER NOT NULL CHECK(accepted_count >= 0), rejected_count INTEGER NOT NULL CHECK(rejected_count >= 0),
          created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS forecast_windows (
          id INTEGER PRIMARY KEY, fetch_id TEXT NOT NULL REFERENCES fetch_runs(fetch_id),
          source_type TEXT NOT NULL, expected_start TEXT, expected_end TEXT, actual_start TEXT, actual_end TEXT,
          expected_count INTEGER NOT NULL CHECK(expected_count >= 0), accepted_count INTEGER NOT NULL CHECK(accepted_count >= 0), status TEXT NOT NULL,
          UNIQUE(fetch_id, source_type)
        );
        CREATE TABLE IF NOT EXISTS fetch_source_results (
          fetch_id TEXT NOT NULL REFERENCES fetch_runs(fetch_id), source_type TEXT NOT NULL,
          expected_count INTEGER NOT NULL CHECK(expected_count >= 0), accepted_count INTEGER NOT NULL CHECK(accepted_count >= 0),
          status TEXT NOT NULL, diagnostic TEXT, PRIMARY KEY(fetch_id, source_type)
        );
        CREATE TABLE IF NOT EXISTS outbox_events (
          event_id TEXT PRIMARY KEY, logical_event_id TEXT NOT NULL, fetch_id TEXT NOT NULL REFERENCES fetch_runs(fetch_id),
          payload_hash TEXT NOT NULL, source_type TEXT NOT NULL, topic TEXT NOT NULL, kafka_key BLOB NOT NULL,
          kafka_value BLOB NOT NULL, value_sha256 TEXT NOT NULL, published_at TEXT NOT NULL,
          state TEXT NOT NULL CHECK(state IN ('PENDING','IN_FLIGHT','RETRYABLE','ACKED','BLOCKED')),
          attempt_count INTEGER NOT NULL DEFAULT 0 CHECK(attempt_count >= 0), created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
          next_eligible_at TEXT, last_error_category TEXT, ack_partition INTEGER, ack_offset INTEGER, ack_timestamp INTEGER
        );
        CREATE TABLE IF NOT EXISTS publish_attempts (
          attempt_id TEXT PRIMARY KEY, event_id TEXT NOT NULL REFERENCES outbox_events(event_id), sequence INTEGER NOT NULL,
          started_at TEXT NOT NULL, completed_at TEXT, outcome TEXT, error_category TEXT, diagnostic TEXT,
          ack_topic TEXT, ack_partition INTEGER, ack_offset INTEGER, ack_timestamp INTEGER, UNIQUE(event_id, sequence)
        );
        CREATE TABLE IF NOT EXISTS api_usage_budget (
          utc_date TEXT NOT NULL, source_group TEXT NOT NULL, reserved_count INTEGER NOT NULL CHECK(reserved_count >= 0), updated_at TEXT NOT NULL,
          PRIMARY KEY(utc_date, source_group)
        );
        CREATE TABLE IF NOT EXISTS poll_runs (
          poll_id TEXT PRIMARY KEY, source_group TEXT NOT NULL, poll_type TEXT NOT NULL, started_at TEXT NOT NULL,
          completed_at TEXT, status TEXT, reserved_count INTEGER NOT NULL DEFAULT 0 CHECK(reserved_count >= 0),
          error_category TEXT, not_before TEXT
        );
        CREATE TABLE IF NOT EXISTS ownership (
          scope TEXT PRIMARY KEY, owner_token TEXT NOT NULL, acquired_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_outbox_eligible ON outbox_events(state, next_eligible_at, created_at);
        CREATE INDEX IF NOT EXISTS idx_attempt_event ON publish_attempts(event_id, sequence);
        """)
        self.conn.execute("INSERT OR IGNORE INTO schema_meta(key,value) VALUES('schema_version','1')")
        self.conn.execute("PRAGMA user_version=1")

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        self.conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        try:
            yield self.conn
        except Exception:
            self.conn.rollback(); raise
        else:
            self.conn.commit()

    def reserve_budget(self, source_group: str, now: str | datetime | date) -> int:
        if source_group not in self.source_limits: raise BudgetExceeded("unknown source group")
        if isinstance(now, date) and not isinstance(now, datetime): day = now.isoformat()
        else: day = now.astimezone(timezone.utc).date().isoformat() if isinstance(now, datetime) else str(now)[:10]
        stamp = _timestamp(None)
        with self.transaction():
            row = self.conn.execute("SELECT reserved_count FROM api_usage_budget WHERE utc_date=? AND source_group=?", (day, source_group)).fetchone()
            current = int(row[0]) if row else 0
            combined = self.conn.execute("SELECT COALESCE(SUM(reserved_count),0) FROM api_usage_budget WHERE utc_date=?", (day,)).fetchone()[0]
            if current >= self.source_limits[source_group] or int(combined) >= self.combined_limit: raise BudgetExceeded("API budget exhausted")
            if self.fault: self.fault("budget_before_commit")
            if row: self.conn.execute("UPDATE api_usage_budget SET reserved_count=reserved_count+1, updated_at=? WHERE utc_date=? AND source_group=?", (stamp, day, source_group))
            else: self.conn.execute("INSERT INTO api_usage_budget VALUES(?,?,?,?)", (day, source_group, 1, stamp))
            return current + 1

    def budget_reservation(self, source_group: str):
        """Return the ApiClient-compatible durable reservation adapter."""
        store = self
        class Reservation:
            def reserve(self, group, utc_date, attempt_number):
                if group != source_group: raise BudgetExceeded("source group adapter mismatch")
                store.reserve_budget(group, utc_date)
                return True
        return Reservation()

    def durable_not_before(self, source_group: str):
        store = self
        return lambda: store.latest_not_before(source_group)

    def _assert_owner_token(self, owner_token: str) -> None:
        if not owner_token: raise OwnershipError("owner token required")
        row = self.conn.execute("SELECT 1 FROM ownership WHERE owner_token=?", (owner_token,)).fetchone()
        active = self.conn.execute("SELECT COUNT(*) FROM ownership").fetchone()[0]
        if active and not row: raise OwnershipError("stale or unknown owner token")

    def persist_batch(self, *, fetch_id: str, source_group: str, events: Iterable[Mapping[str, Any]], fetched_at: str, batch_prepared_at: str, status: str = "SUCCESS", rejected_count: int = 0,
                      source_results: Iterable[Mapping[str, Any]] | None = None,
                      forecast_windows: Iterable[Mapping[str, Any]] | None = None) -> int:
        rows = list(events)
        incoming_ids = {validate_event(item["event"] if "event" in item else item)["event_id"] for item in rows}
        now = _timestamp(None)
        with self.transaction():
            existing_fetch = self.conn.execute("SELECT status, accepted_count, rejected_count, source_group FROM fetch_runs WHERE fetch_id=?", (fetch_id,)).fetchone()
            if existing_fetch and (existing_fetch[0] != status or existing_fetch[1] != len(rows) or existing_fetch[2] != rejected_count): raise IntegrityConflict("conflicting fetch metadata")
            if existing_fetch and existing_fetch[3] != source_group: raise IntegrityConflict("conflicting fetch source group")
            if not existing_fetch:
                self.conn.execute("INSERT INTO fetch_runs VALUES(?,?,?,?,?,?,?,?,?)", (fetch_id, source_group, None, _timestamp(fetched_at), _timestamp(batch_prepared_at), status, len(rows), rejected_count, now))
                if self.fault: self.fault("fetch_insert")
            else:
                existing_ids = {r[0] for r in self.conn.execute("SELECT event_id FROM outbox_events WHERE fetch_id=?", (fetch_id,))}
                if existing_ids != incoming_ids: raise IntegrityConflict("conflicting fetch event set")
            for result in source_results or ():
                source_type = result["source_type"]
                values = (fetch_id, source_type, int(result.get("expected_count", 0)), int(result.get("accepted_count", 0)), result["status"], result.get("diagnostic"))
                old = self.conn.execute("SELECT expected_count,accepted_count,status,diagnostic FROM fetch_source_results WHERE fetch_id=? AND source_type=?", (fetch_id, source_type)).fetchone()
                if old and tuple(old) != values[1:]: raise IntegrityConflict("conflicting source diagnostics")
                if not old: self.conn.execute("INSERT INTO fetch_source_results VALUES(?,?,?,?,?,?)", values)
            for window in forecast_windows or ():
                values = (fetch_id, window["source_type"], window.get("expected_start"), window.get("expected_end"), window.get("actual_start"), window.get("actual_end"), int(window.get("expected_count", 0)), int(window.get("accepted_count", 0)), window["status"])
                old = self.conn.execute("SELECT expected_start,expected_end,actual_start,actual_end,expected_count,accepted_count,status FROM forecast_windows WHERE fetch_id=? AND source_type=?", (fetch_id, window["source_type"])).fetchone()
                if old and tuple(old) != values[2:]: raise IntegrityConflict("conflicting forecast window")
                if not old: self.conn.execute("INSERT INTO forecast_windows(fetch_id,source_type,expected_start,expected_end,actual_start,actual_end,expected_count,accepted_count,status) VALUES(?,?,?,?,?,?,?,?,?)", values)
            for item in rows:
                event = validate_event(item["event"] if "event" in item else item)
                value = item.get("value", serialize_event(event)); key = item.get("key", kafka_message_key(event)); topic = item.get("topic", topic_for_source(event["source_type"]))
                if type(value) is not bytes or type(key) is not bytes: raise IntegrityConflict("outbox key/value must be bytes")
                if value != serialize_event(event): raise IntegrityConflict("noncanonical serialized event")
                if key != kafka_message_key(event) or topic != topic_for_source(event["source_type"]): raise IntegrityConflict("routing mismatch")
                digest = hashlib.sha256(value).hexdigest(); old = self.conn.execute("SELECT * FROM outbox_events WHERE event_id=?", (event["event_id"],)).fetchone()
                if old:
                    immutable = (old[1], old[2], old[3], old[4], old[5], bytes(old[6]), bytes(old[7]), old[8], old[9])
                    current = (event["logical_event_id"], fetch_id, event["payload_hash"], event["source_type"], topic, key, value, digest, event["published_at"])
                    if immutable != current: raise IntegrityConflict("conflicting event_id bytes or routing")
                    continue
                if self.fault: self.fault("event_insert")
                self.conn.execute("INSERT INTO outbox_events(event_id,logical_event_id,fetch_id,payload_hash,source_type,topic,kafka_key,kafka_value,value_sha256,published_at,state,attempt_count,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,0,?,?)", (event["event_id"], event["logical_event_id"], fetch_id, event["payload_hash"], event["source_type"], topic, key, value, digest, event["published_at"], "PENDING", now, now))
        return len(rows)

    def acquire_owner(self, scope: str, owner_token: str | None = None) -> str:
        token = owner_token or str(uuid.uuid4()); lock = _OwnerFile(self.path.with_name(self.path.name + "." + scope.lower() + ".lock")); lock.acquire()
        try:
            with self.transaction(): self.conn.execute("INSERT OR REPLACE INTO ownership(scope,owner_token,acquired_at) VALUES(?,?,?)", (scope, token, utc_now()))
        except Exception:
            lock.release(); raise
        self._owners[scope] = lock; return token

    def release_owner(self, scope: str, owner_token: str) -> None:
        row = self.conn.execute("SELECT owner_token FROM ownership WHERE scope=?", (scope,)).fetchone()
        if not row or row[0] != owner_token: raise OwnershipError("owner token mismatch")
        with self.transaction(): self.conn.execute("DELETE FROM ownership WHERE scope=? AND owner_token=?", (scope, owner_token))
        lock = self._owners.pop(scope, None)
        if lock: lock.release()

    def claim_events(self, owner_token: str, *, limit: int = 100, now: str | None = None) -> list[OutboxItem]:
        self._assert_owner_token(owner_token)
        stamp = now or utc_now(); result: list[OutboxItem] = []
        with self.transaction():
            if self.fault: self.fault("claim_before_commit")
            rows = self.conn.execute("SELECT * FROM outbox_events WHERE state IN ('PENDING','RETRYABLE') AND (next_eligible_at IS NULL OR next_eligible_at<=?) ORDER BY created_at,event_id LIMIT ?", (stamp, int(limit))).fetchall()
            for row in rows:
                self.conn.execute("UPDATE outbox_events SET state='IN_FLIGHT',attempt_count=attempt_count+1,updated_at=? WHERE event_id=? AND state IN ('PENDING','RETRYABLE')", (stamp, row[0]))
                result.append(self._item(row, state="IN_FLIGHT", attempt_count=row[11] + 1))
                self._start_attempt(row[0], row[11] + 1, stamp)
        return result

    def _item(self, row: sqlite3.Row, *, state: str | None = None, attempt_count: int | None = None) -> OutboxItem:
        return OutboxItem(row[0], row[1], row[2], row[4], row[5], bytes(row[6]), bytes(row[7]), row[8], state or row[10], attempt_count if attempt_count is not None else row[11], row[13])

    def _start_attempt(self, event_id: str, sequence: int, stamp: str) -> str:
        aid = str(uuid.uuid4()); self.conn.execute("INSERT INTO publish_attempts(attempt_id,event_id,sequence,started_at,outcome) VALUES(?,?,?,?,?)", (aid,event_id,sequence,stamp,"STARTED")); return aid

    def mark_acked(self, event_id: str, ack: AckMetadata, *, now: str | None = None, owner_token: str | None = None) -> None:
        if owner_token is not None: self._assert_owner_token(owner_token)
        stamp = now or utc_now(); row = self.conn.execute("SELECT topic,state FROM outbox_events WHERE event_id=?", (event_id,)).fetchone()
        if not row: raise StateError("unknown outbox event")
        if row[1] == "ACKED": return
        if row[1] != "IN_FLIGHT" or ack.topic != row[0] or ack.partition < 0 or ack.offset < 0: raise InvalidTransition("invalid ACK")
        with self.transaction():
            if self.fault: self.fault("ack_before_commit")
            self.conn.execute("UPDATE outbox_events SET state='ACKED',updated_at=?,ack_partition=?,ack_offset=?,ack_timestamp=? WHERE event_id=?", (stamp,ack.partition,ack.offset,ack.timestamp,event_id))
            self.conn.execute("UPDATE publish_attempts SET completed_at=?,outcome='ACKED',ack_topic=?,ack_partition=?,ack_offset=?,ack_timestamp=? WHERE event_id=? AND sequence=(SELECT attempt_count FROM outbox_events WHERE event_id=?)", (stamp,ack.topic,ack.partition,ack.offset,ack.timestamp,event_id,event_id))

    def mark_retryable(self, event_id: str, category: str, *, not_before: str | None = None, now: str | None = None, owner_token: str | None = None) -> None:
        if owner_token is not None: self._assert_owner_token(owner_token)
        stamp = now or utc_now(); with_tx = self.transaction()
        with with_tx:
            row = self.conn.execute("SELECT state,attempt_count FROM outbox_events WHERE event_id=?", (event_id,)).fetchone()
            if not row or row[0] != "IN_FLIGHT": raise InvalidTransition("event is not in flight")
            self.conn.execute("UPDATE outbox_events SET state='RETRYABLE',next_eligible_at=?,last_error_category=?,updated_at=? WHERE event_id=?", (not_before,category,stamp,event_id))
            self.conn.execute("UPDATE publish_attempts SET completed_at=?,outcome='RETRYABLE',error_category=? WHERE event_id=? AND sequence=?", (stamp,category,event_id,row[1]))

    def mark_blocked(self, event_id: str, category: str, *, now: str | None = None, owner_token: str | None = None) -> None:
        if owner_token is not None: self._assert_owner_token(owner_token)
        stamp = now or utc_now()
        with self.transaction():
            row = self.conn.execute("SELECT state,attempt_count FROM outbox_events WHERE event_id=?", (event_id,)).fetchone()
            if not row or row[0] != "IN_FLIGHT": raise InvalidTransition("event is not in flight")
            self.conn.execute("UPDATE outbox_events SET state='BLOCKED',last_error_category=?,updated_at=? WHERE event_id=?", (category,stamp,event_id))
            self.conn.execute("UPDATE publish_attempts SET completed_at=?,outcome='BLOCKED',error_category=? WHERE event_id=? AND sequence=?", (stamp,category,event_id,row[1]))

    def set_not_before(self, source_group: str, not_before: str) -> None:
        with self.transaction():
            old = self.conn.execute("SELECT not_before FROM poll_runs WHERE poll_id=?", ("gate-"+source_group,)).fetchone()
            if old and old[0] >= not_before: return
            if old:
                self.conn.execute("UPDATE poll_runs SET started_at=?,status='DEFERRED',not_before=? WHERE poll_id=?", (utc_now(),not_before,"gate-"+source_group))
            else:
                self.conn.execute("INSERT INTO poll_runs(poll_id,source_group,poll_type,started_at,status,not_before) VALUES(?,?,?,?,?,?)", ("gate-"+source_group,source_group,"deferred",utc_now(),"DEFERRED",not_before))

    def latest_not_before(self, source_group: str) -> str | None:
        row = self.conn.execute("SELECT MAX(not_before) FROM poll_runs WHERE source_group=?", (source_group,)).fetchone(); return row[0]

    def recover_in_flight(self) -> int:
        with self.transaction():
            cur = self.conn.execute("UPDATE outbox_events SET state='RETRYABLE',last_error_category='UNKNOWN_ACK',updated_at=? WHERE state='IN_FLIGHT'", (utc_now(),)); return cur.rowcount

    def integrity(self) -> tuple[str, list[sqlite3.Row]]:
        check = self.conn.execute("PRAGMA integrity_check").fetchone()[0]
        foreign = self.conn.execute("PRAGMA foreign_key_check").fetchall()
        return check, foreign

    def close(self) -> None:
        for scope in list(self._owners):
            try:
                row = self.conn.execute("SELECT owner_token FROM ownership WHERE scope=?", (scope,)).fetchone()
                if row: self.release_owner(scope, row[0])
            except Exception: pass
        self.conn.close()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()
