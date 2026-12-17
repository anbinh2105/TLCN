"""Injectable Kafka publisher backed by the durable SQLite outbox."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol
import hashlib
import importlib.metadata

from .producer_state import AckMetadata, OutboxItem, StateStore


class PublisherError(RuntimeError): pass
class RetryablePublishError(PublisherError): pass
class FatalPublishError(PublisherError): pass
class UnknownPublishOutcome(PublisherError): pass


class KafkaFuture(Protocol):
    def get(self, timeout: float | None = None) -> Any: ...


class KafkaTransport(Protocol):
    def send(self, topic: str, *, key: bytes, value: bytes) -> KafkaFuture: ...
    def flush(self, timeout: float | None = None) -> None: ...
    def close(self, timeout: float | None = None) -> None: ...


@dataclass(frozen=True)
class PublisherConfig:
    bootstrap_servers: str = "127.0.0.1:9092"
    acks: str = "all"
    enable_idempotence: bool = True
    retries: int = 3
    max_in_flight_requests_per_connection: int = 1
    request_timeout_ms: int = 30000
    delivery_timeout_ms: int = 120000
    max_block_ms: int = 60000


@dataclass(frozen=True)
class PublishReport:
    attempted: int
    acked: int
    retryable: int
    fatal: int
    unknown: int


def kafka_client_capabilities() -> dict[str, Any]:
    """Inspect installed kafka-python source without constructing a client."""
    version = importlib.metadata.version("kafka-python")
    from kafka import KafkaProducer
    supported = {key: key in KafkaProducer.DEFAULT_CONFIG for key in ("acks", "enable_idempotence", "retries", "max_in_flight_requests_per_connection", "request_timeout_ms", "delivery_timeout_ms", "max_block_ms")}
    return {"version": version, "supported": supported, "future": "kafka.producer.future.FutureRecordMetadata", "send": "KafkaProducer.send", "ack": "FutureRecordMetadata.get"}


def kafka_configuration(config: PublisherConfig | None = None) -> dict[str, Any]:
    c = config or PublisherConfig()
    caps = kafka_client_capabilities()["supported"]
    if not all(caps.values()): raise PublisherError("installed kafka-python lacks required configuration capability")
    return {"bootstrap_servers": c.bootstrap_servers, "acks": c.acks, "enable_idempotence": c.enable_idempotence, "retries": c.retries, "max_in_flight_requests_per_connection": c.max_in_flight_requests_per_connection, "request_timeout_ms": c.request_timeout_ms, "delivery_timeout_ms": c.delivery_timeout_ms, "max_block_ms": c.max_block_ms}


def _ack(value: Any, expected_topic: str) -> AckMetadata:
    topic = getattr(value, "topic", None); partition = getattr(value, "partition", None); offset = getattr(value, "offset", None); timestamp = getattr(value, "timestamp", None)
    if topic != expected_topic or type(partition) is not int or partition < 0 or type(offset) is not int or offset < 0: raise FatalPublishError("invalid Kafka ACK metadata")
    return AckMetadata(topic, partition, offset, timestamp)


class KafkaPublisher:
    """Claim committed outbox records and publish their original bytes."""

    def __init__(self, store: StateStore, transport: KafkaTransport, owner_token: str, *, ack_timeout: float = 30.0, should_stop: Callable[[], bool] = lambda: False):
        self.store, self.transport, self.owner_token, self.ack_timeout, self.should_stop = store, transport, owner_token, ack_timeout, should_stop

    def drain(self, *, limit: int = 100) -> PublishReport:
        if self.should_stop(): return PublishReport(0,0,0,0,0)
        items = self.store.claim_events(self.owner_token, limit=limit)
        counts = [0,0,0,0,0]
        for item in items:
            if self.should_stop(): break
            counts[0] += 1
            try:
                if hashlib.sha256(item.value).hexdigest() != item.value_sha256: raise FatalPublishError("stored Kafka value digest mismatch")
                future = self.transport.send(item.topic, key=item.key, value=item.value)
                ack = _ack(future.get(timeout=self.ack_timeout), item.topic)
                self.store.mark_acked(item.event_id, ack, owner_token=self.owner_token); counts[1] += 1
            except FatalPublishError:
                self.store.mark_blocked(item.event_id, "FATAL_PUBLISH", owner_token=self.owner_token); counts[3] += 1
            except TimeoutError:
                self.store.mark_retryable(item.event_id, "UNKNOWN_ACK", owner_token=self.owner_token); counts[4] += 1
            except Exception as exc:
                category = getattr(exc, "error_category", "RETRYABLE_PUBLISH")
                self.store.mark_retryable(item.event_id, category, owner_token=self.owner_token); counts[2] += 1
        return PublishReport(*counts)

    def close(self, timeout: float | None = None) -> None:
        self.transport.close(timeout=timeout)
