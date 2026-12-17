"""Controlled S3.7 synthetic Kafka producer; runtime execution is explicit."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Callable
from typing import Any, Dict, Optional

from s37_kafka_test_contract import (
    EXPECTED_END_OFFSET_EXCLUSIVE,
    EXPECTED_START_OFFSET,
    PRODUCER_BOOTSTRAP,
    TEST_PARTITION,
    TEST_TOPIC,
    ContractError,
    fixture,
    validate_topic,
    validate_complete_dataset,
)


class SeedFailure(ContractError):
    def __init__(self, code: str, evidence: Dict[str, Any]):
        super().__init__(code)
        self.evidence = evidence


CONSUMER_REQUEST_TIMEOUT_MS = 30000
OFFSET_QUERY_TIMEOUT_MS = 10000
CONSUMER_CLOSE_TIMEOUT_MS = 10000
PRODUCER_REQUEST_TIMEOUT_MS = 10000
PRODUCER_DELIVERY_TIMEOUT_MS = 15000
PRODUCER_MAX_BLOCK_MS = 15000
PRODUCER_CLOSE_TIMEOUT_SECONDS = 15
ACK_TIMEOUT_SECONDS = 15


def _failure_evidence(
    args: argparse.Namespace,
    results: list[Dict[str, Any]],
    attempted_count: int,
    pre_seed: Optional[Dict[str, Any]],
    post_seed: Optional[Dict[str, Any]],
    failure_stage: str,
    primary_failure: Optional[str],
    cleanup_failures: list[str],
) -> Dict[str, Any]:
    return {
        "mode": "seed",
        "topic": args.topic,
        "bootstrap_server": args.bootstrap_server,
        "expected_message_count": 6,
        "attempted_message_count": attempted_count,
        "acknowledged_message_count": sum(item.get("delivery_status") == "ACKNOWLEDGED" for item in results),
        "delivery_unknown_count": sum(item.get("delivery_status") == "DELIVERY_UNKNOWN" for item in results),
        "not_attempted_count": len(fixture()) - attempted_count,
        "delivery_results": results,
        "pre_seed_offsets": pre_seed,
        "post_seed_offsets": post_seed,
        "failure_stage": failure_stage,
        "primary_failure": primary_failure,
        "cleanup_failures": cleanup_failures,
        "cleanup_status": "FAIL" if cleanup_failures else "PASS",
        "overall_status": "FAIL",
    }


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TLCN S3.7 controlled Kafka seed")
    parser.add_argument("--topic", required=True)
    parser.add_argument("--bootstrap-server", required=True)
    parser.add_argument("--confirm-seed", action="store_true")
    return parser.parse_args(argv)


def _load_kafka_clients() -> tuple[Any, Any, Any]:
    from kafka import KafkaConsumer, KafkaProducer
    from kafka import TopicPartition
    return KafkaProducer, KafkaConsumer, TopicPartition


def _read_offsets(bootstrap: str, topic: str) -> Dict[str, Any]:
    _, consumer_class, topic_partition_class = _load_kafka_clients()
    consumer = consumer_class(
        bootstrap_servers=[bootstrap],
        group_id=None,
        enable_auto_commit=False,
        allow_auto_create_topics=False,
        request_timeout_ms=CONSUMER_REQUEST_TIMEOUT_MS,
    )
    primary_failure: Optional[Exception] = None
    result: Optional[Dict[str, Any]] = None
    try:
        partitions = consumer.partitions_for_topic(topic)
        if partitions != {TEST_PARTITION}:
            raise ContractError("TOPIC_PARTITION_CONTRACT_MISMATCH")
        tp = topic_partition_class(topic, TEST_PARTITION)
        beginning = consumer.beginning_offsets([tp], timeout_ms=OFFSET_QUERY_TIMEOUT_MS)[tp]
        ending = consumer.end_offsets([tp], timeout_ms=OFFSET_QUERY_TIMEOUT_MS)[tp]
        result = {"partitions": sorted(partitions), "earliest": beginning, "latest": ending}
    except Exception as exc:
        primary_failure = exc
    finally:
        try:
            consumer.close(autocommit=False, timeout_ms=CONSUMER_CLOSE_TIMEOUT_MS)
        except Exception as exc:
            if primary_failure is None:
                raise SeedFailure("OFFSET_CONSUMER_CLOSE_FAILURE", {"primary_failure": None, "cleanup_failures": [type(exc).__name__]}) from exc
            else:
                raise SeedFailure("OFFSET_QUERY_AND_CONSUMER_CLOSE_FAILURE", {"primary_failure": type(primary_failure).__name__, "cleanup_failures": [type(exc).__name__]}) from primary_failure
    if primary_failure is not None:
        raise primary_failure
    assert result is not None
    return result


def _build_producer(bootstrap: str) -> Any:
    KafkaProducer, _, _ = _load_kafka_clients()
    return KafkaProducer(
        bootstrap_servers=[bootstrap],
        acks="all",
        enable_idempotence=False,
        retries=0,
        allow_auto_create_topics=False,
        request_timeout_ms=PRODUCER_REQUEST_TIMEOUT_MS,
        delivery_timeout_ms=PRODUCER_DELIVERY_TIMEOUT_MS,
        max_block_ms=PRODUCER_MAX_BLOCK_MS,
        max_in_flight_requests_per_connection=1,
        linger_ms=0,
    )


def run_seed(args: argparse.Namespace, producer: Any = None, offset_reader: Any = None) -> Dict[str, Any]:
    validate_topic(args.topic, args.bootstrap_server)
    if not args.confirm_seed:
        raise ContractError("SEED_CONFIRMATION_REQUIRED")
    if args.topic != TEST_TOPIC or args.bootstrap_server != PRODUCER_BOOTSTRAP:
        raise ContractError("PRODUCER_ENDPOINT_NOT_ALLOWED")
    fixture_records = fixture()
    validate_complete_dataset([{"topic": TEST_TOPIC, "partition": TEST_PARTITION, "offset": index, "key": item["event_id"], "value": json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False)} for index, item in enumerate(fixture_records)])
    read_offsets: Callable[[str, str], Dict[str, Any]] = offset_reader or _read_offsets
    pre_seed = read_offsets(args.bootstrap_server, args.topic)
    if pre_seed["earliest"] != EXPECTED_START_OFFSET or pre_seed["latest"] != EXPECTED_START_OFFSET:
        raise ContractError("TEST_TOPIC_NOT_EMPTY")
    active_producer = producer or _build_producer(args.bootstrap_server)
    results: list[Dict[str, Any]] = []
    attempted_count = 0
    primary_failure: Optional[Exception] = None
    cleanup_failures: list[str] = []
    try:
        for item in fixture_records:
            attempted_count += 1
            raw = json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            try:
                future = active_producer.send(args.topic, key=item["event_id"].encode("utf-8"), value=raw, partition=TEST_PARTITION)
                metadata = future.get(timeout=ACK_TIMEOUT_SECONDS)
            except Exception as exc:
                results.append({"event_id": item["event_id"], "delivery_status": "DELIVERY_UNKNOWN", "exception_type": type(exc).__name__})
                primary_failure = SeedFailure("DELIVERY_UNKNOWN", {})
                break
            result = {"event_id": item["event_id"], "topic": metadata.topic, "partition": metadata.partition, "offset": metadata.offset, "delivery_status": "ACKNOWLEDGED"}
            results.append(result)
            if result["topic"] != TEST_TOPIC or result["partition"] != TEST_PARTITION or result["offset"] != len(results) - 1:
                primary_failure = SeedFailure("DELIVERY_METADATA_MISMATCH", {})
                break
        if primary_failure is None:
            try:
                active_producer.flush(timeout=PRODUCER_CLOSE_TIMEOUT_SECONDS)
            except Exception as exc:
                primary_failure = SeedFailure("PRODUCER_FLUSH_FAILURE", {})
    finally:
        try:
            active_producer.close(timeout=PRODUCER_CLOSE_TIMEOUT_SECONDS)
        except Exception as exc:
            cleanup_failures.append(type(exc).__name__)
    if primary_failure is not None or cleanup_failures:
        code = str(primary_failure) if primary_failure is not None else "PRODUCER_CLOSE_FAILURE"
        raise SeedFailure(code, _failure_evidence(args, results, attempted_count, pre_seed, None, "PRODUCER_DELIVERY_OR_CLEANUP", code, cleanup_failures))
    try:
        post_seed = read_offsets(args.bootstrap_server, args.topic)
    except Exception as exc:
        raise SeedFailure("POST_SEED_OFFSET_QUERY_FAILURE", _failure_evidence(args, results, attempted_count, pre_seed, None, "POST_SEED_OFFSET_VERIFICATION", type(exc).__name__, [])) from exc
    if post_seed["earliest"] != EXPECTED_START_OFFSET or post_seed["latest"] != EXPECTED_END_OFFSET_EXCLUSIVE:
        raise SeedFailure("POST_SEED_OFFSETS_MISMATCH", _failure_evidence(args, results, attempted_count, pre_seed, post_seed, "POST_SEED_OFFSET_VERIFICATION", "POST_SEED_OFFSETS_MISMATCH", []))
    return {"mode": "seed", "topic": args.topic, "bootstrap_server": args.bootstrap_server, "expected_message_count": 6, "attempted_message_count": len(results), "acknowledged_message_count": len(results), "delivery_results": results, "pre_seed_offsets": pre_seed, "post_seed_offsets": post_seed, "cleanup_status": "PASS", "overall_status": "PASS"}


def main(argv: Optional[list[str]] = None) -> int:
    args = None
    try:
        args = _parse_args(argv)
        result = run_seed(args)
        print(json.dumps(result, sort_keys=True))
        return 0
    except SystemExit:
        raise
    except SeedFailure as exc:
        report = {"mode": "seed", "topic": args.topic if args is not None else None, "overall_status": "FAIL", "failure_stage": "PRODUCER_RUNTIME", "diagnostic_code": "S37_" + str(exc).upper(), "cleanup_status": "NOT_AVAILABLE"}
        report.update(exc.evidence)
        report.setdefault("diagnostic_code", "S37_" + str(exc).upper())
        report.setdefault("exception_type", type(exc).__name__)
        print(json.dumps(report, sort_keys=True))
        return 1
    except Exception as exc:
        print(json.dumps({"mode": "seed", "overall_status": "FAIL", "failure_stage": "PRODUCER_RUNTIME", "exception_type": type(exc).__name__, "diagnostic_code": "S37_" + type(exc).__name__.upper()}, sort_keys=True))
        return 2 if isinstance(exc, (ContractError, ValueError)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
