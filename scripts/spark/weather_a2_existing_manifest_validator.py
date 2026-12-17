"""Read-only validator for the existing Weather A2 TEST Manifest.

This module validates the persistent signed receipt, one JSONL Manifest record,
and the exact uploaded TEST object.  It has no write-capable storage operation
and performs at most one ``head_object`` call when used with a real client.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Any

from weather_a2_test_manifest_writer import _verify_uploaded_object
from weather_a2_test_upload import (
    EXPECTED_BUCKET,
    EXPECTED_OBJECT_KEY,
    EXPECTED_RECEIPT_PATH,
    EXPECTED_SHA256,
    EXPECTED_SIZE,
    verify_receipt_document,
)
from transformation.silver.weather_environment import (
    TEST_BRONZE_ROOT,
    TEST_MANIFEST_PREFIX,
    TEST_TARGET,
    WeatherEnvironment,
)


EXPECTED_BATCH_ID = "20261110_010000"
EXPECTED_SOURCE = "weather"
EXPECTED_SOURCE_FILE = "weather_insert_02.csv"
EXPECTED_RECORD_COUNT = 1
EXPECTED_MANIFEST = Path("/opt/weather-a2-test-manifests/20261110_010000.jsonl")
EXPECTED_TEST_ENVIRONMENT = WeatherEnvironment(
    name="test",
    manifest_path=str(EXPECTED_MANIFEST),
    bronze_root=TEST_BRONZE_ROOT,
    manifest_prefix=TEST_MANIFEST_PREFIX,
    target_table=TEST_TARGET,
)


def _read_one_manifest_record(manifest_text: str) -> dict[str, Any]:
    """Parse exactly one non-empty JSONL record without writing anything."""

    records = []
    for line_number, line in enumerate(manifest_text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed Manifest JSON at line {line_number}.") from exc
        if not isinstance(record, dict):
            raise ValueError("Manifest JSONL record must be an object.")
        records.append(record)

    if len(records) != 1:
        raise ValueError("Exactly one Weather Manifest record is required.")
    return records[0]


def _require_timezone_aware(timestamp: Any) -> None:
    if not isinstance(timestamp, str) or not timestamp:
        raise ValueError("Manifest ingestion_timestamp must be a non-empty string.")
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError as exc:
        raise ValueError("Manifest ingestion_timestamp is not ISO-8601.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Manifest ingestion_timestamp must be timezone-aware.")


def validate_manifest_record(record: dict[str, Any], receipt: Any) -> None:
    """Validate the exact V1 record and its identity with the signed receipt."""

    # Reuse the existing Weather V1 schema, path, source, status and type rules.
    from transformation.silver.weather_environment import validate_manifest_schema

    validate_manifest_schema(
        EXPECTED_BATCH_ID,
        {EXPECTED_SOURCE: [record]},
        environment=EXPECTED_TEST_ENVIRONMENT,
    )

    expected = {
        "batch_id": EXPECTED_BATCH_ID,
        "source": EXPECTED_SOURCE,
        "source_file": EXPECTED_SOURCE_FILE,
        "object_path": EXPECTED_OBJECT_KEY,
        "checksum": EXPECTED_SHA256,
        "file_size": EXPECTED_SIZE,
        "record_count": EXPECTED_RECORD_COUNT,
        "status": "SUCCESS",
    }
    for field, value in expected.items():
        if record.get(field) != value:
            raise ValueError(f"Manifest field {field!r} does not match the TEST contract.")

    _require_timezone_aware(record.get("ingestion_timestamp"))

    receipt_values = {
        "batch_id": receipt.batch_id,
        "source_file": EXPECTED_SOURCE_FILE,
        "object_path": receipt.key,
        "checksum": receipt.sha256,
        "file_size": receipt.file_size,
        "record_count": receipt.record_count,
    }
    for field, value in receipt_values.items():
        if record.get(field) != value:
            raise ValueError(f"Receipt and Manifest disagree on {field!r}.")

    if receipt.bucket != EXPECTED_BUCKET or receipt.key != EXPECTED_OBJECT_KEY:
        raise ValueError("Receipt object identity is outside the exact TEST scope.")
    if record["ingestion_timestamp"] != receipt.upload_completed_at:
        raise ValueError("Receipt and Manifest ingestion timestamps differ.")


def validate_existing_manifest(
    manifest_text: str,
    receipt_document: dict[str, Any],
    client: Any,
    *,
    secret: str,
) -> dict[str, Any]:
    """Validate receipt, Manifest and exact remote object using one HEAD only."""

    receipt = verify_receipt_document(receipt_document, secret=secret)
    record = _read_one_manifest_record(manifest_text)
    validate_manifest_record(record, receipt)

    # Existing verification performs exactly one HEAD on the allowlisted object.
    _verify_uploaded_object(client, receipt)
    return {
        "status": "PASS",
        "batch_id": EXPECTED_BATCH_ID,
        "object_key": EXPECTED_OBJECT_KEY,
        "manifest_record_count": 1,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only Weather A2 TEST Manifest validator")
    parser.add_argument("--manifest", default=str(EXPECTED_MANIFEST))
    parser.add_argument("--receipt", default=str(EXPECTED_RECEIPT_PATH))
    args = parser.parse_args()

    if Path(args.manifest) != EXPECTED_MANIFEST or Path(args.receipt) != EXPECTED_RECEIPT_PATH:
        print("VALIDATION_FAIL: only the exact TEST Manifest and receipt paths are allowed.")
        return 1

    try:
        secret = __import__("os").environ.get("WEATHER_A2_RECEIPT_HMAC_SECRET")
        if not secret:
            raise RuntimeError("HMAC secret is missing.")
        manifest_text = Path(args.manifest).read_text(encoding="utf-8")
        receipt_document = json.loads(Path(args.receipt).read_text(encoding="utf-8"))

        # Client creation is lazy and only the verifier's one HEAD is allowed.
        from weather_a2_test_upload import create_test_s3_client

        result = validate_existing_manifest(
            manifest_text,
            receipt_document,
            create_test_s3_client(),
            secret=secret,
        )
        print(f"VALIDATION_PASS: batch_id={result['batch_id']} manifest_record_count=1")
        return 0
    except Exception as exc:  # fail closed without printing secrets or signatures
        print(f"VALIDATION_FAIL: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

