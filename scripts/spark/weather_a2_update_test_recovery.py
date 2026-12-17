"""Strict, TEST-only recovery for the Weather A2 UPDATE manifest.

Recovery evidence is not an original upload receipt.
The recovery manifest uses MinIO LastModified as its timestamp source.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from weather_a2_update_test_upload import (
    EXPECTED_BUCKET,
    EXPECTED_OBJECT_KEY,
    EXPECTED_SHA256,
    EXPECTED_SIZE,
)

from weather_a2_update_test_manifest_writer import (
    EXPECTED_MANIFEST,
    EXPECTED_BATCH_ID,
    EXPECTED_SOURCE,
    EXPECTED_SOURCE_FILE,
    EXPECTED_AUTHORIZED_OBJECT,
)

from transformation.silver.weather_environment import (
    TEST_PER_BATCH_MANIFEST_ROOT,
    validate_test_manifest_path,
)

EXPECTED_EVIDENCE = (
    Path(TEST_PER_BATCH_MANIFEST_ROOT)
    / "20261110_020000_recovery_evidence.json"
)

EXPECTED_INCIDENT = "UPLOAD_SUCCEEDED_RECEIPT_NOT_PERSISTED"


def _parse_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a timestamp string.")

    timestamp = datetime.fromisoformat(value)

    if timestamp.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone.")

    return timestamp.astimezone(timezone.utc)


def verify_recovery_evidence(
    client: Any,
    *,
    evidence_path: Path = EXPECTED_EVIDENCE,
) -> dict[str, Any]:
    """Verify exact recovery evidence against current MinIO object."""

    if evidence_path != EXPECTED_EVIDENCE:
        raise ValueError("Unexpected TEST recovery evidence path.")

    if not evidence_path.is_file():
        raise FileNotFoundError("TEST recovery evidence is missing.")

    evidence = json.loads(
        evidence_path.read_text(encoding="utf-8")
    )

    expected_fields = {
        "evidence_schema_version": "1",
        "evidence_type": "POST_UPLOAD_RECOVERY_VERIFICATION",
        "environment": "test",
        "incident": EXPECTED_INCIDENT,
        "batch_id": EXPECTED_BATCH_ID,
        "object_uri": f"s3a://{EXPECTED_BUCKET}/{EXPECTED_OBJECT_KEY}",
        "file_size": EXPECTED_SIZE,
        "sha256": EXPECTED_SHA256,
        "metadata_sha256_verified": True,
        "content_sha256_verified": True,
        "original_upload_receipt_available": False,
        "original_upload_timestamp_attested": False,
    }

    for field, expected in expected_fields.items():
        actual = evidence.get(field)

        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(
                f"Recovery evidence field mismatch: {field}"
            )

    object_time = _parse_timestamp(
        evidence.get("object_last_modified"),
        "object_last_modified",
    )

    recovery_time = _parse_timestamp(
        evidence.get("recovery_verified_at"),
        "recovery_verified_at",
    )

    if object_time > recovery_time:
        raise ValueError(
            "Object timestamp is after recovery verification."
        )

    info = client.head_object(
        Bucket=EXPECTED_BUCKET,
        Key=EXPECTED_OBJECT_KEY,
    )

    if info.get("ContentLength") != EXPECTED_SIZE:
        raise ValueError("Remote object size mismatch.")

    metadata = info.get("Metadata") or {}

    if metadata.get("sha256") != EXPECTED_SHA256:
        raise ValueError("Remote SHA256 metadata mismatch.")

    if info.get("ETag") != evidence.get("object_etag"):
        raise ValueError("Remote ETag differs from recovery evidence.")

    if info.get("VersionId") != evidence.get("object_version_id"):
        raise ValueError(
            "Remote VersionId differs from recovery evidence."
        )

    remote_time = info.get("LastModified")

    if remote_time is None:
        raise ValueError("Remote LastModified is missing.")

    if remote_time.astimezone(timezone.utc) != object_time:
        raise ValueError(
            "Remote LastModified differs from recovery evidence."
        )

    response = client.get_object(
        Bucket=EXPECTED_BUCKET,
        Key=EXPECTED_OBJECT_KEY,
    )

    try:
        content = response["Body"].read()
    finally:
        response["Body"].close()

    if len(content) != EXPECTED_SIZE:
        raise ValueError("Remote object content size mismatch.")

    if hashlib.sha256(content).hexdigest() != EXPECTED_SHA256:
        raise ValueError("Remote object content SHA256 mismatch.")

    return {
        "evidence": evidence,
        "object_last_modified": object_time.isoformat(),
    }


def create_recovery_test_manifest(
    client: Any,
    *,
    authorize_recovery: bool = False,
    manifest_path: Path = EXPECTED_MANIFEST,
    evidence_path: Path = EXPECTED_EVIDENCE,
) -> dict[str, Any]:
    """Create one TEST manifest from verified recovery evidence."""

    if authorize_recovery is not True:
        raise PermissionError(
            "Explicit TEST recovery authorization is required."
        )

    if manifest_path != EXPECTED_MANIFEST:
        raise ValueError("Unexpected TEST manifest path.")

    validated = Path(
        validate_test_manifest_path(
            str(manifest_path),
            batch_id=EXPECTED_BATCH_ID,
        )
    )

    if validated != manifest_path.resolve(strict=False):
        raise ValueError("Invalid TEST manifest path.")

    if not manifest_path.parent.is_dir():
        raise FileNotFoundError(
            "TEST manifest directory does not exist."
        )

    if manifest_path.exists():
        raise FileExistsError(
            "TEST manifest already exists; overwrite refused."
        )

    verification = verify_recovery_evidence(
        client,
        evidence_path=evidence_path,
    )

    record = {
        "batch_id": EXPECTED_BATCH_ID,
        "source": EXPECTED_SOURCE,
        "source_file": EXPECTED_SOURCE_FILE,
        "object_path": EXPECTED_AUTHORIZED_OBJECT,
        "ingestion_timestamp": verification[
            "object_last_modified"
        ],
        "file_size": EXPECTED_SIZE,
        "checksum": EXPECTED_SHA256,
        "record_count": 1,
        "status": "SUCCESS",
    }

    payload = (
        json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL

    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY

    fd = os.open(manifest_path, flags, 0o600)

    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())

    return record