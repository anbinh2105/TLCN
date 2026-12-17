"""Fail-closed TEST-only uploader for the approved Weather UPDATE fixture.

This module has no import-time network or execution side effects. Runtime upload
requires an explicit authorization flag and an injected S3-compatible client.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_LOCAL_FIXTURE = PROJECT_ROOT / "diagnostics/weather/a2_local_update_01/weather_update_01_utf8.csv"
EXPECTED_BUCKET = "flood-lakehouse"
EXPECTED_OBJECT_KEY = (
    "bronze-test/weather/run_id=WX_A2_RUN_PROPOSAL_20261110_01/"
    "scenario=UPDATE/batch_id=20261110_020000/weather_update_01_utf8.csv"
)
EXPECTED_URI = f"s3a://{EXPECTED_BUCKET}/{EXPECTED_OBJECT_KEY}"
EXPECTED_SIZE = 176
EXPECTED_SHA256 = "784f2aaef2166005d7027dafe78178cd1e4d8705e5689e39f0aa446727a0c997"
RECEIPT_SCHEMA_VERSION = "1"
RECEIPT_HMAC_ENV = "WEATHER_A2_RECEIPT_HMAC_SECRET"
EXPECTED_RECEIPT_PATH = Path(
    "/opt/weather-a2-test-manifests/receipts/20261110_020000.json"
)
EXPECTED_HEADER = [
    "timestamp",
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "wind_direction",
    "latitude",
    "longitude",
]
EXPECTED_ROW = [
    "2026-11-07 01:00:00",
    "29.5",
    "78.0",
    "1010.0",
    "3.0",
    "120.0",
    "10.0",
    "105.75",
]
_RECEIPT_TOKEN = object()


@dataclass(frozen=True)
class UploadReceipt:
    bucket: str
    key: str
    batch_id: str
    sha256: str
    file_size: int
    record_count: int
    upload_completed_at: str
    verified: bool
    etag: str | None
    version_id: str | None
    _token: object


def _receipt_secret(secret: str | None = None) -> bytes:
    value = secret if secret is not None else os.environ.get(RECEIPT_HMAC_ENV)
    if not value or len(value.encode("utf-8")) < 32:
        raise RuntimeError("A runtime HMAC secret of at least 32 bytes is required.")
    return value.encode("utf-8")


def receipt_payload(receipt: UploadReceipt) -> dict[str, Any]:
    if not isinstance(receipt, UploadReceipt) or not receipt.verified:
        raise ValueError("Only a verified UploadReceipt can be signed.")
    return {
        "receipt_schema_version": RECEIPT_SCHEMA_VERSION,
        "bucket": receipt.bucket,
        "key": receipt.key,
        "batch_id": receipt.batch_id,
        "sha256": receipt.sha256,
        "file_size": receipt.file_size,
        "record_count": receipt.record_count,
        "upload_completed_at": receipt.upload_completed_at,
        "object_etag": receipt.etag,
        "object_version_id": receipt.version_id,
        "post_upload_verified": receipt.verified,
    }


def _canonical_json(value: dict[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")


def signed_receipt_document(receipt: UploadReceipt, *, secret: str | None = None) -> dict[str, Any]:
    payload = receipt_payload(receipt)
    signature = hmac.new(_receipt_secret(secret), _canonical_json(payload), hashlib.sha256).hexdigest()
    return {**payload, "hmac_sha256": signature}


def verify_receipt_document(document: dict[str, Any], *, secret: str | None = None) -> UploadReceipt:
    if not isinstance(document, dict) or not isinstance(document.get("hmac_sha256"), str):
        raise ValueError("Signed receipt is missing its HMAC.")
    signature = document["hmac_sha256"]
    payload = {key: value for key, value in document.items() if key != "hmac_sha256"}
    expected = hmac.new(_receipt_secret(secret), _canonical_json(payload), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected):
        raise ValueError("Signed receipt HMAC verification failed.")
    if payload.get("receipt_schema_version") != RECEIPT_SCHEMA_VERSION:
        raise ValueError("Unsupported receipt schema version.")
    if payload.get("bucket") != EXPECTED_BUCKET or payload.get("key") != EXPECTED_OBJECT_KEY:
        raise ValueError("Signed receipt object identity is outside the TEST allowlist.")
    if payload.get("batch_id") != "20261110_020000":
        raise ValueError("Signed receipt batch is not allowed.")
    if payload.get("sha256") != EXPECTED_SHA256 or payload.get("file_size") != EXPECTED_SIZE:
        raise ValueError("Signed receipt fixture metadata is invalid.")
    if payload.get("record_count") != 1 or payload.get("post_upload_verified") is not True:
        raise ValueError("Signed receipt verification fields are invalid.")
    if not isinstance(payload.get("upload_completed_at"), str):
        raise ValueError("Signed receipt timestamp must include timezone information.")
    try:
        timestamp = datetime.fromisoformat(payload["upload_completed_at"])
    except ValueError as exc:
        raise ValueError("Signed receipt timestamp is invalid.") from exc
    if timestamp.utcoffset() is None:
        raise ValueError("Signed receipt timestamp must include timezone information.")
    return UploadReceipt(
        bucket=payload["bucket"], key=payload["key"], batch_id=payload["batch_id"],
        sha256=payload["sha256"], file_size=payload["file_size"],
        record_count=payload["record_count"], upload_completed_at=payload["upload_completed_at"],
        verified=payload["post_upload_verified"], etag=payload.get("object_etag"),
        version_id=payload.get("object_version_id"), _token=_RECEIPT_TOKEN,
    )


def write_signed_receipt(receipt: UploadReceipt, *, receipt_path: Path = EXPECTED_RECEIPT_PATH, secret: str | None = None) -> dict[str, Any]:
    document = signed_receipt_document(receipt, secret=secret)
    if receipt_path != EXPECTED_RECEIPT_PATH or receipt_path.parent.name != "receipts":
        raise ValueError("Only the exact TEST receipt path is allowed.")
    if not receipt_path.parent.is_dir():
        raise FileNotFoundError("TEST receipt directory must already exist.")
    payload = (_canonical_json(document) + b"\n")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(receipt_path, flags, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return document


def create_test_s3_client() -> Any:
    """Create the TEST S3 client only at explicit runtime execution time."""
    endpoint = os.environ.get("MINIO_ENDPOINT")
    access_key = os.environ.get("MINIO_ACCESS_KEY")
    secret_key = os.environ.get("MINIO_SECRET_KEY")
    if not endpoint or not access_key or not secret_key:
        raise RuntimeError("TEST S3 endpoint and credentials must be supplied at runtime.")
    if not endpoint.startswith(("http://", "https://")):
        endpoint = f"http://{endpoint}"

    import boto3  # type: ignore
    from botocore.config import Config  # type: ignore

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="us-east-1",
        config=Config(
            signature_version="s3v4",
            retries={"total_max_attempts": 1, "mode": "standard"},
        ),
    )


def _expected_key(uri: str) -> str:
    parsed = urlsplit(uri)
    if parsed.scheme != "s3a" or parsed.netloc != EXPECTED_BUCKET:
        raise ValueError("Only the approved TEST bucket is allowed.")
    if parsed.query or parsed.fragment or "*" in parsed.path or "?" in parsed.path:
        raise ValueError("Destination URI contains unsupported wildcard/query data.")
    key = parsed.path.lstrip("/")
    if key != EXPECTED_OBJECT_KEY or ".." in key.split("/"):
        raise ValueError("Destination object is outside the exact UPDATE allowlist.")
    if key.startswith("bronze/") or not key.startswith("bronze-test/"):
        raise ValueError("Production Bronze paths are forbidden.")
    return key


def validate_local_fixture(path: Path = EXPECTED_LOCAL_FIXTURE) -> dict[str, Any]:
    """Validate the exact approved local bytes before any client is used."""
    resolved = path.resolve()
    if resolved != EXPECTED_LOCAL_FIXTURE.resolve():
        raise ValueError("Only the approved local UPDATE fixture is allowed.")
    raw = resolved.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError("Fixture must be UTF-8 without BOM.")
    if len(raw) != EXPECTED_SIZE:
        raise ValueError(f"Unexpected fixture size: {len(raw)}")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("Fixture SHA-256 does not match the approved bytes.")
    text = raw.decode("utf-8")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if len(rows) != 2 or rows[0] != EXPECTED_HEADER or rows[1] != EXPECTED_ROW:
        raise ValueError("Fixture header or row does not match the exact UPDATE contract.")
    return {"path": str(resolved), "size": len(raw), "sha256": digest, "record_count": 1}


def upload_exact_update(
    client: Any,
    *,
    authorize_upload: bool = False,
    source_path: Path = EXPECTED_LOCAL_FIXTURE,
    destination_uri: str = EXPECTED_URI,
) -> dict[str, Any]:
    """Conditionally create the exact object and verify size/checksum metadata.

    The caller must provide an explicit authorization flag. No retry, overwrite,
    delete, HEAD-then-PUT-only decision, or ETag-as-SHA256 assumption is used.
    """
    if authorize_upload is not True:
        raise PermissionError("Explicit TEST upload authorization is required.")
    fixture = validate_local_fixture(source_path)
    key = _expected_key(destination_uri)
    with source_path.open("rb") as stream:
        try:
            client.put_object(
                Bucket=EXPECTED_BUCKET,
                Key=key,
                Body=stream,
                ContentLength=fixture["size"],
                ContentType="text/csv",
                IfNoneMatch="*",
                Metadata={"sha256": fixture["sha256"]},
            )
        except Exception as exc:
            raise RuntimeError("Conditional TEST object creation failed; no retry performed.") from exc

    try:
        info = client.head_object(Bucket=EXPECTED_BUCKET, Key=key)
    except Exception as exc:
        raise RuntimeError("Uploaded TEST object could not be verified.") from exc
    remote_size = info.get("ContentLength")
    remote_hash = (info.get("Metadata") or {}).get("sha256")
    if remote_size != fixture["size"] or remote_hash != fixture["sha256"]:
        raise RuntimeError("TEST object size or explicit SHA-256 metadata mismatch.")
    return UploadReceipt(
        bucket=EXPECTED_BUCKET,
        key=key,
        batch_id="20261110_020000",
        sha256=fixture["sha256"],
        file_size=fixture["size"],
        record_count=fixture["record_count"],
        upload_completed_at=datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
        verified=True,
        etag=info.get("ETag"),
        version_id=info.get("VersionId"),
        _token=_RECEIPT_TOKEN,
    )


def main() -> None:
    """Refuse standalone CLI execution; receipt handoff must stay in-process."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--authorize-upload", action="store_true")
    args = parser.parse_args()
    if not args.authorize_upload:
        raise SystemExit("Refusing upload: --authorize-upload is required.")
    raise SystemExit(
        "The CLI cannot hand an authenticated receipt to the Manifest writer; "
        "call upload_exact_update() and create_exact_test_manifest() in one process."
    )


if __name__ == "__main__":
    main()
