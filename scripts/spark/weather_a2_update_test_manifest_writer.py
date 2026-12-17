"""Fail-closed local TEST Manifest V1 writer for the approved Weather UPDATE.

The Weather runtime Manifest is a JSONL file. Each line is one V1 record; the
loader groups those records into the ``{"weather": [...]}`` mapping in memory.
This module performs create-only local-file creation and never overwrites an
existing Manifest. It has no import-time network or execution side effects.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from weather_a2_update_test_upload import (
    EXPECTED_BUCKET,
    EXPECTED_OBJECT_KEY,
    EXPECTED_SIZE,
    EXPECTED_SHA256,
    EXPECTED_RECEIPT_PATH,
    UploadReceipt,
    _RECEIPT_TOKEN,
    verify_receipt_document,
)
from transformation.silver.weather_environment import validate_test_manifest_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_MANIFEST = Path("/opt/weather-a2-test-manifests/20261110_020000.jsonl")
EXPECTED_BATCH_ID = "20261110_020000"
EXPECTED_SOURCE = "weather"
EXPECTED_SOURCE_FILE = "weather_update_01_utf8.csv"
EXPECTED_AUTHORIZED_OBJECT = EXPECTED_OBJECT_KEY


def _verify_uploaded_object(client: Any, receipt: UploadReceipt) -> None:
    try:
        info = client.head_object(Bucket=EXPECTED_BUCKET, Key=EXPECTED_AUTHORIZED_OBJECT)
    except Exception as exc:
        raise RuntimeError("Approved UPDATE object is unavailable for Manifest creation.") from exc
    if info.get("ContentLength") != receipt.file_size or receipt.file_size != EXPECTED_SIZE:
        raise ValueError("Uploaded object size does not match the approved fixture.")
    if (info.get("Metadata") or {}).get("sha256") != receipt.sha256 or receipt.sha256 != EXPECTED_SHA256:
        raise ValueError("Uploaded object SHA-256 metadata does not match the approved fixture.")
    if receipt.bucket != EXPECTED_BUCKET or receipt.key != EXPECTED_AUTHORIZED_OBJECT:
        raise ValueError("Upload receipt object identity is outside the exact TEST allowlist.")
    if receipt.batch_id != EXPECTED_BATCH_ID or receipt.record_count != 1 or not receipt.verified:
        raise ValueError("Upload receipt batch or verification fields are invalid.")


def create_exact_test_manifest(
    client: Any,
    *,
    receipt: UploadReceipt | None = None,
    authorize_manifest: bool = False,
    manifest_path: Path = EXPECTED_MANIFEST,
    receipt_path: Path = EXPECTED_RECEIPT_PATH,
    hmac_secret: str | None = None,
) -> dict[str, Any]:
    """Create one V1 JSONL record only if the exact object is verified.

    ``O_EXCL`` provides create-only semantics for the local mounted Manifest
    file. An existing file is always rejected; no append/overwrite path exists.
    """
    if authorize_manifest is not True:
        raise PermissionError("Explicit TEST Manifest authorization is required.")
    if receipt is not None:
        raise PermissionError("Phase C requires the persistent signed TEST receipt.")
    if receipt_path != EXPECTED_RECEIPT_PATH or not receipt_path.is_file():
        raise FileNotFoundError("Signed TEST UploadReceipt is required.")
    document = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt = verify_receipt_document(document, secret=hmac_secret)
    if not isinstance(receipt, UploadReceipt) or receipt._token is not _RECEIPT_TOKEN:
        raise PermissionError("Only a verified TEST UploadReceipt is accepted.")
    validated_path = Path(validate_test_manifest_path(str(manifest_path), batch_id=EXPECTED_BATCH_ID))
    if validated_path != manifest_path.resolve(strict=False):
        raise ValueError("Manifest path is not the exact per-batch TEST path.")
    _verify_uploaded_object(client, receipt)
    if manifest_path.exists():
        raise FileExistsError("Existing TEST Manifest refused; no overwrite or append performed.")
    if not manifest_path.parent.is_dir():
        raise FileNotFoundError("TEST Manifest parent directory must already exist.")

    record = {
        "batch_id": EXPECTED_BATCH_ID,
        "source": EXPECTED_SOURCE,
        "source_file": EXPECTED_SOURCE_FILE,
        "object_path": EXPECTED_AUTHORIZED_OBJECT,
        "ingestion_timestamp": receipt.upload_completed_at,
        "file_size": receipt.file_size,
        "checksum": receipt.sha256,
        "record_count": receipt.record_count,
        "status": "SUCCESS",
    }
    payload = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(manifest_path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        raise
    return record


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--authorize-manifest", action="store_true")
    args = parser.parse_args()
    raise SystemExit(
        "The CLI cannot receive an authenticated uploader receipt; "
        "call both helpers in one process."
    )


if __name__ == "__main__":
    main()
