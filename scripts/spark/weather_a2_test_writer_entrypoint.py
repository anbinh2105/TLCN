"""Fail-closed TEST-only writer entrypoint.

The repository verifies that the Spark image contains the MinIO SDK, but it
does not verify a MinIO conditional-create adapter compatible with the
uploader's IfNoneMatch contract.  This entrypoint therefore exposes the two
authorization phases without making either phase executable until that gap is
resolved.  Importing this module has no network or filesystem side effects.
"""

from __future__ import annotations

import argparse

from weather_a2_test_upload import (
    create_test_s3_client,
    upload_exact_insert,
    write_signed_receipt,
)
from weather_a2_test_manifest_writer import create_exact_test_manifest


EXPECTED_BATCH_ID = "20261110_010000"
EXPECTED_BUCKET = "flood-lakehouse"
EXPECTED_OBJECT_KEY = (
    "bronze-test/weather/run_id=WX_A2_RUN_PROPOSAL_20261110_01/"
    "scenario=INSERT/batch_id=20261110_010000/weather_insert_02.csv"
)
EXPECTED_MANIFEST_PATH = "/opt/weather-a2-test-manifests/20261110_010000.jsonl"


def run_upload_phase(*, authorize_phase: bool = False) -> None:
    """Phase B boundary; never falls back to overwrite-capable upload."""
    if authorize_phase is not True:
        raise PermissionError("Explicit Phase B TEST authorization is required.")
    client = create_test_s3_client()
    receipt = upload_exact_insert(client, authorize_upload=True)
    write_signed_receipt(receipt)
    print(
        "UPLOAD_VERIFIED "
        f"bucket={receipt.bucket} key={receipt.key} batch_id={receipt.batch_id} "
        f"sha256={receipt.sha256} file_size={receipt.file_size} "
        f"record_count={receipt.record_count}"
    )


def run_manifest_phase(*, authorize_phase: bool = False) -> None:
    """Phase C reads and verifies the persistent signed receipt only."""
    if authorize_phase is not True:
        raise PermissionError("Explicit Phase C TEST authorization is required.")
    client = create_test_s3_client()
    create_exact_test_manifest(client, authorize_manifest=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Weather A2 TEST-only writer boundary")
    parser.add_argument("--phase", choices=("upload", "manifest"), required=True)
    parser.add_argument("--batch-id", default=EXPECTED_BATCH_ID)
    parser.add_argument("--authorize-test-phase", action="store_true")
    args = parser.parse_args()

    if args.batch_id != EXPECTED_BATCH_ID:
        parser.error("Only batch 20261110_010000 is allowed.")
    if args.phase == "upload":
        run_upload_phase(authorize_phase=args.authorize_test_phase)
    else:
        run_manifest_phase(authorize_phase=args.authorize_test_phase)


if __name__ == "__main__":
    main()
