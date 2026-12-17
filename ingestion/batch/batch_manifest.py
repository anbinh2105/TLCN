"""Read-only Batch Manifest V1 for TLCN Incremental Batch."""

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = ROOT / "data/metadata/ingestion_log.jsonl"

SOURCES = (
    "weather",
    "rainfall",
    "river_discharge",
    "water_level",
    "tide",
)

BATCH_ID_PATTERN = re.compile(r"^\d{8}_\d{6}$")
PRODUCTION_OBJECT_PREFIX_TEMPLATE = "bronze/{source}/"


def validate_manifest_record_integrity(
    record,
    *,
    actual_file_size,
    actual_checksum,
    actual_record_count,
):
    """Validate TEST-mode object metadata against the manifest record."""
    expected_size = record.get("file_size")
    expected_checksum = record.get("checksum")
    expected_count = record.get("record_count")

    if (
        isinstance(expected_size, bool)
        or not isinstance(expected_size, int)
        or expected_size < 0
    ):
        raise ValueError("Manifest file_size must be a non-negative integer")
    if (
        not isinstance(expected_checksum, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_checksum)
    ):
        raise ValueError("Manifest checksum must be a SHA-256 hex digest")
    if (
        isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or expected_count < 0
    ):
        raise ValueError(
            "Manifest record_count must be a non-negative integer"
        )

    if actual_file_size != expected_size:
        raise ValueError("Manifest file_size does not match object")
    if actual_checksum.lower() != expected_checksum.lower():
        raise ValueError("Manifest checksum does not match object")
    if actual_record_count != expected_count:
        raise ValueError("Manifest record_count does not match object")

    return record


def load_batch_manifest(
    batch_id,
    log_path=LOG_PATH,
    object_prefix_template=PRODUCTION_OBJECT_PREFIX_TEMPLATE,
):
    """Return validated Bronze objects for one ingestion batch."""

    if not isinstance(batch_id, str) or not BATCH_ID_PATTERN.fullmatch(batch_id):
        raise ValueError("Invalid batch_id format: expected YYYYMMDD_HHMMSS")

    log_path = Path(log_path)

    if not isinstance(object_prefix_template, str) or "{source}" not in object_prefix_template:
        raise ValueError("Manifest object prefix template is invalid")

    if not log_path.is_file():
        raise FileNotFoundError(f"Missing ingestion log: {log_path}")

    manifest = defaultdict(list)
    seen_objects = set()
    failed_records = []
    skipped_count = 0

    with log_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object at line {line_number}"
                )

            if record.get("batch_id") != batch_id:
                continue

            source = record.get("source")

            if source not in SOURCES:
                raise ValueError(
                    f"Unsupported source at line {line_number}: {source}"
                )

            status = record.get("status")

            if status == "FAILED":
                failed_records.append((source, line_number))
                continue

            if status == "SKIPPED":
                skipped_count += 1
                continue

            if status != "SUCCESS":
                raise ValueError(
                    f"Invalid status at line {line_number}: {status}"
                )

            object_path = record.get("object_path")
            checksum = record.get("checksum")

            expected_prefix = object_prefix_template.format(source=source)

            if not isinstance(object_path, str):
                raise ValueError(
                    f"Missing object_path at line {line_number}"
                )

            if not object_path.startswith(expected_prefix):
                raise ValueError(
                    f"Invalid Bronze prefix at line {line_number}"
                )

            if f"/batch_id={batch_id}/" not in object_path:
                raise ValueError(
                    f"Batch ID mismatch at line {line_number}"
                )

            if not object_path.lower().endswith((".csv", ".xlsx")):
                raise ValueError(
                    f"Unsupported file extension at line {line_number}"
                )

            if any(
                part in ("", ".", "..")
                for part in object_path.split("/")
            ):
                raise ValueError(
                    f"Unsafe object path at line {line_number}"
                )

            if any(char in object_path for char in ("*", "?", "[", "]")):
                raise ValueError(
                    f"Wildcard object path at line {line_number}"
                )

            if not isinstance(checksum, str) or not checksum.strip():
                raise ValueError(
                    f"Missing checksum at line {line_number}"
                )

            if object_path in seen_objects:
                raise ValueError(
                    f"Duplicate Bronze object: {object_path}"
                )

            seen_objects.add(object_path)
            manifest[source].append(record)

    if failed_records:
        raise RuntimeError(
            f"Batch {batch_id} contains FAILED ingestion records: "
            f"{failed_records}"
        )

    result = {
        source: sorted(
            manifest[source],
            key=lambda record: record["object_path"],
        )
        for source in SOURCES
    }

    print("BATCH_ID:", batch_id)
    print("SKIPPED_RECORDS:", skipped_count)

    for source, records in result.items():
        print(f"MANIFEST_SOURCE: {source} OBJECTS: {len(records)}")

    print("BATCH_MANIFEST_VALIDATION: PASS")

    return result
