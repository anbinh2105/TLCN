import json
import tempfile
from pathlib import Path

from ingestion.batch.batch_manifest import (
    SOURCES,
    load_batch_manifest,
)

BATCH_ID = "20261103_120000"


def make_record(source, status="SUCCESS", **overrides):
    record = {
        "batch_id": BATCH_ID,
        "source": source,
        "status": status,
        "object_path": (
            f"bronze/{source}/"
            f"ingestion_date=2026-11-03/"
            f"batch_id={BATCH_ID}/"
            f"{source}.csv"
        ),
        "checksum": f"checksum-{source}",
    }
    record.update(overrides)
    return record


def run_manifest(records, batch_id=BATCH_ID):
    with tempfile.TemporaryDirectory() as directory:
        log_path = Path(directory) / "ingestion_log.jsonl"

        with log_path.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record) + "\n")

        return load_batch_manifest(batch_id, log_path)


def expect_failure(name, records, exception, batch_id=BATCH_ID):
    try:
        run_manifest(records, batch_id)
    except exception:
        print(f"{name}: PASS")
        return

    raise AssertionError(f"{name}: Expected failure")


def main():
    records = [
        make_record(source)
        for source in SOURCES
    ]

    manifest = run_manifest(records)

    assert set(manifest) == set(SOURCES)
    assert all(len(manifest[source]) == 1 for source in SOURCES)

    print("FIVE_SOURCE_SUCCESS: PASS")

    other_batch = make_record(
        "weather",
        batch_id="20261102_120000",
    )

    manifest = run_manifest(records + [other_batch])

    assert sum(len(v) for v in manifest.values()) == 5

    print("OTHER_BATCH_IGNORED: PASS")

    skipped = make_record(
        "weather",
        status="SKIPPED",
        object_path=None,
    )

    manifest = run_manifest([skipped])

    assert sum(len(v) for v in manifest.values()) == 0

    print("SKIPPED_IGNORED: PASS")

    expect_failure(
        "FAILED_RECORD_BLOCKED",
        [make_record("rainfall", status="FAILED")],
        RuntimeError,
    )

    expect_failure(
        "DUPLICATE_OBJECT_BLOCKED",
        [make_record("weather"), make_record("weather")],
        ValueError,
    )

    expect_failure(
        "INVALID_PATH_BLOCKED",
        [make_record("weather", object_path="bronze/rainfall/bad.csv")],
        ValueError,
    )

    expect_failure(
        "MISSING_CHECKSUM_BLOCKED",
        [make_record("weather", checksum=None)],
        ValueError,
    )

    expect_failure(
        "INVALID_BATCH_ID_BLOCKED",
        records,
        ValueError,
        batch_id="../invalid",
    )

    print("A1_6_81_BATCH_MANIFEST_TEST: PASS")


if __name__ == "__main__":
    main()
