"""Test-only River Discharge Incremental CLI V1."""

import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path

from pyspark.sql import functions as F

from transformation.silver.common import (
    MINIO_BUCKET,
    create_spark_session,
    get_bronze_path,
)
from transformation.silver.river_discharge_to_silver import (
    transform_river_discharge,
)
from transformation.silver.river_discharge_incremental import (
    MANIFEST_PREFIX,
    TEST_TABLE,
    read_river_discharge_manifest_objects,
    validate_merge_source,
    validate_river_discharge_numeric_source,
    validate_manifest_batch_id,
    validate_river_discharge_manifest_records,
    validate_target_table,
    merge_river_discharge_incremental,
)
from ingestion.batch.batch_manifest import validate_manifest_record_integrity


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_MANIFEST_ROOT = PROJECT_ROOT / "data/metadata/testing"
TEST_MANIFEST_DEFAULT = TEST_MANIFEST_ROOT / "river_discharge_ingestion_log.jsonl"
TEST_MANIFEST_PREFIX = "bronze-test/river_discharge/"
TEST_BRONZE_PREFIX = (
    f"s3a://{MINIO_BUCKET}/bronze-test/river_discharge/"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="River Discharge Incremental V1 (test table only)"
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input-path")
    input_group.add_argument("--batch-id")
    parser.add_argument(
        "--input-mode",
        choices=("production", "test"),
        default="production",
    )
    parser.add_argument("--manifest-path")
    parser.add_argument("--target-table", default=TEST_TABLE)
    parser.add_argument(
        "--mode",
        choices=("dry-run", "merge-test"),
        default="dry-run",
    )
    return parser.parse_args()


def _manifest_path_for_test(value):
    path = Path(value).resolve() if value else TEST_MANIFEST_DEFAULT.resolve()
    root = TEST_MANIFEST_ROOT.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            "TEST Manifest path must be inside data/metadata/testing"
        ) from exc
    return path


def manifest_object_s3a_paths(object_paths, input_mode="production"):
    """Map validated Manifest names onto the configured Bronze prefix."""
    if input_mode == "test":
        bronze_prefix = TEST_BRONZE_PREFIX
        manifest_prefix = TEST_MANIFEST_PREFIX
    elif input_mode == "production":
        bronze_prefix = get_bronze_path("river_discharge")
        manifest_prefix = MANIFEST_PREFIX
    else:
        raise ValueError("Unknown River Discharge input mode")

    if not isinstance(bronze_prefix, str) or not bronze_prefix.endswith("/"):
        raise ValueError(
            "River Discharge Bronze prefix must be a directory path."
        )

    result = []
    for object_path in object_paths:
        if not isinstance(object_path, str) or not object_path.startswith(
            manifest_prefix
        ):
            raise ValueError(
                "River Discharge Manifest object is outside the "
                "validated input prefix."
            )

        relative_path = object_path[len(manifest_prefix):]
        if (
            not relative_path
            or any(
                part in ("", ".", "..")
                for part in relative_path.split("/")
            )
            or any(char in object_path for char in ("*", "?", "[", "]"))
            or not object_path.lower().endswith(".csv")
        ):
            raise ValueError(
                "River Discharge Manifest object path is unsafe."
            )

        result.append(bronze_prefix + relative_path)

    return result


def _validate_single_input_path(input_path, input_mode):
    expected_prefix = (
        TEST_BRONZE_PREFIX
        if input_mode == "test"
        else get_bronze_path("river_discharge")
    )
    if not isinstance(input_path, str) or not input_path.startswith(
        expected_prefix
    ):
        raise ValueError(
            "River Discharge input must be inside the selected Bronze prefix"
        )

    relative_path = input_path[len(expected_prefix):]
    if (
        not relative_path
        or relative_path.endswith("/")
        or any(part in ("", ".", "..") for part in relative_path.split("/"))
    ):
        raise ValueError(
            "River Discharge input must be a valid single Bronze object path"
        )
    if any(char in input_path for char in ("*", "?", "[", "]")):
        raise ValueError("Wildcard input paths are not allowed")
    if not input_path.lower().endswith(".csv"):
        raise ValueError("Input must be a single CSV object")
    return input_path


def _count_csv_records(raw_bytes):
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("TEST fixture is not valid UTF-8 CSV") from exc

    rows = list(csv.reader(io.StringIO(text)))
    if not rows or set((column.strip() for column in rows[0])) < {
        "timestamp",
        "station",
        "discharge_m3s",
    }:
        raise ValueError("TEST fixture CSV header is missing required columns")
    return max(len(rows) - 1, 0)


def validate_test_manifest_integrity(spark, records, object_paths):
    """Validate TEST Manifest metadata before reading/transformation."""
    if len(records) != len(object_paths):
        raise ValueError("Manifest records and object paths are misaligned")

    for record, object_path in zip(records, object_paths):
        rows = (
            spark.read.format("binaryFile")
            .load(object_path)
            .select("length", "content")
            .collect()
        )
        if len(rows) != 1:
            raise ValueError("TEST Manifest object must resolve to one file")

        raw_bytes = bytes(rows[0]["content"])
        validate_manifest_record_integrity(
            record,
            actual_file_size=int(rows[0]["length"]),
            actual_checksum=hashlib.sha256(raw_bytes).hexdigest(),
            actual_record_count=_count_csv_records(raw_bytes),
        )

    return True


def main():
    args = parse_args()

    if args.input_mode == "test" and args.manifest_path is not None:
        manifest_path = _manifest_path_for_test(args.manifest_path)
    elif args.manifest_path is not None:
        raise ValueError(
            "--manifest-path is only allowed with --input-mode test"
        )
    else:
        manifest_path = None

    if args.input_mode == "test" and args.batch_id and manifest_path is None:
        raise ValueError(
            "TEST mode with --batch-id requires --manifest-path"
        )
    if args.manifest_path is not None and args.input_path is not None:
        raise ValueError(
            "--manifest-path cannot be combined with --input-path"
        )

    # Reject production targets before Spark initialization.
    target_table = validate_target_table(args.target_table)

    manifest_paths = None
    manifest_records = None
    if args.batch_id is not None:
        batch_id = validate_manifest_batch_id(args.batch_id)
        if args.input_mode == "test":
            from ingestion.batch.batch_manifest import load_batch_manifest

            manifest = load_batch_manifest(
                batch_id,
                log_path=manifest_path,
                object_prefix_template="bronze-test/{source}/",
            )
        else:
            from ingestion.batch.batch_manifest import load_batch_manifest

            manifest = load_batch_manifest(batch_id)
        manifest_records = manifest["river_discharge"]
        manifest_paths = validate_river_discharge_manifest_records(
            batch_id,
            manifest,
            object_prefix=(
                TEST_MANIFEST_PREFIX
                if args.input_mode == "test"
                else MANIFEST_PREFIX
            ),
        )
    else:
        _validate_single_input_path(args.input_path, args.input_mode)

    print("RIVER_DISCHARGE_INCREMENTAL_CLI_START")
    if manifest_paths is not None:
        print("BATCH_ID:", batch_id)
        print("MANIFEST_OBJECTS:", len(manifest_paths))
    else:
        print("INPUT_PATH:", args.input_path)
    print("TARGET_TABLE:", target_table)
    print("INPUT_MODE:", args.input_mode)
    print("MODE:", args.mode)

    spark = create_spark_session("river-discharge-incremental-cli-v1")

    try:
        if manifest_paths is not None:
            object_paths = manifest_object_s3a_paths(
                manifest_paths,
                input_mode=args.input_mode,
            )
            if args.input_mode == "test":
                validate_test_manifest_integrity(
                    spark,
                    manifest_records,
                    object_paths,
                )
            bronze_df = read_river_discharge_manifest_objects(
                spark,
                object_paths,
            )
        else:
            bronze_df = (
                spark.read
                .option("header", "true")
                .option("inferSchema", "false")
                .csv(args.input_path)
                .withColumn("_bronze_source_file", F.input_file_name())
            )

        validate_river_discharge_numeric_source(bronze_df)
        silver_df = transform_river_discharge(bronze_df)

        print("SILVER_ROW_COUNT:", silver_df.count())

        if args.mode == "merge-test":
            merge_river_discharge_incremental(
                spark,
                silver_df,
                table_name=target_table,
            )
        else:
            validate_merge_source(silver_df)
            print("DRY-RUN: No Iceberg MERGE")

        print("RIVER_DISCHARGE_INCREMENTAL_CLI_SUCCESS")

    finally:
        spark.stop()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"RIVER_DISCHARGE_INCREMENTAL_CLI_FAILED: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
