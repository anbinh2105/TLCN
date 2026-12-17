"""Test-only Rainfall Incremental CLI V1."""

import argparse
import sys

from pyspark.sql import functions as F

from transformation.silver.common import (
    create_spark_session,
    get_bronze_path,
)
from transformation.silver.rainfall_to_silver import transform_rainfall
from transformation.silver.rainfall_incremental import (
    MANIFEST_PREFIX,
    TEST_TABLE,
    read_rainfall_manifest_objects,
    validate_manifest_batch_id,
    validate_rainfall_manifest_records,
    validate_timestamp_timezone,
    validate_target_table,
    merge_rainfall_incremental,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rainfall Incremental V1 (test table only)"
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input-path")
    input_group.add_argument("--batch-id")
    parser.add_argument("--target-table", default=TEST_TABLE)
    parser.add_argument(
        "--mode",
        choices=("dry-run", "merge-test"),
        default="dry-run",
    )
    parser.add_argument(
        "--timestamp-timezone",
        default=None,
        help="Required for Manifest mode; explicit timezone contract for raw timestamps.",
    )
    return parser.parse_args()


def manifest_object_s3a_paths(object_paths):
    """Map validated Manifest object names onto the configured Rainfall Bronze prefix."""
    bronze_prefix = get_bronze_path("rainfall")

    if not isinstance(bronze_prefix, str) or not bronze_prefix.endswith("/"):
        raise ValueError("Rainfall Bronze prefix must be a directory path.")

    result = []
    for object_path in object_paths:
        if not isinstance(object_path, str) or not object_path.startswith(MANIFEST_PREFIX):
            raise ValueError(
                "Rainfall Manifest object is outside the validated Bronze prefix."
            )

        relative_path = object_path[len(MANIFEST_PREFIX):]
        if (
            not relative_path
            or any(part in ("", ".", "..") for part in relative_path.split("/"))
            or any(char in object_path for char in ("*", "?", "[", "]"))
            or not object_path.lower().endswith(".csv")
        ):
            raise ValueError("Rainfall Manifest object path is unsafe.")

        result.append(bronze_prefix + relative_path)

    return result


def main():
    args = parse_args()

    # Reject production targets before Spark initialization.
    target_table = validate_target_table(args.target_table)

    manifest_paths = None
    if args.batch_id is not None:
        if args.timestamp_timezone is None:
            raise ValueError(
                "--timestamp-timezone is required with --batch-id"
            )

        batch_id = validate_manifest_batch_id(args.batch_id)
        timestamp_timezone = validate_timestamp_timezone(
            args.timestamp_timezone
        )

        from ingestion.batch.batch_manifest import load_batch_manifest

        manifest = load_batch_manifest(batch_id)
        manifest_paths = validate_rainfall_manifest_records(
            batch_id,
            manifest,
        )
    else:
        if args.timestamp_timezone is not None:
            raise ValueError(
                "--timestamp-timezone is only supported with --batch-id"
            )

        expected_prefix = get_bronze_path("rainfall")

        if not args.input_path.startswith(expected_prefix):
            raise ValueError(
                "Rainfall input must be inside "
                f"{expected_prefix!r}"
            )

        relative_path = args.input_path[len(expected_prefix):]

        if (
            not relative_path
            or relative_path.endswith("/")
            or any(part in ("", ".", "..") for part in relative_path.split("/"))
        ):
            raise ValueError(
                "Rainfall input must be a valid single Bronze object path"
            )

        if any(char in args.input_path for char in ("*", "?", "[", "]")):
            raise ValueError("Wildcard input paths are not allowed")

        if not args.input_path.lower().endswith(".csv"):
            raise ValueError("Input must be a single CSV object")

    print("RAINFALL_INCREMENTAL_CLI_START")
    if manifest_paths is not None:
        print("BATCH_ID:", batch_id)
        print("MANIFEST_OBJECTS:", len(manifest_paths))
    else:
        print("INPUT_PATH:", args.input_path)
    print("TARGET_TABLE:", target_table)
    print("MODE:", args.mode)

    spark = create_spark_session("rainfall-incremental-cli-v1")

    try:
        if manifest_paths is not None:
            spark.conf.set("spark.sql.session.timeZone", timestamp_timezone)
            bronze_df = read_rainfall_manifest_objects(
                spark,
                manifest_object_s3a_paths(manifest_paths),
            )
        else:
            bronze_df = (
                spark.read
                .option("header", "true")
                .option("inferSchema", "false")
                .csv(args.input_path)
                .withColumn("_bronze_source_file", F.input_file_name())
            )

        silver_df = transform_rainfall(bronze_df)

        print("SILVER_ROW_COUNT:", silver_df.count())

        if args.mode == "merge-test":
            merge_rainfall_incremental(
                spark,
                silver_df,
                table_name=target_table,
            )
        else:
            print("DRY-RUN: No Iceberg MERGE")

        print("RAINFALL_INCREMENTAL_CLI_SUCCESS")

    finally:
        spark.stop()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"RAINFALL_INCREMENTAL_CLI_FAILED: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
