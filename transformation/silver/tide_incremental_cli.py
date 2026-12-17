
"""
Tide Incremental V1 CLI.

Reads exactly one Bronze Tide object and MERGEs into
the allowlisted Iceberg TEST table only.
"""

from __future__ import annotations

import argparse
import sys

from transformation.silver.common import (
    MINIO_BUCKET,
    create_spark_session,
)
from transformation.silver.tide_to_silver import (
    BRONZE_PREFIX,
    TIDE_SCHEMA,
    download_object,
    get_minio_client,
    read_tide_csv,
    read_tide_xlsx,
    transform_to_silver,
)
from transformation.silver.tide_incremental import (
    MANIFEST_PREFIX,
    TEST_TABLE,
    merge_tide_incremental,
    validate_manifest_batch_id,
    validate_merge_source,
    validate_tide_manifest_records,
    validate_target_table,
)


def parse_input_path(input_path: str) -> str:
    """Validate an S3A URI and return its MinIO object name."""

    prefix = f"s3a://{MINIO_BUCKET}/"

    if not input_path.startswith(prefix):
        raise ValueError(
            f"Input must be inside bucket {MINIO_BUCKET!r}"
        )

    object_name = input_path[len(prefix):]

    if not object_name.startswith(BRONZE_PREFIX):
        raise ValueError(
            f"Input must be a file under {BRONZE_PREFIX!r}"
        )

    relative_path = object_name[len(BRONZE_PREFIX):]

    if (
        not relative_path
        or relative_path.endswith("/")
        or any(
            part in ("", ".", "..")
            for part in relative_path.split("/")
        )
    ):
        raise ValueError(
            "Tide input must be a valid single Bronze object path"
        )

    if any(char in input_path for char in ("*", "?", "[", "]")):
        raise ValueError("Wildcard input paths are not allowed")

    if not object_name.lower().endswith((".csv", ".xlsx")):
        raise ValueError(
            "Only Tide CSV and XLSX inputs are supported"
        )

    return object_name


def read_single_bronze_tide(spark, input_path: str):
    """Download and parse exactly one Bronze Tide object."""

    object_name = parse_input_path(input_path)

    client = get_minio_client()
    file_bytes = download_object(client, object_name)

    if object_name.lower().endswith(".xlsx"):
        rows = read_tide_xlsx(object_name, file_bytes)
    else:
        rows = read_tide_csv(object_name, file_bytes)

    if not rows:
        raise ValueError(
            f"No Tide records found in {object_name}"
        )

    print("BRONZE_OBJECT:", object_name)
    print("BRONZE_ROW_COUNT:", len(rows))

    return spark.createDataFrame(rows, schema=TIDE_SCHEMA)


def manifest_object_s3a_paths(object_names: list[str]) -> list[str]:
    """Map validated Manifest object names to configured S3A paths."""
    bucket_prefix = f"s3a://{MINIO_BUCKET}/"
    result = []

    for object_name in object_names:
        if not isinstance(object_name, str) or not object_name.startswith(
            MANIFEST_PREFIX
        ):
            raise ValueError(
                "Tide Manifest object is outside the validated Bronze prefix."
            )
        result.append(bucket_prefix + object_name)

    return result


def read_tide_manifest_objects(spark, object_names: list[str]):
    """Download and parse exactly the validated Manifest Tide objects."""
    if not object_names:
        raise ValueError("Tide Manifest object list cannot be empty.")

    client = get_minio_client()
    all_rows = []

    for object_name in object_names:
        file_bytes = download_object(client, object_name)

        if object_name.lower().endswith(".xlsx"):
            rows = read_tide_xlsx(object_name, file_bytes)
        elif object_name.lower().endswith(".csv"):
            rows = read_tide_csv(object_name, file_bytes)
        else:
            raise ValueError(f"Unsupported Tide Manifest object: {object_name}")

        if not rows:
            raise ValueError(f"No Tide records found in {object_name}")
        all_rows.extend(rows)

    if not all_rows:
        raise ValueError("No Tide records found in Manifest objects.")

    print("MANIFEST_OBJECTS:", len(object_names))
    print("BRONZE_ROW_COUNT:", len(all_rows))

    return spark.createDataFrame(all_rows, schema=TIDE_SCHEMA)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tide Incremental V1 — TEST ONLY"
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input-path",
        help="Full s3a:// URI of one Bronze Tide CSV/XLSX",
    )
    input_group.add_argument(
        "--batch-id",
        help="Regular Manifest V1 batch ID",
    )

    parser.add_argument(
        "--target-table",
        default=TEST_TABLE,
        help="Only the Tide Incremental TEST table is allowed",
    )

    parser.add_argument(
        "--mode",
        choices=("dry-run", "merge-test"),
        default="dry-run",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Reject unauthorized targets BEFORE creating Spark
    # or downloading any data.
    target_table = validate_target_table(args.target_table)

    manifest_objects = None
    if args.batch_id is not None:
        batch_id = validate_manifest_batch_id(args.batch_id)

        from ingestion.batch.batch_manifest import load_batch_manifest

        manifest = load_batch_manifest(batch_id)
        manifest_objects = validate_tide_manifest_records(
            batch_id,
            manifest,
        )
        manifest_object_s3a_paths(manifest_objects)
        input_object = None
    else:
        input_object = parse_input_path(args.input_path)

    print("TIDE_INCREMENTAL_V1: START")
    print("TARGET_TABLE:", target_table)
    print("MODE:", args.mode)
    if manifest_objects is not None:
        print("BATCH_ID:", batch_id)
        print("SOURCE_OBJECTS:", manifest_objects)
    else:
        print("INPUT_OBJECT:", input_object)

    spark = create_spark_session(
        app_name="Tide-Incremental-V1-TEST"
    )

    try:
        if manifest_objects is not None:
            bronze_df = read_tide_manifest_objects(
                spark,
                manifest_objects,
            )
        else:
            bronze_df = read_single_bronze_tide(
                spark,
                args.input_path,
            )

        silver_df = transform_to_silver(bronze_df)
        validate_merge_source(silver_df)
        print("SILVER_ROW_COUNT:", silver_df.count())

        if args.mode == "merge-test":
            merge_tide_incremental(
                spark=spark,
                silver_df=silver_df,
                table_name=target_table,
            )
        else:
            print("DRY-RUN: No Iceberg MERGE")

        print("TIDE_INCREMENTAL_V1: SUCCESS")

    finally:
        spark.stop()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"TIDE_INCREMENTAL_CLI_FAILED: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
