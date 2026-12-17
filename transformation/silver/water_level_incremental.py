"""
Water Level Incremental V1 — Bronze reader and timezone validation.

Dry-run and TEST-only incremental Iceberg MERGE CLI.
"""

import argparse
import re
import sys
from datetime import datetime
from pathlib import PurePosixPath
from zoneinfo import ZoneInfo

from ingestion.batch.batch_manifest import load_batch_manifest
from transformation.silver.water_level_to_silver import (
    RAW_SCHEMA,
    create_spark_session,
    transform_water_level,
    create_minio_client,
    read_water_level_xlsx,
)

VIETNAM_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
TEST_PREFIX = "bronze-test/water_level/"
MANIFEST_PREFIX = "bronze/water_level/"
BATCH_ID_PATTERN = re.compile(r"^\d{8}_\d{6}$")

TEST_TABLE = "lakehouse.silver.water_level_incremental_test"


def validate_target_table(table_name: str) -> str:
    """Only allow writes to the dedicated Water Level test table."""
    if table_name != TEST_TABLE:
        raise ValueError(
            f"Water Level Incremental V1 refuses target table: "
            f"{table_name!r}. Only {TEST_TABLE!r} is allowed."
        )
    return table_name

from pyspark.sql import functions as F


def validate_merge_source(df):
    """Reject null or duplicate business keys before Iceberg MERGE."""
    required_columns = {"station_code", "timestamp"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    null_keys = df.filter(
        F.col("station_code").isNull()
        | (F.trim(F.col("station_code")) == "")
        | F.col("timestamp").isNull()
    )

    if null_keys.limit(1).count() > 0:
        raise ValueError(
            "Water Level incremental batch contains NULL/empty business keys"
        )

    duplicate_keys = (
        df.groupBy("station_code", "timestamp")
        .count()
        .filter(F.col("count") > 1)
    )

    if duplicate_keys.limit(1).count() > 0:
        raise ValueError(
            "Water Level incremental batch contains duplicate business keys"
        )

    return df

def normalize_timestamp(value):
    """Interpret source XLSX timestamps as Vietnam local time."""
    if value is None:
        return None

    if not isinstance(value, datetime):
        raise ValueError(
            f"Unsupported Water Level timestamp: {value!r}"
        )

    if value.tzinfo is None:
        return value.replace(tzinfo=VIETNAM_TZ)

    return value.astimezone(VIETNAM_TZ)


def validate_manifest_batch_id(batch_id):
    """Validate a Manifest V1 batch id; backfill ids are unsupported."""
    if not isinstance(batch_id, str) or not BATCH_ID_PATTERN.fullmatch(batch_id):
        raise ValueError(
            "Invalid batch_id format: expected YYYYMMDD_HHMMSS; "
            "backfill ids are not supported by Manifest V1."
        )
    return batch_id


def validate_manifest_water_level_records(batch_id, manifest):
    """Return all safe Water Level XLSX objects from a validated manifest."""
    validate_manifest_batch_id(batch_id)

    if not isinstance(manifest, dict):
        raise ValueError("Batch manifest must be a mapping.")

    records = manifest.get("water_level", [])
    if not isinstance(records, list) or not records:
        raise ValueError(f"Batch {batch_id} contains no Water Level objects.")

    object_paths = []
    seen = set()
    expected_batch_component = f"batch_id={batch_id}"

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Water Level manifest record must be an object.")
        if record.get("batch_id") != batch_id:
            raise ValueError("Water Level manifest record has the wrong batch id.")
        if record.get("source") != "water_level":
            raise ValueError("Water Level manifest record has the wrong source.")
        if record.get("status") != "SUCCESS":
            raise ValueError("Water Level manifest contains a non-SUCCESS record.")

        object_path = record.get("object_path")
        if not isinstance(object_path, str) or not object_path:
            raise ValueError("Water Level manifest object_path is missing.")
        if not object_path.startswith(MANIFEST_PREFIX):
            raise ValueError("Water Level object is outside bronze/water_level/.")
        if any(part in ("", ".", "..") for part in object_path.split("/")):
            raise ValueError("Water Level object path is unsafe.")
        if expected_batch_component not in PurePosixPath(object_path).parts:
            raise ValueError("Water Level object is outside the requested batch.")
        if any(char in object_path for char in ("*", "?", "[", "]")):
            raise ValueError("Water Level object path cannot contain wildcards.")
        if not object_path.lower().endswith(".xlsx"):
            raise ValueError("Water Level Manifest objects must be XLSX files.")
        if object_path in seen:
            raise ValueError(f"Duplicate Water Level object: {object_path}")

        seen.add(object_path)
        object_paths.append(object_path)

    return sorted(object_paths)


def normalize_water_level_records(records):
    """Normalize source timestamps without dropping or deduplicating records."""
    normalized = []
    for record in records:
        values = list(record)
        if len(values) < 5:
            raise ValueError("Water Level record has no timestamp column.")
        values[4] = normalize_timestamp(values[4])
        normalized.append(tuple(values))
    return normalized


def validate_manifest_business_keys(records):
    """Fail closed on duplicate station/timestamp records across XLSX objects."""
    seen = set()
    for record in records:
        if len(record) < 5:
            raise ValueError("Water Level record is missing business key columns.")
        station_code = record[1]
        timestamp = record[4]

        if not isinstance(station_code, str) or not station_code.strip():
            raise ValueError(
                "Water Level record has a NULL, non-string, or empty station code."
            )
        if not isinstance(timestamp, datetime):
            raise ValueError(
                "Water Level record has a NULL or invalid timestamp."
            )

        key = (station_code.strip(), timestamp)
        if key in seen:
            raise ValueError(
                "Water Level Manifest batch contains duplicate business keys."
            )
        seen.add(key)


def read_manifest_water_level_records(object_paths):
    """Read every validated Manifest XLSX using one MinIO client."""
    client = create_minio_client()
    all_records = []

    for object_path in object_paths:
        records = read_water_level_xlsx(client, object_path)
        if not records:
            raise ValueError(f"Selected XLSX contains no records: {object_path}")
        all_records.extend(records)

    if not all_records:
        raise ValueError("Manifest Water Level objects contain no records.")

    normalized = normalize_water_level_records(all_records)
    validate_manifest_business_keys(normalized)
    return normalized


def read_selected_water_level_records(object_name):
    """Read one explicitly selected XLSX object from MinIO."""
    if not object_name.startswith(TEST_PREFIX):
        raise ValueError(
            "Water Level object must be inside "
            f"{TEST_PREFIX!r}"
        )

    relative_path = object_name[len(TEST_PREFIX):]

    if (
        not relative_path
        or relative_path.endswith("/")
        or any(
            part in ("", ".", "..")
            for part in relative_path.split("/")
        )
    ):
        raise ValueError(
            "Water Level object must be a valid single XLSX object."
        )

    if any(char in object_name for char in ("*", "?", "[", "]")):
        raise ValueError(
            "Water Level object cannot contain wildcard characters."
        )

    if not object_name.lower().endswith(".xlsx"):
        raise ValueError(
            "Water Level source must be XLSX."
        )

    client = create_minio_client()
    records = read_water_level_xlsx(client, object_name)

    if not records:
        raise ValueError("Selected XLSX contains no records")

    return normalize_water_level_records(records)


def main():
    parser = argparse.ArgumentParser()
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--object-name")
    input_group.add_argument("--batch-id")
    parser.add_argument(
        "--mode",
        choices=("dry-run", "merge-test"),
        default="dry-run",
    )
    args = parser.parse_args()

    print("WATER_LEVEL_INCREMENTAL_CLI_START")
    print("MODE:", args.mode)
    if args.batch_id is not None:
        validate_manifest_batch_id(args.batch_id)
        manifest = load_batch_manifest(args.batch_id)
        manifest_objects = validate_manifest_water_level_records(
            args.batch_id,
            manifest,
        )
        print("BATCH_ID:", args.batch_id)
        print("MANIFEST_OBJECTS:", len(manifest_objects))
        records = read_manifest_water_level_records(manifest_objects)
    else:
        print("INPUT_OBJECT:", args.object_name)
        # Preserve the existing TEST-prefix-only behavior.
        records = read_selected_water_level_records(args.object_name)

    print("RAW_SCHEMA_COLUMNS:", len(RAW_SCHEMA.fields))
    print("RECORD_COUNT:", len(records))

    for record in records[:3]:
        print(
            "SAMPLE:",
            record[1],
            record[4],
            record[5],
        )

    print("PASS: XLSX records normalized")

    if args.mode == "dry-run":
        print("NO ICEBERG WRITE")
        print("WATER_LEVEL_INCREMENTAL_CLI_SUCCESS")
        return

    # TEST-only write. Production targets remain blocked.
    target_table = validate_target_table(TEST_TABLE)
    print("TARGET_TABLE:", target_table)

    spark = create_spark_session(
        app_name="water-level-incremental-test"
    )

    try:
        raw_df = spark.createDataFrame(
            records,
            schema=RAW_SCHEMA,
        )

        silver_df = transform_water_level(raw_df)

        print("SILVER_ROW_COUNT:", silver_df.count())

        merge_water_level_incremental(
            spark,
            silver_df,
            table_name=target_table,
        )

        print("WATER_LEVEL_INCREMENTAL_CLI_SUCCESS")

    finally:
        spark.stop()


MERGE_COLUMNS = (
    "timestamp",
    "station_code",
    "water_level_m",
    "country_code",
    "parameter",
    "label",
    "unit",
    "observation_type",
    "approval_level",
    "grade",
    "quality_flag",
    "source",
    "source_file",
    "silver_processed_at",
)

BUSINESS_COLUMNS = tuple(
    column
    for column in MERGE_COLUMNS
    if column not in ("timestamp", "station_code", "source", "source_file", "silver_processed_at")
)


def merge_water_level_incremental(spark, silver_df, table_name=TEST_TABLE):
    """MERGE validated Silver records into the dedicated Iceberg test table."""
    table_name = validate_target_table(table_name)

    missing = set(MERGE_COLUMNS) - set(silver_df.columns)
    if missing:
        raise ValueError(f"Missing Silver columns: {sorted(missing)}")

    validate_merge_source(silver_df)

    if not spark.catalog.tableExists(table_name):
        raise ValueError(f"Target Iceberg table does not exist: {table_name}")

    view_name = "water_level_incremental_merge_source"

    # Materialize the source so validation and MERGE use the same batch.
    from pyspark import StorageLevel

    source_df = silver_df.select(*MERGE_COLUMNS).persist(
        StorageLevel.MEMORY_AND_DISK
    )

    try:
        source_df.count()

        change_count = count_merge_changes(
            spark,
            source_df,
            table_name,
        )

        print("MERGE_CHANGE_COUNT:", change_count)

        if change_count == 0:
            print("NO_OP: No business changes; skipping Iceberg MERGE")
            return

        source_df.createOrReplaceTempView(view_name)

        # Null-safe comparisons handle optional business fields correctly.
        changed_condition = " OR ".join(
            f"NOT (target.`{col}` <=> source.`{col}`)"
            for col in BUSINESS_COLUMNS
        )

        update_assignments = ",\n".join(
            f"target.`{col}` = source.`{col}`"
            for col in MERGE_COLUMNS
            if col not in ("timestamp", "station_code")
        )

        insert_columns = ", ".join(
            f"`{col}`" for col in MERGE_COLUMNS
        )
        insert_values = ", ".join(
            f"source.`{col}`" for col in MERGE_COLUMNS
        )

        merge_sql = f"""
        MERGE INTO {table_name} AS target
        USING {view_name} AS source
        ON target.station_code = source.station_code
        AND target.timestamp = source.timestamp
        WHEN MATCHED AND ({changed_condition}) THEN
            UPDATE SET {update_assignments}
        WHEN NOT MATCHED THEN
            INSERT ({insert_columns})
            VALUES ({insert_values})
        """

        spark.sql(merge_sql)

    finally:
        spark.catalog.dropTempView(view_name)
        source_df.unpersist()

def count_merge_changes(spark, source_df, table_name=TEST_TABLE):
    """Count new or changed business records before MERGE."""
    table_name = validate_target_table(table_name)

    target_df = spark.table(table_name)

    source = source_df.alias("source")
    target = target_df.alias("target")

    join_condition = (
        (F.col("source.station_code") == F.col("target.station_code"))
        & (F.col("source.timestamp") == F.col("target.timestamp"))
    )

    joined = source.join(target, join_condition, "left")

    changed_condition = None

    for column in BUSINESS_COLUMNS:
        condition = ~F.col(f"source.{column}").eqNullSafe(
            F.col(f"target.{column}")
        )

        changed_condition = (
            condition
            if changed_condition is None
            else changed_condition | condition
        )

    needs_merge = (
        F.col("target.station_code").isNull()
        | changed_condition
    )

    return joined.filter(needs_merge).count()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"WATER_LEVEL_INCREMENTAL_CLI_FAILED: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
    
