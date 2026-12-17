"""
Rainfall Incremental V1.

Safe incremental processing for Rainfall Silver.
Only the dedicated Iceberg test table is writable.
"""

import re

from pyspark.sql import functions as F

from transformation.silver.rainfall_to_silver import SOURCE

TEST_TABLE = "lakehouse.silver.rainfall_incremental_test"
MANIFEST_PREFIX = "bronze/rainfall/"
BATCH_ID_PATTERN = re.compile(r"^\d{8}_\d{6}$")

MERGE_KEYS = (
    "timestamp",
    "latitude",
    "longitude",
)

BUSINESS_COLUMNS = (
    "rainfall_mm",
    "quality_flag",
)


def validate_manifest_batch_id(batch_id: str) -> str:
    """Validate a regular Manifest V1 batch id; reject backfill ids."""
    if not isinstance(batch_id, str) or not BATCH_ID_PATTERN.fullmatch(batch_id):
        raise ValueError(
            "Invalid batch_id format: expected YYYYMMDD_HHMMSS; "
            "backfill ids are not supported by Manifest V1."
        )
    return batch_id


def validate_rainfall_manifest_records(batch_id: str, manifest: dict) -> list[str]:
    """Return all concrete, safe Rainfall CSV paths from a Manifest."""
    validate_manifest_batch_id(batch_id)

    if not isinstance(manifest, dict):
        raise ValueError("Batch Manifest must be a mapping.")

    records = manifest.get(SOURCE, [])
    if not isinstance(records, list) or not records:
        raise ValueError(f"Batch {batch_id} contains no Rainfall objects.")

    expected_batch_component = f"batch_id={batch_id}"
    object_paths = []
    seen = set()

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Rainfall Manifest record must be an object.")
        if record.get("source") != SOURCE:
            raise ValueError("Rainfall Manifest record has the wrong source.")
        if record.get("batch_id") != batch_id:
            raise ValueError("Rainfall Manifest record has the wrong batch id.")
        if record.get("status") != "SUCCESS":
            raise ValueError("Rainfall Manifest contains a non-SUCCESS record.")

        object_path = record.get("object_path")
        if not isinstance(object_path, str) or not object_path:
            raise ValueError("Rainfall Manifest object_path is missing.")
        if not object_path.startswith(MANIFEST_PREFIX):
            raise ValueError("Rainfall object is outside bronze/rainfall/.")
        if any(part in ("", ".", "..") for part in object_path.split("/")):
            raise ValueError("Rainfall object path is unsafe.")
        if expected_batch_component not in object_path.split("/"):
            raise ValueError("Rainfall object is outside the requested batch.")
        if any(char in object_path for char in ("*", "?", "[", "]")):
            raise ValueError("Rainfall object path cannot contain wildcards.")
        if not object_path.lower().endswith(".csv"):
            raise ValueError("Rainfall Manifest objects must be CSV files.")
        if object_path in seen:
            raise ValueError(f"Duplicate Rainfall object: {object_path}")

        seen.add(object_path)
        object_paths.append(object_path)

    return sorted(object_paths)


def validate_timestamp_timezone(timestamp_timezone: str | None) -> str:
    """Require an explicit, valid timezone contract for Manifest mode."""
    if not timestamp_timezone:
        raise ValueError(
            "Manifest mode requires --timestamp-timezone; timezone provenance "
            "has not been inferred automatically."
        )

    from zoneinfo import ZoneInfo

    try:
        ZoneInfo(timestamp_timezone)
    except Exception as exc:
        raise ValueError(
            f"Unknown timestamp timezone: {timestamp_timezone}"
        ) from exc
    return timestamp_timezone


def read_rainfall_manifest_objects(spark, object_paths: list[str]):
    """Read only concrete Manifest CSV objects and preserve file lineage."""
    if not object_paths:
        raise ValueError("Rainfall Manifest object list cannot be empty.")

    return (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .csv(object_paths)
        .withColumn("_bronze_source_file", F.input_file_name())
    )


def validate_target_table(table_name: str) -> str:
    """Reject any target other than the dedicated test table."""
    if table_name != TEST_TABLE:
        raise ValueError(
            f"Rainfall Incremental V1 refuses target table: "
            f"{table_name!r}. Only {TEST_TABLE!r} is allowed."
        )
    return table_name


def validate_merge_source(df):
    """Reject missing, null, invalid, or duplicate business keys."""
    missing = set(MERGE_KEYS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required business-key columns: {sorted(missing)}"
        )

    invalid_keys = df.filter(
        F.col("timestamp").isNull()
        | F.col("latitude").isNull()
        | F.col("longitude").isNull()
        | F.isnan(F.col("latitude"))
        | F.isnan(F.col("longitude"))
        | (F.col("latitude") < -90)
        | (F.col("latitude") > 90)
        | (F.col("longitude") < -180)
        | (F.col("longitude") > 180)
    )

    if invalid_keys.limit(1).count() > 0:
        raise ValueError(
            "Rainfall incremental batch contains invalid business keys"
        )

    duplicate_keys = (
        df.groupBy(*MERGE_KEYS)
        .count()
        .filter(F.col("count") > 1)
    )

    if duplicate_keys.limit(1).count() > 0:
        raise ValueError(
            "Rainfall incremental batch contains duplicate business keys"
        )

    return df


def count_merge_changes(spark, source_df, table_name=TEST_TABLE):
    """Count new or changed rainfall records before an Iceberg MERGE."""
    table_name = validate_target_table(table_name)
    validate_merge_source(source_df)

    target_df = spark.table(table_name)

    joined = source_df.alias("source").join(
        target_df.alias("target"),
        (
            F.col("source.timestamp") == F.col("target.timestamp")
        )
        & (
            F.col("source.latitude") == F.col("target.latitude")
        )
        & (
            F.col("source.longitude") == F.col("target.longitude")
        ),
        "left",
    )

    changed_condition = None

    for column in BUSINESS_COLUMNS:
        condition = ~F.col(
            f"source.{column}"
        ).eqNullSafe(
            F.col(f"target.{column}")
        )

        changed_condition = (
            condition
            if changed_condition is None
            else changed_condition | condition
        )

    needs_merge = (
        F.col("target.timestamp").isNull()
        | changed_condition
    )

    return joined.filter(needs_merge).count()


MERGE_COLUMNS = (
    "timestamp",
    "rainfall_mm",
    "latitude",
    "longitude",
    "quality_flag",
    "source",
    "source_file",
    "silver_processed_at",
)


def merge_rainfall_incremental(spark, silver_df, table_name=TEST_TABLE):
    """Merge rainfall changes into the allowlisted Iceberg test table."""
    table_name = validate_target_table(table_name)

    missing = set(MERGE_COLUMNS) - set(silver_df.columns)
    if missing:
        raise ValueError(
            f"Rainfall MERGE missing columns: {sorted(missing)}"
        )

    validate_merge_source(silver_df)

    if not spark.catalog.tableExists(table_name):
        raise ValueError(f"Target table does not exist: {table_name}")

    # Materialize the source and truncate nondeterministic
    # lineage before Iceberg MERGE (same approach as Weather).
    source_df = (
        silver_df.select(*MERGE_COLUMNS)
        .localCheckpoint(eager=True)
    )

    stage_view = "rainfall_incremental_merge_source"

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

        source_df.createOrReplaceTempView(stage_view)

        changed_condition = " OR ".join(
            f"NOT (target.`{column}` <=> source.`{column}`)"
            for column in BUSINESS_COLUMNS
        )

        update_assignments = ",\n".join(
            f"target.`{column}` = source.`{column}`"
            for column in MERGE_COLUMNS
            if column not in MERGE_KEYS
        )

        insert_columns = ", ".join(
            f"`{column}`" for column in MERGE_COLUMNS
        )

        insert_values = ", ".join(
            f"source.`{column}`" for column in MERGE_COLUMNS
        )

        join_condition = " AND ".join(
            f"target.`{column}` = source.`{column}`"
            for column in MERGE_KEYS
        )

        merge_sql = f"""
            MERGE INTO {table_name} AS target
            USING {stage_view} AS source
            ON {join_condition}
            WHEN MATCHED AND ({changed_condition})
                THEN UPDATE SET
                    {update_assignments}
            WHEN NOT MATCHED
                THEN INSERT ({insert_columns})
                VALUES ({insert_values})
        """

        spark.sql(merge_sql)

        print("RAINFALL_MERGE: COMPLETED")

    finally:
        if stage_view in [
            table.name
            for table in spark.catalog.listTables()
            if table.isTemporary
        ]:
            spark.catalog.dropTempView(stage_view)

        # Checkpointed source is released with the Spark application.

