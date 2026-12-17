
"""
Tide Incremental V1.
Test-only Iceberg MERGE, preserving native HOURLY grain.
"""

import re

from pyspark.sql import functions as F

TEST_TABLE = "lakehouse.silver.tide_incremental_test"
MANIFEST_PREFIX = "bronze/tide/"
BATCH_ID_PATTERN = re.compile(r"^\d{8}_\d{6}$")

MERGE_KEYS = ("timestamp",)

BUSINESS_COLUMNS = (
    "tide_height_m",
    "quality_flag",
    "recovery_method",
)

MERGE_COLUMNS = (
    "timestamp",
    "tide_height_m",
    "quality_flag",
    "recovery_method",
    "source",
    "source_file",
    "silver_processed_at",
)


def validate_manifest_batch_id(batch_id: str) -> str:
    """Validate a regular Manifest V1 batch id; reject backfill ids."""
    if not isinstance(batch_id, str) or not BATCH_ID_PATTERN.fullmatch(batch_id):
        raise ValueError(
            "Invalid batch_id format: expected YYYYMMDD_HHMMSS; "
            "backfill ids are not supported by Manifest V1."
        )
    return batch_id


def validate_tide_manifest_records(
    batch_id: str,
    manifest: dict,
) -> list[str]:
    """Return all safe Tide CSV/XLSX object names from a Manifest."""
    validate_manifest_batch_id(batch_id)

    if not isinstance(manifest, dict):
        raise ValueError("Batch Manifest must be a mapping.")

    records = manifest.get("tide", [])
    if not isinstance(records, list) or not records:
        raise ValueError(f"Batch {batch_id} contains no Tide objects.")

    expected_batch_component = f"batch_id={batch_id}"
    object_paths = []
    seen = set()

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Tide Manifest record must be an object.")
        if record.get("source") != "tide":
            raise ValueError("Tide Manifest record has the wrong source.")
        if record.get("batch_id") != batch_id:
            raise ValueError("Tide Manifest record has the wrong batch id.")
        if record.get("status") != "SUCCESS":
            raise ValueError("Tide Manifest contains a non-SUCCESS record.")

        object_path = record.get("object_path")
        if not isinstance(object_path, str) or not object_path:
            raise ValueError("Tide Manifest object_path is missing.")
        if not object_path.startswith(MANIFEST_PREFIX):
            raise ValueError("Tide object is outside bronze/tide/.")
        if any(
            part in ("", ".", "..")
            for part in object_path.split("/")
        ):
            raise ValueError("Tide object path is unsafe.")
        if expected_batch_component not in object_path.split("/"):
            raise ValueError("Tide object is outside the requested batch.")
        if any(char in object_path for char in ("*", "?", "[", "]")):
            raise ValueError("Tide object path cannot contain wildcards.")
        if not object_path.lower().endswith((".csv", ".xlsx")):
            raise ValueError(
                "Tide Manifest objects must be CSV or XLSX files."
            )
        if object_path in seen:
            raise ValueError(f"Duplicate Tide object: {object_path}")

        seen.add(object_path)
        object_paths.append(object_path)

    return sorted(object_paths)


def validate_target_table(table_name: str) -> str:
    if table_name != TEST_TABLE:
        raise ValueError(
            f"Tide Incremental V1 refuses target table: "
            f"{table_name!r}. Only {TEST_TABLE!r} is allowed."
        )
    return table_name


def validate_merge_source(df):
    missing = set(MERGE_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Tide MERGE missing columns: {sorted(missing)}"
        )

    if df.filter(F.col("timestamp").isNull()).limit(1).count():
        raise ValueError(
            "Tide batch contains NULL timestamps"
        )

    duplicate_keys = (
        df.groupBy("timestamp")
        .count()
        .filter(F.col("count") > 1)
    )

    if duplicate_keys.limit(1).count():
        raise ValueError(
            "Tide batch contains duplicate timestamps"
        )

    invalid_quality = df.filter(
        F.col("quality_flag").isNull()
        | (~F.col("quality_flag").isin(
            "OBSERVED",
            "RECOVERED",
            "MISSING",
        ))
    )

    if invalid_quality.limit(1).count():
        raise ValueError(
            "Tide batch contains invalid quality flags"
        )

    inconsistent_quality = df.filter(
        (
            F.col("quality_flag").isin("OBSERVED", "RECOVERED")
            & F.col("tide_height_m").isNull()
        )
        | (
            (F.col("quality_flag") == "MISSING")
            & F.col("tide_height_m").isNotNull()
        )
        | (
            (F.col("quality_flag") == "RECOVERED")
            & (
                F.col("recovery_method").isNull()
                | (F.trim(F.col("recovery_method")) == "")
            )
        )
    )

    if inconsistent_quality.limit(1).count():
        raise ValueError(
            "Tide batch contains inconsistent quality metadata"
        )

    return df


def count_merge_changes(spark, source_df, table_name=TEST_TABLE):
    table_name = validate_target_table(table_name)
    validate_merge_source(source_df)

    target_df = spark.table(table_name)

    joined = source_df.alias("source").join(
        target_df.alias("target"),
        F.col("source.timestamp") == F.col("target.timestamp"),
        "left",
    )

    changed_condition = None

    for column in BUSINESS_COLUMNS:
        condition = ~F.col(
            f"source.{column}"
        ).eqNullSafe(F.col(f"target.{column}"))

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


def merge_tide_incremental(
    spark,
    silver_df,
    table_name=TEST_TABLE,
):
    table_name = validate_target_table(table_name)

    validate_merge_source(silver_df)

    if not spark.catalog.tableExists(table_name):
        raise ValueError(
            f"Target table does not exist: {table_name}"
        )

    source_df = (
        silver_df.select(*MERGE_COLUMNS)
        .localCheckpoint(eager=True)
    )

    stage_view = "tide_incremental_merge_source"

    try:
        source_df.count()

        change_count = count_merge_changes(
            spark,
            source_df,
            table_name,
        )

        print("MERGE_CHANGE_COUNT:", change_count)

        if change_count == 0:
            print(
                "NO_OP: No business changes; skipping Iceberg MERGE"
            )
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

        print("TIDE_MERGE: COMPLETED")

    finally:
        if stage_view in [
            table.name
            for table in spark.catalog.listTables()
            if table.isTemporary
        ]:
            spark.catalog.dropTempView(stage_view)
