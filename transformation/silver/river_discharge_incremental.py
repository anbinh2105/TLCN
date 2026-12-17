"""
River Discharge Incremental V1.
Test-only Iceberg MERGE, preserving native DAILY grain.
"""

import re

from pyspark.sql import functions as F

TEST_TABLE = "lakehouse.silver.river_discharge_incremental_test"
MANIFEST_PREFIX = "bronze/river_discharge/"
BATCH_ID_PATTERN = re.compile(r"^\d{8}_\d{6}$")

MERGE_KEYS = ("timestamp", "station")
BUSINESS_COLUMNS = ("discharge_m3s", "quality_flag")

MERGE_COLUMNS = (
    "timestamp",
    "station",
    "discharge_m3s",
    "quality_flag",
    "source",
    "source_file",
    "silver_processed_at",
)

RAW_NUMERIC_PATTERN = (
    r"^[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))"
    r"(?:[eE][+-]?\d+)?$"
)


def validate_manifest_batch_id(batch_id: str) -> str:
    """Validate a regular Manifest V1 batch id; reject backfill ids."""
    if not isinstance(batch_id, str) or not BATCH_ID_PATTERN.fullmatch(batch_id):
        raise ValueError(
            "Invalid batch_id format: expected YYYYMMDD_HHMMSS; "
            "backfill ids are not supported by Manifest V1."
        )
    return batch_id


def validate_river_discharge_manifest_records(
    batch_id: str,
    manifest: dict,
    object_prefix: str = MANIFEST_PREFIX,
) -> list[str]:
    """Return all safe River Discharge CSV object names in a Manifest."""
    validate_manifest_batch_id(batch_id)

    if not isinstance(manifest, dict):
        raise ValueError("Batch Manifest must be a mapping.")

    records = manifest.get("river_discharge", [])
    if not isinstance(records, list) or not records:
        raise ValueError(
            f"Batch {batch_id} contains no River Discharge objects."
        )

    expected_batch_component = f"batch_id={batch_id}"
    object_paths = []
    seen = set()

    for record in records:
        if not isinstance(record, dict):
            raise ValueError(
                "River Discharge Manifest record must be an object."
            )
        if record.get("source") != "river_discharge":
            raise ValueError(
                "River Discharge Manifest record has the wrong source."
            )
        if record.get("batch_id") != batch_id:
            raise ValueError(
                "River Discharge Manifest record has the wrong batch id."
            )
        if record.get("status") != "SUCCESS":
            raise ValueError(
                "River Discharge Manifest contains a non-SUCCESS record."
            )

        object_path = record.get("object_path")
        if not isinstance(object_path, str) or not object_path:
            raise ValueError(
                "River Discharge Manifest object_path is missing."
            )
        if not isinstance(object_prefix, str) or not object_prefix.endswith("/"):
            raise ValueError("River Discharge Manifest prefix is invalid")
        if not object_path.startswith(object_prefix):
            raise ValueError(
                "River Discharge object is outside "
                f"{object_prefix}."
            )
        if any(
            part in ("", ".", "..")
            for part in object_path.split("/")
        ):
            raise ValueError("River Discharge object path is unsafe.")
        if expected_batch_component not in object_path.split("/"):
            raise ValueError(
                "River Discharge object is outside the requested batch."
            )
        if any(char in object_path for char in ("*", "?", "[", "]")):
            raise ValueError(
                "River Discharge object path cannot contain wildcards."
            )
        if not object_path.lower().endswith(".csv"):
            raise ValueError(
                "River Discharge Manifest objects must be CSV files."
            )
        if object_path in seen:
            raise ValueError(
                f"Duplicate River Discharge object: {object_path}"
            )

        seen.add(object_path)
        object_paths.append(object_path)

    return sorted(object_paths)


def read_river_discharge_manifest_objects(spark, object_paths: list[str]):
    """Read only concrete Manifest CSV objects and preserve file lineage."""
    if not object_paths:
        raise ValueError(
            "River Discharge Manifest object list cannot be empty."
        )

    return (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .csv(object_paths)
        .withColumn("_bronze_source_file", F.input_file_name())
    )


def validate_river_discharge_numeric_source(df):
    """Reject invalid raw discharge values before Bronze -> Silver casting."""
    if "discharge_m3s" not in df.columns:
        raise ValueError(
            "River Discharge source is missing numeric column: discharge_m3s"
        )

    raw = F.col("discharge_m3s")
    trimmed = F.trim(raw)
    parsed = F.expr(
        "try_cast(trim(`discharge_m3s`) AS DOUBLE)"
    )

    invalid = raw.isNotNull() & (
        (trimmed == "")
        | (~trimmed.rlike(RAW_NUMERIC_PATTERN))
        | parsed.isNull()
        | F.isnan(parsed)
        | (parsed == F.lit(float("inf")))
        | (parsed == F.lit(float("-inf")))
    )

    if df.filter(invalid).limit(1).count() > 0:
        raise ValueError(
            "River Discharge contains blank, malformed, non-finite, "
            "or overflowing discharge_m3s values"
        )

    return df


def validate_target_table(table_name: str) -> str:
    if table_name != TEST_TABLE:
        raise ValueError(
            f"River Discharge Incremental V1 refuses target table: "
            f"{table_name!r}. Only {TEST_TABLE!r} is allowed."
        )
    return table_name


def validate_merge_source(df):
    missing = set(MERGE_KEYS) - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing business-key columns: {sorted(missing)}"
        )

    invalid_keys = df.filter(
        F.col("timestamp").isNull()
        | F.col("station").isNull()
        | (F.trim(F.col("station")) == "")
    )

    if invalid_keys.limit(1).count() > 0:
        raise ValueError(
            "River Discharge batch contains invalid business keys"
        )

    duplicate_keys = (
        df.groupBy(*MERGE_KEYS)
        .count()
        .filter(F.col("count") > 1)
    )

    if duplicate_keys.limit(1).count() > 0:
        raise ValueError(
            "River Discharge batch contains duplicate business keys"
        )

    return df


def count_merge_changes(spark, source_df, table_name=TEST_TABLE):
    table_name = validate_target_table(table_name)
    validate_merge_source(source_df)

    target_df = spark.table(table_name)

    joined = source_df.alias("source").join(
        target_df.alias("target"),
        (F.col("source.timestamp") == F.col("target.timestamp"))
        & (F.col("source.station") == F.col("target.station")),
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


def merge_river_discharge_incremental(
    spark,
    silver_df,
    table_name=TEST_TABLE,
):
    table_name = validate_target_table(table_name)

    missing = set(MERGE_COLUMNS) - set(silver_df.columns)
    if missing:
        raise ValueError(
            f"River Discharge MERGE missing columns: {sorted(missing)}"
        )

    validate_merge_source(silver_df)

    if not spark.catalog.tableExists(table_name):
        raise ValueError(f"Target table does not exist: {table_name}")

    source_df = (
        silver_df.select(*MERGE_COLUMNS)
        .localCheckpoint(eager=True)
    )

    stage_view = "river_discharge_incremental_merge_source"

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

        print("RIVER_DISCHARGE_MERGE: COMPLETED")

    finally:
        if stage_view in [
            table.name
            for table in spark.catalog.listTables()
            if table.isTemporary
        ]:
            spark.catalog.dropTempView(stage_view)
