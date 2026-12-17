from datetime import datetime, timezone

from pyspark.sql import functions as F

from transformation.silver.common import create_spark_session
from transformation.silver.water_level_to_silver import (
    RAW_SCHEMA,
    transform_water_level,
)
from transformation.silver.water_level_incremental import (
    TEST_TABLE,
    read_selected_water_level_records,
    merge_water_level_incremental,
)

OBJECT_NAME = (
    "bronze-test/water_level/case_001/"
    "water_level_incremental_case_001.xlsx"
)

spark = create_spark_session("water-level-incremental-update-test")

try:
    records = read_selected_water_level_records(OBJECT_NAME)
    assert len(records) == 3

    raw_df = spark.createDataFrame(records, schema=RAW_SCHEMA)
    silver_df = transform_water_level(raw_df)

    target_time = datetime(
        2026, 9, 18, 0, 15, tzinfo=timezone.utc
    )

    # Change only the 07:15 Vietnam-time observation.
    updated_df = silver_df.withColumn(
        "water_level_m",
        F.when(
            F.col("timestamp") == F.lit(target_time),
            F.lit(0.75),
        ).otherwise(F.col("water_level_m")),
    )

    before = spark.table(TEST_TABLE)
    assert before.count() == 3, "Expected 3 existing test rows"

    print("UPDATE_TARGET:", TEST_TABLE)
    print("UPDATE_SOURCE_COUNT:", updated_df.count())

    # Ensure the source contains exactly one changed observation.
    changed = updated_df.filter(
        F.col("water_level_m") == 0.75
    ).count()
    assert changed == 1, "Expected exactly one changed source row"

    print("CHANGED_SOURCE_ROWS:", changed)

    merge_water_level_incremental(spark, updated_df)

    spark.catalog.refreshTable(TEST_TABLE)
    result = spark.table(TEST_TABLE)

    assert result.count() == 3, "UPDATE must not create extra rows"

    rows = result.select(
        "timestamp", "water_level_m"
    ).orderBy("timestamp").collect()

    actual = [row.water_level_m for row in rows]
    print("WATER_LEVEL_VALUES:", actual)

    assert actual == [0.5, 0.75, 0.6], (
        f"Unexpected values after UPDATE: {actual}"
    )

    print("PASS: Water Level incremental UPDATE")
    print("PRODUCTION TABLE NOT TARGETED")

finally:
    spark.stop()
