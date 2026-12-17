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

spark = create_spark_session("water-level-incremental-noop-test")

try:
    records = read_selected_water_level_records(OBJECT_NAME)
    assert len(records) == 3

    raw_df = spark.createDataFrame(records, schema=RAW_SCHEMA)
    silver_df = transform_water_level(raw_df)

    target_time = datetime(
        2026, 9, 18, 0, 15, tzinfo=timezone.utc
    )

    # Match the values already stored after the UPDATE test.
    source_df = silver_df.withColumn(
        "water_level_m",
        F.when(
            F.col("timestamp") == F.lit(target_time),
            F.lit(0.75),
        ).otherwise(F.col("water_level_m")),
    )

    print("NOOP_TARGET:", TEST_TABLE)

    before = spark.table(TEST_TABLE)
    assert before.count() == 3

    merge_water_level_incremental(spark, source_df)

    spark.catalog.refreshTable(TEST_TABLE)
    result = spark.table(TEST_TABLE)

    rows = result.select(
        "timestamp", "water_level_m"
    ).orderBy("timestamp").collect()

    actual = [row.water_level_m for row in rows]

    print("NOOP_ROW_COUNT:", len(rows))
    print("NOOP_WATER_LEVEL_VALUES:", actual)

    assert actual == [0.5, 0.75, 0.6]
    assert len(rows) == 3

    print("PASS: Water Level incremental NO-OP data unchanged")
    print("SNAPSHOT CHECK REQUIRED IN TRINO")
    print("PRODUCTION TABLE NOT TARGETED")

finally:
    spark.stop()
