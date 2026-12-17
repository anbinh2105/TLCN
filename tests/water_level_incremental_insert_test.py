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

spark = create_spark_session("water-level-incremental-insert-test")

try:
    records = read_selected_water_level_records(OBJECT_NAME)
    print("BRONZE_RECORD_COUNT:", len(records))

    raw_df = spark.createDataFrame(records, schema=RAW_SCHEMA)
    silver_df = transform_water_level(raw_df)

    source_count = silver_df.count()
    print("SILVER_SOURCE_COUNT:", source_count)
    assert source_count == 3

    before_count = spark.table(TEST_TABLE).count()
    print("TEST_TABLE_BEFORE:", before_count)
    assert before_count == 0, "Test table must be empty before INSERT test"

    print("MERGE_TARGET:", TEST_TABLE)
    merge_water_level_incremental(spark, silver_df)

    spark.catalog.refreshTable(TEST_TABLE)

    result = spark.table(TEST_TABLE)
    after_count = result.count()

    print("TEST_TABLE_AFTER:", after_count)
    assert after_count == 3, "Expected exactly 3 rows after MERGE"

    result.select(
        "station_code",
        "timestamp",
        "water_level_m",
        "quality_flag",
    ).orderBy("timestamp").show(truncate=False)

    print("PASS: Water Level incremental INSERT")
    print("PRODUCTION TABLE NOT TARGETED")

finally:
    spark.stop()
