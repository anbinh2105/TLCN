from datetime import datetime

from pyspark.sql.types import (
    StructType,
    StructField,
    TimestampType,
    DoubleType,
    StringType,
)

from transformation.silver.common import create_spark_session, stop_spark
from transformation.silver.rainfall_incremental import (
    TEST_TABLE,
    count_merge_changes,
)

SCHEMA = StructType([
    StructField("timestamp", TimestampType(), True),
    StructField("latitude", DoubleType(), True),
    StructField("longitude", DoubleType(), True),
    StructField("rainfall_mm", DoubleType(), True),
    StructField("quality_flag", StringType(), True),
])


def main():
    spark = create_spark_session("rainfall-count-changes-test")

    try:
        target_count = spark.table(TEST_TABLE).count()
        print("TEST_TABLE_ROWS:", target_count)

        if target_count != 0:
            raise AssertionError(
                "Test table must be empty for this test"
            )

        rows = [
            (datetime(2026, 10, 1, 8), 10.0, 105.75, 0.2, "OBSERVED"),
            (datetime(2026, 10, 1, 9), 10.0, 105.75, 0.5, "OBSERVED"),
        ]

        source_df = spark.createDataFrame(rows, schema=SCHEMA)

        change_count = count_merge_changes(
            spark,
            source_df,
            TEST_TABLE,
        )

        print("MERGE_CHANGE_COUNT:", change_count)

        assert change_count == 2, (
            f"Expected 2 changes, got {change_count}"
        )

        print("RAINFALL_COUNT_CHANGES: PASS")

    finally:
        stop_spark(spark)


if __name__ == "__main__":
    main()
