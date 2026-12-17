from datetime import datetime, timezone

from pyspark.sql.types import (
    StructType, StructField, TimestampType,
    DoubleType, StringType,
)

from transformation.silver.common import create_spark_session, stop_spark
from transformation.silver.rainfall_incremental import (
    TEST_TABLE,
    count_merge_changes,
    merge_rainfall_incremental,
)

SCHEMA = StructType([
    StructField("timestamp", TimestampType(), False),
    StructField("rainfall_mm", DoubleType(), True),
    StructField("latitude", DoubleType(), False),
    StructField("longitude", DoubleType(), False),
    StructField("quality_flag", StringType(), True),
    StructField("source", StringType(), True),
    StructField("source_file", StringType(), True),
    StructField("silver_processed_at", TimestampType(), True),
])


def main():
    spark = create_spark_session("rainfall-late-arriving-test")

    try:
        source_df = spark.createDataFrame(
            [(
                datetime(2026, 10, 1, 7, tzinfo=timezone.utc),
                1.2,
                10.0,
                105.75,
                "OBSERVED",
                "rainfall",
                "rainfall_incremental_late_arriving_test.csv",
                datetime(2026, 10, 31, 16, tzinfo=timezone.utc),
            )],
            schema=SCHEMA,
        )

        before_count = spark.table(TEST_TABLE).count()
        print("ROWS_BEFORE:", before_count)
        assert before_count == 2

        changes = count_merge_changes(spark, source_df, TEST_TABLE)
        print("EXPECTED_CHANGE_COUNT:", changes)
        assert changes == 1

        merge_rainfall_incremental(spark, source_df, TEST_TABLE)

        result = spark.table(TEST_TABLE)
        after_count = result.count()
        print("ROWS_AFTER:", after_count)
        assert after_count == 3

        expected = [
            (7, 1.2),
            (8, 0.8),
            (9, 0.5),
        ]

        actual = sorted([
            (row.timestamp.hour, row.rainfall_mm)
            for row in result.select("timestamp", "rainfall_mm").collect()
        ])

        print("ACTUAL_ROWS:", actual)
        assert actual == expected

        print("RAINFALL_LATE_ARRIVING: PASS")

    finally:
        stop_spark(spark)


if __name__ == "__main__":
    main()
