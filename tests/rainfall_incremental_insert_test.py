from datetime import datetime, timezone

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
    spark = create_spark_session("rainfall-incremental-insert-test")

    try:
        before_count = spark.table(TEST_TABLE).count()
        print("ROWS_BEFORE:", before_count)

        if before_count != 0:
            raise AssertionError(
                "INSERT test requires an empty test table"
            )

        rows = [
            (
                datetime(2026, 10, 1, 8, tzinfo=timezone.utc),
                0.2,
                10.0,
                105.75,
                "OBSERVED",
                "rainfall",
                "rainfall_incremental_test.csv",
                datetime(2026, 10, 31, 8, tzinfo=timezone.utc),
            ),
            (
                datetime(2026, 10, 1, 9, tzinfo=timezone.utc),
                0.5,
                10.0,
                105.75,
                "OBSERVED",
                "rainfall",
                "rainfall_incremental_test.csv",
                datetime(2026, 10, 31, 8, tzinfo=timezone.utc),
            ),
        ]

        source_df = spark.createDataFrame(rows, schema=SCHEMA)

        merge_rainfall_incremental(
            spark,
            source_df,
            TEST_TABLE,
        )

        result_df = spark.table(TEST_TABLE)
        after_count = result_df.count()

        print("ROWS_AFTER:", after_count)

        assert after_count == 2, (
            f"Expected 2 rows, got {after_count}"
        )

        print("RAINFALL_INSERT: PASS")

    finally:
        stop_spark(spark)


if __name__ == "__main__":
    main()
