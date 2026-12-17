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
    spark = create_spark_session("rainfall-idempotency-test")

    try:
        rows = [
            (
                datetime(2026, 10, 1, 8, tzinfo=timezone.utc),
                0.8, 10.0, 105.75, "OBSERVED",
                "rainfall", "rainfall_incremental_retry.csv",
                datetime(2026, 10, 31, 16, tzinfo=timezone.utc),
            ),
            (
                datetime(2026, 10, 1, 9, tzinfo=timezone.utc),
                0.5, 10.0, 105.75, "OBSERVED",
                "rainfall", "rainfall_incremental_retry.csv",
                datetime(2026, 10, 31, 16, tzinfo=timezone.utc),
            ),
        ]

        source_df = spark.createDataFrame(rows, schema=SCHEMA)

        before_count = spark.table(TEST_TABLE).count()
        assert before_count == 2

        changes = count_merge_changes(spark, source_df, TEST_TABLE)
        print("EXPECTED_CHANGE_COUNT:", changes)
        assert changes == 0

        merge_rainfall_incremental(spark, source_df, TEST_TABLE)

        result = spark.table(TEST_TABLE)
        assert result.count() == 2

        print("ROWS_AFTER:", result.count())
        print("RAINFALL_IDEMPOTENCY: PASS")

    finally:
        stop_spark(spark)


if __name__ == "__main__":
    main()
