from datetime import datetime, timezone

from pyspark.sql.types import (
    StructType, StructField, TimestampType,
    DoubleType, StringType,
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
    spark = create_spark_session("rainfall-incremental-update-test")

    try:
        timestamp = datetime(2026, 10, 1, 8, tzinfo=timezone.utc)

        before = spark.table(TEST_TABLE).filter(
            (F.col("timestamp") == F.lit(timestamp))
            & (F.col("latitude") == 10.0)
            & (F.col("longitude") == 105.75)
        )

        assert spark.table(TEST_TABLE).count() == 2
        assert before.count() == 1
        assert before.first()["rainfall_mm"] == 0.2

        rows = [(
            timestamp,
            0.8,
            10.0,
            105.75,
            "OBSERVED",
            "rainfall",
            "rainfall_incremental_update_test.csv",
            datetime(2026, 10, 31, 14, tzinfo=timezone.utc),
        )]

        source_df = spark.createDataFrame(rows, schema=SCHEMA)

        merge_rainfall_incremental(spark, source_df, TEST_TABLE)

        result = spark.table(TEST_TABLE)
        assert result.count() == 2

        updated = result.filter(
            (F.col("timestamp") == F.lit(timestamp))
            & (F.col("latitude") == 10.0)
            & (F.col("longitude") == 105.75)
        )

        assert updated.count() == 1
        assert updated.first()["rainfall_mm"] == 0.8

        print("ROWS_AFTER: 2")
        print("UPDATED_RAINFALL_MM: 0.8")
        print("RAINFALL_UPDATE: PASS")

    finally:
        stop_spark(spark)


if __name__ == "__main__":
    from pyspark.sql import functions as F
    main()
