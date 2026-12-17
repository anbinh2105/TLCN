from datetime import datetime, timezone
from math import nan

from pyspark.sql.types import (
    StructType,
    StructField,
    TimestampType,
    DoubleType,
)

from transformation.silver.common import create_spark_session, stop_spark
from transformation.silver.rainfall_incremental import validate_merge_source


SCHEMA = StructType([
    StructField("timestamp", TimestampType(), True),
    StructField("latitude", DoubleType(), True),
    StructField("longitude", DoubleType(), True),
])


def expect_rejected(spark, name, rows, schema=SCHEMA):
    df = spark.createDataFrame(rows, schema=schema)

    try:
        validate_merge_source(df)
    except ValueError as exc:
        print(f"{name}: PASS ({exc})")
    else:
        raise AssertionError(f"{name}: expected ValueError")


def main():
    spark = create_spark_session("rainfall-validation-edge-test")

    try:
        t = datetime(2026, 10, 1, 8, tzinfo=timezone.utc)

        expect_rejected(
            spark, "NULL_LATITUDE",
            [(t, None, 105.75)],
        )

        expect_rejected(
            spark, "NULL_LONGITUDE",
            [(t, 10.0, None)],
        )

        expect_rejected(
            spark, "NAN_LATITUDE",
            [(t, nan, 105.75)],
        )

        expect_rejected(
            spark, "NAN_LONGITUDE",
            [(t, 10.0, nan)],
        )

        expect_rejected(
            spark, "INVALID_LONGITUDE",
            [(t, 10.0, 185.0)],
        )

        missing_schema = StructType([
            StructField("timestamp", TimestampType(), True),
            StructField("latitude", DoubleType(), True),
        ])

        expect_rejected(
            spark, "MISSING_KEY_COLUMN",
            [(t, 10.0)],
            schema=missing_schema,
        )

        print("RAINFALL_VALIDATION_EDGE: PASS")

    finally:
        stop_spark(spark)


if __name__ == "__main__":
    main()
