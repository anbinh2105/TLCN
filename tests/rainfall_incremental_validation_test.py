from datetime import datetime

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


def check_rejected(spark, name, rows):
    df = spark.createDataFrame(rows, schema=SCHEMA)

    try:
        validate_merge_source(df)
    except ValueError:
        print(f"{name}: PASS")
    else:
        raise AssertionError(f"{name}: expected ValueError")


def main():
    spark = create_spark_session("rainfall-incremental-validation-test")

    try:
        t1 = datetime(2026, 10, 1, 8)
        t2 = datetime(2026, 10, 1, 9)

        valid = spark.createDataFrame(
            [(t1, 10.0, 105.75), (t2, 10.0, 105.75)],
            schema=SCHEMA,
        )

        validate_merge_source(valid)
        print("VALID_KEYS: PASS")

        check_rejected(
            spark,
            "NULL_TIMESTAMP",
            [(None, 10.0, 105.75)],
        )

        check_rejected(
            spark,
            "INVALID_LATITUDE",
            [(t1, 95.0, 105.75)],
        )

        check_rejected(
            spark,
            "DUPLICATE_BUSINESS_KEY",
            [(t1, 10.0, 105.75), (t1, 10.0, 105.75)],
        )

        print("RAINFALL_VALIDATION: PASS")

    finally:
        stop_spark(spark)


if __name__ == "__main__":
    main()
