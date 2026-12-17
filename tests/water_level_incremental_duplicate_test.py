from datetime import datetime, timezone

from pyspark.sql import Row
from pyspark.sql.types import (
    StructType, StructField, StringType, TimestampType
)

from transformation.silver.common import create_spark_session
from transformation.silver.water_level_incremental import (
    validate_merge_source,
)

spark = create_spark_session("water-level-duplicate-key-test")

try:
    timestamp = datetime(2026, 9, 18, 0, 15, tzinfo=timezone.utc)

    schema = StructType([
        StructField("station_code", StringType(), True),
        StructField("timestamp", TimestampType(), True),
    ])

    duplicate_df = spark.createDataFrame(
        [
            ("039803", timestamp),
            ("039803", timestamp),
        ],
        schema=schema,
    )

    print("DUPLICATE_INPUT_COUNT:", duplicate_df.count())

    try:
        validate_merge_source(duplicate_df)
    except ValueError as exc:
        print("EXPECTED_VALIDATION_ERROR:", str(exc))
        print("PASS: Duplicate business key rejected")
    else:
        raise AssertionError(
            "FAIL: Duplicate business key was accepted"
        )

    print("NO_ICEBERG_WRITE_PERFORMED")

finally:
    spark.stop()

# ============================================================
# NULL / BLANK BUSINESS KEY VALIDATION TEST
# ============================================================

spark = create_spark_session("water-level-null-key-test")

try:
    timestamp = datetime(2026, 9, 18, 0, 15, tzinfo=timezone.utc)

    schema = StructType([
        StructField("station_code", StringType(), True),
        StructField("timestamp", TimestampType(), True),
    ])

    test_cases = [
        ("NULL_STATION_CODE", [(None, timestamp)]),
        ("NULL_TIMESTAMP", [("039803", None)]),
        ("BLANK_STATION_CODE", [("   ", timestamp)]),
    ]

    for case_name, records in test_cases:
        invalid_df = spark.createDataFrame(records, schema=schema)

        try:
            validate_merge_source(invalid_df)
        except ValueError as exc:
            print(f"EXPECTED_VALIDATION_ERROR [{case_name}]: {exc}")
            print(f"PASS: {case_name} rejected")
        else:
            raise AssertionError(
                f"FAIL: {case_name} was accepted"
            )

    print("PASS: All NULL/BLANK business key tests")
    print("NO_ICEBERG_WRITE_PERFORMED")

finally:
    spark.stop()
