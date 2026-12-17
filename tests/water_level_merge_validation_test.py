from transformation.silver.common import create_spark_session
from transformation.silver.water_level_incremental import validate_merge_source

spark = create_spark_session("water-level-merge-validation-test")

try:
    # Case 1: Dữ liệu hợp lệ
    valid_df = spark.createDataFrame(
        [
            ("039803", "2026-09-18 07:00:00"),
            ("039803", "2026-09-18 07:15:00"),
        ],
        ["station_code", "timestamp"],
    )

    validate_merge_source(valid_df)
    print("PASS: Valid business keys accepted")

    # Case 2: Station code NULL
    null_df = spark.createDataFrame(
        [
            ("039803", "2026-09-18 07:00:00"),
            (None, "2026-09-18 07:15:00"),
        ],
        valid_df.schema,
    )

    try:
        validate_merge_source(null_df)
    except ValueError:
        print("PASS: NULL business key rejected")
    else:
        raise AssertionError("FAIL: NULL business key accepted")

    # Case 3: Trùng business key
    duplicate_df = spark.createDataFrame(
        [
            ("039803", "2026-09-18 07:00:00"),
            ("039803", "2026-09-18 07:00:00"),
        ],
        valid_df.schema,
    )

    try:
        validate_merge_source(duplicate_df)
    except ValueError:
        print("PASS: Duplicate business key rejected")
    else:
        raise AssertionError("FAIL: Duplicate business key accepted")

    print("PASS: All merge source validation tests")
    print("NO ICEBERG WRITE")

finally:
    spark.stop()
