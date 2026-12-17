from datetime import timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from transformation.silver.water_level_incremental import (
    read_selected_water_level_records,
)

from transformation.silver.water_level_to_silver import (
    RAW_SCHEMA,
    transform_water_level,
)

OBJECT_NAME = (
    "bronze-test/water_level/case_001/"
    "water_level_incremental_case_001.xlsx"
)

spark = None

try:
    spark = (
        SparkSession.builder
        .appName("water-level-incremental-spark-test")
        .getOrCreate()
    )

    spark.conf.set(
        "spark.sql.session.timeZone",
        "Asia/Ho_Chi_Minh",
    )

    records = read_selected_water_level_records(OBJECT_NAME)

    df = spark.createDataFrame(records, schema=RAW_SCHEMA)

    print("SPARK_ROW_COUNT:", df.count())

    print("SPARK_SESSION_DISPLAY:")
    df.select(
        "station_code", "timestamp", "water_level_m"
    ).orderBy("timestamp").show(truncate=False)

    actual = [
        (
            row["timestamp"].replace(
                tzinfo=timezone.utc
            ).isoformat(),
            row["water_level_m"],
        )
        for row in df.orderBy("timestamp").collect()
    ]

    expected = [
        ("2026-09-18T00:00:00+00:00", 0.5),
        ("2026-09-18T00:15:00+00:00", 0.55),
        ("2026-09-18T00:30:00+00:00", 0.6),
    ]

    print("ACTUAL_UTC:", actual)
    print("EXPECTED_UTC:", expected)

    assert actual == expected, "Timestamp/value mismatch"

    duplicate_groups = (
        df.groupBy("station_code", "timestamp")
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    null_keys = df.filter(
        F.col("station_code").isNull()
        | F.col("timestamp").isNull()
    ).count()

    print("DUPLICATE_KEY_GROUPS:", duplicate_groups)
    print("NULL_KEY_ROWS:", null_keys)

    assert duplicate_groups == 0
    assert null_keys == 0

    silver_df = transform_water_level(df)

    expected_columns = [
        "timestamp",
        "station_code",
        "water_level_m",
        "country_code",
        "parameter",
        "label",
        "unit",
        "observation_type",
        "approval_level",
        "grade",
        "quality_flag",
        "source",
        "source_file",
        "silver_processed_at",
    ]

    assert silver_df.columns == expected_columns, (
        f"Unexpected Silver columns: {silver_df.columns}"
    )

    silver_rows = silver_df.orderBy("timestamp").collect()

    assert len(silver_rows) == 3

    print("SILVER_COLUMN_COUNT:", len(silver_df.columns))
    print("SILVER_ROW_COUNT:", len(silver_rows))

    for row in silver_rows:
        print(
            "SILVER_SAMPLE:",
            row["station_code"],
            row["timestamp"],
            row["water_level_m"],
            row["quality_flag"],
            row["source"],
        )

    assert all(
        row["quality_flag"] == "OBSERVED"
        for row in silver_rows
    )

    assert all(
        row["source"] == "water_level"
        for row in silver_rows
    )

    assert all(
        row["source_file"].startswith(
            "s3a://flood-lakehouse/bronze-test/water_level/"
        )
        for row in silver_rows
    )

    assert all(
        row["silver_processed_at"] is not None
        for row in silver_rows
    )

    print("PASS: Water Level Silver transformation")

    print("SILVER_SPARK_SCHEMA:")
    silver_df.printSchema()

    print("TIMESTAMP_SPARK_TYPE:", silver_df.schema["timestamp"].dataType)
    print(
        "PROCESSED_AT_SPARK_TYPE:",
        silver_df.schema["silver_processed_at"].dataType,
    )

    print(
        "SPARK_SESSION_TIMEZONE:",
        spark.conf.get("spark.sql.session.timeZone"),
    )

    print("PASS: Spark timestamps and business keys")
    print("NO ICEBERG WRITE")

finally:
    if spark is not None:
        spark.stop()
