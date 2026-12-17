from pyspark.sql import SparkSession, functions as F
from transformation.silver.river_discharge_to_silver import (
    standardize_river_discharge,
)

spark = (
    SparkSession.builder
    .master("local[1]")
    .appName("river-discharge-daily-grain-test")
    .config("spark.sql.session.timeZone", "Asia/Ho_Chi_Minh")
    .getOrCreate()
)

try:
    bronze = spark.createDataFrame(
        [
            ("2026-10-01", "Hau River - Can Tho", "54700.59"),
            ("2026-10-02", "Hau River - Can Tho", "58209.31"),
        ],
        "timestamp STRING, station STRING, discharge_m3s STRING",
    )

    silver = standardize_river_discharge(bronze)

    checked = silver.select(
        F.date_format(
            F.col("timestamp"), "yyyy-MM-dd HH:mm:ss"
        ).alias("local_timestamp"),
        "station",
        "discharge_m3s",
    )

    rows = checked.orderBy("local_timestamp").collect()

    for row in rows:
        print(
            "DAILY_RECORD:",
            row["local_timestamp"],
            row["station"],
            row["discharge_m3s"],
        )

    assert len(rows) == 2, "Unexpected DAILY row count"
    print("DAILY_ROW_COUNT_PASS")

    assert [r["local_timestamp"] for r in rows] == [
        "2026-10-01 00:00:00",
        "2026-10-02 00:00:00",
    ], "Timestamp is not midnight in Asia/Ho_Chi_Minh"
    print("DAILY_MIDNIGHT_TIMESTAMP_PASS")

    assert [r["discharge_m3s"] for r in rows] == [
        54700.59,
        58209.31,
    ], "Discharge values changed"
    print("DISCHARGE_VALUES_PRESERVED_PASS")

    print("RIVER_DISCHARGE_DAILY_GRAIN_PASS")

finally:
    spark.stop()
