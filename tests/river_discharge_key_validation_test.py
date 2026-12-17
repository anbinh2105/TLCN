from pyspark.sql import SparkSession
from transformation.silver.river_discharge_incremental import validate_merge_source

spark = (
    SparkSession.builder
    .master("local[1]")
    .appName("river-discharge-key-validation-test")
    .getOrCreate()
)

try:
    valid = spark.createDataFrame(
        [("2026-10-01", "Hau River - Can Tho")],
        "timestamp STRING, station STRING",
    )

    validate_merge_source(valid)
    print("VALID_KEYS_PASS")

    cases = {
        "NULL_TIMESTAMP": [(None, "Hau River - Can Tho")],
        "NULL_STATION": [("2026-10-01", None)],
        "BLANK_STATION": [("2026-10-01", "   ")],
        "DUPLICATE_KEYS": [
            ("2026-10-01", "Hau River - Can Tho"),
            ("2026-10-01", "Hau River - Can Tho"),
        ],
    }

    for name, rows in cases.items():
        df = spark.createDataFrame(
            rows,
            "timestamp STRING, station STRING",
        )

        try:
            validate_merge_source(df)
        except ValueError:
            print(f"{name}_REJECTED_PASS")
        else:
            raise AssertionError(f"{name} was not rejected")

    print("RIVER_DISCHARGE_KEY_VALIDATION_PASS")

finally:
    spark.stop()
