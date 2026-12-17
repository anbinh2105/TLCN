from transformation.silver.common import create_spark_session

INPUT_PATH = (
    "s3a://flood-lakehouse/bronze/rainfall/"
    "incremental_tests/rainfall_incremental_cli_test.csv"
)

spark = create_spark_session("rainfall-s3a-read-smoke-test")

try:
    print("SPARK_TIMEZONE:", spark.conf.get("spark.sql.session.timeZone"))

    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .csv(INPUT_PATH)
    )

    df.show(truncate=False)

    count = df.count()
    print("SPARK_S3A_ROW_COUNT:", count)

    assert count == 2, f"Expected 2 rows, got {count}"

    print("SPARK_S3A_READ_PASS")
finally:
    spark.stop()
