from transformation.silver.common import create_spark_session

TABLE = "lakehouse.silver.water_level_incremental_test"

spark = create_spark_session("water-level-iceberg-test-check")

try:
    print("TARGET_TABLE:", TABLE)
    print("TABLE_EXISTS:", spark.catalog.tableExists(TABLE))

    assert spark.catalog.tableExists(TABLE), (
        f"Iceberg test table not found: {TABLE}"
    )

    df = spark.table(TABLE)

    print("ICEBERG_TEST_SCHEMA:")
    df.printSchema()

    count = df.count()
    print("ICEBERG_TEST_ROW_COUNT:", count)

    assert len(df.columns) == 14
    assert count == 0, "Test table is not empty"

    print("PASS: Spark can read empty Iceberg test table")
    print("NO ICEBERG WRITE")

finally:
    spark.stop()
