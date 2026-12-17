
from pyspark.sql import SparkSession
import os

def main():
    access_key = os.environ["MINIO_ACCESS_KEY"]
    secret_key = os.environ["MINIO_SECRET_KEY"]

    spark = (
        SparkSession.builder
        .appName("tlcn-lakehouse-connection-test")
        .config("spark.hadoop.fs.s3a.access.key", access_key)
        .config("spark.hadoop.fs.s3a.secret.key", secret_key)
        .getOrCreate()
    )

    try:
        print("Spark version:", spark.version)
        print("Spark master:", spark.sparkContext.master)
        print(
            "SPARK_SESSION_TIMEZONE:",
            spark.conf.get("spark.sql.session.timeZone")
        )

        print("\n=== ICEBERG NAMESPACES ===")
        spark.sql(
            "SHOW NAMESPACES IN lakehouse"
        ).show(truncate=False)

        print("\n=== SILVER TABLES ===")
        spark.sql(
            "SHOW TABLES IN lakehouse.silver"
        ).show(truncate=False)

        
        print("\n=== ICEBERG DATA READ TEST ===")

        table_name = "lakehouse.silver.water_level_incremental_test"

        df = spark.table(table_name)

        print("Table:", table_name)

        print("\nSchema:")
        df.printSchema()

        print("\nSample data:")
        
        df.select(
            "station_code",
            "timestamp",
            "water_level_m",
            "quality_flag",
            "source_file"
        ).orderBy("station_code", "timestamp").show(20, truncate=False)


        print("\n=== WATER LEVEL TEST SNAPSHOTS ===")
        spark.sql(
            """
            SELECT
                snapshot_id,
                committed_at,
                operation
            FROM lakehouse.silver.water_level_incremental_test.snapshots
            ORDER BY committed_at DESC
            LIMIT 10
            """
        ).show(truncate=False)

        print("\nICEBERG DATA READ TEST: PASS")

        print("\nLAKEHOUSE CONNECTION TEST: PASS")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
