import os
from pathlib import Path

from transformation.silver.common import create_spark_session, stop_spark

SOURCE_TABLE = "lakehouse.gold.ml_hourly"
OUTPUT_PATH = "/opt/project/exports/ml_hourly/data"

def main():
    spark = create_spark_session(
        app_name="export-ml-hourly-parquet",
        master="local[2]",
    )

    try:
        df = spark.table(SOURCE_TABLE)

        print(f"Source table: {SOURCE_TABLE}")
        print(f"Total rows: {df.count()}")
        print(f"Total columns: {len(df.columns)}")

        df.printSchema()

        df.coalesce(1).write.mode("errorifexists").parquet(
            OUTPUT_PATH
        )

        print(f"Parquet exported to: {OUTPUT_PATH}")

    finally:
        stop_spark(spark)

if __name__ == "__main__":
    main()
