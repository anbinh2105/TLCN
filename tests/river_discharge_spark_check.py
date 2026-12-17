from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .master("local[1]")
    .appName("river-discharge-spark-classic-check")
    .getOrCreate()
)

try:
    print("SPARK_CLASSIC_SESSION_PASS")
    print("SPARK_VERSION:", spark.version)
    print("SPARK_MASTER:", spark.sparkContext.master)
finally:
    spark.stop()
