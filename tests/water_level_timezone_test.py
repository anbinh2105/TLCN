from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, TimestampType

spark = SparkSession.builder.appName(
    "water-level-timezone-test"
).getOrCreate()

spark.conf.set("spark.sql.session.timeZone", "Asia/Ho_Chi_Minh")

naive_dt = datetime(2026, 9, 18, 7, 0, 0)
aware_dt = naive_dt.replace(
    tzinfo=ZoneInfo("Asia/Ho_Chi_Minh")
)

schema = StructType([
    StructField("timestamp", TimestampType(), True)
])

for name, dt in [
    ("naive", naive_dt),
    ("aware_ict", aware_dt),
]:
    df = spark.createDataFrame([(dt,)], schema=schema)

    print(f"CASE={name}")
    print("Spark session display:")
    df.show(truncate=False)

    actual_utc = df.collect()[0]["timestamp"].replace(
        tzinfo=timezone.utc
    )

    print("ACTUAL_UTC=", actual_utc.isoformat())

expected_utc = aware_dt.astimezone(timezone.utc)
print("EXPECTED_UTC=", expected_utc.isoformat())

spark.stop()
