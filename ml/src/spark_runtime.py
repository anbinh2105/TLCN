"""Shared Spark runtime construction for ML workflows.

This module is intentionally neutral so model training and ML Validation share
the runtime without depending on comparison-specific code.
"""
from __future__ import annotations


def spark_session():
    """Create the project's standard local Spark session.

    Keep the established runtime settings unchanged. Import PySpark lazily so
    importing ML modules for metadata and pure-Python metrics does not start or
    require a Spark runtime.
    """
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.master("local[2]")
        .appName("TLCN-ML-V1")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
