"""Local-only Spark DataFrame tests for River Discharge Incremental V1.

This file is prepared for a later approved runtime test step. Importing it does
not create a SparkSession or connect to any external service. Running it later
uses only an in-memory local SparkSession and never reads or writes Iceberg.
"""

import sys
import os
from pathlib import Path
from unittest.mock import Mock, patch

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from transformation.silver import river_discharge_incremental_cli as cli
from transformation.silver.river_discharge_incremental import (
    validate_merge_source,
    validate_river_discharge_numeric_source,
)
from transformation.silver.river_discharge_to_silver import (
    transform_river_discharge,
)


RAW_SCHEMA = (
    "timestamp STRING, station STRING, discharge_m3s STRING, "
    "_bronze_source_file STRING"
)
BATCH_ID = "20261001_223615"
LOCAL_MASTER_PREFIX = "local["


def _read_config_file(path):
    """Read a Spark/Hadoop config file without changing the environment."""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise RuntimeError(
            "Cannot verify local-only Spark configuration"
        ) from exc


def _config_entries(text):
    entries = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        if "=" in line:
            key, value = line.split("=", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            key, value = parts
        entries[key.strip()] = value.strip()
    return entries


def _assert_local_only_environment():
    """Fail closed if inherited Spark/Hadoop config is not verifiably local."""
    risky_env = (
        "PYSPARK_SUBMIT_ARGS",
        "SPARK_REMOTE",
        "SPARK_CONNECT_URL",
    )
    for name in risky_env:
        if os.environ.get(name, "").strip():
            raise RuntimeError(
                f"Refusing Spark test with inherited {name} configuration"
            )

    config_paths = []
    spark_conf_dir = os.environ.get("SPARK_CONF_DIR", "").strip()
    if spark_conf_dir:
        config_paths.append(Path(spark_conf_dir) / "spark-defaults.conf")

    spark_home = os.environ.get("SPARK_HOME", "").strip()
    if spark_home:
        config_paths.append(Path(spark_home) / "conf" / "spark-defaults.conf")

    entries = {}
    for path in config_paths:
        if path.exists():
            entries.update(_config_entries(_read_config_file(path)))

    master = entries.get("spark.master", "").strip().lower()
    if master and not master.startswith(LOCAL_MASTER_PREFIX):
        raise RuntimeError(
            "Refusing Spark test with non-local spark.master configuration"
        )

    if entries.get("spark.remote", "").strip():
        raise RuntimeError("Refusing Spark test with spark.remote configuration")

    if entries.get("spark.jars.packages", "").strip() or entries.get(
        "spark.jars", ""
    ).strip():
        raise RuntimeError(
            "Refusing Spark test with inherited dependency-loading configuration"
        )

    catalog_impl = entries.get("spark.sql.catalogImplementation", "").strip()
    if catalog_impl and catalog_impl.lower() != "in-memory":
        raise RuntimeError(
            "Refusing Spark test with non-memory catalog configuration"
        )

    risky_prefixes = (
        "spark.sql.catalog.",
        "spark.hadoop.fs.s3a.",
        "spark.hadoop.hive.metastore.",
    )
    if any(key.startswith(risky_prefixes) for key in entries):
        raise RuntimeError(
            "Refusing Spark test with external catalog/filesystem configuration"
        )

    default_fs = entries.get("spark.hadoop.fs.defaultFS", "").strip().lower()
    if default_fs and not default_fs.startswith(("file:", "local")):
        raise RuntimeError(
            "Refusing Spark test with non-local Hadoop filesystem configuration"
        )

    hadoop_conf_dir = os.environ.get("HADOOP_CONF_DIR", "").strip()
    if hadoop_conf_dir:
        hadoop_path = Path(hadoop_conf_dir)
        if not hadoop_path.exists():
            raise RuntimeError("Cannot verify HADOOP_CONF_DIR configuration")
        try:
            xml_paths = list(hadoop_path.glob("*.xml"))
        except OSError as exc:
            raise RuntimeError(
                "Cannot verify HADOOP_CONF_DIR configuration"
            ) from exc
        for path in xml_paths:
            text = _read_config_file(path).lower()
            if any(
                marker in text
                for marker in (
                    "s3a://",
                    "hdfs://",
                    "spark://",
                    "hive.metastore",
                )
            ):
                raise RuntimeError(
                    "Refusing Spark test with external Hadoop configuration"
                )


def valid_path(name="discharge.csv"):
    return (
        "bronze/river_discharge/ingestion_date=2026-10-01/"
        f"batch_id={BATCH_ID}/{name}"
    )


def record(path):
    return {
        "batch_id": BATCH_ID,
        "source": "river_discharge",
        "status": "SUCCESS",
        "object_path": path,
    }


def manifest(*records):
    return {"river_discharge": list(records)}


def raw_df(spark, discharge, source_file="source-a.csv", station="A2FUNC_RD"):
    return spark.createDataFrame(
        [("2026-11-07", station, discharge, source_file)],
        RAW_SCHEMA,
    )


def assert_numeric_case(
    spark,
    raw_value,
    expected_quality=None,
    expected_value=None,
):
    bronze = raw_df(spark, raw_value)
    validate_river_discharge_numeric_source(bronze)
    silver = transform_river_discharge(bronze)
    rows = silver.select("discharge_m3s", "quality_flag").collect()
    assert len(rows) == 1
    assert rows[0]["quality_flag"] == expected_quality
    if expected_value is None:
        assert rows[0]["discharge_m3s"] is None
    else:
        assert abs(rows[0]["discharge_m3s"] - expected_value) < 1e-12
    return rows[0]


def test_numeric_values(spark):
    valid_cases = (
        ("12", "OBSERVED", 12.0),
        ("12.25", "OBSERVED", 12.25),
        ("1.225e1", "OBSERVED", 12.25),
        ("-12.25", "INVALID", -12.25),
        (None, "MISSING", None),
    )

    for raw_value, expected_quality, expected_value in valid_cases:
        assert_numeric_case(
            spark,
            raw_value,
            expected_quality,
            expected_value,
        )


def test_numeric_invalid_values_rejected(spark):
    invalid_cases = (
        "",
        "   ",
        "abc",
        "NaN",
        "Infinity",
        "-Infinity",
        "1e309",
    )

    for raw_value in invalid_cases:
        try:
            validate_river_discharge_numeric_source(raw_df(spark, raw_value))
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected rejection for {raw_value!r}")


def test_exact_duplicate_same_source_file_keeps_one(spark):
    bronze = spark.createDataFrame(
        [
            ("2026-11-07", "A2FUNC_RD", "12.0", "source-a.csv"),
            ("2026-11-07", "A2FUNC_RD", "12.0", "source-a.csv"),
        ],
        RAW_SCHEMA,
    )

    validate_river_discharge_numeric_source(bronze)
    silver = transform_river_discharge(bronze)
    assert silver.count() == 1
    validate_merge_source(silver)


def test_duplicate_key_different_source_file_is_rejected(spark):
    bronze = spark.createDataFrame(
        [
            ("2026-11-07", "A2FUNC_RD", "12.0", "source-a.csv"),
            ("2026-11-07", "A2FUNC_RD", "12.0", "source-b.csv"),
        ],
        RAW_SCHEMA,
    )

    validate_river_discharge_numeric_source(bronze)
    silver = transform_river_discharge(bronze)

    try:
        validate_merge_source(silver)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected duplicate business key rejection")


def test_duplicate_key_different_discharge_is_rejected(spark):
    bronze = spark.createDataFrame(
        [
            ("2026-11-07", "A2FUNC_RD", "12.0", "source-a.csv"),
            ("2026-11-07", "A2FUNC_RD", "13.0", "source-a.csv"),
        ],
        RAW_SCHEMA,
    )

    validate_river_discharge_numeric_source(bronze)
    silver = transform_river_discharge(bronze)

    try:
        validate_merge_source(silver)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected duplicate business key rejection")


def test_unique_daily_business_keys_pass(spark):
    bronze = spark.createDataFrame(
        [
            ("2026-11-07", "A2FUNC_RD", "12.0", "source-a.csv"),
            ("2026-11-08", "A2FUNC_RD", "13.0", "source-a.csv"),
        ],
        RAW_SCHEMA,
    )

    validate_river_discharge_numeric_source(bronze)
    silver = transform_river_discharge(bronze)
    validate_merge_source(silver)
    assert silver.count() == 2
    assert silver.filter(F.col("timestamp").isNull()).count() == 0
    non_midnight = silver.filter(
        (F.hour("timestamp") != 0)
        | (F.minute("timestamp") != 0)
        | (F.second("timestamp") != 0)
    ).count()
    assert non_midnight == 0
    actual_dates = {
        row["formatted"]
        for row in silver.select(
            F.date_format(
                "timestamp", "yyyy-MM-dd HH:mm:ss"
            ).alias("formatted")
        ).collect()
    }
    assert actual_dates == {
        "2026-11-07 00:00:00",
        "2026-11-08 00:00:00",
    }


def test_cli_numeric_failure_stops_before_transform_and_merge(spark):
    invalid_bronze = raw_df(spark, "abc")
    transform = Mock()
    merge = Mock()
    count_changes = Mock()

    def run_cli(argv, manifest_mode):
        spark_stub = Mock()
        spark_reader = spark_stub.read
        spark_reader.option.return_value = spark_reader
        spark_reader.csv.return_value = invalid_bronze

        patches = [
            patch.object(sys, "argv", argv),
            patch.object(cli, "create_spark_session", return_value=spark_stub),
            patch.object(cli, "transform_river_discharge", transform),
            patch.object(cli, "merge_river_discharge_incremental", merge),
            patch(
                "transformation.silver.river_discharge_incremental."
                "count_merge_changes",
                count_changes,
            ),
        ]
        if manifest_mode:
            patches.extend(
                [
                    patch(
                        "ingestion.batch.batch_manifest.load_batch_manifest",
                        return_value=manifest(
                            record(valid_path())
                        ),
                    ),
                    patch.object(
                        cli,
                        "read_river_discharge_manifest_objects",
                        return_value=invalid_bronze,
                    ),
                ]
            )

        try:
            active = []
            for item in patches:
                active.append(item.start())
            try:
                cli.main()
            except ValueError:
                pass
            else:
                raise AssertionError("Expected numeric validation failure")
        finally:
            for item in reversed(patches):
                item.stop()

    run_cli(
        [
            "river_discharge_incremental_cli",
            "--input-path",
            "s3a://bucket/bronze/river_discharge/input.csv",
        ],
        manifest_mode=False,
    )
    run_cli(
        ["river_discharge_incremental_cli", "--batch-id", BATCH_ID],
        manifest_mode=True,
    )

    transform.assert_not_called()
    count_changes.assert_not_called()
    merge.assert_not_called()


def run_all(spark):
    test_numeric_values(spark)
    test_numeric_invalid_values_rejected(spark)
    test_exact_duplicate_same_source_file_keeps_one(spark)
    test_duplicate_key_different_source_file_is_rejected(spark)
    test_duplicate_key_different_discharge_is_rejected(spark)
    test_unique_daily_business_keys_pass(spark)
    test_cli_numeric_failure_stops_before_transform_and_merge(spark)


if __name__ == "__main__":
    _assert_local_only_environment()
    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("river-discharge-incremental-dataframe-test")
        .config("spark.sql.session.timeZone", "Asia/Ho_Chi_Minh")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.catalogImplementation", "in-memory")
        .getOrCreate()
    )
    try:
        run_all(spark)
        print("RIVER_DISCHARGE_INCREMENTAL_DATAFRAME_TEST_PASS")
    finally:
        spark.stop()
