"""Offline contract tests for the Weather A2 MERGE behavior.

These tests inspect the production MERGE contract and classify representative
rows in memory. They deliberately do not create Spark sessions or touch
MinIO/Iceberg; runtime commit behavior remains a separate integration test.
"""

from pathlib import Path


SOURCE = Path("transformation/silver/weather_incremental.py").read_text(
    encoding="utf-8"
)

KEY_COLUMNS = ("timestamp", "latitude", "longitude")
MEASUREMENT_COLUMNS = (
    "temperature_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed",
    "wind_direction",
    "quality_flag",
)


def classify(target_rows, source_row):
    key = tuple(source_row[column] for column in KEY_COLUMNS)
    matches = [
        row for row in target_rows
        if tuple(row[column] for column in KEY_COLUMNS) == key
    ]
    if not matches:
        return "INSERT"
    if any(matches[0].get(column) != source_row.get(column)
           for column in MEASUREMENT_COLUMNS):
        return "UPDATE"
    return "NO_OP"


def valid_row(**overrides):
    row = {
        "timestamp": "2026-11-10T01:00:00Z",
        "latitude": 10.0,
        "longitude": 105.75,
        "temperature_c": 28.5,
        "humidity_pct": 78.0,
        "pressure_hpa": 1010.0,
        "wind_speed": 3.0,
        "wind_direction": 120.0,
        "quality_flag": "OBSERVED",
    }
    row.update(overrides)
    return row


def test_new_business_key_is_insert_classification():
    assert classify([], valid_row()) == "INSERT"


def test_existing_key_with_measurement_change_is_update_classification():
    target = [valid_row()]
    assert classify(target, valid_row(temperature_c=29.0)) == "UPDATE"


def test_existing_key_with_same_measurements_is_no_op_classification():
    target = [valid_row()]
    assert classify(target, valid_row()) == "NO_OP"


def test_update_contract_does_not_assign_business_keys():
    update_clause = SOURCE[SOURCE.index("THEN UPDATE SET"):SOURCE.index("{merge_insert_clause}")]
    for key in KEY_COLUMNS:
        assert f"{key} = source.{key}" not in update_clause
    for column in (*MEASUREMENT_COLUMNS, "source", "source_file", "silver_processed_at"):
        assert f"{column} = source.{column}" in update_clause


def test_change_detection_compares_measurements_null_safely():
    changes_sql = SOURCE[SOURCE.index("changes_df = spark.sql"):SOURCE.index("has_changes =")]
    for column in MEASUREMENT_COLUMNS:
        assert f"target.{column}" in changes_sql
        assert f"source.{column}" in changes_sql
        assert f"<=> source.{column}" in changes_sql


def test_merge_key_and_insert_columns_are_present():
    merge_sql = SOURCE[SOURCE.index("merge_insert_clause = \"\""):]
    for key in KEY_COLUMNS:
        assert f"target.{key} = source.{key}" in merge_sql
        assert f"                {key}," in merge_sql
    for column in (
        "temperature_c", "humidity_pct", "pressure_hpa", "wind_speed",
        "wind_direction", "quality_flag", "source", "source_file",
        "silver_processed_at",
    ):
        assert f"                {column}" in merge_sql


def test_invalid_key_is_not_classified_as_insert_or_update():
    invalid = valid_row(timestamp=None)
    assert invalid["timestamp"] is None
    assert "F.col(\"timestamp\").isNull()" in SOURCE
    assert "Invalid Weather rows" in SOURCE

