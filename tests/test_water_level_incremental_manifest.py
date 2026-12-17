import sys
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from transformation.silver import water_level_incremental as wi


BATCH_ID = "20261001_223615"


def valid_path(name="water_level.xlsx", batch_id=BATCH_ID):
    return f"bronze/water_level/ingestion_date=2026-10-01/batch_id={batch_id}/{name}"


def record(path, *, status="SUCCESS", source="water_level", batch_id=BATCH_ID):
    return {
        "batch_id": batch_id,
        "source": source,
        "status": status,
        "object_path": path,
    }


def manifest(*records):
    return {"water_level": list(records)}


class WaterLevelManifestTests(unittest.TestCase):
    def test_valid_manifest_one_xlsx(self):
        self.assertEqual(
            wi.validate_manifest_water_level_records(
                BATCH_ID, manifest(record(valid_path()))
            ),
            [valid_path()],
        )

    def test_valid_manifest_multiple_xlsx(self):
        paths = [valid_path("b.xlsx"), valid_path("a.xlsx")]
        self.assertEqual(
            wi.validate_manifest_water_level_records(
                BATCH_ID, manifest(*(record(path) for path in paths))
            ),
            sorted(paths),
        )

    def test_invalid_and_backfill_batch_ids(self):
        for batch_id in ("bad", "20261001_223615_backfill"):
            with self.assertRaises(ValueError):
                wi.validate_manifest_batch_id(batch_id)

    def test_missing_batch_and_missing_water_level(self):
        with patch.object(wi, "load_batch_manifest", side_effect=FileNotFoundError()):
            with self.assertRaises(FileNotFoundError):
                wi.load_batch_manifest(BATCH_ID)
        with self.assertRaises(ValueError):
            wi.validate_manifest_water_level_records(BATCH_ID, {})

    def test_failed_record_wrong_source_and_wrong_batch(self):
        cases = [
            record(valid_path(), status="FAILED"),
            record(valid_path(), source="weather"),
            record(valid_path(), batch_id="20261001_223616"),
        ]
        for item in cases:
            with self.subTest(item=item):
                with self.assertRaises(ValueError):
                    wi.validate_manifest_water_level_records(BATCH_ID, manifest(item))

    def test_invalid_paths_are_rejected(self):
        paths = [
            "bronze/weather/batch_id=20261001_223615/weather.xlsx",
            valid_path("wrong.csv"),
            valid_path("*.xlsx"),
            "bronze/water_level/../batch_id=20261001_223615/water_level.xlsx",
            "",
        ]
        for path in paths:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    wi.validate_manifest_water_level_records(BATCH_ID, manifest(record(path)))

    def test_duplicate_object_paths_are_rejected(self):
        path = valid_path()
        with self.assertRaises(ValueError):
            wi.validate_manifest_water_level_records(BATCH_ID, manifest(record(path), record(path)))

    def test_cli_requires_exactly_one_input(self):
        for argv in (
            ["water_level_incremental"],
            ["water_level_incremental", "--object-name", valid_path(), "--batch-id", BATCH_ID],
        ):
            with patch.object(wi.sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    wi.main()

    def test_manifest_validation_precedes_minio_and_spark(self):
        argv = ["water_level_incremental", "--batch-id", BATCH_ID]
        with patch.object(wi.sys, "argv", argv), \
                patch.object(wi, "load_batch_manifest", side_effect=ValueError("invalid manifest")), \
                patch.object(wi, "create_minio_client", side_effect=AssertionError("MinIO created")), \
                patch.object(wi, "create_spark_session", side_effect=AssertionError("Spark created")):
            with self.assertRaises(ValueError):
                wi.main()

    def test_object_name_keeps_test_only_behavior(self):
        with self.assertRaises(ValueError):
            wi.read_selected_water_level_records("bronze/water_level/prod.xlsx")
        self.assertEqual(wi.TEST_TABLE, "lakehouse.silver.water_level_incremental_test")
        with self.assertRaises(ValueError):
            wi.validate_target_table("lakehouse.silver.water_level")

    def test_naive_timestamp_uses_vietnam_timezone(self):
        value = wi.normalize_timestamp(datetime(2026, 10, 1, 12, 0, 0))
        self.assertEqual(value.tzinfo, wi.VIETNAM_TZ)
        self.assertEqual(value.utcoffset().total_seconds(), 7 * 3600)

    def test_aware_timestamp_is_converted_without_manual_shift(self):
        value = wi.normalize_timestamp(datetime(2026, 10, 1, 5, 0, tzinfo=timezone.utc))
        self.assertEqual(value.hour, 12)
        self.assertEqual(value.tzinfo, wi.VIETNAM_TZ)

    def test_trimmed_station_codes_share_business_key(self):
        timestamp = datetime(2026, 10, 1, 1)
        rows = [
            ("VN", "CT01", "p", "l", timestamp, 1.0, "m", "O", "A", "G", "s3a://x"),
            ("VN", " CT01 ", "p", "l", timestamp, 2.0, "m", "O", "A", "G", "s3a://x"),
        ]
        with self.assertRaises(ValueError):
            wi.validate_manifest_business_keys(rows)

    def test_distinct_station_codes_same_timestamp_are_accepted(self):
        timestamp = datetime(2026, 10, 1, 1)
        rows = [
            ("VN", "CT01", "p", "l", timestamp, 1.0, "m", "O", "A", "G", "s3a://x"),
            ("VN", "CT02", "p", "l", timestamp, 2.0, "m", "O", "A", "G", "s3a://x"),
        ]
        wi.validate_manifest_business_keys(rows)

    def test_empty_null_or_non_string_station_code_is_rejected(self):
        timestamp = datetime(2026, 10, 1, 1)
        for station_code in ("   ", None, 123):
            row = ("VN", station_code, "p", "l", timestamp, 1.0, "m", "O", "A", "G", "s3a://x")
            with self.subTest(station_code=station_code):
                with self.assertRaises(ValueError):
                    wi.validate_manifest_business_keys([row])

    def test_null_or_non_datetime_timestamp_is_rejected(self):
        for timestamp in (None, "2026-10-01 01:00:00"):
            row = ("VN", "CT01", "p", "l", timestamp, 1.0, "m", "O", "A", "G", "s3a://x")
            with self.subTest(timestamp=timestamp):
                with self.assertRaises(ValueError):
                    wi.validate_manifest_business_keys([row])

    def test_same_station_with_different_timestamps_is_accepted(self):
        rows = [
            ("VN", "CT01", "p", "l", datetime(2026, 10, 1, 1), 1.0, "m", "O", "A", "G", "s3a://x"),
            ("VN", " CT01 ", "p", "l", datetime(2026, 10, 1, 2), 2.0, "m", "O", "A", "G", "s3a://x"),
        ]
        wi.validate_manifest_business_keys(rows)

    def test_all_manifest_objects_are_read_and_late_records_retained(self):
        paths = [valid_path("early.xlsx"), valid_path("late.xlsx")]
        rows = [
            ("VN", "A", "p", "l", datetime(2026, 10, 1, 1), 1.0, "m", "O", "A", "G", "s3a://x"),
            ("VN", "A", "p", "l", datetime(2026, 12, 31, 1), 2.0, "m", "O", "A", "G", "s3a://x"),
        ]
        with patch.object(wi, "create_minio_client", return_value=object()), \
                patch.object(wi, "read_water_level_xlsx", side_effect=[rows[:1], rows[1:]]) as reader:
            result = wi.read_manifest_water_level_records(paths)
        self.assertEqual(len(result), 2)
        self.assertEqual(reader.call_count, 2)

    def test_duplicate_business_keys_fail_closed(self):
        row = ("VN", "A", "p", "l", datetime(2026, 10, 1, 1), 1.0, "m", "O", "A", "G", "s3a://x")
        with patch.object(wi, "create_minio_client", return_value=object()), \
                patch.object(wi, "read_water_level_xlsx", return_value=[row, row]):
            with self.assertRaises(ValueError):
                wi.read_manifest_water_level_records([valid_path()])


if __name__ == "__main__":
    unittest.main()
