import ast
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from transformation.silver import tide_incremental as ti
from transformation.silver import tide_incremental_cli as cli


BATCH_ID = "20261001_223615"


def valid_path(name="tide.csv", batch_id=BATCH_ID):
    return f"bronze/tide/ingestion_date=2026-10-01/batch_id={batch_id}/{name}"


def record(path, *, status="SUCCESS", source="tide", batch_id=BATCH_ID):
    return {
        "batch_id": batch_id,
        "source": source,
        "status": status,
        "object_path": path,
    }


def manifest(*records):
    return {"tide": list(records)}


class FakeSpark:
    def __init__(self):
        self.created = []

    def createDataFrame(self, rows, schema):
        self.created.append((rows, schema))
        return {"rows": rows, "schema": schema}


class TideManifestTests(unittest.TestCase):
    def test_valid_regular_batch_id(self):
        self.assertEqual(ti.validate_manifest_batch_id(BATCH_ID), BATCH_ID)

    def test_invalid_and_backfill_batch_ids(self):
        for batch_id in ("bad", "20261001_223615_backfill"):
            with self.assertRaises(ValueError):
                ti.validate_manifest_batch_id(batch_id)

    def test_missing_and_wrong_source_records(self):
        with self.assertRaises(ValueError):
            ti.validate_tide_manifest_records(BATCH_ID, {})
        with self.assertRaises(ValueError):
            ti.validate_tide_manifest_records(
                BATCH_ID,
                manifest(record(valid_path(), source="weather")),
            )

    def test_wrong_batch_and_non_success_status(self):
        for item in (
            record(valid_path(), batch_id="20261001_223616"),
            record(valid_path(), status="FAILED"),
        ):
            with self.subTest(item=item):
                with self.assertRaises(ValueError):
                    ti.validate_tide_manifest_records(BATCH_ID, manifest(item))

    def test_invalid_prefix_batch_component_extension_traversal_wildcard(self):
        paths = (
            "bronze/weather/batch_id=20261001_223615/tide.csv",
            valid_path("tide.csv", batch_id="20261001_223616"),
            valid_path("tide.txt"),
            "bronze/tide/../batch_id=20261001_223615/tide.csv",
            valid_path("*.csv"),
            "",
        )
        for path in paths:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    ti.validate_tide_manifest_records(BATCH_ID, manifest(record(path)))

    def test_duplicate_paths_and_deterministic_multiple_objects(self):
        paths = [valid_path("b.xlsx"), valid_path("a.csv"), valid_path("c.csv")]
        self.assertEqual(
            ti.validate_tide_manifest_records(
                BATCH_ID, manifest(*(record(path) for path in paths))
            ),
            sorted(paths),
        )
        with self.assertRaises(ValueError):
            ti.validate_tide_manifest_records(
                BATCH_ID, manifest(record(paths[0]), record(paths[0]))
            )

    def test_manifest_storage_paths_use_configured_bucket(self):
        names = [valid_path("a.csv"), valid_path("b.xlsx")]
        with patch.object(cli, "MINIO_BUCKET", "custom-bucket"):
            self.assertEqual(
                cli.manifest_object_s3a_paths(names),
                [f"s3a://custom-bucket/{name}" for name in names],
            )

    def test_manifest_storage_path_rejects_outside_prefix(self):
        with self.assertRaises(ValueError):
            cli.manifest_object_s3a_paths(["bronze/weather/tide.csv"])

    def test_manifest_reader_downloads_exact_objects_and_dispatches(self):
        names = [valid_path("a.csv"), valid_path("b.xlsx")]
        rows_csv = [("date", "time", "height", 1.0, "OK", None, names[0])]
        rows_xlsx = [("date", "time", "height", 2.0, "RECOVERED", "excel_date_d_m", names[1])]
        spark = FakeSpark()
        client = object()

        with patch.object(cli, "get_minio_client", return_value=client), \
                patch.object(cli, "download_object", side_effect=[b"csv", b"xlsx"]) as download, \
                patch.object(cli, "read_tide_csv", return_value=rows_csv) as csv_reader, \
                patch.object(cli, "read_tide_xlsx", return_value=rows_xlsx) as xlsx_reader, \
                patch.object(cli, "list_tide_objects", side_effect=AssertionError("prefix scan"), create=True):
            result = cli.read_tide_manifest_objects(spark, names)

        self.assertEqual(result["rows"], rows_csv + rows_xlsx)
        self.assertEqual(download.call_args_list, [call(client, names[0]), call(client, names[1])])
        csv_reader.assert_called_once_with(names[0], b"csv")
        xlsx_reader.assert_called_once_with(names[1], b"xlsx")

    def test_cli_arguments_are_mutually_exclusive(self):
        for argv in (
            ["tide_incremental_cli"],
            ["tide_incremental_cli", "--input-path", "x", "--batch-id", BATCH_ID],
        ):
            with patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    cli.parse_args()

    def test_cli_defaults_to_dry_run(self):
        with patch.object(sys, "argv", ["tide_incremental_cli", "--input-path", "s3a://bucket/bronze/tide/tide.csv"]):
            args = cli.parse_args()
        self.assertEqual(args.mode, "dry-run")

    def test_production_target_rejected_before_spark_or_minio(self):
        argv = [
            "tide_incremental_cli",
            "--input-path", "s3a://bucket/bronze/tide/tide.csv",
            "--target-table", "lakehouse.silver.tide",
        ]
        with patch.object(sys, "argv", argv), \
                patch.object(cli, "create_spark_session", side_effect=AssertionError("Spark")), \
                patch.object(cli, "get_minio_client", side_effect=AssertionError("MinIO")):
            with self.assertRaises(ValueError):
                cli.main()

    def test_manifest_validation_precedes_spark_and_minio(self):
        argv = ["tide_incremental_cli", "--batch-id", BATCH_ID]
        with patch.object(sys, "argv", argv), \
                patch("ingestion.batch.batch_manifest.load_batch_manifest", side_effect=ValueError("invalid")), \
                patch.object(cli, "create_spark_session", side_effect=AssertionError("Spark")), \
                patch.object(cli, "get_minio_client", side_effect=AssertionError("MinIO")):
            with self.assertRaises(ValueError):
                cli.main()

    def test_dry_run_does_not_call_merge(self):
        args = ["tide_incremental_cli", "--input-path", "s3a://bucket/bronze/tide/tide.csv"]
        fake_spark = Mock()
        fake_df = Mock()
        fake_df.count.return_value = 1
        fake_spark.createDataFrame.return_value = fake_df
        with patch.object(sys, "argv", args), \
                patch.object(cli, "MINIO_BUCKET", "bucket"), \
                patch.object(cli, "create_spark_session", return_value=fake_spark), \
                patch.object(cli, "read_single_bronze_tide", return_value=fake_df), \
                patch.object(cli, "transform_to_silver", return_value=fake_df), \
                patch.object(cli, "validate_merge_source", return_value=fake_df), \
                patch.object(cli, "merge_tide_incremental") as merge:
            cli.main()
        merge.assert_not_called()
        fake_spark.stop.assert_called_once_with()

    def test_merge_test_uses_existing_test_only_contract(self):
        self.assertEqual(ti.MERGE_KEYS, ("timestamp",))
        self.assertEqual(
            ti.BUSINESS_COLUMNS,
            ("tide_height_m", "quality_flag", "recovery_method"),
        )
        self.assertEqual(ti.TEST_TABLE, "lakehouse.silver.tide_incremental_test")
        with self.assertRaises(ValueError):
            ti.validate_target_table("lakehouse.silver.tide")

    def test_quality_duplicate_and_recovery_validation_remain_spark_contract(self):
        source = Path(ti.__file__).read_text(encoding="utf-8-sig")
        self.assertIn("def validate_merge_source", source)
        self.assertIn("duplicate timestamps", source)
        self.assertIn("invalid quality flags", source)
        self.assertIn("inconsistent quality metadata", source)
        self.assertNotIn("tide_is_recovered", source)

    def test_excel_recovery_and_transformation_are_reused_unchanged(self):
        incremental = Path(ti.__file__).read_text(encoding="utf-8-sig")
        cli_source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        transformation = Path(
            "transformation/silver/tide_to_silver.py"
        ).read_text(encoding="utf-8-sig")
        self.assertNotIn("def recover_excel_date_height", incremental)
        self.assertNotIn("def read_tide_xlsx", incremental)
        self.assertIn("read_tide_xlsx", cli_source)
        self.assertIn("read_tide_csv", cli_source)
        self.assertIn("transform_to_silver", cli_source)
        self.assertIn("excel_date_d_m", transformation)
        self.assertIn("number_format", transformation)

    def test_hourly_grain_and_no_write_path(self):
        transformation = Path(
            "transformation/silver/tide_to_silver.py"
        ).read_text(encoding="utf-8-sig")
        cli_source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        self.assertIn("HOURLY", Path(ti.__file__).read_text(encoding="utf-8-sig"))
        self.assertNotIn("resample", transformation.lower())
        self.assertNotIn("forward-fill", transformation.lower())
        self.assertNotIn("write_silver", cli_source)
        self.assertNotIn("tide_to_silver.main", cli_source)

    def test_cli_ast_and_no_prefix_scan(self):
        source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        ast.parse(source)
        self.assertNotIn("read_bronze_tide", source)
        self.assertNotIn("list_tide_objects", source)
        self.assertNotIn("recursiveFileLookup", source)


if __name__ == "__main__":
    unittest.main()
