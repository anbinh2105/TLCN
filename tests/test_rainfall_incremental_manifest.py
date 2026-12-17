import ast
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from transformation.silver import rainfall_incremental as ri
from transformation.silver import rainfall_incremental_cli as cli


BATCH_ID = "20261001_223615"


def valid_path(name="rainfall.csv", batch_id=BATCH_ID):
    return f"bronze/rainfall/ingestion_date=2026-10-01/batch_id={batch_id}/{name}"


def record(path, *, status="SUCCESS", source="rainfall", batch_id=BATCH_ID):
    return {
        "batch_id": batch_id,
        "source": source,
        "status": status,
        "object_path": path,
    }


def manifest(*records):
    return {"rainfall": list(records)}


class RainfallManifestTests(unittest.TestCase):
    def test_valid_batch_id_and_manifest(self):
        self.assertEqual(ri.validate_manifest_batch_id(BATCH_ID), BATCH_ID)
        self.assertEqual(
            ri.validate_rainfall_manifest_records(
                BATCH_ID, manifest(record(valid_path()))
            ),
            [valid_path()],
        )

    def test_invalid_and_backfill_batch_ids(self):
        for batch_id in ("bad", "20261001_223615_backfill"):
            with self.assertRaises(ValueError):
                ri.validate_manifest_batch_id(batch_id)

    def test_missing_rainfall_records(self):
        with self.assertRaises(ValueError):
            ri.validate_rainfall_manifest_records(BATCH_ID, {})

    def test_wrong_source_non_success_and_wrong_batch(self):
        cases = (
            record(valid_path(), source="weather"),
            record(valid_path(), status="FAILED"),
            record(valid_path(), batch_id="20261001_223616"),
        )
        for item in cases:
            with self.subTest(item=item):
                with self.assertRaises(ValueError):
                    ri.validate_rainfall_manifest_records(BATCH_ID, manifest(item))

    def test_invalid_prefix_extension_traversal_and_wildcard(self):
        paths = (
            "bronze/weather/batch_id=20261001_223615/weather.csv",
            valid_path("rainfall.xlsx"),
            "bronze/rainfall/../batch_id=20261001_223615/rainfall.csv",
            valid_path("*.csv"),
            "",
        )
        for path in paths:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    ri.validate_rainfall_manifest_records(BATCH_ID, manifest(record(path)))

    def test_duplicate_paths_and_multiple_deterministic_objects(self):
        path_a = valid_path("a.csv")
        path_b = valid_path("b.csv")
        self.assertEqual(
            ri.validate_rainfall_manifest_records(
                BATCH_ID, manifest(record(path_b), record(path_a))
            ),
            [path_a, path_b],
        )
        with self.assertRaises(ValueError):
            ri.validate_rainfall_manifest_records(
                BATCH_ID, manifest(record(path_a), record(path_a))
            )

    def test_timezone_is_explicit_and_validated(self):
        with self.assertRaises(ValueError):
            ri.validate_timestamp_timezone(None)
        with self.assertRaises(ValueError):
            ri.validate_timestamp_timezone("Not/A_Timezone")
        self.assertEqual(
            ri.validate_timestamp_timezone("UTC"),
            "UTC",
        )

    def test_cli_requires_one_input_and_rejects_conflict(self):
        for argv in (
            ["rainfall_incremental_cli"],
            ["rainfall_incremental_cli", "--input-path", "x", "--batch-id", BATCH_ID],
        ):
            with patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    cli.parse_args()

    def test_manifest_validation_precedes_spark(self):
        argv = [
            "rainfall_incremental_cli",
            "--batch-id", BATCH_ID,
            "--timestamp-timezone", "UTC",
        ]
        fake_manifest = manifest(record(valid_path()))
        with patch.object(sys, "argv", argv), \
                patch("ingestion.batch.batch_manifest.load_batch_manifest", return_value=fake_manifest), \
                patch.object(cli, "create_spark_session", side_effect=AssertionError("Spark created")):
            with self.assertRaises(AssertionError):
                cli.main()

    def test_no_implicit_merge_and_test_only_target(self):
        args = ["rainfall_incremental_cli", "--input-path", "s3a://flood-lakehouse/bronze/rainfall/x.csv"]
        with patch.object(sys, "argv", args):
            parsed = cli.parse_args()
        self.assertEqual(parsed.mode, "dry-run")
        self.assertEqual(ri.TEST_TABLE, "lakehouse.silver.rainfall_incremental_test")
        with self.assertRaises(ValueError):
            ri.validate_target_table("lakehouse.silver.rainfall")

    def test_business_key_contract_and_legacy_apis_remain(self):
        self.assertEqual(ri.MERGE_KEYS, ("timestamp", "latitude", "longitude"))
        self.assertTrue(callable(ri.validate_merge_source))
        self.assertTrue(callable(ri.merge_rainfall_incremental))
        self.assertTrue(callable(ri.read_rainfall_manifest_objects))

    def test_no_transformation_logic_was_copied_into_incremental_reader(self):
        source = Path(ri.__file__).read_text(encoding="utf-8-sig")
        self.assertNotIn("def standardize_rainfall", source)
        self.assertNotIn("def transform_rainfall", source)
        self.assertIn("input_file_name", source)

    def test_cli_has_explicit_manifest_and_merge_guards(self):
        source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        self.assertIn("load_batch_manifest", source)
        self.assertIn("timestamp-timezone", source)
        self.assertIn('args.mode == "merge-test"', source)
        self.assertNotIn("batch-start", source)
        ast.parse(source)

    def test_manifest_paths_use_default_configured_bronze_prefix(self):
        paths = [valid_path("a.csv"), valid_path("b.csv")]
        with patch.object(cli, "get_bronze_path", return_value="s3a://flood-lakehouse/bronze/rainfall/"):
            self.assertEqual(
                cli.manifest_object_s3a_paths(paths),
                [
                    "s3a://flood-lakehouse/bronze/rainfall/ingestion_date=2026-10-01/batch_id=20261001_223615/a.csv",
                    "s3a://flood-lakehouse/bronze/rainfall/ingestion_date=2026-10-01/batch_id=20261001_223615/b.csv",
                ],
            )

    def test_manifest_paths_use_custom_configured_bucket(self):
        path = valid_path("rain.csv")
        with patch.object(cli, "get_bronze_path", return_value="s3a://custom-bucket/bronze/rainfall/"):
            self.assertEqual(
                cli.manifest_object_s3a_paths([path]),
                ["s3a://custom-bucket/bronze/rainfall/ingestion_date=2026-10-01/batch_id=20261001_223615/rain.csv"],
            )

    def test_manifest_path_conversion_has_no_hardcoded_bucket(self):
        source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        self.assertNotIn('f"s3a://flood-lakehouse/', source)
        self.assertIn('get_bronze_path("rainfall")', source)

    def test_manifest_path_conversion_preserves_order_without_spark(self):
        paths = [valid_path("z.csv"), valid_path("a.csv")]
        with patch.object(cli, "get_bronze_path", return_value="s3a://bucket/bronze/rainfall/"), \
                patch.object(cli, "create_spark_session", side_effect=AssertionError("Spark created")) as spark:
            converted = cli.manifest_object_s3a_paths(paths)
        self.assertEqual([path.rsplit("/", 1)[-1] for path in converted], ["z.csv", "a.csv"])
        spark.assert_not_called()

    def test_invalid_manifest_path_conversion_is_rejected(self):
        invalid_paths = [
            "bronze/weather/batch_id=20261001_223615/weather.csv",
            valid_path("../rain.csv"),
            valid_path("*.csv"),
            valid_path("rain.xlsx"),
        ]
        with patch.object(cli, "get_bronze_path", return_value="s3a://bucket/bronze/rainfall/"):
            for path in invalid_paths:
                with self.subTest(path=path):
                    with self.assertRaises(ValueError):
                        cli.manifest_object_s3a_paths([path])


if __name__ == "__main__":
    unittest.main()
