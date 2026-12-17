import ast
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from transformation.silver import river_discharge_incremental as ri
from transformation.silver import river_discharge_incremental_cli as cli
from ingestion.batch.batch_manifest import (
    load_batch_manifest,
    validate_manifest_record_integrity,
)


BATCH_ID = "20261001_223615"


def valid_path(name="discharge.csv", batch_id=BATCH_ID):
    return f"bronze/river_discharge/ingestion_date=2026-10-01/batch_id={batch_id}/{name}"


def record(path, *, status="SUCCESS", source="river_discharge", batch_id=BATCH_ID):
    return {
        "batch_id": batch_id,
        "source": source,
        "status": status,
        "object_path": path,
    }


def manifest(*records):
    return {"river_discharge": list(records)}


class RiverDischargeManifestTests(unittest.TestCase):
    def test_production_defaults_remain_unchanged(self):
        with patch.object(
            sys,
            "argv",
            [
                "river_discharge_incremental_cli",
                "--input-path",
                "s3a://bucket/bronze/river_discharge/a.csv",
            ],
        ):
            args = cli.parse_args()
        self.assertEqual(args.input_mode, "production")
        self.assertIsNone(args.manifest_path)

    def test_test_mode_requires_explicit_manifest_for_batch(self):
        with patch.object(
            sys,
            "argv",
            [
                "river_discharge_incremental_cli",
                "--input-mode",
                "test",
                "--batch-id",
                BATCH_ID,
            ],
        ):
            args = cli.parse_args()
        self.assertEqual(args.input_mode, "test")
        self.assertIsNone(args.manifest_path)

    def test_test_prefix_isolated_from_production_prefix(self):
        test_path = (
            "bronze-test/river_discharge/"
            f"batch_id={BATCH_ID}/fixture.csv"
        )
        self.assertEqual(
            cli._validate_single_input_path(
                "s3a://flood-lakehouse/bronze-test/river_discharge/"
                f"batch_id={BATCH_ID}/fixture.csv",
                "test",
            ),
            "s3a://flood-lakehouse/bronze-test/river_discharge/"
            f"batch_id={BATCH_ID}/fixture.csv",
        )
        self.assertEqual(
            cli.manifest_object_s3a_paths([test_path], "test"),
            [
                "s3a://flood-lakehouse/bronze-test/river_discharge/"
                f"batch_id={BATCH_ID}/fixture.csv"
            ],
        )
        with self.assertRaises(ValueError):
            cli._validate_single_input_path(
                "s3a://flood-lakehouse/bronze/river_discharge/a.csv",
                "test",
            )

    def test_test_manifest_path_allowlist(self):
        allowed = cli.TEST_MANIFEST_ROOT / "case.jsonl"
        self.assertEqual(cli._manifest_path_for_test(str(allowed)), allowed.resolve())
        with self.assertRaises(ValueError):
            cli._manifest_path_for_test(str(Path("data/metadata/ingestion_log.jsonl")))

    def test_test_manifest_prefix_loader(self):
        record = {
            "batch_id": BATCH_ID,
            "source": "river_discharge",
            "status": "SUCCESS",
            "object_path": (
                "bronze-test/river_discharge/"
                f"batch_id={BATCH_ID}/fixture.csv"
            ),
            "checksum": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            result = load_batch_manifest(
                BATCH_ID,
                path,
                object_prefix_template="bronze-test/{source}/",
            )
        self.assertEqual(result["river_discharge"][0]["object_path"], record["object_path"])

    def test_manifest_metadata_integrity(self):
        raw = b"timestamp,station,discharge_m3s\n2099-12-31,A2,12.34\n"
        record = {
            "file_size": len(raw),
            "checksum": hashlib.sha256(raw).hexdigest(),
            "record_count": 1,
        }
        self.assertIs(
            validate_manifest_record_integrity(
                record,
                actual_file_size=len(raw),
                actual_checksum=record["checksum"],
                actual_record_count=1,
            ),
            record,
        )
        for field, value in (
            ("file_size", len(raw) + 1),
            ("checksum", "b" * 64),
            ("record_count", 2),
        ):
            bad = dict(record)
            bad[field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_manifest_record_integrity(
                        bad,
                        actual_file_size=len(raw),
                        actual_checksum=record["checksum"],
                        actual_record_count=1,
                    )

    def test_test_integrity_reader_accepts_valid_bytes(self):
        raw = b"timestamp,station,discharge_m3s\n2099-12-31,A2,12.34\n"
        record = {
            "file_size": len(raw),
            "checksum": hashlib.sha256(raw).hexdigest(),
            "record_count": 1,
        }

        class Reader:
            def format(self, _):
                return self

            def load(self, _):
                return self

            def select(self, *_):
                return self

            def collect(self):
                return [{"length": len(raw), "content": raw}]

        class FakeSpark:
            read = Reader()

        self.assertTrue(
            cli.validate_test_manifest_integrity(
                FakeSpark(),
                [record],
                ["s3a://bucket/bronze-test/river_discharge/fixture.csv"],
            )
        )

    def test_test_integrity_reader_rejects_missing_object(self):
        class Reader:
            def format(self, _):
                return self

            def load(self, _):
                return self

            def select(self, *_):
                return self

            def collect(self):
                return []

        class FakeSpark:
            read = Reader()

        with self.assertRaises(ValueError):
            cli.validate_test_manifest_integrity(
                FakeSpark(),
                [{"file_size": 0, "checksum": "a" * 64, "record_count": 0}],
                ["s3a://bucket/bronze-test/river_discharge/missing.csv"],
            )

    def test_test_integrity_failure_stops_before_transform_and_merge(self):
        manifest_record = {
            "batch_id": BATCH_ID,
            "source": "river_discharge",
            "status": "SUCCESS",
            "object_path": (
                "bronze-test/river_discharge/"
                f"batch_id={BATCH_ID}/fixture.csv"
            ),
        }
        fake_spark = Mock()
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "manifest.jsonl"
            manifest_path.write_text("{}\n", encoding="utf-8")
            argv = [
                "river_discharge_incremental_cli",
                "--input-mode", "test",
                "--batch-id", BATCH_ID,
                "--manifest-path", str(cli.TEST_MANIFEST_ROOT / "fixture.jsonl"),
                "--target-table", ri.TEST_TABLE,
            ]
            with patch.object(sys, "argv", argv), \
                    patch.object(cli, "create_spark_session", return_value=fake_spark), \
                    patch("ingestion.batch.batch_manifest.load_batch_manifest", return_value={"river_discharge": [manifest_record]}), \
                    patch.object(cli, "validate_river_discharge_manifest_records", return_value=[manifest_record["object_path"]]), \
                    patch.object(cli, "validate_test_manifest_integrity", side_effect=ValueError("checksum")), \
                    patch.object(cli, "transform_river_discharge") as transform, \
                    patch.object(cli, "merge_river_discharge_incremental") as merge:
                with self.assertRaises(ValueError):
                    cli.main()
        transform.assert_not_called()
        merge.assert_not_called()

    def test_valid_regular_batch_id(self):
        self.assertEqual(ri.validate_manifest_batch_id(BATCH_ID), BATCH_ID)

    def test_invalid_and_backfill_batch_ids(self):
        for batch_id in ("bad", "20261001_223615_backfill"):
            with self.assertRaises(ValueError):
                ri.validate_manifest_batch_id(batch_id)

    def test_missing_source_records(self):
        with self.assertRaises(ValueError):
            ri.validate_river_discharge_manifest_records(BATCH_ID, {})

    def test_wrong_source_batch_and_status(self):
        cases = (
            record(valid_path(), source="rainfall"),
            record(valid_path(), batch_id="20261001_223616"),
            record(valid_path(), status="FAILED"),
        )
        for item in cases:
            with self.subTest(item=item):
                with self.assertRaises(ValueError):
                    ri.validate_river_discharge_manifest_records(BATCH_ID, manifest(item))

    def test_invalid_prefix_batch_component_extension_traversal_wildcard(self):
        paths = (
            "bronze/weather/batch_id=20261001_223615/weather.csv",
            valid_path("wrong.csv", batch_id="20261001_223616"),
            valid_path("discharge.xlsx"),
            "bronze/river_discharge/../batch_id=20261001_223615/discharge.csv",
            valid_path("*.csv"),
            "",
        )
        for path in paths:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    ri.validate_river_discharge_manifest_records(BATCH_ID, manifest(record(path)))

    def test_duplicate_paths_and_multiple_deterministic_objects(self):
        path_a = valid_path("a.csv")
        path_b = valid_path("b.csv")
        self.assertEqual(
            ri.validate_river_discharge_manifest_records(
                BATCH_ID, manifest(record(path_b), record(path_a))
            ),
            [path_a, path_b],
        )
        with self.assertRaises(ValueError):
            ri.validate_river_discharge_manifest_records(
                BATCH_ID, manifest(record(path_a), record(path_a))
            )

    def test_manifest_paths_use_default_and_custom_bucket(self):
        path = valid_path()
        with patch.object(cli, "get_bronze_path", return_value="s3a://default-bucket/bronze/river_discharge/"):
            self.assertEqual(
                cli.manifest_object_s3a_paths([path]),
                [f"s3a://default-bucket/{path}"],
            )
        with patch.object(cli, "get_bronze_path", return_value="s3a://custom-bucket/bronze/river_discharge/"):
            self.assertEqual(
                cli.manifest_object_s3a_paths([path]),
                [f"s3a://custom-bucket/{path}"],
            )

    def test_manifest_paths_preserve_order_without_spark(self):
        paths = [valid_path("z.csv"), valid_path("a.csv")]
        with patch.object(cli, "get_bronze_path", return_value="s3a://bucket/bronze/river_discharge/"), \
                patch.object(cli, "create_spark_session", side_effect=AssertionError("Spark created")) as spark:
            converted = cli.manifest_object_s3a_paths(paths)
        self.assertEqual([path.rsplit("/", 1)[-1] for path in converted], ["z.csv", "a.csv"])
        spark.assert_not_called()

    def test_manifest_path_conversion_rejects_invalid_object(self):
        invalid = [
            "bronze/weather/batch_id=20261001_223615/weather.csv",
            valid_path("../discharge.csv"),
            valid_path("*.csv"),
            valid_path("discharge.xlsx"),
        ]
        with patch.object(cli, "get_bronze_path", return_value="s3a://bucket/bronze/river_discharge/"):
            for path in invalid:
                with self.subTest(path=path):
                    with self.assertRaises(ValueError):
                        cli.manifest_object_s3a_paths([path])

    def test_cli_input_arguments_are_mutually_exclusive(self):
        for argv in (
            ["river_discharge_incremental_cli"],
            ["river_discharge_incremental_cli", "--input-path", "x", "--batch-id", BATCH_ID],
        ):
            with patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    cli.parse_args()

    def test_cli_defaults_to_dry_run(self):
        with patch.object(sys, "argv", ["river_discharge_incremental_cli", "--input-path", "s3a://bucket/bronze/river_discharge/x.csv"]):
            args = cli.parse_args()
        self.assertEqual(args.mode, "dry-run")

    def test_production_target_is_rejected(self):
        with self.assertRaises(ValueError):
            ri.validate_target_table("lakehouse.silver.river_discharge")
        self.assertEqual(ri.TEST_TABLE, "lakehouse.silver.river_discharge_incremental_test")

    def test_manifest_validation_precedes_spark(self):
        argv = ["river_discharge_incremental_cli", "--batch-id", BATCH_ID]
        with patch.object(sys, "argv", argv), \
                patch("ingestion.batch.batch_manifest.load_batch_manifest", side_effect=ValueError("invalid manifest")), \
                patch.object(cli, "create_spark_session", side_effect=AssertionError("Spark created")):
            with self.assertRaises(ValueError):
                cli.main()

    def test_dry_run_has_no_merge_call(self):
        source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        self.assertIn('args.mode == "merge-test"', source)
        self.assertIn("validate_merge_source(silver_df)", source)
        self.assertIn("DRY-RUN: No Iceberg MERGE", source)
        self.assertNotIn("write_river_discharge_silver", source)

    def test_valid_dry_run_calls_business_key_validation_once_without_merge(self):
        fake_spark = Mock()
        fake_df = Mock()
        fake_df.withColumn.return_value = fake_df
        fake_df.count.return_value = 1
        fake_spark.read.option.return_value = fake_spark.read
        fake_spark.read.csv.return_value = fake_df

        with patch.object(
            sys,
            "argv",
            [
                "river_discharge_incremental_cli",
                "--input-path",
                "s3a://flood-lakehouse/bronze/river_discharge/input.csv",
                "--mode",
                "dry-run",
            ],
        ), patch.object(cli, "create_spark_session", return_value=fake_spark), \
                patch.object(cli.F, "input_file_name", return_value=Mock()), \
                patch.object(cli, "validate_river_discharge_numeric_source"), \
                patch.object(cli, "transform_river_discharge", return_value=fake_df), \
                patch.object(cli, "validate_merge_source", return_value=fake_df) as validate_keys, \
                patch.object(cli, "merge_river_discharge_incremental") as merge:
            cli.main()

        validate_keys.assert_called_once_with(fake_df)
        merge.assert_not_called()
        fake_spark.stop.assert_called_once()

    def test_invalid_dry_run_stops_before_success_and_merge(self):
        fake_spark = Mock()
        fake_df = Mock()
        fake_df.withColumn.return_value = fake_df
        fake_df.count.return_value = 1
        fake_spark.read.option.return_value = fake_spark.read
        fake_spark.read.csv.return_value = fake_df

        with patch.object(
            sys,
            "argv",
            [
                "river_discharge_incremental_cli",
                "--input-path",
                "s3a://flood-lakehouse/bronze/river_discharge/input.csv",
                "--mode",
                "dry-run",
            ],
        ), patch.object(cli, "create_spark_session", return_value=fake_spark), \
                patch.object(cli.F, "input_file_name", return_value=Mock()), \
                patch.object(cli, "validate_river_discharge_numeric_source"), \
                patch.object(cli, "transform_river_discharge", return_value=fake_df), \
                patch.object(cli, "validate_merge_source", side_effect=ValueError("invalid key")), \
                patch.object(cli, "merge_river_discharge_incremental") as merge, \
                patch("builtins.print") as printer:
            with self.assertRaises(ValueError):
                cli.main()

        merge.assert_not_called()
        printed = " ".join(str(call) for call in printer.call_args_list)
        self.assertNotIn("RIVER_DISCHARGE_INCREMENTAL_CLI_SUCCESS", printed)
        fake_spark.stop.assert_called_once()

    def test_merge_test_keeps_test_target(self):
        source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        self.assertIn("validate_target_table", source)
        self.assertIn("table_name=target_table", source)
        self.assertNotIn("lakehouse.silver.river_discharge\"", source)

    def test_no_create_or_replace_write_in_incremental_code(self):
        incremental = Path(ri.__file__).read_text(encoding="utf-8-sig")
        cli_source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        self.assertNotIn("createOrReplace()", incremental)
        self.assertNotIn("createOrReplace()", cli_source)

    def test_daily_grain_and_business_keys_are_unchanged(self):
        self.assertEqual(ri.MERGE_KEYS, ("timestamp", "station"))
        self.assertEqual(ri.BUSINESS_COLUMNS, ("discharge_m3s", "quality_flag"))
        transformation = Path(
            "transformation/silver/river_discharge_to_silver.py"
        ).read_text(encoding="utf-8-sig")
        self.assertIn('"yyyy-MM-dd"', transformation)
        self.assertIn("values become YYYY-MM-DD 00:00:00", transformation)
        self.assertNotIn("+ timedelta(hours=7)", transformation)
        self.assertNotIn("resample", transformation.lower())
        self.assertNotIn("forward_fill", transformation.lower())

    def test_cli_ast_and_no_recursive_scan(self):
        source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        ast.parse(source)
        self.assertIn("read_river_discharge_manifest_objects", source)
        self.assertNotIn("recursiveFileLookup", source)

    def test_numeric_validator_contract_is_declared(self):
        incremental = Path(ri.__file__).read_text(encoding="utf-8-sig")
        self.assertIn(
            "def validate_river_discharge_numeric_source",
            incremental,
        )
        self.assertIn("try_cast", incremental)
        self.assertIn("RAW_NUMERIC_PATTERN", incremental)
        self.assertIn("isNotNull", incremental)
        self.assertIn("isnan", incremental)
        self.assertIn('float("inf")', incremental)
        self.assertIn('float("-inf")', incremental)

    def test_cli_validates_raw_numeric_before_transformation_and_merge(self):
        source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        ast.parse(source)
        validate_pos = source.index(
            "validate_river_discharge_numeric_source(bronze_df)"
        )
        transform_pos = source.index("transform_river_discharge(bronze_df)")
        merge_pos = source.index(
            "merge_river_discharge_incremental(\n                spark"
        )
        self.assertLess(validate_pos, transform_pos)
        self.assertLess(transform_pos, merge_pos)
        self.assertEqual(
            source.count(
                "validate_river_discharge_numeric_source(bronze_df)"
            ),
            1,
        )

    def test_incremental_only_changes_preserve_historical_and_daily_contracts(self):
        incremental = Path(ri.__file__).read_text(encoding="utf-8-sig")
        cli_source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        transformation = Path(
            "transformation/silver/river_discharge_to_silver.py"
        ).read_text(encoding="utf-8-sig")
        common = Path("transformation/silver/common.py").read_text(
            encoding="utf-8-sig"
        )
        self.assertNotIn("createOrReplace()", incremental)
        self.assertNotIn("write_river_discharge_silver", cli_source)
        self.assertIn("remove_exact_duplicates(df)", transformation)
        self.assertIn('"yyyy-MM-dd"', transformation)
        self.assertIn("def remove_exact_duplicates", common)

    def test_all_cli_input_modes_share_the_same_bronze_validation_call(self):
        source = Path(cli.__file__).read_text(encoding="utf-8-sig")
        manifest_read = source.index("read_river_discharge_manifest_objects(")
        single_read = source.index('.csv(args.input_path)')
        validation = source.index(
            "validate_river_discharge_numeric_source(bronze_df)"
        )
        self.assertLess(manifest_read, validation)
        self.assertLess(single_read, validation)
        self.assertEqual(source.count("bronze_df ="), 2)
        self.assertIn('default="dry-run"', source)


if __name__ == "__main__":
    unittest.main()
