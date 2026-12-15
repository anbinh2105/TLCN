"""Controlled candidate preparation: synthetic inputs and mocked writes only."""
from __future__ import annotations

import copy
from contextlib import redirect_stderr, redirect_stdout
from datetime import timezone
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))
sys.path.insert(0, str(ROOT / "test"))
import build_features as reference
import export_ml_features as exporter
from test_ml_feature_engineering import fixture, TZ


class ControlledExportPermissionTests(unittest.TestCase):
    def test_metadata_sidecar_does_not_break_parquet_directory_readback(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory(prefix="tlcn-parquet-readback-") as temp:
            output = Path(temp)
            pq.write_table(pa.table({"fixture": [1, 2]}), output / "part-00000.parquet")
            exporter.write_candidate_schema(output, {"feature_sets_status": "pending_selection"})
            self.assertTrue((output / "_candidate_schema.json").exists())
            self.assertEqual(pq.read_table(output).to_pydict(), {"fixture": [1, 2]})

    def test_opt_in_only_and_no_test_or_all_scope(self):
        self.assertFalse(exporter.arguments([]).prepare_development_export)
        args = exporter.arguments(["--prepare-development-export", "--scope", "train-validation"])
        self.assertTrue(args.prepare_development_export)
        for scope in ["test", "all"]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                exporter.arguments(["--prepare-development-export", "--scope", scope])

    def test_permission_does_not_mutate_or_enable_pipeline(self):
        _, config, _ = fixture()
        before = copy.deepcopy(config)
        with tempfile.TemporaryDirectory(prefix="tlcn-controlled-fixture-") as temp:
            with self.assertRaisesRegex(PermissionError, "disabled"):
                exporter.validate_export_request(ROOT, ROOT / "ml/data/gold/ml_hourly_parquet", Path(temp), config, "train")
            destination = exporter.validate_export_request(ROOT, ROOT / "ml/data/gold/ml_hourly_parquet", Path(temp), config, "train",
                                                          prepare_development=True)
            self.assertFalse(destination.exists())
            self.assertEqual(destination.parts[-3:], (reference.EXPERIMENT_ID, "train", "candidates"))
        self.assertEqual(config, before)
        self.assertFalse(config["migration"]["execution_ready"])

    def test_reader_denied_before_read_without_explicit_permission(self):
        _, config, _ = fixture()
        spark = MagicMock()
        with self.assertRaisesRegex(PermissionError, "before reading"):
            exporter.read_development_source(spark, Path("not-opened.parquet"), config, "train")
        spark.read.parquet.assert_not_called()
        for scope in ["test", "all"]:
            with self.assertRaises(PermissionError):
                exporter.read_development_source(spark, Path("not-opened.parquet"), config, scope, authorized=True)
        spark.read.parquet.assert_not_called()

    def test_history_uses_actual_definitions_and_calendar_day(self):
        _, config, _ = fixture()
        w = reference.candidate_source_window(config)
        self.assertEqual(w["source_start"], pd.Timestamp("2020-12-24", tz=TZ))
        self.assertEqual(w["context_hours_before_target_start"], 192)
        self.assertEqual(w["max_hourly_lag_hours"], 72)
        self.assertEqual(w["max_rolling_lookback_hours"], 24)
        self.assertEqual(w["max_discharge_lag_days"], 7)
        self.assertEqual(w["max_source_age_relative_to_target_hours"], 197)
        definitions, columns, tides = reference._make_feature_metadata()
        definitions = copy.deepcopy(definitions)
        definitions["fixture_lag_240h"] = {"group": "water_level", "known_at_origin": False,
                                           "latest_source_offset_hours": -240}
        with patch.object(reference, "_make_feature_metadata", return_value=(definitions, columns, tides)):
            extended = reference.candidate_source_window(config)
        self.assertEqual(extended["max_hourly_lag_hours"], 240)
        self.assertEqual(extended["context_hours_before_target_start"], 246)
        self.assertEqual(extended["source_start"], pd.Timestamp("2020-12-21 18:00", tz=TZ))

    def test_validation_history_crosses_train_boundary(self):
        _, config, _ = fixture()
        w = reference.candidate_source_window(config, "validation")
        self.assertEqual(w["target_start"], pd.Timestamp("2024-01-01", tz=TZ))
        self.assertEqual(w["earliest_origin"], pd.Timestamp("2023-12-31 18:00", tz=TZ))
        self.assertEqual(w["source_start"], pd.Timestamp("2023-12-24", tz=TZ))

    def test_output_cannot_write_gold_even_in_controlled_mode(self):
        _, config, _ = fixture()
        with self.assertRaisesRegex(PermissionError, "protected"):
            exporter.validate_export_request(ROOT, ROOT / "ml/data/gold/ml_hourly_parquet",
                                              ROOT / "ml/data/gold", config, "train-validation", prepare_development=True)

    def test_export_evidence_acknowledges_physical_test_decode(self):
        _, config, _ = fixture()
        result = exporter.candidate_export_metadata(config, "train-validation", ["tide_lag_1h"],
                                                     ["tide_lag_1h", "target_time"], controlled=True)
        self.assertTrue(result["physical_test_decode_possible"])
        self.assertFalse(result["test_records_used_for_feature_calculations"])
        self.assertFalse(result["test_features_exported"])
        self.assertFalse(result["pipeline_execution_ready"])
        self.assertEqual(result["feature_sets_status"], "pending_selection")
        self.assertNotIn("locked", json.dumps(result))

    def test_main_routes_opt_in_only_to_exporter_reader_without_unlocking(self):
        _, config, gold = fixture()
        before = copy.deepcopy(config)
        with tempfile.TemporaryDirectory(prefix="tlcn-controlled-fixture-") as temp:
            import build_features_spark as builder
            with patch.object(reference, "load_configuration", return_value=(config, gold)), \
                    patch.object(reference, "development_parquet_plan", side_effect=AssertionError("strict reader was used")), \
                    patch.object(builder, "read_gold", side_effect=AssertionError("shared reader was used")), \
                    patch("pyspark.sql.SparkSession") as session, \
                    patch.object(exporter, "read_development_source") as reader, \
                    patch.object(exporter, "export_candidates", return_value={"candidate_columns": ["fixture"]}) as export, \
                    redirect_stdout(io.StringIO()) as stdout:
                spark = session.builder.appName.return_value.master.return_value
                spark.config.return_value = spark
                spark.getOrCreate.return_value = spark
                exporter.main(["--project-root", str(ROOT), "--output", temp,
                               "--prepare-development-export", "--scope", "train-validation"])
                self.assertTrue(reader.call_args.kwargs["authorized"])
                self.assertTrue(export.call_args.args[-1].prepare_development_export)
                spark.stop.assert_called_once()
                self.assertIn("physically decode Test 2025", stdout.getvalue())
            self.assertFalse(any(Path(temp).iterdir()))
        self.assertEqual(config, before)


class ControlledExportSparkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["PYSPARK_PYTHON"] = sys.executable
        os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
        os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
        from pyspark.sql import SparkSession, types as T

        cls.spark = (SparkSession.builder.master("local[2]").appName("TLCN-4B1-Synthetic-Preparation")
                     .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
                     .config("spark.sql.session.timeZone", "UTC").config("spark.sql.shuffle.partitions", "2")
                     .getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")
        early, cls.config, cls.gold = fixture(hours=264, start="2020-12-23")
        boundary, _, _ = fixture(hours=264, start="2023-12-23")
        ending, _, _ = fixture(hours=26, start="2024-12-31")
        early.loc[:23, "tide_quality_flag"] = "RECOVERED"
        early.loc[:23, "tide_is_recovered"] = False  # Outside required context: must not reach gate.
        early.loc[:23, "tide_recovery_method"] = "OLD_CONTEXT_POISON"
        # One invalid development target must stay null; never impute it.
        early.loc[226, "water_level_mean"] = float("inf")
        ending.loc[24:, "tide_quality_flag"] = "RECOVERED"
        ending.loc[24:, "tide_is_recovered"] = False
        ending.loc[24:, "tide_recovery_method"] = "TEST_POISON"
        ending.loc[24:, "tide_source_file"] = "TEST_POISON"
        ending.loc[24:, "water_level_mean"] = 999999.0
        raw = pd.concat([early, boundary, ending, ending.iloc[[24]]], ignore_index=True)
        cls.pandas_mixed = raw.copy()
        raw = raw.sample(frac=1, random_state=11).reset_index(drop=True)
        fields = []
        for name in raw.columns:
            typ = (T.TimestampType() if name == "hour_start" else T.DateType() if name == "discharge_source_date" else
                   T.BooleanType() if name.endswith("_usable") or name in ["tide_present", "tide_is_recovered", "discharge_is_hourly_observation"] else
                   T.DoubleType() if pd.api.types.is_numeric_dtype(raw[name]) else T.StringType())
            fields.append(T.StructField(name, typ, True))
        records = []
        for _, row in raw.iterrows():
            values = []
            for field in fields:
                value = row[field.name]
                if field.name == "hour_start": value = value.to_pydatetime().replace(tzinfo=timezone.utc)
                elif value is None or value is pd.NA: value = None
                elif isinstance(field.dataType, T.DoubleType): value = float(value)
                elif isinstance(field.dataType, T.BooleanType): value = bool(value)
                values.append(value)
            records.append(tuple(values))
        cls.mixed = cls.spark.createDataFrame(records, T.StructType(fields))

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_mixed_source_is_filtered_before_feature_checks_and_all_outputs(self):
        from pyspark.sql import functions as F
        import build_features_spark as builder

        clean = exporter.prepare_development_source(self.mixed, self.config, "train-validation", authorized=True).cache()
        try:
            timestamps = [r[0] for r in clean.select(F.date_format("hour_start", "yyyy-MM-dd HH:mm:ss")).collect()]
            self.assertEqual(min(timestamps), "2020-12-24 00:00:00")
            self.assertEqual(max(timestamps), "2024-12-31 23:00:00")
            self.assertFalse(any(t.startswith("2025") for t in timestamps))
            # This would fail metadata and duplicate checks if Test/old-context
            # records had reached the builder. No intermediate Parquet exists.
            frame, candidates = builder.build_features_spark(clean, gold_contract=self.gold,
                experiment_config=self.config, wind_direction_unit="degrees", timestamp_mode="local_naive")
            frame = frame.cache()
            try:
                exporter.validate_candidate_frame(frame, self.config, "train-validation", candidates)
                records = frame.toJSON().collect()
                self.assertFalse(any("TEST_POISON" in r or "OLD_CONTEXT_POISON" in r for r in records))
                rows = [json.loads(r) for r in records]
                self.assertEqual({r["horizon_hours"] for r in rows}, {1, 3, 6})
                self.assertTrue(all("2021" <= r["target_time"][:4] <= "2024" for r in rows))
                self.assertTrue(all(r["experiment_id"] == reference.EXPERIMENT_ID for r in rows))
                for r in rows:
                    origin = pd.Timestamp(r["forecast_origin"]).tz_localize(None)
                    target = pd.Timestamp(r["target_time"]).tz_localize(None)
                    cutoff = origin - pd.Timedelta(hours=1)
                    self.assertEqual(target, origin + pd.Timedelta(hours=r["horizon_hours"]))
                    for name, provenance in r.items():
                        if not name.endswith("_provenance") or provenance is None: continue
                        for member in provenance if isinstance(provenance, list) else [provenance]:
                            source_time = pd.Timestamp(member["source_time"]).tz_localize(None)
                            self.assertLessEqual(source_time, cutoff)
                            self.assertLess(source_time, pd.Timestamp("2025-01-01"))
                    for d in reference.DISCHARGE_LAGS_DAYS:
                        date = r.get(f"discharge_lag_{d}d_source_date")
                        if date: self.assertLess(pd.Timestamp(date).date(), origin.date())
                for year in [2021, 2024]:
                    first = [r for r in rows if r["target_time"].startswith(f"{year}-01-01T00:00:00")]
                    self.assertEqual(len(first), 3)
                    for r in first:
                        self.assertEqual(r["discharge_lag_7d"], 240.0)
                        self.assertIsNotNone(r.get("wl_mean_lag_72h"))
                        self.assertIsNotNone(r.get("tide_roll_mean_24h"))
                    recovered = next(r for r in first if r["horizon_hours"] == 3)["tide_lag_1h_provenance"]
                    self.assertTrue(recovered["is_recovered"])
                    self.assertEqual(recovered["recovery_method"], "excel_date_d_m")
                    self.assertEqual(pd.Timestamp(recovered["source_time"]).tz_localize(None), pd.Timestamp(f"{year-1}-12-31 20:00"))
                invalid = [r for r in rows if r["target_time"].startswith("2021-01-01T10:00:00")]
                self.assertEqual(len(invalid), 3)
                self.assertTrue(all(not r["target_is_valid"] and r.get("target_water_level") is None for r in invalid))
            finally:
                frame.unpersist()
        finally:
            clean.unpersist()

    def test_validation_only_filter_keeps_prior_train_history(self):
        from pyspark.sql import functions as F

        clean = exporter.prepare_development_source(self.mixed, self.config, "validation", authorized=True)
        times = [r[0] for r in clean.select(F.date_format("hour_start", "yyyy-MM-dd HH:mm:ss")).collect()]
        self.assertEqual(min(times), "2023-12-24 00:00:00")
        self.assertIn("2023-12-31 23:00:00", times)
        self.assertNotIn("2025-01-01 00:00:00", times)
        self.assertTrue(all(t >= "2023-12-24 00:00:00" and t < "2025-01-01 00:00:00" for t in times))
        # Independent reference uses exactly the filtered context, no Test rows.
        local = reference.normalize_hour_start_once(self.pandas_mixed.hour_start, self.gold, "utc_naive")
        permitted = (local >= pd.Timestamp("2023-12-24", tz=TZ)) & (local < pd.Timestamp("2025-01-01", tz=TZ))
        raw = self.pandas_mixed.loc[permitted].copy()
        result = reference.build_features(raw, gold_contract=self.gold, experiment_config=self.config, scope="validation")
        first = result[result.target_time.eq(pd.Timestamp("2024-01-01", tz=TZ))]
        self.assertEqual(len(first), 3)
        self.assertTrue(first.discharge_lag_7d.eq(240.0).all())
        self.assertTrue(result.target_time.dt.year.eq(2024).all())


if __name__ == "__main__":
    unittest.main()
