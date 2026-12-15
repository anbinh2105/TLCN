"""ML V1 splitter contracts: fixtures/mocks, never creates real ML splits."""
import copy
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))
import common
import build_features as builder
import split_dataset as splitter

CONFIG = common.load_experiment(ROOT)
SELECTION = common.load_feature_selection(ROOT)
DEFINITIONS, CANDIDATES, _ = builder._make_feature_metadata()
SETS = common.validate_feature_selection(SELECTION, common.EXPERIMENT_ID, CANDIDATES)


def request(output=None):
    return dict(root=ROOT, output=output, config=copy.deepcopy(CONFIG), feature_sets=copy.deepcopy(SETS),
                columns=splitter.output_columns(SETS["extended"], DEFINITIONS), definitions=DEFINITIONS,
                intervals={s: common.split_interval(CONFIG, common.EXPERIMENT_ID, s) for s in splitter.SPLITS},
                files=[], paths=splitter.split_plan(output or Path("fixture")))


def record(target="2024-01-01 00:00", horizon=1):
    target = datetime.fromisoformat(target).replace(tzinfo=timezone.utc)
    origin = target - timedelta(hours=horizon)
    row = {n: 1.0 for n in SETS["extended"]}
    row.update(location_id=CONFIG["problem"]["location_id"], experiment_id=common.EXPERIMENT_ID,
               forecast_origin=origin, feature_cutoff_time=origin-timedelta(hours=1),
               target_time=target, horizon_hours=horizon, target_water_level=2.0,
               target_usable=True, target_is_valid=True)
    def lineage(time):
        return dict(source_time=time, quality_flag="RECOVERED", is_recovered=True,
                    recovery_method="fixture_excel_recovery", present=True, usable=True, value_valid=True)
    for name in SETS["extended"]:
        definition = DEFINITIONS[name]
        p = definition.get("provenance_column")
        if p:
            if "full_window_hours" in definition:
                row[p] = [lineage(origin-timedelta(hours=k)) for k in range(definition["full_window_hours"], 0, -1)]
            else:
                row[p] = lineage(origin+timedelta(hours=definition["latest_source_offset_hours"]))
        if name.startswith("discharge_lag_"):
            days = int(name.removeprefix("discharge_lag_").removesuffix("d"))
            row[name+"_source_date"] = origin.date()-timedelta(days=days)
            row[name+"_source_age_days"] = days
    return row


class ResolverTests(unittest.TestCase):
    def test_official_order_shared_across_horizons_and_copied(self):
        for h in splitter.HORIZONS:
            for name, expected in SETS.items():
                actual = common.get_feature_names(SELECTION, common.EXPERIMENT_ID, name, h)
                self.assertEqual(actual, expected)
                actual.reverse()
                self.assertEqual(SELECTION["feature_sets"][name]["columns"], expected)

    def test_legacy_manifest_branch_set_and_bad_horizon_rejected(self):
        legacy = common.read_yaml(ROOT / SELECTION["provenance"]["legacy_manifest_path"])
        cases = [(legacy, common.EXPERIMENT_ID, "core", 1),
                 (SELECTION, "primary", "core", 1), (SELECTION, "tide_comparison", "core", 1),
                 (SELECTION, common.EXPERIMENT_ID, "full", 1),
                 (SELECTION, common.EXPERIMENT_ID, "minimal", 2),
                 (SELECTION, common.EXPERIMENT_ID, "minimal", True)]
        for manifest, eid, name, h in cases:
            with self.subTest(eid=eid, name=name, h=h), self.assertRaises((ValueError, KeyError)):
                common.get_feature_names(manifest, eid, name, h, candidate_columns=CANDIDATES)

    def test_corrupt_count_duplicate_nesting_and_non_candidate_rejected(self):
        for corruption in ("duplicate", "order", "count", "unknown", "metadata"):
            altered = copy.deepcopy(SELECTION)
            entry = altered["feature_sets"]["extended"]
            if corruption == "duplicate": entry["columns"][-1] = entry["columns"][0]
            elif corruption == "order": entry["columns"].reverse()
            elif corruption == "count": entry["count"] = 27
            elif corruption == "unknown": entry["columns"][-1] = "unregistered_predictor"
            else: entry["columns"][-1] = "tide_lag_1h_provenance"
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                common.validate_feature_selection(altered, common.EXPERIMENT_ID, CANDIDATES)

    def test_metadata_target_provenance_never_predictors(self):
        for name in ["target_water_level", "target_is_valid", "experiment_id", "feature_branch",
                     "tide_roll_12h_provenance", "discharge_lag_1d_source_date"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                common.validate_feature_names([name])

    def test_schema_pin_is_verified(self):
        altered = copy.deepcopy(SELECTION)
        altered["provenance"]["candidate_schema_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "hash"):
            common.load_candidate_schema(altered, ROOT)

    def test_wall_clock_utc_tag_does_not_shift_year_boundary(self):
        values = pd.Series(pd.to_datetime(["2023-12-31T23:00:00Z", "2024-01-01T00:00:00Z"]))
        result = common.feature_wall_time(values)
        self.assertEqual(result.dt.year.tolist(), [2023, 2024])
        self.assertEqual(result.dt.hour.tolist(), [23, 0])

    def test_pandas_split_validator_uses_target_not_origin_and_finite_target(self):
        frame = pd.DataFrame([record(horizon=6)]).assign(split="validation")
        kwargs = dict(config=CONFIG, experiment_id=common.EXPERIMENT_ID, split="validation", horizon=6,
                      feature_names=SETS["minimal"])
        frame.loc[0, "wl_mean_lag_1h"] = np.nan
        self.assertEqual(common.validate_split_frame(frame, **kwargs)["rows"], 1)
        for bad in [np.nan, float("inf"), -float("inf")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                common.validate_split_frame(frame.assign(target_water_level=bad), **kwargs)
        with self.assertRaises(ValueError):
            common.validate_split_frame(frame.assign(target_time=pd.Timestamp("2025-01-01")), **kwargs)


class SplitPreflightTests(unittest.TestCase):
    def test_default_closed_before_config_or_any_data_read(self):
        with patch.object(splitter, "load_experiment") as load, self.assertRaises(PermissionError):
            splitter.run_splits(MagicMock(), project_root=ROOT, output_root=Path("unused"))
        load.assert_not_called()

    def test_no_test_scope_or_branch_cli(self):
        for flag in ["--split", "--scope", "--branch"]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                splitter.arguments(["--output-root", "unused", flag, "test"])

    def test_plan_has_six_paths_without_feature_set_duplication(self):
        plan = splitter.split_plan(Path("fixture"))
        self.assertEqual(len(set(plan.values())), 6)
        self.assertEqual(set(k[0] for k in plan), {"train", "validation"})
        for p in plan.values():
            self.assertFalse(set(p.parts) & {"test", "minimal", "core", "extended", "primary", "tide_comparison"})
        cols = request()["columns"]
        self.assertEqual(cols[:26], SETS["extended"])
        self.assertEqual(len(cols), 45)
        self.assertEqual(len(cols), len(set(cols)))
        self.assertIn("tide_roll_12h_provenance", cols)
        self.assertIn("discharge_lag_7d_source_date", cols)

    def test_real_candidate_footer_preflight_only_and_pipeline_remains_disabled(self):
        # Only existing sidecar/footer metadata: no candidate value scan or write.
        with tempfile.TemporaryDirectory(prefix="tlcn-split-preflight-") as temp:
            dest = Path(temp)/"new-output"
            plan = splitter.prepare_split_request(project_root=ROOT, output_root=dest,
                                                  prepare_development_splits=True)
            self.assertEqual(len(plan["paths"]), 6)
            self.assertFalse(dest.exists())
            self.assertFalse(plan["config"]["migration"]["execution_ready"])
            with self.assertRaises(PermissionError):
                splitter.prepare_split_request(project_root=ROOT, output_root=dest,
                    input_path=ROOT/"ml/data/gold/ml_hourly_parquet", prepare_development_splits=True)
            dest.mkdir()
            with self.assertRaises(FileExistsError):
                splitter.prepare_split_request(project_root=ROOT, output_root=dest,
                                              prepare_development_splits=True)

    def test_mixed_footer_or_absent_bounds_blocked_without_decode(self):
        schema = {"candidate_columns": [], "metadata_columns": ["target_time", "forecast_origin", "feature_cutoff_time"]}
        for stats in [True, False]:
            with tempfile.TemporaryDirectory(prefix="tlcn-split-footer-") as temp:
                path = Path(temp)
                # Synthetic boundary rows only, never repository Test records.
                values = pa.array([datetime(2024, 12, 31, 23), datetime(2025, 1, 1)], type=pa.timestamp("us"))
                table = pa.table({n: values for n in schema["metadata_columns"]})
                pq.write_table(table, path/"part.parquet", write_statistics=stats)
                with patch.object(pq.ParquetFile, "read") as read, self.assertRaises(PermissionError):
                    splitter._footer_preflight(path, schema, pd.Timestamp("2021-01-01"), pd.Timestamp("2025-01-01"))
                read.assert_not_called()

    def test_writer_mock_six_outputs_no_optional_reports(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-split-mock-") as temp:
            req = request(Path(temp)/"output")
            frames = {k: MagicMock() for k in req["paths"]}
            for part in frames.values(): part.count.return_value = 2
            spark = MagicMock()
            spark.read.parquet.return_value.count.return_value = 2
            spark.read.parquet.return_value.columns = req["columns"]
            with patch.object(splitter, "prepare_split_request", return_value=req), \
                 patch.object(splitter, "build_split_frames", return_value=(frames, {k:1 for k in frames})):
                result = splitter.run_splits(spark, project_root=ROOT, output_root=req["output"], prepare_development_splits=True)
            self.assertEqual(len(result["datasets"]), 6)
            self.assertEqual({p.name for p in req["output"].iterdir()}, {"_split_manifest.json"})
            for key, part in frames.items():
                part.write.mode.assert_called_once_with("errorifexists")
                part.write.mode.return_value.parquet.assert_called_once_with(str(req["paths"][key]))


class SplitSparkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["PYSPARK_PYTHON"] = sys.executable
        os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
        os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
        from pyspark.sql import SparkSession, types as T
        cls.spark = (SparkSession.builder.master("local[2]").appName("TLCN-6A-Synthetic-Splits")
                     .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
                     .config("spark.sql.session.timeZone", "UTC").config("spark.sql.shuffle.partitions", "2").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")
        provenance = T.StructType([T.StructField("source_time", T.TimestampType()),
            T.StructField("quality_flag", T.StringType()), T.StructField("is_recovered", T.BooleanType()),
            T.StructField("recovery_method", T.StringType()), T.StructField("present", T.BooleanType()),
            T.StructField("usable", T.BooleanType()), T.StructField("value_valid", T.BooleanType())])
        fields = []
        for name in request()["columns"]:
            if name == "split": continue
            if name.endswith("_provenance"):
                typ = T.ArrayType(provenance) if "roll_" in name else provenance
            elif name.endswith("_source_date"): typ = T.DateType()
            elif name.endswith("_source_age_days") or name == "horizon_hours": typ = T.IntegerType()
            elif name in ["forecast_origin", "target_time", "feature_cutoff_time"]: typ = T.TimestampType()
            elif name in ["target_is_valid", "target_usable"]: typ = T.BooleanType()
            elif name in ["location_id", "experiment_id"]: typ = T.StringType()
            else: typ = T.DoubleType()
            fields.append(T.StructField(name, typ, True))
        cls.schema = T.StructType(fields)

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def frame(self, records):
        return self.spark.createDataFrame(records, self.schema)

    def test_boundary_literals_do_not_depend_on_python_host_timezone(self):
        from pyspark.sql import functions as F
        with patch("pyspark.sql.types.time.mktime", side_effect=AssertionError("Host-local timestamp conversion")):
            value = self.spark.range(1).select(F.date_format(
                splitter._clock_literal(pd.Timestamp("2024-01-01 00:00:00")), "yyyy-MM-dd HH:mm:ss")).first()[0]
        self.assertEqual(value, "2024-01-01 00:00:00")

    def test_six_target_time_splits_preserve_missing_and_exclude_invalid(self):
        rows = []
        for h in splitter.HORIZONS:
            for target in ["2021-01-01", "2023-12-31 23:00", "2024-01-01", "2024-12-31 23:00"]:
                row = record(target, h)
                row["wl_mean_lag_1h"] = None
                rows.append(row)
            for k, value in enumerate([None, float("nan"), float("inf"), -float("inf"), 2.0]):
                row = record(f"2024-06-01 {k:02d}:00", h)
                row.update(target_water_level=value, target_is_valid=False)
                if k == 4: row["target_usable"] = False
                rows.append(row)
        # Shuffle physical order; target year, never origin year, chooses split.
        frames, excluded = splitter.build_split_frames(self.frame(list(reversed(rows))), request())
        self.assertEqual(len(frames), 6)
        for key, frame in frames.items():
            self.assertEqual(excluded[key], 0 if key[0] == "train" else 5)
            records = frame.collect()
            self.assertEqual(len(records), 2)
            self.assertTrue(all(r.wl_mean_lag_1h is None for r in records))
            self.assertEqual(frame.columns[:26], SETS["extended"])
            # Format using Spark's UTC session; Python collection may use host TZ.
            from pyspark.sql import functions as F
            years = {r.year for r in frame.select(F.year("target_time").alias("year")).collect()}
            self.assertTrue(years <= ({2021, 2023} if key[0] == "train" else {2024}))
            self.assertEqual(records[0].tide_lag_1h_provenance.quality_flag, "RECOVERED")

    def test_reject_bad_alignment_cutoff_scope_duplicate_and_source_lineage(self):
        variants = []
        row = record(); row["target_time"] += timedelta(hours=1); variants.append([row])
        row = record(); row["feature_cutoff_time"] = row["forecast_origin"]; variants.append([row])
        variants.append([record("2025-01-01")])
        variants.append([record(), record()])
        row = record(); row["tide_lag_1h_provenance"]["source_time"] = row["forecast_origin"]; variants.append([row])
        row = record(); row["tide_roll_12h_provenance"][-1]["source_time"] = row["forecast_origin"]; variants.append([row])
        row = record(); row["discharge_lag_1d_source_date"] = row["forecast_origin"].date(); variants.append([row])
        row = record(); row["target_is_valid"] = False; variants.append([row])
        for i, records in enumerate(variants):
            with self.subTest(case=i), self.assertRaises(ValueError):
                splitter.validate_candidates(self.frame(records), request())


if __name__ == "__main__":
    unittest.main()
