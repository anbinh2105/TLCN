"""Synthetic ML V1 fixtures only. Never decode repository Gold or Test data."""
from __future__ import annotations

import copy
from contextlib import redirect_stderr
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from datetime import timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))
import build_features as pandas_builder
import export_ml_features as exporter

TZ = pandas_builder.BUSINESS_TZ


def fixture(hours=120, start="2020-12-29"):
    local = pd.date_range(start, periods=hours, freq="h", tz=TZ)
    index = np.arange(hours, dtype=float)
    raw = pd.DataFrame({"hour_start": local.tz_convert("UTC").tz_localize(None),
                        "location_id": pandas_builder.EXPECTED_LOCATION})
    for column in ["water_level_mean", "water_level_min", "water_level_max", "water_level_completeness",
                   "water_level_obs_count", "rainfall_mm", "temperature_c", "humidity_pct", "pressure_hpa",
                   "wind_speed", "wind_direction", "tide_height_m"]:
        raw[column] = 1 + index / 100
    raw["water_level_min"] = raw.water_level_mean - .2
    raw["water_level_max"] = raw.water_level_mean + .2
    raw["rainfall_mm"] = index % 3
    raw["wind_direction"] = (index * 10) % 360
    for source in ["water_level", "rainfall", "weather", "discharge", "tide"]:
        raw[source + "_usable"] = True
        raw[source + "_quality_flag"] = "COMPLETE" if source == "water_level" else "OBSERVED"
    raw["discharge_m3s"] = [float(t.day * 10) for t in local]
    raw["discharge_source_date"] = local.date
    raw["discharge_source_temporal_grain"] = "DAILY"
    raw["discharge_alignment_method"] = "DAILY_EXPANDED"
    raw["discharge_is_hourly_observation"] = False
    raw["tide_present"] = True
    raw["tide_is_recovered"] = index % 4 == 0
    raw.loc[raw.tide_is_recovered, "tide_quality_flag"] = "RECOVERED"
    raw["tide_recovery_method"] = pd.Series(["excel_date_d_m" if x else None for x in raw.tide_is_recovered], dtype=object)
    raw["tide_source_file"] = [f"fixture-{i}" for i in range(hours)]
    config, gold = pandas_builder.load_configuration(ROOT)
    return raw, config, gold


def build(raw=None, **kwargs):
    base, config, gold = fixture()
    return pandas_builder.build_features(raw if raw is not None else base,
                                         experiment_config=config, gold_contract=gold, **kwargs)


def origin_row(samples, hour="2021-01-01 13:00", horizon=1):
    return samples.loc[samples.forecast_origin.eq(pd.Timestamp(hour, tz=TZ)) & samples.horizon_hours.eq(horizon)].iloc[0]


class FeatureEngineeringTests(unittest.TestCase):
    def test_observed_and_recovered_have_source_aligned_metadata(self):
        samples = build()
        row = origin_row(samples)
        record = row.tide_lag_1h_provenance
        self.assertEqual(record["source_time"], pd.Timestamp("2021-01-01 12:00", tz=TZ))
        self.assertEqual(record["quality_flag"], "RECOVERED")
        self.assertEqual(record["recovery_method"], "excel_date_d_m")
        self.assertTrue(record["value_valid"])
        self.assertEqual(record["source_file"], "fixture-84")
        self.assertAlmostEqual(row.tide_lag_1h, 1.84)
        self.assertEqual(row.tide_lag_2h_provenance["quality_flag"], "OBSERVED")
        self.assertAlmostEqual(row.tide_lag_2h, 1.83)
        self.assertEqual([r["source_time"] for r in row.tide_roll_3h_provenance],
                         list(pd.date_range("2021-01-01 10:00", periods=3, freq="h", tz=TZ)))

    def test_invalid_tide_is_missing_without_dropping_target(self):
        base, _, _ = fixture()
        for value, usable in [(None, True), (float("nan"), True), (float("inf"), True), (-float("inf"), True), (1.2, False)]:
            raw = base.copy()
            raw.loc[84, "tide_height_m"] = value
            raw.loc[84, "tide_usable"] = usable
            row = origin_row(build(raw))
            self.assertTrue(pd.isna(row.tide_lag_1h))
            self.assertFalse(row.tide_lag_1h_provenance["value_valid"])
            self.assertTrue(row.target_is_valid)
            self.assertTrue(pd.isna(row.tide_roll_mean_3h))

    def test_inconsistent_recovery_metadata_is_rejected(self):
        raw, _, _ = fixture()
        raw.loc[84, "tide_is_recovered"] = False
        with self.assertRaisesRegex(ValueError, "metadata disagree"):
            build(raw)

    def test_lags_and_rolling_exclude_origin_and_future(self):
        raw, _, _ = fixture()
        before = origin_row(build(raw))
        raw.loc[85:, ["tide_height_m", "water_level_mean", "rainfall_mm"]] = 999999.0
        after = origin_row(build(raw))
        for name in ["wl_mean_lag_1h", "tide_lag_1h", "tide_roll_mean_3h", "rain_sum_roll_3h"]:
            self.assertEqual(before[name], after[name])
        self.assertAlmostEqual(before.tide_roll_mean_3h, np.mean([1.82, 1.83, 1.84]))
        self.assertAlmostEqual(before.tide_roll_std_3h, np.std([1.82, 1.83, 1.84], ddof=1))

    def test_real_timestamp_gap_masks_exact_lag_and_full_window(self):
        raw, _, _ = fixture()
        row = origin_row(build(raw.drop(index=84)))
        self.assertTrue(pd.isna(row.tide_lag_1h))
        self.assertIsNone(row.tide_lag_1h_provenance)
        self.assertTrue(pd.isna(row.tide_roll_mean_3h))
        self.assertEqual(len(row.tide_roll_3h_provenance), 2)
        self.assertAlmostEqual(row.tide_lag_2h, 1.83)

    def test_shuffled_rows_do_not_change_features_or_provenance(self):
        raw, _, _ = fixture()
        expected = build(raw).sort_values(["forecast_origin", "horizon_hours"]).reset_index(drop=True)
        actual = build(raw.sample(frac=1, random_state=17)).sort_values(["forecast_origin", "horizon_hours"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, actual)

    def test_no_valid_history_at_train_start_is_preserved_as_missing(self):
        raw, _, _ = fixture()
        raw.loc[:71, ["water_level_usable", "tide_usable"]] = False
        samples = build(raw)
        row = origin_row(samples, "2021-01-01 00:00")
        self.assertTrue(row.target_is_valid)
        self.assertTrue(pd.isna(row.wl_mean_lag_1h))
        self.assertTrue(pd.isna(row.tide_roll_mean_24h))
        self.assertEqual(set(samples.target_time.dt.year), {2021})

    def test_discharge_only_uses_previous_local_dates(self):
        samples = build()
        row = origin_row(samples, "2021-01-01 00:00")
        self.assertEqual(row.discharge_lag_1d, 310.0)
        self.assertEqual(str(row.discharge_lag_1d_source_date), "2020-12-31")
        self.assertEqual(row.discharge_lag_1d_source_age_days, 1)
        self.assertLess(row.discharge_lag_1d_source_date, row.forecast_origin.date())

    def test_nonfinite_targets_and_other_sources_are_masked(self):
        raw, _, _ = fixture()
        raw.loc[84, "water_level_mean"] = float("inf")
        raw.loc[84, "temperature_c"] = float("inf")
        row = origin_row(build(raw))
        self.assertTrue(pd.isna(row.wl_mean_lag_1h))
        self.assertTrue(pd.isna(row.temperature_lag_1h))
        target = origin_row(build(raw), "2021-01-01 11:00")
        self.assertFalse(target.target_is_valid)
        self.assertTrue(pd.isna(target.target_water_level))

    def test_single_experiment_dynamic_schema_without_legacy_manifest(self):
        raw, config, gold = fixture()
        with patch.object(pandas_builder, "load_configuration", side_effect=AssertionError("unexpected config fallback")):
            result = pandas_builder.build_features(raw, experiment_config=config, gold_contract=gold)
        candidates = result.attrs["feature_columns"]
        self.assertEqual(len(candidates), len(set(candidates)))
        self.assertEqual(set(result.experiment_id), {pandas_builder.EXPERIMENT_ID})
        self.assertNotIn("feature_branch", result)
        self.assertFalse(any("provenance" in c for c in candidates))
        self.assertTrue(set(candidates).issubset(result.columns))
        self.assertEqual(result.attrs["feature_sets_status"], "pending_selection")
        for file in ["build_features_spark.py", "export_ml_features.py"]:
            source = (ROOT / "ml/src" / file).read_text(encoding="utf-8")
            self.assertNotIn("223", source)
            self.assertNotIn("199", source)
            self.assertNotIn("selected_features.yaml", source)

    def test_duplicate_keys_and_unsupported_horizons_are_rejected(self):
        raw, _, _ = fixture()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build(pd.concat([raw, raw.iloc[[0]]], ignore_index=True))
        for horizons in [[2], [True], [1, 1]]:
            with self.assertRaises(ValueError):
                build(raw, horizons=horizons)

    def test_timezone_aware_values_are_not_shifted_again(self):
        raw, _, _ = fixture()
        expected = build(raw)
        raw.hour_start = raw.hour_start.dt.tz_localize("UTC").dt.tz_convert(TZ)
        pd.testing.assert_frame_equal(expected, build(raw))

    def test_test_scope_and_out_of_scope_source_are_rejected(self):
        with self.assertRaises(PermissionError):
            build(scope="test")
        raw, _, _ = fixture()
        raw.loc[119, "hour_start"] = pd.Timestamp("2024-12-31 17:00")  # Test midnight VN.
        with self.assertRaisesRegex(PermissionError, "Test source"):
            build(raw)

    def test_target_year_boundary_does_not_export_validation_or_test_targets(self):
        for year, scope in [(2023, "train"), (2024, "validation")]:
            raw, config, gold = fixture(hours=48, start=f"{year}-12-30")
            samples = pandas_builder.build_features(raw, experiment_config=config, gold_contract=gold, scope=scope)
            self.assertEqual(set(samples.target_time.dt.year), {year})
            self.assertEqual(len(samples), 47 + 45 + 42)
            self.assertTrue(samples.target_time.lt(pd.Timestamp(f"{year+1}-01-01", tz=TZ)).all())

    def test_mixed_parquet_denied_before_any_source_decode(self):
        raw, config, _ = fixture()
        with tempfile.TemporaryDirectory(prefix="tlcn-fe-fixture-") as temp:
            p = Path(temp) / "mixed.parquet"
            pq.write_table(pa.Table.from_pandas(raw, preserve_index=False), p, use_deprecated_int96_timestamps=True)
            with patch.object(pq.ParquetFile, "read_row_groups", side_effect=AssertionError("decoded")):
                with self.assertRaisesRegex(PermissionError, "unknown row-group"):
                    pandas_builder.read_gold_parquet(p, ROOT)

    def test_known_mixed_test_rowgroup_is_denied_before_decode(self):
        raw, config, _ = fixture()
        raw.loc[119, "hour_start"] = pd.Timestamp("2024-12-31 17:00")
        with tempfile.TemporaryDirectory(prefix="tlcn-fe-fixture-") as temp:
            p = Path(temp) / "mixed.parquet"
            pq.write_table(pa.Table.from_pandas(raw, preserve_index=False), p)
            with patch.object(pq.ParquetFile, "read_row_groups", side_effect=AssertionError("decoded")):
                with self.assertRaisesRegex(PermissionError, "mixed"):
                    pandas_builder.development_parquet_plan(p, config)

    def test_spark_reader_rejects_file_with_excluded_test_rowgroup(self):
        import build_features_spark as spark_builder
        raw, config, _ = fixture(hours=4, start="2021-01-01")
        raw.loc[2:, "hour_start"] = [pd.Timestamp("2024-12-31 17:00"), pd.Timestamp("2024-12-31 18:00")]
        with tempfile.TemporaryDirectory(prefix="tlcn-fe-fixture-") as temp:
            p = Path(temp) / "separate-groups.parquet"
            pq.write_table(pa.Table.from_pandas(raw, preserve_index=False), p, row_group_size=2)
            spark = MagicMock()
            with self.assertRaisesRegex(PermissionError, "wholly isolated"):
                spark_builder.read_gold(spark, str(p), experiment_config=config)
            spark.read.parquet.assert_not_called()

    def test_export_disabled_before_scan_or_spark_and_no_test_cli(self):
        with patch.object(pandas_builder, "development_parquet_plan", side_effect=AssertionError("scanned")):
            with self.assertRaisesRegex(PermissionError, "disabled"):
                exporter.main(["--project-root", str(ROOT)])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            exporter.arguments(["--scope", "test"])

    def test_output_experiment_identity_and_gold_overlap_protection(self):
        _, cfg, _ = fixture()
        config = copy.deepcopy(cfg)
        config["migration"]["execution_ready"] = True  # Synthetic config only.
        with tempfile.TemporaryDirectory(prefix="tlcn-fe-fixture-") as temp:
            destination = exporter.validate_export_request(ROOT, ROOT / "ml/data/gold/ml_hourly_parquet",
                                                           Path(temp), config, "train")
            self.assertEqual(destination.parts[-3:], (pandas_builder.EXPERIMENT_ID, "train", "candidates"))
        with self.assertRaises(PermissionError):
            exporter.validate_export_request(ROOT, ROOT / "ml/data/gold/ml_hourly_parquet",
                                             ROOT / "ml/data/gold", config, "train")


class SparkParityTests(unittest.TestCase):
    def test_spark_matches_pandas_on_shuffled_gapped_quality_fixture(self):
        os.environ["PYSPARK_PYTHON"] = sys.executable
        os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
        os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
        from pyspark.sql import SparkSession, functions as F, types as T
        import build_features_spark as spark_builder

        raw, config, gold = fixture()
        raw.loc[80, "tide_height_m"] = float("inf")
        raw.loc[83, "tide_height_m"] = None
        raw.loc[84, "tide_height_m"] = float("nan")
        raw.loc[85, "tide_height_m"] = -float("inf")
        raw.loc[86, "tide_usable"] = False
        raw.loc[82, "water_level_usable"] = False
        raw.loc[87, "water_level_mean"] = float("inf")
        raw.loc[86, "temperature_c"] = float("inf")
        raw = raw.drop(index=81).sample(frac=1, random_state=3).reset_index(drop=True)
        expected = pandas_builder.build_features(raw, experiment_config=config, gold_contract=gold)
        spark = (SparkSession.builder.master("local[2]").appName("TLCN-4A-Synthetic-Parity")
                 .config("spark.ui.enabled", "false").config("spark.sql.session.timeZone", "UTC")
                 .config("spark.ui.showConsoleProgress", "false")
                 .config("spark.sql.shuffle.partitions", "2").getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
        try:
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
                    v = row[field.name]
                    if field.name == "hour_start": v = v.to_pydatetime().replace(tzinfo=timezone.utc)
                    elif v is None or v is pd.NA: v = None
                    elif isinstance(field.dataType, T.DoubleType): v = float(v)
                    elif isinstance(field.dataType, T.BooleanType): v = bool(v)
                    values.append(v)
                records.append(tuple(values))
            source = spark.createDataFrame(records, T.StructType(fields)).cache()
            actual, candidates = spark_builder.build_features_spark(source, gold_contract=gold,
                                                                     experiment_config=config, wind_direction_unit="degrees")
            self.assertEqual(set(candidates), set(expected.attrs["feature_columns"]))
            provenance = [c for c in actual.columns if c.endswith("_provenance")]
            selected = [F.date_format("forecast_origin", "yyyy-MM-dd HH:mm:ss").alias("origin"),
                        F.date_format("target_time", "yyyy-MM-dd HH:mm:ss").alias("target"),
                        "horizon_hours", "target_water_level", "target_is_valid", "experiment_id"]
            selected += candidates
            selected += [F.to_json(c).alias(c) for c in provenance]
            selected += [F.col(c).cast("string").alias(c) for c in actual.columns if c.endswith("_source_date")]
            rows = actual.select(*selected).collect()
            self.assertEqual(len(rows), len(expected))
            expected = expected.set_index(["forecast_origin", "horizon_hours"])
            for row in rows:
                e = expected.loc[(pd.Timestamp(row.origin, tz=TZ), row.horizon_hours)]
                self.assertEqual(pd.Timestamp(row.target, tz=TZ), e.target_time)
                self.assertEqual(row.experiment_id, pandas_builder.EXPERIMENT_ID)
                self.assertEqual(row.target_is_valid, bool(e.target_is_valid))
                for name in candidates + ["target_water_level"]:
                    x, y = row[name], e[name]
                    if pd.isna(y): self.assertIsNone(x, name)
                    else: self.assertTrue(math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-8), (name, x, y))
                for name in provenance:
                    got = json.loads(row[name]) if row[name] else None
                    want = e[name]
                    if want is None:
                        self.assertIsNone(got)
                        continue
                    pairs = zip(got, want) if isinstance(want, list) else [(got, want)]
                    for g, w in pairs:
                        self.assertEqual(pd.Timestamp(g["source_time"]).tz_localize(None), w["source_time"].tz_localize(None))
                        for field in ["quality_flag", "is_recovered", "recovery_method", "source_file", "value_valid", "present", "usable"]:
                            self.assertEqual(g.get(field), w.get(field))
                    if isinstance(want, list): self.assertEqual(len(got), len(want))
                for name in [c for c in actual.columns if c.endswith("_source_date")]:
                    self.assertEqual(row[name], None if pd.isna(e[name]) else str(e[name]))
        finally:
            spark.stop()


if __name__ == "__main__":
    unittest.main()
