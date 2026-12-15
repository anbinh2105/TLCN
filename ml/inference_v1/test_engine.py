from __future__ import annotations

import unittest
import tempfile
from unittest.mock import Mock, patch
from pathlib import Path

import numpy as np
import pandas as pd

from ml.inference_v1.engine import build_core_features, normalize_origin
from ml.inference_v1.engine import ParquetSource
from ml.src import build_features
import pyarrow as pa
import pyarrow.parquet as pq
from ml.final_v1.policy import ContractError
from ml.inference_v1.engine import InferenceEngine


LOCATION = build_features.EXPECTED_LOCATION


def synthetic_history(origin: pd.Timestamp) -> pd.DataFrame:
    local = pd.date_range(origin.normalize() - pd.Timedelta(days=7),
                          origin - pd.Timedelta(hours=1), freq="h", tz=build_features.BUSINESS_TZ)
    utc_naive = local.tz_convert("UTC").tz_localize(None)
    day = local.date
    n = len(local)
    observed = np.linspace(0.2, 0.8, n)
    return pd.DataFrame({
        "hour_start": utc_naive, "location_id": LOCATION,
        "water_level_mean": observed, "water_level_min": observed - 0.1,
        "water_level_max": observed + 0.1, "water_level_completeness": 1.0,
        "water_level_obs_count": 4, "water_level_quality_flag": "OBSERVED",
        "water_level_usable": True, "rainfall_mm": np.arange(n, dtype=float) % 5,
        "rainfall_quality_flag": "OBSERVED", "rainfall_usable": True,
        "discharge_m3s": np.repeat(np.arange((n + 23) // 24, dtype=float) + 10, 24)[:n],
        "discharge_quality_flag": "OBSERVED", "discharge_source_date": day,
        "discharge_source_temporal_grain": "DAILY", "discharge_alignment_method": "DAILY_EXPANDED",
        "discharge_is_hourly_observation": False, "discharge_usable": True,
        "temperature_c": 27.0, "humidity_pct": 80.0, "pressure_hpa": 1008.0,
        "wind_speed": 2.0, "wind_direction": 180.0, "weather_quality_flag": "OBSERVED",
        "weather_usable": True, "tide_height_m": observed / 2, "tide_quality_flag": "OBSERVED",
        "tide_is_recovered": False, "tide_usable": True, "tide_present": True,
        "tide_recovery_method": None,
    })


class InferenceFeatureTests(unittest.TestCase):
    def test_single_cell_predict_and_predict_all_keep_scope(self):
        from types import SimpleNamespace
        from ml.inference_v1 import engine as module
        engine = InferenceEngine(Mock())
        engine._frozen_plan = Mock(return_value=(None, None, None, None))
        def request(h, a):
            return SimpleNamespace(location_id=LOCATION, forecast_origin="2025-06-15T12:00:00+07:00",
                horizon=h, algorithm=a, feature_set="core", model_metadata_sha256="a"*64,
                preprocessing_sha256="b"*64)
        with patch.object(module, "_docker_predict", return_value=.5) as worker:
            result=engine.predict(request(3,"svr"))
            worker.assert_called_once()
            self.assertEqual(result.horizon_hours,3)
        engine.prepare = Mock(side_effect=lambda **kw: request(kw["horizon"],kw["algorithm"]))
        with patch.object(module, "_docker_predict", return_value=.5) as worker:
            results=engine.predict_all(location_id=LOCATION,forecast_origin="2025-06-15T12:00:00+07:00")
            self.assertEqual(worker.call_count,3)
            self.assertEqual([(r.algorithm,r.horizon_hours) for r in results],[("xgboost",1),("svr",3),("svr",6)])

    def test_invalid_cell_and_ram_guard_fail_before_worker_launch(self):
        from ml.inference_v1 import engine as module
        source=Mock()
        engine=InferenceEngine(source)
        with self.assertRaises(ContractError):
            engine.prepare(location_id=LOCATION,forecast_origin="2025-06-15T12:00:00+07:00",algorithm="svr",horizon=1)
        source.read_history.assert_not_called()
        with patch("ml.validation_v1.docker_validation_runner._windows_available_memory",return_value=4096*1024**2-1), \
             patch.object(module.subprocess,"run") as docker_run:
            with self.assertRaisesRegex(ContractError,"4096 MiB required"):
                module._docker_predict(Path('.'),None,None,None)
            docker_run.assert_not_called()

    def setUp(self):
        self.origin = normalize_origin("2022-06-15T12:00:00+07:00")
        self.raw = synthetic_history(self.origin)

    def test_core_order_and_frozen_feature_count(self):
        values, experiment_id = build_core_features(self.raw, location_id=LOCATION,
            forecast_origin=self.origin, horizon=1)
        self.assertEqual(experiment_id, "ml_v1_tide_2021_2025")
        self.assertEqual(values.shape, (19,))
        self.assertTrue(np.isfinite(values).all())

    def test_distant_rain_observation_does_not_enter_core_lags(self):
        baseline, _ = build_core_features(self.raw, location_id=LOCATION,
            forecast_origin=self.origin, horizon=3)
        future = self.raw.copy()
        future.loc[0, "rainfall_mm"] = 999999.0  # outside all Core rain lag/rolling windows
        same, _ = build_core_features(future, location_id=LOCATION,
            forecast_origin=self.origin, horizon=3)
        np.testing.assert_allclose(baseline, same, rtol=0, atol=0, equal_nan=True)

    def test_parquet_source_filters_future_rows_before_feature_builder(self):
        future = self.raw.iloc[-1].copy()
        future["hour_start"] = self.origin.tz_convert("UTC").tz_localize(None)
        future["rainfall_mm"] = 1_000_000.0
        source_frame = pd.concat([self.raw, future.to_frame().T], ignore_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gold.parquet"
            pq.write_table(pa.Table.from_pandas(source_frame, preserve_index=False), path)
            read = ParquetSource(path).read_history(LOCATION, self.origin)
        self.assertTrue(read["hour_start"].le(self.origin - pd.Timedelta(hours=1)).all())
        self.assertFalse(read["hour_start"].eq(self.origin).any())

    def test_rejects_any_source_after_cutoff(self):
        bad = self.raw.copy()
        extra = bad.iloc[-1].copy()
        extra["hour_start"] = self.origin.tz_convert("UTC").tz_localize(None)
        extra["discharge_source_date"] = self.origin.date()
        bad = pd.concat([bad, extra.to_frame().T], ignore_index=True)
        with self.assertRaisesRegex(Exception, "after forecast cutoff"):
            build_core_features(bad, location_id=LOCATION,
                forecast_origin=self.origin, horizon=6)

    def test_engine_replay_range_accepts_2021_through_2025(self):
        class NoReadSource:
            def read_history(self, location_id, forecast_origin):
                raise AssertionError("invalid-scope tests must not read source")

        engine = InferenceEngine(NoReadSource())
        for year in range(2021, 2026):
            origin = f"{year}-06-15T12:00:00+07:00"
            self.assertEqual(normalize_origin(origin).year, year)
        for invalid in (
            "2020-12-31T23:00:00+07:00", "2026-01-01T00:00:00+07:00",
            "2025-12-31T18:00:00+07:00", "2021-06-15T12:00:00+08:00",
            "2021-06-15T12:30:00+07:00",
        ):
            with self.subTest(origin=invalid), self.assertRaises(ContractError):
                engine.prepare(location_id=LOCATION, forecast_origin=invalid,
                               algorithm="xgboost", horizon=1)

    def test_feature_history_requires_cutoff_and_never_accepts_future(self):
        missing_cutoff = self.raw.iloc[:-1].copy()
        with self.assertRaisesRegex(Exception, "exact forecast cutoff"):
            build_core_features(missing_cutoff, location_id=LOCATION,
                forecast_origin=self.origin, horizon=1)

    def test_gold_observations_are_separate_quality_gated_targets(self):
        target_times = [self.origin + pd.Timedelta(hours=h) for h in (1, 3, 6)]
        targets = self.raw.iloc[[-1]].copy().iloc[[0] * 3].reset_index(drop=True)
        targets["hour_start"] = [t.tz_convert("UTC").tz_localize(None) for t in target_times]
        targets["water_level_mean"] = [1.25, 8.0, -0.5]
        targets["water_level_usable"] = [True, False, True]
        targets["water_level_quality_flag"] = ["COMPLETE", "INCOMPLETE", "COMPLETE"]
        gold = pd.concat([self.raw, targets], ignore_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gold.parquet"
            pq.write_table(pa.Table.from_pandas(gold, preserve_index=False), path)
            source = ParquetSource(path)
            observations = source.read_observations(LOCATION, target_times)
        self.assertEqual(observations[target_times[0].isoformat()], 1.25)
        self.assertIsNone(observations[target_times[1].isoformat()])
        self.assertEqual(observations[target_times[2].isoformat()], -0.5)


if __name__ == "__main__":
    unittest.main()
