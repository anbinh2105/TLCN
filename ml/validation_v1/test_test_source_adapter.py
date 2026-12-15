"""Synthetic parity and boundary checks for the isolated Test feature adapter."""

from copy import deepcopy
import unittest
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml.validation_v1 import test_source_adapter as adapter
from ml.validation_v1 import test_contract

import build_features


CORE = list(adapter.load_core_feature_order())


def synthetic_gold(start: str, periods: int) -> pd.DataFrame:
    times = pd.date_range(start, periods=periods, freq="h")
    i = np.arange(periods, dtype=float)
    days = times.date
    frame = pd.DataFrame({
        "hour_start": times,
        "location_id": "CAN_THO_URBAN_CENTER",
        "water_level_mean": 2.0 + i / 1000,
        "water_level_min": 1.8 + i / 1000,
        "water_level_max": 2.2 + i / 1000,
        "water_level_completeness": 1.0,
        "water_level_obs_count": 6,
        "water_level_quality_flag": "OBSERVED",
        "water_level_usable": True,
        "rainfall_mm": (i % 9) / 3,
        "rainfall_quality_flag": "OBSERVED",
        "rainfall_usable": True,
        "discharge_m3s": 100.0 + np.array([d.toordinal() for d in days]),
        "discharge_quality_flag": "OBSERVED",
        "discharge_source_date": days,
        "discharge_source_temporal_grain": "DAILY",
        "discharge_alignment_method": "DAILY_EXPANDED",
        "discharge_is_hourly_observation": False,
        "discharge_usable": True,
        "temperature_c": 25.0 + (i % 7) / 10,
        "humidity_pct": 80.0 + (i % 5),
        "pressure_hpa": 1000.0 + (i % 11) / 10,
        "wind_speed": 2.0 + (i % 4) / 10,
        "wind_direction": (i % 360),
        "weather_quality_flag": "OBSERVED",
        "weather_usable": True,
        "tide_height_m": 1.0 + (i % 13) / 100,
        "tide_quality_flag": "OBSERVED",
        "tide_is_recovered": False,
        "tide_usable": True,
        "tide_present": True,
        "tide_recovery_method": None,
    })
    return frame


def config_for_validation(start: str, end: str) -> dict:
    experiment, _ = build_features.load_configuration(adapter._PROJECT_ROOT)
    result = deepcopy(experiment)
    result["splitting"]["intervals"]["validation"] = {
        "start_inclusive": start, "end_exclusive": end}
    return result


class TestSourceAdapterTests(unittest.TestCase):
    def test_synthetic_core_features_match_validation_builder_exactly(self):
        raw = synthetic_gold("2024-01-01 00:00:00", 24 * 12)
        start, end = "2024-01-10T00:00:00+07:00", "2024-01-13T00:00:00+07:00"
        gold_contract = build_features.load_configuration(adapter._PROJECT_ROOT)[1]
        experiment = config_for_validation(start, end)
        reference = build_features.build_features(raw, gold_contract=gold_contract,
            experiment_config=experiment, horizons=(1, 3, 6), scope="validation",
            timestamp_mode="local_naive")
        test_core = adapter._build_samples(raw, gold_contract=gold_contract,
            experiment_config=experiment,
            target_start=pd.Timestamp(start), target_end=pd.Timestamp(end),
            horizons=(1, 3, 6), timestamp_mode="local_naive")
        comparable = adapter.SAMPLE_COLUMNS + CORE
        reference = reference.copy()
        reference["split"] = "test"
        pd.testing.assert_frame_equal(
            reference[comparable].reset_index(drop=True),
            test_core[comparable].reset_index(drop=True),
            check_dtype=False)

    def test_test_year_boundary_and_horizon_alignment(self):
        raw = synthetic_gold("2024-12-24 00:00:00", 24 * 12)
        experiment, gold_contract = build_features.load_configuration(adapter._PROJECT_ROOT)
        output = adapter.build_test_samples(raw, gold_contract=gold_contract,
            experiment_config=experiment, core_feature_order=CORE,
            timestamp_mode="local_naive")
        target = pd.to_datetime(output["target_time"])
        self.assertTrue((target >= pd.Timestamp("2025-01-01")).all())
        self.assertTrue((target < pd.Timestamp("2026-01-01")).all())
        self.assertTrue((target == output["forecast_origin"]
                         + pd.to_timedelta(output["horizon_hours"], unit="h")).all())
        self.assertTrue((output["feature_cutoff_time"]
                         == output["forecast_origin"] - pd.Timedelta(hours=1)).all())
        self.assertEqual(list(output.columns), adapter.SAMPLE_COLUMNS + CORE)

    def test_authorized_gold_loader_accepts_parquet_without_row_group_statistics(self):
        import pyarrow.parquet as pq

        experiment, gold_contract = build_features.load_configuration(adapter._PROJECT_ROOT)
        raw = synthetic_gold("2024-12-20 00:00:00", 24 * 20)
        with tempfile.TemporaryDirectory(prefix="tlcn-test-gold-no-stats-") as temp:
            root = Path(temp)
            gold = root / "ml/data/gold/ml_hourly_parquet"
            gold.mkdir(parents=True)
            path = gold / "part.parquet"
            raw.to_parquet(path, index=False, engine="pyarrow", write_statistics=False)
            with pq.ParquetFile(path) as parquet:
                self.assertIsNone(parquet.metadata.row_group(0).column(
                    parquet.schema_arrow.get_field_index("hour_start")).statistics)
            scope_sha = "e" * 64
            grant = test_contract._TestAccessGrant(test_contract.NEW_TEST_RUN_ID,
                test_contract.SELECTION_PAYLOAD_SHA256, scope_sha, os.getpid(),
                test_contract._GRANT_TOKEN)
            with patch.object(adapter.feature_engine, "load_configuration",
                              return_value=(experiment, gold_contract)):
                loaded, roster = adapter.gold_source_loader(root, grant=grant,
                    test_run_id=test_contract.NEW_TEST_RUN_ID,
                    selection_sha256=test_contract.SELECTION_PAYLOAD_SHA256,
                    source_scope_sha256=scope_sha)
            self.assertTrue(roster)
            self.assertTrue(loaded["hour_start"].lt(adapter.TEST_END).all())
            self.assertTrue(loaded["hour_start"].ge(adapter.TEST_START - pd.Timedelta(days=30)).all())
            self.assertEqual(roster[0]["path"], "ml/data/gold/ml_hourly_parquet/part.parquet")

    def test_gold_loader_rejects_forged_grant_before_path_io(self):
        with self.assertRaisesRegex(Exception, "verified Test access grant"):
            adapter.gold_source_loader(Path("Z:/does-not-exist"), grant={"approval": True},
                test_run_id=test_contract.NEW_TEST_RUN_ID,
                selection_sha256=test_contract.SELECTION_PAYLOAD_SHA256,
                source_scope_sha256="f" * 64)

    def test_invalid_core_order_rejected(self):
        raw = synthetic_gold("2024-12-24 00:00:00", 24 * 12)
        experiment, gold_contract = build_features.load_configuration(adapter._PROJECT_ROOT)
        with self.assertRaisesRegex(Exception, "Core feature order"):
            adapter.build_test_samples(raw, gold_contract=gold_contract,
                experiment_config=experiment, core_feature_order=list(reversed(CORE)),
                timestamp_mode="local_naive")

    def test_forged_grant_rejected_before_gold_loader(self):
        touched = []
        payload = {"test_run_id": test_contract.TEST_RUN_ID,
                   "selection_manifest_sha256": test_contract.SELECTION_PAYLOAD_SHA256}
        def forbidden_loader():
            touched.append(True)
            raise AssertionError("Gold I/O happened before authorization")
        experiment, gold_contract = build_features.load_configuration(adapter._PROJECT_ROOT)
        with self.assertRaises(Exception):
            adapter.load_authorized_test_features(grant={"approval": True},
                contract_payload=payload, source_scope_sha256="a" * 64,
                gold_loader=forbidden_loader, gold_contract=gold_contract,
                experiment_config=experiment, core_feature_order=CORE)
        self.assertEqual(touched, [])

    def test_local_session_cannot_change_approved_source_scope(self):
        scope = {"experiment_id": test_contract.EXPERIMENT_ID,
                 "test_run_id": test_contract.TEST_RUN_ID, "split": "test",
                 "target_year": 2025,
                 "selection_manifest_sha256": test_contract.SELECTION_PAYLOAD_SHA256,
                 "source_root": test_contract.TEST_SOURCE_ROOT.as_posix()}
        session = object.__new__(test_contract.LocalTestApprovalSession)
        session._token = test_contract._SESSION_TOKEN
        session._pid = os.getpid()
        session._closed = False
        session._root = adapter._PROJECT_ROOT
        session._scope = scope
        session._scope_sha256 = test_contract.digest(scope)
        with self.assertRaisesRegex(Exception, "scope mismatch"):
            session.grant(run_id=test_contract.TEST_RUN_ID,
                selection_sha256=test_contract.SELECTION_PAYLOAD_SHA256,
                source_scope_sha256="a" * 64)


if __name__ == "__main__":
    unittest.main()
