"""Small synthetic fixtures only; never read repository Gold or Test records."""
from __future__ import annotations

import tempfile
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml/src"))
import audit_gold as audit


TZ = "Asia/Ho_Chi_Minh"


def contracts():
    return ({"time": {"timezone": TZ, "start": "2021-01-01 00:00:00",
                      "end": "2021-01-02 23:00:00"}},
            {"time": {"timezone_for_interpretation": TZ}})


def settings(start="2021-01-01", end="2021-01-03"):
    gold, ml = contracts()
    return {"start": pd.Timestamp(start, tz=TZ), "end": pd.Timestamp(end, tz=TZ),
            "history_start": pd.Timestamp(start, tz=TZ) - pd.Timedelta(hours=198),
            "timezone": TZ, "location_id": "fixture", "horizons": [1, 3, 6],
            "experiment_id": "fixture", "scope": "train-validation",
            "gold_contract": gold, "ml_contract": ml,
            "config": {"time": {"timestamp_interpretation":
                "notebook_01_gold_contract_convention_selected_for_experiment"},
                "features": {"discharge": {"availability_rule": "prior_local_day"}}}}


def table(times):
    times = pd.DatetimeIndex(times)
    if times.tz is None:
        times = times.tz_localize(TZ)
    n = len(times)
    data = {"hour_start": pa.array(times.tz_convert("UTC")),
            "location_id": pa.array(["fixture"] * n)}
    for source, values in audit.SOURCE_VALUES.items():
        for name in values:
            data[name] = pa.array([1.0] * n, type=pa.float64())
        data[source + "_present"] = pa.array([True] * n)
        data[source + "_usable"] = pa.array([True] * n)
        data[source + "_quality_flag"] = pa.array(["OBSERVED"] * n)
    data["tide_is_recovered"] = pa.array([False] * n)
    data["tide_recovery_method"] = pa.array([None] * n, type=pa.string())
    data["discharge_source_date"] = pa.array(times.date, type=pa.date32())
    data["discharge_source_temporal_grain"] = pa.array(["DAILY"] * n)
    data["discharge_alignment_method"] = pa.array(["DAILY_EXPANDED"] * n)
    data["discharge_is_hourly_observation"] = pa.array([False] * n)
    return pa.table(data)


def replace(t, column, values, typ=None):
    arr = pa.array(values, type=typ or t.schema.field(column).type, from_pandas=False)
    return t.set_column(t.schema.get_field_index(column), column, arr)


class GoldAuditTests(unittest.TestCase):
    def test_aware_utc_year_boundary(self):
        gold, ml = contracts()
        mode = audit.resolve_timestamp_mode(pa.timestamp("us", tz="UTC"), gold, ml)
        values = pd.DatetimeIndex(["2020-12-31T16:00:00Z", "2020-12-31T17:00:00Z"])
        result = audit.normalize_timestamps(values, mode, TZ)
        self.assertEqual(result.year.tolist(), [2020, 2021])
        self.assertEqual(result.hour.tolist(), [23, 0])
        self.assertEqual(values.hour.tolist(), [16, 17])  # Original values unchanged.

    def test_already_normalized_aware_local_no_double_shift(self):
        values = pd.date_range("2021-01-01", periods=2, freq="h", tz=TZ)
        result = audit.normalize_timestamps(values, {"mode": "utc_naive"}, TZ)
        self.assertTrue(result.equals(values))

    def test_explicit_local_naive_contract_no_shift(self):
        gold, ml = contracts()
        ml["time"]["parquet_naive_timezone"] = TZ
        mode = audit.resolve_timestamp_mode(pa.timestamp("ns"), gold, ml)
        result = audit.normalize_timestamps(["2021-01-01 00:00:00"], mode, TZ)
        self.assertEqual(result[0].hour, 0)

    def test_naive_without_evidence_is_blocked(self):
        gold, ml = contracts()
        with self.assertRaises(audit.AuditBlocked):
            audit.resolve_timestamp_mode(pa.timestamp("ns"), gold, ml)

    def test_contract_endpoint_interpretation_utc_and_local(self):
        gold, ml = contracts()
        policy = "notebook_01_gold_contract_convention_selected_for_experiment"
        local = (pd.Timestamp("2021-01-01"), pd.Timestamp("2021-01-02 23:00"))
        utc = tuple(t - pd.Timedelta(hours=7) for t in local)
        self.assertEqual(audit.resolve_timestamp_mode(pa.timestamp("ns"), gold, ml, local, policy)["mode"], "local_naive")
        self.assertEqual(audit.resolve_timestamp_mode(pa.timestamp("ns"), gold, ml, utc, policy)["mode"], "utc_naive")

    def test_conflicting_contract_timezone_blocked(self):
        gold, ml = contracts()
        ml["time"]["timezone_for_interpretation"] = "UTC"
        with self.assertRaises(audit.AuditBlocked):
            audit.resolve_timestamp_mode(pa.timestamp("us", tz="UTC"), gold, ml)

    def test_null_nan_infinity_are_distinct(self):
        values = pa.chunked_array([pa.array([None, float("nan"), float("inf"), -float("inf"), 2.0], from_pandas=False)])
        profile = audit.numeric_profile(values.to_pandas(), values.is_null().to_numpy())
        self.assertEqual(profile, {"null_in_gold": 1, "nan_or_non_numeric_in_gold": 1,
                                  "positive_infinity": 1, "negative_infinity": 1, "finite": 1})

    def test_target_requires_usable_and_finite(self):
        f = pd.DataFrame({"water_level_mean": [1.0, 2.0, np.nan, np.inf],
                          "water_level_usable": [True, False, True, True]})
        self.assertEqual(audit.source_valid(f, "water_level").tolist(), [True, False, False, False])

    def test_tide_accepts_recovered_but_not_unusable_or_nonfinite(self):
        f = pd.DataFrame({"tide_height_m": [1.2, 1.8, 2.0, np.inf, 2.0],
                          "tide_usable": [True, True, False, True, True],
                          "tide_quality_flag": ["OBSERVED", "RECOVERED", "RECOVERED", "OBSERVED", "INVALID"]})
        self.assertEqual(audit.source_valid(f, "tide").tolist(), [True, True, False, False, False])

    def test_missing_run_lengths_include_missing_clock_slots(self):
        s = pd.Series([True, False, False, True, False],
                      index=pd.date_range("2021-01-01", periods=5, freq="h", tz=TZ))
        runs = audit.invalid_runs(s)
        self.assertEqual([r["hours"] for r in runs], [2, 1])

    def test_quality_windows_align_target_minus_horizon_minus_one(self):
        t = table(pd.date_range("2020-12-30", "2021-01-02 23:00", freq="h", tz=TZ))
        mode = {"mode": "aware"}
        result = audit.summarize_quality(t, settings(), mode)
        self.assertEqual(result["yearly"][0]["target_valid"], 48)
        self.assertEqual([w["all24_water_level_valid"] for w in result["strict24_history_quality_only"]], [48, 48, 48])
        # Removing one source observation affects history and target separately.
        values = t["water_level_mean"].to_pylist()
        origin = pd.Timestamp("2021-01-01 00:00", tz=TZ)
        times = pd.DatetimeIndex(t["hour_start"].to_pandas()).tz_convert(TZ)
        values[times.get_loc(origin - pd.Timedelta(hours=1))] = None
        result = audit.summarize_quality(replace(t, "water_level_mean", values), settings(), mode)
        self.assertEqual(result["yearly"][0]["target_valid"], 48)
        self.assertTrue(all(w["all24_water_level_valid"] < 48 for w in result["strict24_history_quality_only"]))

    def test_recovery_metadata_inconsistency_is_reported(self):
        t = table(pd.date_range("2021-01-01", periods=2, freq="h", tz=TZ))
        t = replace(t, "tide_quality_flag", ["RECOVERED", "OBSERVED"])
        result = audit.summarize_quality(t, settings(end="2021-01-01 02:00"), {"mode": "aware"})
        q = result["yearly"][0]["sources"]["tide"]
        self.assertEqual(q["recovered_flag_mismatch"], 1)
        self.assertEqual(q["recovered_without_method"], 1)
        self.assertEqual(result["status"], "REVIEW")

    def test_mixed_validation_test_rowgroup_is_not_decoded(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-audit-fixture-") as temp:
            p = Path(temp) / "mixed.parquet"
            pq.write_table(table(pd.DatetimeIndex(["2024-12-31 23:00", "2025-01-01 00:00"]).tz_localize(TZ)), p)
            s = settings(end="2025-01-01")
            with patch.object(audit, "read_safe_groups") as decode:
                with self.assertRaisesRegex(audit.AuditBlocked, "crosses permitted interval"):
                    audit.inspect_and_plan([p], s, {})
            decode.assert_not_called()

    def test_int96_without_timestamp_bounds_is_blocked(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-audit-fixture-") as temp:
            p = Path(temp) / "int96.parquet"
            pq.write_table(table(pd.date_range("2021-01-01", periods=2, freq="h", tz=TZ)), p,
                           use_deprecated_int96_timestamps=True)
            evidence = {}
            with self.assertRaisesRegex(audit.AuditBlocked, "cannot prove"):
                audit.inspect_and_plan([p], settings(), evidence)
            self.assertFalse(evidence["parquet_metadata"][0]["row_groups"][0]["timestamp_bounds_available"])

    def test_run_does_not_decode_any_group_when_later_group_crosses_test(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-audit-fixture-") as temp:
            root = Path(temp)
            p = root / "mixed.parquet"
            times = pd.DatetimeIndex(["2021-01-01 00:00", "2021-01-01 01:00",
                                     "2024-12-31 23:00", "2025-01-01 00:00"]).tz_localize(TZ)
            pq.write_table(table(times), p, row_group_size=2)
            with patch.object(audit, "load_settings", return_value=settings(end="2025-01-01")), \
                    patch.object(audit, "read_safe_groups") as decode:
                result, output = audit.run_audit(root, input_path=p, mixed_source_audit=False)
            decode.assert_not_called()
            self.assertEqual(result["status"], "BLOCKED")
            self.assertEqual(result["decoded_row_groups"], [])
            self.assertTrue(result["gold_hash_unchanged"])
            self.assertTrue((output / "audit_report.json").is_file())
            self.assertNotIn("quality", result)

    def test_existing_report_is_not_overwritten(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-audit-fixture-") as temp:
            root = Path(temp)
            output = root / "ml/outputs/audit/old_report"
            output.mkdir(parents=True)
            sentinel = output / "audit_report.json"
            sentinel.write_text("old evidence", encoding="utf-8")
            with self.assertRaisesRegex(audit.AuditBlocked, "overwrite"):
                audit.write_outputs({"experiment_id": "fixture"}, root, output)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "old evidence")

    def test_fully_safe_rowgroup_can_be_read(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-audit-fixture-") as temp:
            p = Path(temp) / "safe.parquet"
            pq.write_table(table(pd.date_range("2021-01-01", periods=2, freq="h", tz=TZ)), p)
            evidence = {"decoded_row_groups": []}
            plan = audit.inspect_and_plan([p], settings(), evidence)
            actual = audit.read_safe_groups(plan, evidence)
            self.assertEqual(actual.num_rows, 2)
            self.assertEqual(len(evidence["decoded_row_groups"]), 1)

    def test_scope_test_rejected_before_config_read(self):
        with patch.object(audit, "read_yaml") as read:
            with self.assertRaises(audit.AuditBlocked):
                audit.load_settings(Path("unused"), "test")
        read.assert_not_called()

    def test_load_settings_default_scan_ends_at_test_boundary(self):
        cfg = {"schema_version": 2, "experiment_id": "fixture", "experiments": {"fixture": {}},
               "time": {"business_timezone": TZ},
               "data_checks": {"gold_contract": "gold.yaml", "ml_source_contract": "ml.yaml"},
               "problem": {"location_id": "fixture", "horizons_hours": [1, 3, 6]},
               "features": {"existing_candidate_grid": {"hourly_lag_hours": [1, 72],
                   "rolling_window_hours": [24], "discharge_lag_days": [1, 7]}},
               "splitting": {"intervals": {
                   "train": {"start_inclusive": "2021-01-01T00:00:00+07:00", "end_exclusive": "2024-01-01T00:00:00+07:00"},
                   "validation": {"start_inclusive": "2024-01-01T00:00:00+07:00", "end_exclusive": "2025-01-01T00:00:00+07:00"},
                   "test": {"start_inclusive": "2025-01-01T00:00:00+07:00", "end_exclusive": "2026-01-01T00:00:00+07:00"}}}}
        gold, ml = contracts()
        with patch.object(audit, "read_yaml", side_effect=[cfg, gold, ml]):
            s = audit.load_settings(Path("fixture"), "train-validation")
        self.assertEqual(s["end"], pd.Timestamp("2025-01-01", tz=TZ))
        self.assertEqual(s["start"].year, 2021)
        self.assertLess(s["history_start"], s["start"])

    def test_authorized_mixed_scan_does_not_require_footer_bounds(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-audit-fixture-") as temp:
            p = Path(temp) / "mixed.parquet"
            pq.write_table(table(pd.DatetimeIndex(["2021-01-01", "2025-01-01"]).tz_localize(TZ)),
                           p, use_deprecated_int96_timestamps=True)
            evidence = {"legacy_timezone_evidence": {"mode": "utc_naive", "basis": "fixture"}}
            plan = audit.inspect_and_plan([p], settings(), evidence, mixed_source_audit=True)
            self.assertEqual(len(plan), 1)
            self.assertFalse(evidence["parquet_metadata"][0]["row_groups"][0]["timestamp_bounds_available"])
            self.assertEqual(evidence["timestamp_interpretation"]["mode"], "utc_naive")

    def test_legacy_evidence_verified_from_saved_notebook_and_builder(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-audit-fixture-") as temp:
            root = Path(temp)
            notebook = root / "ml/notebooks/01_eda_visualization.ipynb"
            builder = root / "ml/src/build_features.py"
            notebook.parent.mkdir(parents=True)
            builder.parent.mkdir(parents=True)
            code = 'utc_candidate = raw_hour_start.dt.tz_localize("UTC").dt.tz_convert(BUSINESS_TZ)'
            saved = "Timezone interpretation: INT96 values matched contract after one UTC-to-business-time conversion."
            notebook.write_text(json.dumps({"cells": [{"source": [code], "outputs": [{"text": [saved]}]}]}), encoding="utf-8")
            builder.write_text(code, encoding="utf-8")
            self.assertEqual(audit.legacy_timezone_evidence(root, settings())["mode"], "utc_naive")
            notebook.write_text(json.dumps({"cells": []}), encoding="utf-8")
            with self.assertRaisesRegex(audit.AuditBlocked, "evidence"):
                audit.legacy_timezone_evidence(root, settings())

    def test_evidence_cannot_override_conflicting_explicit_storage_contract(self):
        gold, ml = contracts()
        ml["time"]["parquet_naive_timezone"] = TZ
        with self.assertRaisesRegex(audit.AuditBlocked, "contradicts"):
            audit.resolve_timestamp_mode(pa.timestamp("ns"), gold, ml,
                                         verified_evidence={"mode": "utc_naive"})

    def test_source_anchor_conflict_blocks_without_switching_timezone(self):
        t = table(pd.date_range("2021-01-01 01:00", periods=2, freq="h", tz=TZ))
        with self.assertRaisesRegex(audit.AuditBlocked, "anchor"):
            audit.restrict_analysis_scope(t, settings(), {"mode": "aware"})

    def test_business_year_filter_precedes_all_quality_analysis(self):
        times = pd.DatetimeIndex(["2021-01-01", "2024-12-31 23:00", "2025-01-01"]).tz_localize(TZ)
        t = table(times)
        # Unrelated location, duplicate, invalid values and flags in Test must
        # neither trigger quality findings nor appear in any output.
        t = replace(t, "location_id", ["fixture", "fixture", "TEST_POISON"])
        t = replace(t, "water_level_mean", [1.0, 2.0, float("inf")])
        t = replace(t, "tide_quality_flag", ["OBSERVED", "OBSERVED", "TEST_POISON"])
        s = settings(start="2024-12-31", end="2025-01-01")
        filtered, local = audit.restrict_analysis_scope(t, s, {"mode": "aware"})
        q = audit.summarize_quality(filtered, s, {"mode": "aware"}, local)
        self.assertEqual(local.year.tolist(), [2024])
        self.assertEqual(q["yearly"][0]["target_valid"], 1)
        self.assertNotIn("TEST_POISON", json.dumps(q))
        mutated = replace(t, "water_level_mean", [1.0, 2.0, -999999.0])
        filtered2, local2 = audit.restrict_analysis_scope(mutated, s, {"mode": "aware"})
        self.assertEqual(q, audit.summarize_quality(filtered2, s, {"mode": "aware"}, local2))

    def test_summary_rejects_unfiltered_test_even_if_caller_forgets_filter(self):
        t = table(pd.DatetimeIndex(["2021-01-01", "2025-01-01"]).tz_localize(TZ))
        with self.assertRaisesRegex(audit.AuditBlocked, "permitted"):
            audit.summarize_quality(t, settings(end="2025-01-01"), {"mode": "aware"})

    def test_physical_order_is_advisory_and_does_not_change_history_counts(self):
        t = table(pd.date_range("2020-12-30", "2021-01-02 23:00", freq="h", tz=TZ))
        original = audit.summarize_quality(t, settings(), {"mode": "aware"})
        shuffled = t.take(pa.array(list(range(t.num_rows - 1, -1, -1))))
        result = audit.summarize_quality(shuffled, settings(), {"mode": "aware"})
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["quality_warnings"])
        self.assertEqual(result["strict24_history_quality_only"], original["strict24_history_quality_only"])
        self.assertEqual(result["yearly"], original["yearly"])

    def test_mixed_int96_audit_exports_only_permitted_statistics(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-audit-fixture-") as temp:
            root = Path(temp)
            p = root / "mixed.parquet"
            t = table(pd.DatetimeIndex(["2021-01-01", "2024-12-31 23:00", "2025-01-01"]).tz_localize(TZ))
            t = replace(t, "tide_recovery_method", [None, None, "TEST_POISON"])
            pq.write_table(t, p, use_deprecated_int96_timestamps=True)
            s = settings(start="2024-12-31", end="2025-01-01")
            evidence = {"mode": "utc_naive", "basis": "fixture"}
            with patch.object(audit, "load_settings", return_value=s), \
                    patch.object(audit, "legacy_timezone_evidence", return_value=evidence):
                result, output = audit.run_audit(root, input_path=p)
            self.assertEqual([x["year"] for x in result["quality"]["yearly"]], [2024])
            self.assertEqual(result["quality"]["yearly"][0]["target_valid"], 1)
            self.assertEqual(len(result["decoded_row_groups"]), 1)
            self.assertTrue(result["gold_hash_unchanged"])
            self.assertFalse(result["test_use_policy"]["record_export"])
            for path in output.iterdir():
                self.assertNotIn("TEST_POISON", path.read_text(encoding="utf-8"))
                self.assertNotEqual(path.suffix, ".parquet")


if __name__ == "__main__":
    unittest.main()
