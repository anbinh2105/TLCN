"""Small synthetic checks for Train-only analysis; no Gold or real Test reads."""
import copy
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("tlcn_train_feature_analysis", ROOT / "ml/reports/feature_selection/generate_artifacts.py")
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def fake_dataset(path):
    definitions, names, _ = analysis.builder._make_feature_metadata()
    targets = [datetime(2020, 12, 31, 23, tzinfo=timezone.utc)]
    targets += [datetime(y, 1, 1, tzinfo=timezone.utc) for y in [2021, 2022, 2023, 2024, 2025]]
    rows = []
    for h in analysis.HORIZONS:
        for target in targets + [datetime(2021, 1, 1, 1, tzinfo=timezone.utc)]:
            invalid = target == datetime(2021, 1, 1, 1, tzinfo=timezone.utc)
            origin = target - timedelta(hours=h)
            bad = target.year not in [2021, 2022, 2023] or invalid
            row = {n: 999999.0 if bad else float(target.year-2020) for n in names}
            row.update(location_id=analysis.builder.EXPECTED_LOCATION, experiment_id=analysis.builder.EXPERIMENT_ID,
                       forecast_origin=origin, feature_cutoff_time=origin-timedelta(hours=1), horizon_hours=h,
                       target_time=target, target_water_level=None if invalid else float(target.year-2020),
                       target_usable=not invalid, target_is_valid=not invalid)
            def record(time):
                return {"source_time": target+timedelta(hours=1) if bad else time,
                        "quality_flag": "RECOVERED" if target.year==2021 else "OBSERVED",
                        "is_recovered": target.year==2021, "recovery_method": "fixture" if target.year==2021 else None,
                        "value_valid": True, "usable": True, "present": True}
            for lag in analysis.builder.LAGS_HOURS:
                row[f"tide_lag_{lag}h_provenance"] = record(origin-timedelta(hours=lag))
            for w in analysis.builder.ROLLING_HOURS:
                row[f"tide_roll_{w}h_provenance"] = [record(origin-timedelta(hours=k)) for k in range(w, 0, -1)]
            for days in analysis.builder.DISCHARGE_LAGS_DAYS:
                row[f"discharge_lag_{days}d_source_date"] = origin.date()-timedelta(days=days)
                row[f"discharge_lag_{days}d_source_age_days"] = days
            rows.append(row)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path / "part-00000.parquet")
    (path / "_candidate_schema.json").write_text(json.dumps({"experiment_id": analysis.builder.EXPERIMENT_ID,
        "timestamp_representation": analysis.WALL_CLOCK_REPRESENTATION, "test_features_exported": False,
        "candidate_columns": names}), encoding="utf-8")
    (path / "_export_validation.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
    return table


class TrainFeatureAnalysisTests(unittest.TestCase):
    def test_filter_uses_target_business_clock_without_double_shift(self):
        array = pa.array([datetime(2020, 12, 31, 23, tzinfo=timezone.utc), datetime(2021, 1, 1, tzinfo=timezone.utc),
                          datetime(2023, 12, 31, 23, tzinfo=timezone.utc), datetime(2024, 1, 1, tzinfo=timezone.utc)],
                         type=pa.timestamp("us", tz="UTC"))
        self.assertEqual(analysis.train_mask(analysis.wall_time(array), np.array([1, 3, 6, 1])).tolist(), [False, True, True, False])

    def test_reader_excludes_invalid_targets_validation_test_before_analysis(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-train-analysis-") as temp:
            path = Path(temp)
            fake_dataset(path)
            data, names, definitions, schema, roles, counts, _ = analysis.load_train(ROOT, path)
            self.assertEqual(len(names), len(definitions))
            self.assertEqual(sum(v=="candidate_predictor" for v in roles.values()), len(names))
            self.assertTrue(all(roles[n] != "candidate_predictor" for n in ["target_time", "target_water_level", "target_usable", "experiment_id"]))
            for h in analysis.HORIZONS:
                self.assertEqual(len(data[h]), 3)
                self.assertEqual(counts[h]["candidate_train_rows"], 4)
                self.assertEqual(set(data[h].target_time.dt.year), {2021, 2022, 2023})
                self.assertLess(data[h][names].to_numpy().max(), 999999)
                self.assertEqual(data[h]["_lineage_tide_lag_1h"].tolist(), [1, 0, 0])
                self.assertEqual(data[h]["_lineage_tide_roll_24h"].tolist(), [1, 0, 0])

    def test_conflicting_timestamp_schema_is_blocked(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-train-analysis-") as temp:
            path = Path(temp)
            table = fake_dataset(path)
            index = table.schema.get_field_index("target_time")
            table = table.set_column(index, "target_time", pc.cast(table["target_time"], pa.timestamp("us", tz="Asia/Ho_Chi_Minh")))
            pq.write_table(table, path / "part-00000.parquet")
            with self.assertRaisesRegex(ValueError, "timestamp schema"):
                analysis.load_train(ROOT, path)

    def test_association_uses_only_finite_pairs_and_reports_n(self):
        n, r, rho = analysis.finite_association([1,2,3,np.nan,np.inf], [3,2,1,9,9])
        self.assertEqual(n, 3)
        self.assertAlmostEqual(r, -1)
        self.assertAlmostEqual(rho, -1)
        n, r, rho = analysis.finite_association([1,1,1], [2,3,4])
        self.assertEqual(n, 3)
        self.assertTrue(np.isnan(r) and np.isnan(rho))

    def test_pairwise_redundancy_handles_missing_and_excludes_constants(self):
        frame = pd.DataFrame({"a": [1.,2.,3.,np.nan,5.], "b": [2.,4.,6.,8.,np.nan], "c": [1.]*5})
        definitions = {n: {"source": n, "group": "water_level"} for n in frame}
        pairs = analysis.redundancy({1: frame}, list(frame), definitions)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.iloc[0].n_pairs, 3)
        self.assertAlmostEqual(pairs.iloc[0].pearson_r, 1)
        self.assertNotIn("c", pairs.feature_a.tolist()+pairs.feature_b.tolist())

    def test_roles_reject_target_or_provenance_predictors(self):
        for name in ["target_water_level", "forecast_origin", "tide_lag_1h_provenance"]:
            with self.assertRaises(ValueError):
                analysis.column_roles([name], [name])

    def test_proposal_is_nested_candidates_and_no_official_order(self):
        definitions, names, _ = analysis.builder._make_feature_metadata()
        stats = pd.DataFrame([{"feature": n, "period": "train_all", "horizon_hours": h,
                               "all_null": False, "constant_nonnull": False, "finite_n": 20,
                               "missing_pct": 0., "pearson_r": .1} for n in names for h in analysis.HORIZONS])
        pairs = pd.DataFrame(columns=["feature_a","feature_b"])
        proposal = analysis.propose_feature_sets(stats, pairs, names, definitions)
        selected = proposal["sets"]
        self.assertTrue(set(selected["minimal"]) < set(selected["core"]) < set(selected["extended"]))
        self.assertIsNone(proposal["official_feature_order"])
        broken = copy.deepcopy(selected)
        broken["core"].append("target_water_level")
        with self.assertRaises(ValueError):
            analysis.validate_proposal(broken, names, definitions, stats)

    def test_risky_unverified_wind_units_not_default_proposal_inputs(self):
        definitions, names, _ = analysis.builder._make_feature_metadata()
        self.assertEqual(analysis.feature_risks("wind_speed_lag_1h", definitions["wind_speed_lag_1h"])[0], "review_before_selection")
        self.assertEqual(analysis.feature_risks("tide_lag_1h", definitions["tide_lag_1h"])[0], "conditional_hindcast")


if __name__ == "__main__":
    unittest.main()
