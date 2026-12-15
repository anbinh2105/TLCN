"""Step 9B.2: synthetic temporal contracts only; no TLCN Parquet scans."""
import copy
from contextlib import contextmanager, redirect_stderr
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ml/src"), str(ROOT / "test")]
import train_models as t
import evaluate_models as e
import preprocessing as p
from test_ml_preprocessing import scaffold
from test_ml_dataset_splitter import record


class TemporalProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="tlcn-9b2-synthetic-")
        cls.root = Path(cls.temp.name)
        scaffold(cls.root)
        (cls.root / "ml/config/tabular_protocol.yaml").write_bytes((ROOT / "ml/config/tabular_protocol.yaml").read_bytes())
        cls.protocol = t.load_tabular_protocol(cls.root)
        cls.official_hashes = {str(f): t.sha(f) for f in (ROOT / "ml/models/preprocessing").rglob("state.json")}

    @classmethod
    def tearDownClass(cls):
        assert cls.official_hashes == {f: t.sha(f) for f in cls.official_hashes}
        cls.temp.cleanup()

    def fixture(self, h=1):
        c = p.resolve_preprocessing_contract(self.root, feature_set="extended", horizon=h)
        times = (["2021-01-01 00:00", "2021-01-02 00:00"]
                 + [f"2021-12-31 {hour:02}:00" for hour in range(17, 24)]
                 + ["2022-01-01 00:00", "2022-06-01 00:00"]
                 + [f"2022-12-31 {hour:02}:00" for hour in range(17, 24)]
                 + ["2023-01-01 00:00", "2023-06-01 00:00"])
        rows = []
        for i, date in enumerate(times):
            row = record(date, h)
            row.update(split="train", target_water_level=float(i+2))
            for j, name in enumerate(c.split_manifest["feature_sets"]["extended"]):
                row[name] = float(i+j+1)
            if date.startswith("2021-01-01"):
                row["wl_mean_lag_1h"] = None
            if date.startswith("2022-01-01"):
                row["wl_mean_lag_3h"] = None
            rows.append(row)
        frame = pd.DataFrame(rows)[list(c.columns)]
        for name in ("forecast_origin", "target_time", "feature_cutoff_time"):
            frame[name] = frame[name].dt.tz_localize(None).astype("datetime64[ns]")
        c.split_manifest["datasets"][f"{p.EXPERIMENT_ID}/train/horizon_{h}h"]["rows"] = len(frame)
        return c, frame

    @contextmanager
    def state(self, fold="fold_1", fs="minimal", h=1):
        c, frame = self.fixture(h)
        # Mock only the physical trust boundary around a tiny synthetic frame.
        # Production authenticate_cv_train still calls the unmodified pinned guard.
        source = t.CVTrainSource(c, frame, t._frame_digest(frame), t._CV_TRAIN_PROOF)
        with patch.object(p, "_require_published_manifest"), patch.object(p, "verify_split_integrity"):
            yield t.FoldPreprocessing(source, self.protocol, fold, fs)

    def candidate(self, algorithm="svr", fs="minimal", h=1, position=0):
        return t.protocol_spec(self.protocol, algorithm, self.protocol["algorithms"][algorithm]["candidates"][position]["id"], fs, h)

    @contextmanager
    def projected_source_fixture(self, fs="minimal"):
        extended, wide = self.fixture()
        contract = replace(extended, feature_set=fs, feature_names=tuple(extended.split_manifest["feature_sets"][fs]))
        narrow = wide[t.projected_columns(contract)].copy()
        spark = MagicMock(); spark.conf.get.return_value = "UTC"
        spark.read.parquet.return_value.select.return_value.toPandas.return_value = narrow
        path = p.preprocessing_split_path(contract, "train")
        with patch.object(p, "resolve_preprocessing_contract", return_value=contract), \
             patch.object(p, "_require_published_manifest"), patch.object(p, "_require_row_preflight"), \
             patch.object(p, "verify_split_integrity", return_value=path):
            source = t.authenticate_projected_cv_train(spark, self.root, fs, 1, preflight="synthetic_receipt")
            yield source, wide, spark

    def results(self, algorithm="svr"):
        result = []
        for i, panel in enumerate(self.protocol["algorithms"][algorithm]["candidates"]):
            for j, fold in enumerate(self.protocol["folds"]):
                result.append(dict(candidate_id=panel["id"], fold_id=fold["id"], status="success",
                                   identity=self.candidate(algorithm, position=i).identity,
                                   metrics=dict(rmse=1.0+i+j/10, mae=0.8+i, r2=0.1, coverage=1.0,
                                                n_evaluated=10+j, n_eligible=10+j, cohort_digest=str(j)*64)))
        return result

    def test_finite_panel_and_fit_budget(self):
        self.assertEqual(len(t.model_matrix()), 36)
        self.assertEqual(sum(len(v["candidates"]) for v in self.protocol["algorithms"].values())*3*3*2, 144)
        for a in t.ALGORITHMS:
            for fs in p.FEATURE_SETS:
                for h in t.HORIZONS:
                    for i in range(2): self.candidate(a, fs, h, i).validate()
        self.assertEqual(self.protocol["pilot"]["estimator_fits"], 8)

    def test_candidate_constructors_cpu_and_no_internal_validation(self):
        module = types.ModuleType("xgboost"); module.XGBRegressor = MagicMock()
        with patch.dict(sys.modules, {"xgboost": module}):
            t.make_estimator(self.candidate("xgboost"))
        params = module.XGBRegressor.call_args.kwargs
        self.assertEqual((params["device"], params["n_jobs"], params["tree_method"]), ("cpu", 2, "hist"))
        self.assertEqual(params["random_state"], 42); self.assertNotIn("eval_set", params)
        mlp = t.make_estimator(self.candidate("mlp"))
        self.assertFalse(mlp.early_stopping); self.assertFalse(mlp.shuffle); self.assertEqual(mlp.random_state, 42)
        svr = t.make_estimator(self.candidate())
        self.assertEqual(svr.cache_size, 256); self.assertEqual(svr.max_iter, 100000)

    def test_fold_one_2021_to_2022(self):
        c, frame = self.fixture()
        fold = t.temporal_fold(frame, c, self.protocol, "fold_1")
        self.assertEqual(set(fold["fit"].target_time.dt.year), {2021})
        self.assertEqual(set(fold["tune"].target_time.dt.year), {2022})

    def test_fold_two_expands_2021_2022_to_2023(self):
        c, frame = self.fixture()
        fold = t.temporal_fold(frame, c, self.protocol, "fold_2")
        self.assertEqual(set(fold["fit"].target_time.dt.year), {2021, 2022})
        self.assertEqual(set(fold["tune"].target_time.dt.year), {2023})

    def test_horizon_purge_preserves_tune_earliest_origin_availability(self):
        for h in t.HORIZONS:
            c, frame = self.fixture(h)
            for name in ("fold_1", "fold_2"):
                fold = t.temporal_fold(frame, c, self.protocol, name)
                self.assertEqual(len(fold["purged"]), h)
                self.assertLessEqual(fold["fit"].target_time.max(), fold["tune"].feature_cutoff_time.min())
                self.assertTrue(fold["fit"].merge(fold["tune"], on=p.KEYS).empty)

    def test_no_shuffle_physical_order_independence(self):
        c, frame = self.fixture()
        one = t.temporal_fold(frame, c, self.protocol, "fold_1")
        two = t.temporal_fold(frame.sample(frac=1, random_state=9), c, self.protocol, "fold_1")
        pd.testing.assert_frame_equal(one["fit"], two["fit"])
        pd.testing.assert_frame_equal(one["tune"], two["tune"])
        self.assertEqual(one["cohort_digest"], two["cohort_digest"])

    def test_validation_test_and_invalid_targets_rejected(self):
        for year in (2024, 2025):
            c, frame = self.fixture()
            row = record(f"{year}-01-01 00:00")
            row["split"] = "train"
            extra = pd.DataFrame([row])[list(c.columns)]
            for name in ("forecast_origin", "target_time", "feature_cutoff_time"):
                extra[name] = extra[name].dt.tz_localize(None)
            with self.assertRaises(ValueError):
                t.temporal_fold(pd.concat([frame, extra], ignore_index=True), c, self.protocol, "fold_1")
        for col, value in [("target_usable", False), ("target_is_valid", False), ("target_water_level", np.nan)]:
            c, frame = self.fixture(); frame.loc[0, col] = value
            with self.assertRaises(ValueError): t.temporal_fold(frame, c, self.protocol, "fold_1")

    def test_duplicate_alignment_and_null_clock_rejected(self):
        c, frame = self.fixture()
        with self.assertRaises(ValueError): t.temporal_fold(pd.concat([frame, frame.iloc[:1]], ignore_index=True), c, self.protocol, "fold_1")
        for value in (pd.NaT, pd.Timestamp("2021-01-01 02:00")):
            bad = frame.copy(); bad.loc[0, "feature_cutoff_time"] = value
            with self.assertRaises(ValueError): t.temporal_fold(bad, c, self.protocol, "fold_1")

    def test_fold_train_medians_indicators_not_full_train_or_tune(self):
        with self.state() as state:
            self.assertEqual(state.engine.indicator_feature_names_, ["wl_mean_lag_1h"])
            names = state.names
            expected = np.nanmedian(p._pandas_matrix(state.fold["fit"], names), axis=0)
            np.testing.assert_array_equal(state.engine.imputer.statistics_, expected)
            self.assertEqual(len(state.engine.feature_order_), 10)
        with self.state("fold_2") as state:
            self.assertEqual(state.engine.indicator_feature_names_, ["wl_mean_lag_1h", "wl_mean_lag_3h"])
            self.assertEqual(len(state.engine.feature_order_), 11)

    def test_tune_only_missing_imputed_without_refit_or_new_indicator(self):
        with self.state() as state:
            before = state.engine.imputer.statistics_.copy()
            with patch.object(state.engine, "fit", side_effect=AssertionError("refit")):
                meta, values = state.transform(self.candidate(), partition="tune")
            self.assertEqual(len(values), len(state.fold["tune"]))
            self.assertEqual(values.shape[1], 10)
            self.assertTrue(np.isfinite(values).all())
            np.testing.assert_array_equal(before, state.engine.imputer.statistics_)
            pd.testing.assert_frame_equal(meta, state.fold["tune"][p.SAMPLE_COLUMNS])

    def test_same_fold_cohort_across_all_three_sets(self):
        keys = None
        for fs in p.FEATURE_SETS:
            with self.state(fs=fs) as state:
                actual, values = state.transform(self.candidate(fs=fs), partition="tune")
                if keys is None: keys = actual
                pd.testing.assert_frame_equal(keys, actual)
                self.assertEqual(len(values), len(keys))

    def test_pilot_results_excluded_from_hyperparameter_selection(self):
        with self.state() as original:
            state = t.FoldPreprocessing(original.source, self.protocol, "fold_1", "minimal", pilot=True)
            self.assertTrue(state.pilot)
            self.assertLessEqual(len(state.fold["fit"]), 2048)
            self.assertLessEqual(len(state.fold["tune"]), 1024)
            with self.assertRaises(ValueError): t.FoldPreprocessing(original.source, self.protocol, "fold_2", "minimal", pilot=True)
        result = self.results(); result[0]["metrics"]["pilot"] = True
        with self.assertRaises(ValueError): t.select_cv_candidate(self.protocol, "svr", "minimal", 1, result)

    def test_real_svr_on_small_synthetic_fold_only(self):
        with self.state() as state:
            fitted, metrics = t.fit_cv_candidate(state, self.candidate())
            self.assertEqual(fitted.n_features_in_, 10)
            self.assertEqual(metrics["coverage"], 1.0)
            self.assertFalse(metrics["pilot"])
            self.assertTrue(np.isfinite(metrics["rmse"]))

    def test_scaled_numeric_unscaled_indicators_fixed_order_all_algorithms(self):
        with self.state() as state:
            for algorithm in t.ALGORITHMS:
                _, values = state.transform(self.candidate(algorithm), partition="fit")
                imputed = state.engine.imputer.transform(p._pandas_matrix(state.fold["fit"], state.names))
                expected = state.engine.scaler.transform(imputed) if algorithm in ("svr", "mlp") else imputed
                np.testing.assert_allclose(values[:, :9], expected)
                self.assertTrue(np.isin(values[:, 9:], [0, 1]).all())
                self.assertEqual(values.shape[1], 9+len(state.engine.indicator_feature_names_))

    def test_state_identity_and_nonfold_partitions_blocked(self):
        with self.state() as state:
            for spec in (self.candidate(h=3), self.candidate(fs="core")):
                with self.assertRaises(ValueError): state.transform(spec, partition="tune")
            for part in ("validation", "test"):
                with self.assertRaises(PermissionError): state.transform(self.candidate(), partition=part)
            state.fold["fit"].loc[0, "wl_mean_lag_3h"] = 999.0
            with self.assertRaises(ValueError): state.transform(self.candidate(), partition="fit")

    def test_untrusted_source_and_changed_source_fail_closed(self):
        c, frame = self.fixture()
        source = t.CVTrainSource(c, frame, t._frame_digest(frame), None)
        with self.assertRaises(PermissionError): t.FoldPreprocessing(source, self.protocol, "fold_1", "minimal")
        source = replace(source, _token=t._CV_TRAIN_PROOF)
        with self.assertRaises(PermissionError): source.validate()  # fixture is not pinned Step 6B
        with patch.object(p, "_require_published_manifest"), patch.object(p, "verify_split_integrity"):
            frame.loc[0, "target_water_level"] = 123.0
            with self.assertRaises(ValueError): source.validate()

    def test_all_missing_and_infinity_on_fold_fit_fail_closed(self):
        for value in (np.nan, np.inf):
            c, frame = self.fixture()
            frame.loc[frame.target_time.dt.year.eq(2021), "wl_mean_lag_1h"] = value
            source = t.CVTrainSource(c, frame, t._frame_digest(frame), t._CV_TRAIN_PROOF)
            with patch.object(p, "_require_published_manifest"), patch.object(p, "verify_split_integrity"), self.assertRaises(ValueError):
                t.FoldPreprocessing(source, self.protocol, "fold_1", "minimal")

    def test_authentication_optin_before_source_read(self):
        spark = MagicMock()
        with patch.object(p, "prepare_row_preflight") as trust, self.assertRaises(PermissionError):
            t.authenticate_cv_train(spark, self.root, 1)
        trust.assert_not_called(); spark.read.parquet.assert_not_called()
        spark.conf.get.return_value = "UTC"
        with patch.object(p, "prepare_row_preflight", side_effect=PermissionError("checksum")), self.assertRaises(PermissionError):
            t.authenticate_cv_train(spark, self.root, 1, prepare_temporal_cv=True)
        spark.read.parquet.assert_not_called()

    def test_authenticated_reader_scans_only_train_before_fold_fit(self):
        c, frame = self.fixture(); spark = MagicMock(); spark.conf.get.return_value = "UTC"
        path = p.preprocessing_split_path(c, "train")
        # Row-count assertion is still exercised; only the synthetic fixture differs.
        c.split_manifest["datasets"][f"{p.EXPERIMENT_ID}/train/horizon_1h"]["rows"] = len(frame)
        raw = spark.read.parquet.return_value; raw.toPandas.return_value = frame
        real_validate = p.validate_preprocessing_frame
        def validate(obj, contract, split):
            self.assertEqual(split, "train")
            return real_validate(obj, contract, split) if isinstance(obj, pd.DataFrame) else len(frame)
        with patch.object(p, "prepare_row_preflight", return_value=(self.root, {("train", 1): c}, {("train", 1): path})), \
             patch.object(p, "verify_split_integrity", return_value=path), patch.object(p, "_require_published_manifest"), \
             patch.object(p, "validate_preprocessing_frame", side_effect=validate) as checked, \
             patch.object(p.FittedTabularState, "load", side_effect=AssertionError("official state read")):
            source = t.authenticate_cv_train(spark, self.root, 1, prepare_temporal_cv=True)
        spark.read.parquet.assert_called_once_with(str(path))
        self.assertEqual(len(source.frame), len(frame)); self.assertEqual(checked.call_count, 2)

    def test_cv_metrics_known_fixture_and_undefined_r2(self):
        with self.state() as state:
            cohort = state.fold["tune"][p.SAMPLE_COLUMNS].copy()
            metrics = e.temporal_cv_metrics(cohort, cohort.target_water_level+2, contract=state.contract, protocol=self.protocol, fold_id="fold_1")
            self.assertAlmostEqual(metrics["mae"], 2); self.assertAlmostEqual(metrics["rmse"], 2)
            self.assertEqual(metrics["coverage"], 1.0)
            y = cohort.target_water_level.to_numpy()
            self.assertAlmostEqual(metrics["r2"], 1-4*len(y)/np.sum((y-y.mean())**2))
            cohort["target_water_level"] = 1.0
            metrics = e.temporal_cv_metrics(cohort, np.ones(len(cohort)), contract=state.contract, protocol=self.protocol, fold_id="fold_1")
            self.assertIsNone(metrics["r2"]); self.assertEqual(metrics["r2_undefined_reason"], "constant_target")

    def test_cv_metrics_no_partial_nonfinite_or_validation(self):
        with self.state() as state:
            cohort = state.fold["tune"][p.SAMPLE_COLUMNS].copy()
            for pred in ([1.0], np.full(len(cohort), np.nan)):
                with self.assertRaises(ValueError): e.temporal_cv_metrics(cohort, pred, contract=state.contract, protocol=self.protocol, fold_id="fold_1")
            cohort["split"] = "validation"
            with self.assertRaises(ValueError): e.temporal_cv_metrics(cohort, np.ones(len(cohort)), contract=state.contract, protocol=self.protocol, fold_id="fold_1")

    def test_rmse_ranking_and_equal_fold_weights(self):
        result = self.results()
        selected = t.select_cv_candidate(self.protocol, "svr", "minimal", 1, result)
        self.assertEqual(selected["candidate_id"], "svr_regularized")
        self.assertAlmostEqual(selected["mean_metrics"]["svr_regularized"]["rmse"], 1.05)

    def test_tie_break_mae_then_declared_simple_candidate(self):
        result = self.results()
        for row in result: row["metrics"].update(rmse=1.0, mae=0.5)
        self.assertEqual(t.select_cv_candidate(self.protocol, "svr", "minimal", 1, result)["candidate_id"], "svr_regularized")
        for row in result[2:]: row["metrics"]["mae"] = 0.4
        self.assertEqual(t.select_cv_candidate(self.protocol, "svr", "minimal", 1, result)["candidate_id"], "svr_flexible")

    def test_partial_cohort_or_different_keys_cannot_win(self):
        for change in ({"coverage": 0.5}, {"cohort_digest": "f"*64}, {"n_evaluated": 9}, {"rmse": np.inf}):
            result = self.results(); result[2]["metrics"].update(change)
            with self.assertRaises(ValueError): t.select_cv_candidate(self.protocol, "svr", "minimal", 1, result)

    def test_nonconverged_candidate_ineligible_both_failed_blocked(self):
        result = self.results(); result[0]["status"] = "nonconverged"
        self.assertEqual(t.select_cv_candidate(self.protocol, "svr", "minimal", 1, result)["candidate_id"], "svr_flexible")
        result[2]["status"] = "timeout"
        with self.assertRaises(ValueError): t.select_cv_candidate(self.protocol, "svr", "minimal", 1, result)

    def test_missing_duplicate_or_wrong_identity_results_rejected(self):
        result = self.results()
        cases = [result[:-1], result[:-1]+[result[0]], copy.deepcopy(result)]
        cases[-1][0]["identity"]["horizon_hours"] = 3
        for rows in cases:
            with self.assertRaises(ValueError): t.select_cv_candidate(self.protocol, "svr", "minimal", 1, rows)

    def test_nonconvergence_warning_and_status_stop_ephemeral_fit(self):
        from sklearn.exceptions import ConvergenceWarning
        for failure in ("warning", "status"):
            with self.state() as state:
                model = MagicMock(); model.fit_status_ = 0 if failure == "warning" else 1; model.n_iter_ = 3
                model.n_features_in_ = 10
                model.predict.return_value = np.ones(len(state.fold["tune"]))
                def fit(*args):
                    if failure == "warning": warnings.warn("synthetic only", ConvergenceWarning)
                    return model
                model.fit.side_effect = fit
                with patch.object(t, "make_estimator", return_value=model), self.assertRaisesRegex(ValueError, "nonconverged"):
                    t.fit_cv_candidate(state, self.candidate())

    def test_mock_synthetic_fit_alignment_and_no_official_preprocessing_fit(self):
        with self.state() as state:
            model = MagicMock(); model.fit.return_value = model; model.fit_status_ = 0; model.n_iter_ = 3
            model.n_features_in_ = 10
            model.predict.return_value = state.fold["tune"].target_water_level.to_numpy()
            with patch.object(t, "make_estimator", return_value=model), \
                 patch.object(p.FittedTabularState, "fit", side_effect=AssertionError("official refit")):
                fitted, metrics = t.fit_cv_candidate(state, self.candidate())
            self.assertEqual(metrics["rmse"], 0.0)
            self.assertIs(fitted, model); model.fit.assert_called_once()

    def test_protocol_invalid_configs_and_unbounded_edits(self):
        changes = [lambda c: c.update(seed=7), lambda c: c["folds"][0].update(tune_end="2025-01-01"),
                   lambda c: c["scope"].update(target_years=[2021, 2022, 2023, 2024]),
                   lambda c: c["boundary"].update(purge_fit_tail_hours=0),
                   lambda c: c["resources"].update(concurrency=2),
                   lambda c: c["algorithms"]["xgboost"]["fixed"].update(n_jobs=12),
                   lambda c: c["algorithms"]["xgboost"]["candidates"][0]["parameters"].update(n_estimators=1000000),
                   lambda c: c["algorithms"]["svr"]["candidates"][0]["parameters"].update(C=-1),
                   lambda c: c["algorithms"]["mlp"]["fixed"].update(shuffle=True),
                   lambda c: c["algorithms"]["random_forest"]["candidates"].append({"id": "third", "parameters": {}})]
        for change in changes:
            altered = copy.deepcopy(self.protocol); change(altered)
            with self.assertRaises(ValueError): t.validate_tabular_protocol(altered)

    def test_final_boundary_rejects_labels_newer_than_early_validation_cutoff(self):
        train = pd.DataFrame(dict(split=["train"], target_time=[pd.Timestamp("2023-12-31 23:00")]))
        validation = pd.DataFrame(dict(split=["validation"], feature_cutoff_time=[pd.Timestamp("2023-12-31 17:00")]))
        with self.assertRaisesRegex(ValueError, "boundary decision"): t.assert_final_training_boundary(train, validation)
        validation["feature_cutoff_time"] = pd.Timestamp("2024-01-01 00:00")
        t.assert_final_training_boundary(train, validation)
        with self.assertRaises(PermissionError): t.assert_final_training_boundary(train, validation.assign(split="test"))

    def test_reproducibility_seed_protocol_hash_and_official_state_integrity(self):
        with self.state() as state:
            metadata = t.cv_reproducibility(state, self.candidate(), self.root / "ml/config/tabular_protocol.yaml")
            self.assertIsNone(metadata["seed"])
            self.assertEqual(metadata["protocol_id"], self.protocol["protocol_id"])
            self.assertEqual(len(metadata["protocol_sha256"]), 64)
            self.assertEqual(metadata["purged_count"], 1)
            self.assertEqual(metadata["indicator_features"], ["wl_mean_lag_1h"])
            self.assertEqual(metadata["implementation_provenance_version"], 2)
            self.assertEqual(metadata["implementation_sha256"]["model_factory.py"],
                             t.sha(Path(t.__file__).with_name("model_factory.py")))
            self.assertEqual(metadata["implementation_sha256"]["tabular_protocol.py"],
                             t.sha(Path(t.__file__).with_name("tabular_protocol.py")))
            self.assertEqual(metadata["implementation_sha256"]["resource_monitor.py"],
                             t.sha(Path(t.__file__).with_name("resource_monitor.py")))
            json.dumps(metadata, allow_nan=False)
        self.assertEqual(self.official_hashes, {f: t.sha(f) for f in self.official_hashes})

    def test_business_boundary_host_timezone_independent(self):
        c, frame = self.fixture(6)
        expected = t.temporal_fold(frame, c, self.protocol, "fold_1")["cohort_digest"]
        with patch.dict(os.environ, {"TZ": "America/New_York"}):
            actual = t.temporal_fold(frame, c, self.protocol, "fold_1")
        self.assertEqual(actual["cohort_digest"], expected)
        self.assertEqual(str(actual["tune"].target_time.min()), "2022-01-01 00:00:00")

    def test_cli_still_fail_closed_before_source_access(self):
        args = ["--artifact-root", "unused", "--algorithm", "svr", "--feature-set", "minimal", "--horizon", "1", "--hyperparameters", "unused.json"]
        with patch.object(t, "load_context") as loader, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit): t.main(args)
        loader.assert_not_called()

    def test_controlled_pilot_optin_precedes_all_preflight_and_fit(self):
        spark = MagicMock()
        with patch.object(p, "preflight_development_splits") as scan, self.assertRaises(PermissionError):
            t.authenticate_pilot_train(spark, self.root)
        scan.assert_not_called(); spark.read.parquet.assert_not_called()
        with patch.object(t, "authenticate_pilot_train") as source, self.assertRaises(PermissionError):
            t.run_controlled_pilot(spark, self.root, "svr", "svr_regularized")
        source.assert_not_called()

    def test_pilot_bad_full_preflight_blocks_before_bounded_read_or_fit(self):
        spark = MagicMock(); spark.conf.get.return_value = "UTC"
        with patch.object(p, "preflight_development_splits", side_effect=PermissionError("manifest")), \
             patch.object(p, "load_preprocessing_split") as read, patch.object(t, "fit_cv_candidate") as fit, \
             self.assertRaises(PermissionError):
            t.run_controlled_pilot(spark, self.root, "svr", "svr_regularized", prepare_pilot=True)
        read.assert_not_called(); fit.assert_not_called()

    def test_pilot_source_cannot_issue_full_cv_or_fake_receipt(self):
        c, frame = self.fixture()
        source = t.PilotTrainSource(c, frame, t._frame_digest(frame), None,
                                    dict(fit=2048, tune=1024, purged=1), self.protocol)
        with self.assertRaises(PermissionError): source.validate()
        with self.assertRaises(PermissionError): t.FoldPreprocessing(source, self.protocol, "fold_1", "minimal", pilot=False)

    def test_bounded_pilot_source_rejects_insufficient_or_extra_rows(self):
        c, frame = self.fixture()
        source = t.PilotTrainSource(c, frame, t._frame_digest(frame), None,
                                    dict(fit=2048, tune=1024, purged=1), self.protocol)
        with patch.object(p, "_require_published_manifest"), patch.object(p, "_require_row_preflight"), \
             patch.object(p, "verify_split_integrity"), self.assertRaisesRegex(ValueError, "prefix"):
            source.validate()

    def test_technical_pilot_omits_optional_performance_metrics(self):
        with self.state() as state:
            model = MagicMock(); model.fit.return_value = model; model.fit_status_ = 0; model.n_iter_ = 3; model.n_features_in_ = 10
            model.predict.return_value = np.ones(len(state.fold["tune"]))
            with patch.object(t, "make_estimator", return_value=model), \
                 patch.object(e, "temporal_cv_metrics", side_effect=AssertionError("unselected optional metrics")):
                _, checks = t.fit_cv_candidate(state, self.candidate(), compute_metrics=False)
            for key in ("mae", "rmse", "r2"): self.assertNotIn(key, checks)
            self.assertEqual(checks["coverage"], 1.0)

    def test_synthetic_pilot_roundtrip_uses_only_temporary_files(self):
        with self.state() as state:
            _, checks = t.fit_cv_candidate(state, self.candidate(), compute_metrics=False, roundtrip=True)
            self.assertEqual(checks["roundtrip"], "PASS")
            self.assertGreaterEqual(checks["fit_predict_seconds"], 0)

    def test_pilot_budget_edit_cannot_expand_sample_scope(self):
        for key, value in (("fit_prefix_rows_max", 2049), ("tune_prefix_rows_max", 1025), ("estimator_fits", 9), ("scores_eligible_for_selection", True)):
            protocol = copy.deepcopy(self.protocol); protocol["pilot"][key] = value
            with self.assertRaises(ValueError): t.validate_tabular_protocol(protocol)

    def test_terminal_technical_event_cannot_leak_optional_metrics(self):
        result = dict(status="success", technical_checks=dict(mae=1.0, rmse=2.0, r2=0.5, n_evaluated=10),
                      hyperparameters={"unused": "not a technical summary"})
        event = t.pilot_terminal_event(result)
        self.assertEqual(event["checks"], dict(n_evaluated=10))
        self.assertNotIn("hyperparameters", event)
        self.assertEqual(t.pilot_terminal_event(result, include_metrics=True)["checks"]["mae"], 1.0)

    def test_svr_gate_candidate_a_both_folds_and_yaml_drift_blocked(self):
        for fold in ("fold_1", "fold_2"):
            self.assertEqual(t.resource_gate_spec(self.protocol, fold, "svr"), self.candidate("svr"))
        spec = t.resource_gate_spec(self.protocol, "fold_2", "svr")
        self.assertEqual(self.protocol["algorithms"]["svr"]["candidates"][0]["id"], "svr_regularized")
        self.assertIsNone(spec.seed)
        self.assertEqual(spec.hyperparameters, dict(kernel="rbf", C=1.0, epsilon=0.05,
                         gamma="scale", cache_size=256, max_iter=100000, tol=0.001))
        for fold in ("fold_3", "validation", "test", "pilot"):
            with self.assertRaises(ValueError): t.resource_gate_spec(self.protocol, fold, "svr")
        changed = copy.deepcopy(self.protocol)
        changed["algorithms"]["svr"]["candidates"][0]["parameters"]["C"] = 2.0
        with self.assertRaises(ValueError): t.resource_gate_spec(changed, "fold_1", "svr")
        changed = copy.deepcopy(self.protocol)
        changed["algorithms"]["svr"]["candidates"].reverse()
        with self.assertRaises(ValueError): t.resource_gate_spec(changed, "fold_1", "svr")

    def test_svr_gate_cli_accepts_two_folds_rejects_other_scope_and_missing_optin(self):
        base = ["--prepare-full-fold-resource-gate", "--algorithm", "svr", "--fold", "fold_1"]
        for fold in ("fold_1", "fold_2"):
            with patch.object(t, "require_gate_resources", side_effect=PermissionError("fixture stop before Spark")) as resources, self.assertRaisesRegex(PermissionError,"fixture stop"):
                t.main(base[:-1]+[fold])
            resources.assert_called_once_with(expected_memory_bytes=2147483648)
        for args in (base+["--candidate", "svr_flexible"], base+["--prefix", "2048"],
                     base+["--feature-set", "core"], base+["--feature-set", "extended"],
                     base+["--horizon", "3"], base+["--horizon", "6"], base[1:]):
            with patch.object(t, "require_gate_resources") as resources, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.resource_gate_main(args)
            resources.assert_not_called()

    def test_svr_gate_full_cohort_purge_scaler_identity_and_metadata(self):
        from importlib.metadata import version
        for fold in ("fold_1", "fold_2"):
            with self.state(fold=fold) as original:
                def fit(state, spec, **kwargs):
                    self.assertEqual(spec, self.candidate("svr"))
                    self.assertFalse(kwargs["compute_metrics"]); self.assertTrue(kwargs["roundtrip"])
                    for part in ("fit", "tune"): pd.testing.assert_frame_equal(state.fold[part], original.fold[part])
                    return None, dict(n_evaluated=len(state.fold["tune"]), coverage=1.0, roundtrip="PASS")
                with patch.object(p, "preflight_development_splits", return_value="synthetic_receipt") as preflight, \
                     patch.object(t, "authenticate_projected_cv_train", return_value=original.source) as auth, \
                     patch.object(p, "_require_row_preflight") as receipt, \
                     patch.object(p.FittedTabularState, "load", side_effect=AssertionError("official state")), \
                     patch.object(t, "fit_cv_candidate", side_effect=fit) as fitted:
                    result = t.run_full_fold_gate(MagicMock(), self.root, fold, prepare_gate=True, algorithm="svr")
                preflight.assert_called_once(); auth.assert_called_once(); fitted.assert_called_once()
                receipt.assert_called_once_with(original.source.contract, "synthetic_receipt")
                self.assertEqual(result["fold_id"], fold)
                self.assertEqual(set(original.fold["fit"].target_time.dt.year), {2021} if fold=="fold_1" else {2021,2022})
                self.assertEqual(set(original.fold["tune"].target_time.dt.year), {2022} if fold=="fold_1" else {2023})
                self.assertEqual(original.fold["purged"].target_time.tolist(), [pd.Timestamp("2021-12-31 23:00" if fold=="fold_1" else "2022-12-31 23:00")])
                self.assertEqual(result["algorithm"], "svr")
                self.assertEqual(result["candidate_id"], "svr_regularized")
                self.assertEqual(result["purged_count"], 1)
                self.assertEqual(result["fit_before_purge"], len(original.fold["fit"])+1)
                self.assertEqual(result["fit_rows"], len(original.fold["fit"]))
                self.assertEqual(result["tune_rows"], len(original.fold["tune"]))
                self.assertEqual(result["scaler_fit_rows"], result["fit_rows"])
                self.assertEqual(result["versions"]["scikit-learn"], version("scikit-learn"))
                self.assertFalse(result["selection_eligible"])
                self.assertNotIn("rmse", result["checks"])

    def test_svr_preflight_failure_prevents_projection_preprocessing_and_fit(self):
        for fold in ("fold_1", "fold_2"):
            with patch.object(p, "preflight_development_splits", side_effect=PermissionError("pinned checksum")), \
                 patch.object(t, "authenticate_projected_cv_train") as read, \
                 patch.object(t, "FoldPreprocessing") as preprocess, patch.object(t, "fit_cv_candidate") as fit, \
                 self.assertRaises(PermissionError):
                t.run_full_fold_gate(MagicMock(), self.root, fold, prepare_gate=True, algorithm="svr")
            read.assert_not_called(); preprocess.assert_not_called(); fit.assert_not_called()

    def test_svr_fold_scaled_numeric_binary_indicators_and_joblib_roundtrip(self):
        for fold in ("fold_1", "fold_2"):
            with self.projected_source_fixture() as (source, _, _):
                state = t.FoldPreprocessing(source, self.protocol, fold, "minimal")
                matrix = p._pandas_matrix(state.fold["fit"], state.names)
                np.testing.assert_array_equal(state.engine.imputer.statistics_, np.nanmedian(matrix, axis=0))
                imputed = state.engine.imputer.transform(matrix)
                np.testing.assert_allclose(state.engine.scaler.mean_, imputed.mean(axis=0))
                np.testing.assert_allclose(state.engine.scaler.var_, imputed.var(axis=0))
                medians = state.engine.imputer.statistics_.copy(); mean = state.engine.scaler.mean_.copy()
                before = state.fold["tune"][p.SAMPLE_COLUMNS].copy()
                with patch.object(state.engine, "fit", side_effect=AssertionError("tune refit")), \
                     patch.object(state.engine.scaler, "fit", side_effect=AssertionError("scaler refit")), \
                     patch.object(p.FittedTabularState, "load", side_effect=AssertionError("official state")):
                    meta, x = state.transform(self.candidate("svr"), partition="tune")
                    model, checks = t.fit_cv_candidate(state, self.candidate("svr"), compute_metrics=False, roundtrip=True)
                pd.testing.assert_frame_equal(meta, before)
                expected = state.engine.scaler.transform(state.engine.imputer.transform(p._pandas_matrix(state.fold["tune"], state.names)))
                np.testing.assert_array_equal(x[:, :len(state.names)], expected)
                self.assertTrue(np.isfinite(x).all()); self.assertTrue(np.isin(x[:, len(state.names):], [0, 1]).all())
                np.testing.assert_array_equal(medians, state.engine.imputer.statistics_)
                np.testing.assert_array_equal(mean, state.engine.scaler.mean_)
                self.assertEqual(checks["n_evaluated"], len(before)); self.assertEqual(checks["roundtrip"], "PASS")
                self.assertEqual(checks["roundtrip_model_identity"], "PASS")
                self.assertEqual(checks["roundtrip_model_type"], "sklearn.svm._classes.SVR")
                self.assertEqual(checks["roundtrip_max_abs_error"], 0.0)
                self.assertEqual(checks["convergence"]["fit_status"], 0)
                self.assertFalse(checks["convergence"]["reached_max_iter"])
                self.assertEqual(checks["convergence"]["n_iter"], model.n_iter_)
                self.assertEqual(checks["convergence"]["n_support_vectors"],len(model.support_))
                self.assertEqual(state.engine.indicator_feature_names_,["wl_mean_lag_1h"] if fold=="fold_1" else ["wl_mean_lag_1h","wl_mean_lag_3h"])
                self.assertNotIn("rmse", checks)

    def test_svr_missing_convergence_or_iteration_limit_blocks_before_predict(self):
        for n_iter in (None, 100000):
            with self.state() as state:
                model = MagicMock(); model.fit.return_value = model; model.fit_status_ = 0; model.n_iter_ = n_iter
                with patch.object(t, "make_estimator", return_value=model), self.assertRaisesRegex(ValueError, "nonconverged"):
                    t.fit_cv_candidate(state, self.candidate("svr"), compute_metrics=False, roundtrip=True)
                model.predict.assert_not_called()

    def test_svr_roundtrip_rejects_wrong_loaded_model_type_or_parameters(self):
        from sklearn.svm import SVR
        for restored in (object(), SVR(C=2.0)):
            with self.state() as state, patch("joblib.load", return_value=restored), \
                 self.assertRaisesRegex(ValueError, "identity mismatch"):
                t.fit_cv_candidate(state, self.candidate("svr"), compute_metrics=False, roundtrip=True)

    def test_svr_3g_retry_requires_this_step_fold_algorithm_and_verified_oom(self):
        evidence = dict(step="9D.3a", algorithm="svr", retry_ordinal=1, prior_container="tlcn-ml-9d3a-fixture-2g",
                        previous_limit_bytes=2147483648, image_id=self.protocol["resources"]["image_id"],
                        implementation_provenance_version=2,
                        implementation_files_sha256={name:t.sha(Path(t.__file__).with_name(name))
                                                     for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                        implementation_sha256=t.sha(t.__file__), protocol_sha256=t.sha(ROOT/"ml/config/tabular_protocol.yaml"),
                        exit_code=1, docker_oom_killed=True, cgroup_oom_kill=0, resource_headroom_verified=True)
        self.assertEqual(t.gate_execution_memory(self.protocol, "fold_1", algorithm="svr"), 2147483648)
        self.assertEqual(t.gate_execution_memory(self.protocol, "fold_1", json.dumps(evidence), algorithm="svr"), 3221225472)
        for change in (dict(step="9D.2a"), dict(prior_container="tlcn-ml-9d2a-old-2g"), dict(algorithm="xgboost"),
                       dict(exit_code=0), dict(docker_oom_killed=False), dict(retry_ordinal=2),
                       dict(resource_headroom_verified=False), dict(implementation_sha256="0"*64)):
            with self.assertRaises(PermissionError):
                t.gate_execution_memory(self.protocol, "fold_1", json.dumps({**evidence, **change}), algorithm="svr")
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol, "fold_2", json.dumps(evidence), algorithm="svr")
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol, "fold_1", json.dumps(evidence), algorithm="xgboost")

    def test_svr_fold2_oom_retry_requires_9d3b_evidence_and_unchanged_code(self):
        evidence = dict(step="9D.3b", algorithm="svr", retry_ordinal=1, prior_container="tlcn-ml-9d3b-fixture-2g",
                        previous_limit_bytes=2147483648, image_id=self.protocol["resources"]["image_id"],
                        implementation_provenance_version=2,
                        implementation_files_sha256={name:t.sha(Path(t.__file__).with_name(name))
                                                     for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                        implementation_sha256=t.sha(t.__file__), protocol_sha256=t.sha(ROOT/"ml/config/tabular_protocol.yaml"),
                        exit_code=1, docker_oom_killed=True, cgroup_oom_kill=0, resource_headroom_verified=True)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_2",algorithm="svr"),2147483648)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="svr"),3221225472)
        for change in (dict(step="9D.3a"),dict(prior_container="tlcn-ml-9d3a-old-2g"),dict(algorithm="xgboost"),
                       dict(exit_code=0),dict(docker_oom_killed=False),dict(retry_ordinal=2),
                       dict(resource_headroom_verified=False),dict(implementation_sha256="0"*64),
                       dict(previous_limit_bytes=3221225472)):
            with self.assertRaises(PermissionError):
                t.gate_execution_memory(self.protocol,"fold_2",json.dumps({**evidence,**change}),algorithm="svr")
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_1",json.dumps(evidence),algorithm="svr")
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="xgboost")

    def test_mlp_gate_is_candidate_a_both_folds_and_rejects_yaml_drift(self):
        for fold in ("fold_1","fold_2"):
            self.assertEqual(t.resource_gate_spec(self.protocol,fold,"mlp"),self.candidate("mlp"))
        spec = t.resource_gate_spec(self.protocol,"fold_2","mlp")
        self.assertEqual(spec.seed,42)
        self.assertEqual(self.protocol["algorithms"]["mlp"]["candidates"][0]["id"],"mlp_small")
        params=t.make_estimator(spec).get_params()
        for key,value in dict(hidden_layer_sizes=[32],activation="relu",solver="adam",alpha=0.001,
                              learning_rate_init=0.001,max_iter=2000,tol=0.0001,n_iter_no_change=40,
                              early_stopping=False,shuffle=False,random_state=42,batch_size="auto",
                              learning_rate="constant",warm_start=False,loss="squared_error",
                              beta_1=0.9,beta_2=0.999,epsilon=1e-8).items():
            self.assertEqual(params[key],value)
        for fold in ("fold_3","test","validation","pilot"):
            with self.assertRaises(ValueError): t.resource_gate_spec(self.protocol,fold,"mlp")
        for key,value in (("hidden_layer_sizes",[31]),("alpha",0.002)):
            changed=copy.deepcopy(self.protocol)
            changed["algorithms"]["mlp"]["candidates"][0]["parameters"][key]=value
            with self.assertRaises(ValueError):t.resource_gate_spec(changed,"fold_1","mlp")
        changed=copy.deepcopy(self.protocol);changed["algorithms"]["mlp"]["candidates"].reverse()
        with self.assertRaises(ValueError):t.resource_gate_spec(changed,"fold_1","mlp")

    def test_mlp_gate_cli_accepts_two_folds_blocks_other_scope_and_missing_optin(self):
        base=["--prepare-full-fold-resource-gate","--algorithm","mlp","--fold","fold_1"]
        for fold in ("fold_1","fold_2"):
            with patch.object(t,"require_gate_resources",side_effect=PermissionError("fixture stop before Spark")) as guard,self.assertRaisesRegex(PermissionError,"fixture stop"):
                t.main(base[:-1]+[fold])
            guard.assert_called_once_with(expected_memory_bytes=2147483648)
        for extra in (["--candidate","mlp_regularized"],["--feature-set","core"],["--feature-set","extended"],
                      ["--horizon","3"],["--horizon","6"],["--prefix","2048"]):
            with patch.object(t,"require_gate_resources") as guard,redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):t.main(base+extra)
            guard.assert_not_called()
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):t.resource_gate_main(base[1:])

    def test_mlp_full_gate_identity_cohort_scaler_metadata_and_no_metrics(self):
        from importlib.metadata import version
        for fold in ("fold_1","fold_2"):
            with self.state(fold=fold) as original:
                def fit(state,spec,**kwargs):
                    self.assertEqual(spec,self.candidate("mlp"))
                    self.assertFalse(kwargs["compute_metrics"]);self.assertTrue(kwargs["roundtrip"])
                    for part in ("fit","tune"):pd.testing.assert_frame_equal(state.fold[part],original.fold[part])
                    return None,dict(n_evaluated=len(state.fold["tune"]),coverage=1.0,roundtrip="PASS")
                with patch.object(p,"preflight_development_splits",return_value="fixture") as scan, \
                     patch.object(t,"authenticate_projected_cv_train",return_value=original.source), \
                     patch.object(p,"_require_row_preflight") as receipt, \
                     patch.object(p.FittedTabularState,"load",side_effect=AssertionError("official state")), \
                     patch.object(t,"fit_cv_candidate",side_effect=fit) as fitted:
                    result=t.run_full_fold_gate(MagicMock(),self.root,fold,prepare_gate=True,algorithm="mlp")
                scan.assert_called_once();fitted.assert_called_once();receipt.assert_called_once_with(original.source.contract,"fixture")
                self.assertEqual(result["fold_id"],fold)
                self.assertEqual(set(original.fold["fit"].target_time.dt.year),{2021} if fold=="fold_1" else {2021,2022})
                self.assertEqual(set(original.fold["tune"].target_time.dt.year),{2022} if fold=="fold_1" else {2023})
                self.assertEqual(original.fold["purged"].target_time.tolist(),[pd.Timestamp("2021-12-31 23:00" if fold=="fold_1" else "2022-12-31 23:00")])
                self.assertEqual(result["algorithm"],"mlp");self.assertEqual(result["candidate_id"],"mlp_small")
                self.assertEqual(result["implementation_provenance_version"],2)
                self.assertEqual(result["implementation_files_sha256"],
                                 {name:t.sha(Path(t.__file__).with_name(name))
                                  for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")})
                self.assertEqual(result["purged_count"],1)
                self.assertEqual(result["fit_before_purge"],len(original.fold["fit"])+1)
                self.assertEqual(result["fit_rows"],len(original.fold["fit"]))
                self.assertEqual(result["scaler_fit_rows"],result["fit_rows"])
                self.assertEqual(result["tune_rows"],len(original.fold["tune"]))
                self.assertEqual(result["versions"]["scikit-learn"],version("scikit-learn"))
                self.assertFalse(result["selection_eligible"]);self.assertNotIn("rmse",result["checks"])

    def test_mlp_preflight_failure_blocks_projection_preprocessing_and_fit(self):
        for fold in ("fold_1","fold_2"):
            with patch.object(p,"preflight_development_splits",side_effect=PermissionError("pinned checksum")), \
                 patch.object(t,"authenticate_projected_cv_train") as read,patch.object(t,"FoldPreprocessing") as preprocess, \
                 patch.object(t,"fit_cv_candidate") as fit,self.assertRaises(PermissionError):
                t.run_full_fold_gate(MagicMock(),self.root,fold,prepare_gate=True,algorithm="mlp")
            read.assert_not_called();preprocess.assert_not_called();fit.assert_not_called()

    def test_mlp_fold_train_only_scaled_inputs_finite_network_and_joblib_roundtrip(self):
        for fold in ("fold_1","fold_2"):
            with self.projected_source_fixture() as (source,_,_):
                state=t.FoldPreprocessing(source,self.protocol,fold,"minimal")
                raw=p._pandas_matrix(state.fold["fit"],state.names)
                np.testing.assert_array_equal(state.engine.imputer.statistics_,np.nanmedian(raw,axis=0))
                imputed=state.engine.imputer.transform(raw)
                np.testing.assert_allclose(state.engine.scaler.mean_,imputed.mean(axis=0))
                np.testing.assert_allclose(state.engine.scaler.var_,imputed.var(axis=0))
                mean=state.engine.scaler.mean_.copy();medians=state.engine.imputer.statistics_.copy()
                keys=state.fold["tune"][p.SAMPLE_COLUMNS].copy()
                with patch.object(state.engine,"fit",side_effect=AssertionError("refit")), \
                     patch.object(state.engine.scaler,"fit",side_effect=AssertionError("scaler refit")), \
                     patch.object(p.FittedTabularState,"load",side_effect=AssertionError("official state")):
                    meta,x=state.transform(self.candidate("mlp"),partition="tune")
                    model,checks=t.fit_cv_candidate(state,self.candidate("mlp"),compute_metrics=False,roundtrip=True)
                expected=state.engine.scaler.transform(state.engine.imputer.transform(p._pandas_matrix(state.fold["tune"],state.names)))
                np.testing.assert_array_equal(x[:,:9],expected)
                self.assertTrue(np.isin(x[:,9:],[0,1]).all());self.assertTrue(np.isfinite(x).all())
                pd.testing.assert_frame_equal(meta,keys)
                np.testing.assert_array_equal(mean,state.engine.scaler.mean_);np.testing.assert_array_equal(medians,state.engine.imputer.statistics_)
                self.assertEqual(checks["n_evaluated"],len(keys));self.assertEqual(checks["roundtrip"],"PASS")
                self.assertEqual(checks["roundtrip_model_identity"],"PASS")
                self.assertEqual(checks["roundtrip_policy"],"sklearn_mlp_joblib_rtol_1e-10_atol_1e-12")
                self.assertLessEqual(checks["roundtrip_max_abs_error"],1e-12)
                self.assertEqual(checks["network"]["hidden_layer_sizes"],[32])
                self.assertEqual(checks["network"]["weight_shapes"],[[x.shape[1],32],[32,1]])
                self.assertTrue(checks["convergence"]["parameters_finite"])
                self.assertEqual(checks["convergence"]["convergence_warning_count"],0)
                self.assertFalse(checks["convergence"]["reached_max_iter"])
                self.assertEqual(checks["convergence"]["loss_curve_length"],model.n_iter_)
                self.assertEqual(checks["convergence"]["minimum_loss_observed"],min(model.loss_curve_))
                self.assertEqual(checks["convergence"]["loss_final_minus_best"],model.loss_-model.best_loss_)
                self.assertEqual(state.engine.indicator_feature_names_,["wl_mean_lag_1h"] if fold=="fold_1" else ["wl_mean_lag_1h","wl_mean_lag_3h"])
                self.assertNotIn("rmse",checks)

    def test_mlp_native_float64_joblib_14_dimensions_tolerance(self):
        import joblib
        rng=np.random.default_rng(42);x=rng.normal(size=(64,14));y=0.2*x[:,0]+0.05*x[:,1]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model=t.make_estimator(self.candidate("mlp")).fit(x,y)
        from sklearn.exceptions import ConvergenceWarning
        self.assertFalse(any(issubclass(w.category,ConvergenceWarning) for w in caught))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"model.joblib";joblib.dump(model,path);restored=joblib.load(path)
            self.assertEqual(type(restored),type(model));self.assertEqual(restored.get_params(),model.get_params())
            for before,after in zip(model.coefs_+model.intercepts_,restored.coefs_+restored.intercepts_):np.testing.assert_array_equal(before,after)
            np.testing.assert_allclose(model.predict(x),restored.predict(x),rtol=1e-10,atol=1e-12)

    def test_mlp_nonconvergence_missing_curve_or_nonfinite_weights_block_before_predict(self):
        from sklearn.exceptions import ConvergenceWarning
        for failure in ("max_iter","warning","missing","nonfinite","curve_nan"):
            with self.state() as state:
                model=MagicMock();model.n_iter_=2000 if failure=="max_iter" else (None if failure=="missing" else 2)
                model.loss_=1.0;model.best_loss_=1.0;model.loss_curve_=[2.0]*1999+[1.0] if failure=="max_iter" else [2.0,1.0]
                model.coefs_=[np.ones((10,32)),np.ones((32,1))];model.intercepts_=[np.zeros(32),np.zeros(1)]
                if failure=="nonfinite":model.coefs_[0][0,0]=np.inf
                if failure=="curve_nan":model.loss_curve_[0]=np.nan
                def fit(*args):
                    if failure=="warning":warnings.warn("synthetic optimizer warning",ConvergenceWarning)
                    return model
                model.fit.side_effect=fit
                with patch.object(t,"make_estimator",return_value=model),self.assertRaisesRegex(ValueError,"MLP nonconverged"):
                    t.fit_cv_candidate(state,self.candidate("mlp"),compute_metrics=False,roundtrip=True)
                model.predict.assert_not_called()

    def test_mlp_roundtrip_rejects_wrong_class_or_architecture(self):
        from sklearn.neural_network import MLPRegressor
        for restored in (object(),MLPRegressor(hidden_layer_sizes=(64,))):
            with self.state() as state,patch("joblib.load",return_value=restored),self.assertRaisesRegex(ValueError,"MLP roundtrip.*identity mismatch"):
                t.fit_cv_candidate(state,self.candidate("mlp"),compute_metrics=False,roundtrip=True)

    def test_mlp_3g_retry_requires_9d4a_own_verified_oom_and_same_code(self):
        evidence=dict(step="9D.4a",algorithm="mlp",retry_ordinal=1,prior_container="tlcn-ml-9d4a-fixture-2g",
                      previous_limit_bytes=2147483648,image_id=self.protocol["resources"]["image_id"],
                      implementation_provenance_version=2,
                      implementation_files_sha256={name:t.sha(Path(t.__file__).with_name(name))
                                                   for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                      implementation_sha256=t.sha(t.__file__),protocol_sha256=t.sha(ROOT/"ml/config/tabular_protocol.yaml"),
                      exit_code=1,docker_oom_killed=True,cgroup_oom_kill=0,resource_headroom_verified=True)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_1",algorithm="mlp"),2147483648)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_1",json.dumps(evidence),algorithm="mlp"),3221225472)
        for change in (dict(step="9D.3a"),dict(prior_container="tlcn-ml-9d3a-old-2g"),dict(algorithm="svr"),
                       dict(exit_code=0),dict(docker_oom_killed=False),dict(retry_ordinal=2),
                       dict(resource_headroom_verified=False),dict(implementation_sha256="0"*64),dict(previous_limit_bytes=3221225472)):
            with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_1",json.dumps({**evidence,**change}),algorithm="mlp")
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="mlp")
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_1",json.dumps(evidence),algorithm="svr")

    def test_mlp_fold2_retry_requires_9d4b_own_oom_and_unchanged_code(self):
        evidence=dict(step="9D.4b",algorithm="mlp",retry_ordinal=1,prior_container="tlcn-ml-9d4b-fixture-2g",
                      previous_limit_bytes=2147483648,image_id=self.protocol["resources"]["image_id"],
                      implementation_provenance_version=2,
                      implementation_files_sha256={name:t.sha(Path(t.__file__).with_name(name))
                                                   for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                      implementation_sha256=t.sha(t.__file__),protocol_sha256=t.sha(ROOT/"ml/config/tabular_protocol.yaml"),
                      exit_code=1,docker_oom_killed=True,cgroup_oom_kill=0,resource_headroom_verified=True)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_2",algorithm="mlp"),2147483648)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="mlp"),3221225472)
        for change in (dict(step="9D.4a"),dict(prior_container="tlcn-ml-9d4a-old-2g"),dict(algorithm="svr"),
                       dict(exit_code=0),dict(docker_oom_killed=False),dict(retry_ordinal=2),
                       dict(resource_headroom_verified=False),dict(implementation_sha256="0"*64),dict(previous_limit_bytes=3221225472)):
            with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_2",json.dumps({**evidence,**change}),algorithm="mlp")
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_1",json.dumps(evidence),algorithm="mlp")
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="svr")

    def test_mlp_fold2_final_loss_above_best_is_diagnostic_and_keeps_final_weights(self):
        with self.projected_source_fixture() as (source,_,_):
            state=t.FoldPreprocessing(source,self.protocol,"fold_2","minimal")
            spec=self.candidate("mlp")
            meta,x=state.transform(spec,partition="fit")
            model=t.make_estimator(spec).fit(x,meta.target_water_level.to_numpy(dtype=float))
            self.assertLess(model.n_iter_,spec.hyperparameters["max_iter"])
            self.assertGreater(model.n_iter_,1)
            best=min(model.loss_curve_)
            model.loss_curve_[0]=best;model.loss_curve_[-1]=best+0.01
            model.loss_=model.loss_curve_[-1];model.best_loss_=best
            before=[w.copy() for w in model.coefs_+model.intercepts_]
            with patch.object(model,"fit",return_value=model),patch.object(t,"make_estimator",return_value=model):
                fitted,checks=t.fit_cv_candidate(state,spec,compute_metrics=False,roundtrip=False)
            self.assertIs(fitted,model)
            self.assertEqual(checks["convergence"]["minimum_loss_observed"],best)
            self.assertAlmostEqual(checks["convergence"]["loss_final_minus_best"],0.01)
            self.assertFalse(checks["convergence"]["reached_max_iter"])
            for a,b in zip(before,model.coefs_+model.intercepts_):np.testing.assert_array_equal(a,b)

    def test_resource_gate_exact_two_folds_one_fixed_candidate(self):
        for fold in ("fold_1", "fold_2"):
            spec = t.resource_gate_spec(self.protocol, fold)
            self.assertEqual(spec, self.candidate("random_forest"))
            self.assertEqual(spec.hyperparameters["numTrees"], 100)
        for fold in ("fold_3", "pilot", "validation", "test"):
            with self.assertRaises(ValueError): t.resource_gate_spec(self.protocol, fold)
        changed = copy.deepcopy(self.protocol)
        changed["algorithms"]["random_forest"]["candidates"][0]["parameters"]["numTrees"] = 99
        with self.assertRaises(ValueError): t.resource_gate_spec(changed, "fold_1")

    def test_xgboost_gate_is_candidate_a_cpu_two_folds_only_and_rejects_yaml_drift(self):
        for fold in ("fold_1", "fold_2"):
            spec = t.resource_gate_spec(self.protocol, fold, "xgboost")
            self.assertEqual(spec, self.candidate("xgboost"))
            self.assertEqual(spec.hyperparameters["n_estimators"], 200)
        for fold in ("fold_3", "pilot", "test", "validation"):
            with self.assertRaises(ValueError): t.resource_gate_spec(self.protocol, fold, "xgboost")
        for algorithm in ("lstm",):
            with self.assertRaises(ValueError): t.resource_gate_spec(self.protocol, "fold_1", algorithm)
        changed = copy.deepcopy(self.protocol)
        changed["algorithms"]["xgboost"]["candidates"][0]["parameters"]["n_estimators"] = 199
        with self.assertRaises(ValueError): t.resource_gate_spec(changed,"fold_1","xgboost")
        args=["--prepare-full-fold-resource-gate","--algorithm","xgboost","--fold","test"]
        with patch.object(t,"require_gate_resources") as resources,redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):t.main(args)
        resources.assert_not_called()

    def test_xgboost_full_gate_preserves_cohort_and_disables_official_metrics(self):
        for fold in ("fold_1", "fold_2"):
            with self.state(fold=fold) as original:
                def fit(state,spec,**kwargs):
                    self.assertEqual(spec,self.candidate("xgboost"))
                    self.assertFalse(kwargs["compute_metrics"]);self.assertTrue(kwargs["roundtrip"])
                    pd.testing.assert_frame_equal(state.fold["fit"],original.fold["fit"])
                    pd.testing.assert_frame_equal(state.fold["tune"],original.fold["tune"])
                    return None,dict(n_evaluated=len(state.fold["tune"]),coverage=1.0,roundtrip="PASS")
                with patch.object(p,"preflight_development_splits",return_value="fixture"), \
                     patch.object(t,"authenticate_projected_cv_train",return_value=original.source), \
                     patch.object(p,"_require_row_preflight"),patch.object(t,"fit_cv_candidate",side_effect=fit) as fitted:
                    result=t.run_full_fold_gate(MagicMock(),self.root,fold,prepare_gate=True,algorithm="xgboost")
                fitted.assert_called_once();self.assertEqual(result["candidate_id"],"xgb_small")
                self.assertFalse(result["selection_eligible"])
                self.assertIn("xgboost",result["versions"])
                import xgboost
                self.assertEqual(result["versions"]["xgboost"],xgboost.__version__)
                self.assertEqual(result["algorithm"],"xgboost")
                self.assertEqual(result["fold_id"],fold)
                self.assertEqual(result["purged_count"],1)
                self.assertEqual(result["fit_before_purge"],len(original.fold["fit"])+1)
                self.assertEqual(result["fit_rows"],len(original.fold["fit"]))
                self.assertEqual(result["tune_rows"],len(original.fold["tune"]))

    def test_cpu_xgboost_fold_fixture_unscaled_and_ubj_exact_roundtrip(self):
        import importlib.metadata as metadata
        try:metadata.version("xgboost-cpu")
        except metadata.PackageNotFoundError:self.skipTest("Pinned Docker ML image required")
        for fold in ("fold_1", "fold_2"):
            with self.projected_source_fixture() as (source,_,_):
                state=t.FoldPreprocessing(source,self.protocol,fold,"minimal")
                stages=[]
                with patch.object(p.FittedTabularState,"load",side_effect=AssertionError("official state")), \
                     patch.object(state.engine.scaler,"transform",side_effect=AssertionError("tree scaling")):
                    model,checks=t.fit_cv_candidate(state,self.candidate("xgboost"),compute_metrics=False,
                                                    roundtrip=True,on_stage=stages.append)
                self.assertEqual(model.get_params()["device"],"cpu")
                self.assertEqual(model.get_params()["n_jobs"],2)
                self.assertEqual(model.n_features_in_,len(state.engine.feature_order_))
                self.assertEqual(checks["roundtrip_policy"],"xgboost_cpu_ubj_exact_numeric_values")
                self.assertEqual(checks["roundtrip"],"PASS")
                self.assertIn("after_estimator_fit",stages)
                self.assertGreaterEqual(checks["prediction_seconds"],0)
                self.assertNotIn("rmse",checks)

    def test_resource_gate_optin_and_cli_reject_prefix_and_other_identity(self):
        with patch.object(p, "preflight_development_splits") as scan, self.assertRaises(PermissionError):
            t.run_full_fold_gate(MagicMock(), self.root, "fold_1")
        scan.assert_not_called()
        base = ["--prepare-full-fold-resource-gate", "--fold", "fold_1"]
        for extra in (["--prefix", "2048"], ["--algorithm", "lstm"], ["--candidate", "rf_medium"], ["--display", "terminal"]):
            with patch.object(t, "require_gate_resources") as resources, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(base+extra)
            resources.assert_not_called()

    def test_resource_gate_preflight_failure_prevents_fit(self):
        with patch.object(p, "preflight_development_splits", side_effect=PermissionError("pinned checksum")), \
             patch.object(t, "authenticate_projected_cv_train") as read, patch.object(t, "fit_cv_candidate") as fit, \
             self.assertRaises(PermissionError):
            t.run_full_fold_gate(MagicMock(), self.root, "fold_1", prepare_gate=True)
        read.assert_not_called(); fit.assert_not_called()

    def test_resource_gate_full_cohorts_no_official_state_no_metrics(self):
        for fold in ("fold_1", "fold_2"):
            with self.state(fold=fold) as original:
                expected = t.temporal_fold(original.source.frame, original.source.contract, self.protocol, fold)
                def fit(state, spec, **kwargs):
                    self.assertFalse(state.pilot)
                    self.assertFalse(kwargs["compute_metrics"]); self.assertTrue(kwargs["roundtrip"])
                    for part in ("fit", "tune"): pd.testing.assert_frame_equal(state.fold[part], expected[part])
                    return None, dict(n_evaluated=len(expected["tune"]), coverage=1.0, roundtrip="PASS")
                with patch.object(p, "preflight_development_splits", return_value="fixture_receipt"), \
                     patch.object(t, "authenticate_projected_cv_train", return_value=original.source) as auth, \
                     patch.object(p, "_require_row_preflight") as receipt, \
                     patch.object(t, "fit_cv_candidate", side_effect=fit) as fitted, \
                     patch.object(p.FittedTabularState, "load", side_effect=AssertionError("official statistics")):
                    result = t.run_full_fold_gate(MagicMock(), self.root, fold, prepare_gate=True)
                fitted.assert_called_once(); receipt.assert_called_once_with(original.source.contract, "fixture_receipt")
                self.assertEqual(auth.call_args.kwargs, {"preflight": "fixture_receipt"})
                self.assertEqual(result["fit_rows"], len(expected["fit"]))
                self.assertEqual(result["fit_before_purge"], len(expected["fit"])+len(expected["purged"]))
                self.assertEqual(result["purged_count"], 1)
                self.assertFalse(result["selection_eligible"])
                self.assertNotIn("rmse", result["checks"])

    def test_resource_gate_results_cannot_enter_candidate_ranking(self):
        results = self.results(); results[0]["metrics"]["resource_gate"] = True
        with self.assertRaises(ValueError): t.select_cv_candidate(self.protocol, "svr", "minimal", 1, results)

    def test_resource_gate_actual_cpu_and_ram_limits_required(self):
        with patch.object(t.Path, "is_file", return_value=False), self.assertRaises(PermissionError): t.require_gate_resources()
        with patch.object(t.Path, "is_file", return_value=True), \
             patch.object(t.Path, "read_text", side_effect=["2147483648", "200000 100000"]): t.require_gate_resources()
        with patch.object(t.Path, "is_file", return_value=True), \
             patch.object(t.Path, "read_text", return_value="4294967296"), self.assertRaises(PermissionError): t.require_gate_resources()

    def test_gate_failed_jvm_cleanup_preserves_primary_exception(self):
        spark = MagicMock(); spark.stop.side_effect = ConnectionError("JVM stopped")
        builder = MagicMock()
        for method in ("master", "appName", "config"): getattr(builder, method).return_value = builder
        builder.getOrCreate.return_value = spark
        with patch("pyspark.sql.SparkSession") as factory, patch.object(t, "require_gate_resources"), \
             patch.object(t, "run_full_fold_gate", side_effect=ValueError("original gate failure")), \
             patch.object(t, "gate_memory_observation", return_value=dict(peak_bytes=1, events=dict(oom_kill=1))):
            factory.builder = builder
            with self.assertRaisesRegex(ValueError, "original gate failure"):
                t.resource_gate_main(["--prepare-full-fold-resource-gate", "--project-root", str(self.root), "--fold", "fold_1"])

    def test_gate_memory_diagnostics_keep_oom_events(self):
        with patch.object(t.Path, "read_text", side_effect=["low 0\nhigh 0\nmax 2\noom 1\noom_kill 1\n", "2147000000"]):
            observed = t.gate_memory_observation()
        self.assertEqual(observed["events"]["oom_kill"], 1)
        self.assertEqual(observed["peak_bytes"], 2147000000)

    def test_projection_requires_original_full_receipt_before_read_or_collect(self):
        contract, _ = self.fixture(); spark = MagicMock(); spark.conf.get.return_value = "UTC"
        with patch.object(p, "resolve_preprocessing_contract", return_value=contract), \
             patch.object(p, "_require_published_manifest"), \
             patch.object(p, "_require_row_preflight", side_effect=PermissionError("full preflight missing")), \
             patch.object(p, "verify_split_integrity") as integrity, self.assertRaises(PermissionError):
            t.authenticate_projected_cv_train(spark, self.root, "minimal", 1, preflight=None)
        integrity.assert_not_called(); spark.read.parquet.assert_not_called()
        with patch.object(p, "resolve_preprocessing_contract", return_value=contract), \
             patch.object(p, "_require_published_manifest"), patch.object(p, "_require_row_preflight"), \
             patch.object(p, "verify_split_integrity", side_effect=ValueError("checksum mismatch")), self.assertRaises(ValueError):
            t.authenticate_projected_cv_train(spark, self.root, "minimal", 1, preflight="fixture")
        spark.read.parquet.assert_not_called()

    def test_projection_preserves_all_rows_order_keys_targets_and_missingness(self):
        with self.projected_source_fixture() as (source, wide, spark):
            self.assertEqual(len(source.frame.columns), 19)
            self.assertEqual(len(wide.columns), 45)
            self.assertFalse(any("provenance" in c for c in source.frame))
            pd.testing.assert_frame_equal(source.frame, wide[t.projected_columns(source.contract)])
            spark.read.parquet.return_value.select.assert_called_once_with(*t.projected_columns(source.contract))
            spark.read.parquet.return_value.toPandas.assert_not_called()  # Never collect the wide view.
            self.assertEqual(len(source.frame), len(wide))
            self.assertEqual(source.frame.wl_mean_lag_1h.isna().sum(), wide.wl_mean_lag_1h.isna().sum())
            spark.catalog.clearCache.assert_not_called()
            spark.read.parquet.return_value.unpersist.assert_not_called()

    def test_projection_rejects_changed_values_dropped_rows_and_test_scope(self):
        with self.projected_source_fixture() as (source, wide, _):
            source.frame.loc[0, "wl_mean_lag_3h"] = 999.0
            with self.assertRaises(ValueError): source.validate()
            dropped = source.frame.iloc[:-1].copy()
            with self.assertRaises(ValueError): replace(source, frame=dropped, digest=t._frame_digest(dropped)).validate()
            invalid = source.frame.copy(); invalid["split"] = "test"
            with self.assertRaises((ValueError, PermissionError)):
                replace(source, frame=invalid, digest=t._frame_digest(invalid)).validate()

    def test_projected_and_wide_fold_outputs_numerically_identical(self):
        for fs in p.FEATURE_SETS:
            with self.projected_source_fixture(fs) as (source, wide, _):
                legacy_contract = replace(source.contract, feature_set="extended",
                                          feature_names=tuple(source.contract.split_manifest["feature_sets"]["extended"]))
                legacy = t.CVTrainSource(legacy_contract, wide, t._frame_digest(wide), t._CV_TRAIN_PROOF)
                for fold_id in ("fold_1", "fold_2"):
                    before = t.FoldPreprocessing(legacy, self.protocol, fold_id, fs)
                    after = t.FoldPreprocessing(source, self.protocol, fold_id, fs)
                    pd.testing.assert_frame_equal(before.fold["purged"], after.fold["purged"])
                    np.testing.assert_array_equal(before.engine.imputer.statistics_, after.engine.imputer.statistics_)
                    np.testing.assert_array_equal(before.engine.scaler.mean_, after.engine.scaler.mean_)
                    np.testing.assert_array_equal(before.engine.scaler.scale_, after.engine.scaler.scale_)
                    self.assertEqual(before.engine.indicator_feature_names_, after.engine.indicator_feature_names_)
                    for algorithm in t.ALGORITHMS:
                        for partition in ("fit", "tune"):
                            old_meta, old_x = before.transform(self.candidate(algorithm, fs), partition=partition)
                            new_meta, new_x = after.transform(self.candidate(algorithm, fs), partition=partition)
                            pd.testing.assert_frame_equal(old_meta, new_meta)
                            np.testing.assert_array_equal(old_x, new_x)

    def test_tree_view_does_not_allocate_and_discard_scaled_numerics(self):
        with self.state() as state:
            # Exact pre-optimization tree path: scale, then overwrite numerics.
            frame = state.fold["tune"]
            reference = state.engine.transform(frame)
            reference[:, :len(state.names)] = state.engine.imputer.transform(p._pandas_matrix(frame, state.names))
            with patch.object(state.engine.scaler, "transform", side_effect=AssertionError("unneeded tree scaling")):
                for algorithm in ("random_forest", "xgboost"):
                    _, x = state.transform(self.candidate(algorithm), partition="tune")
                    self.assertEqual(x.shape[1], len(state.engine.feature_order_))
                    np.testing.assert_array_equal(reference, x)

    def test_projected_identity_and_untrusted_construction_blocked(self):
        with self.projected_source_fixture() as (source, _, _):
            with self.assertRaises(PermissionError): replace(source, _token=None).validate()
            with self.assertRaises(ValueError): t.FoldPreprocessing(source, self.protocol, "fold_1", "core")

    def test_memory_diagnostics_are_small_best_effort_and_never_fail_model(self):
        with patch.object(t.Path, "read_text", side_effect=OSError("unsupported")):
            observed = t.memory_checkpoint("fixture_missing_files")
        self.assertIsNone(observed["current_bytes"]); self.assertIsNone(observed["peak_bytes"])
        with patch("builtins.print", side_effect=BrokenPipeError("closed log")):
            self.assertEqual(t.memory_checkpoint("fixture_closed_log")["diagnostic_status"], "unavailable")

    def test_conditional_3g_gate_requires_this_step_oom_and_unchanged_implementation(self):
        evidence = dict(step="9D.1b", retry_ordinal=1, prior_container="tlcn-ml-9d1b-fixture-2g",
                        previous_limit_bytes=2147483648, image_id=self.protocol["resources"]["image_id"],
                        implementation_provenance_version=2,
                        implementation_files_sha256={name:t.sha(Path(t.__file__).with_name(name))
                                                     for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                        implementation_sha256=t.sha(t.__file__), protocol_sha256=t.sha(ROOT/"ml/config/tabular_protocol.yaml"),
                        exit_code=1, docker_oom_killed=True, cgroup_oom_kill=0, resource_headroom_verified=True)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_1"),2147483648)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_1",json.dumps(evidence)),3221225472)
        for change in (dict(retry_ordinal=2),dict(previous_limit_bytes=3221225472),dict(exit_code=0),
                       dict(docker_oom_killed=False),dict(resource_headroom_verified=False),dict(implementation_sha256="0"*64),
                       dict(prior_container="tlcn-ml-9d1-old-2g")):
            with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_1",json.dumps({**evidence,**change}))
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence))
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_1","not json")

    def test_3g_gate_checks_actual_cgroup_limit_and_memory_label(self):
        with patch.object(t.Path,"is_file",return_value=True), \
             patch.object(t.Path,"read_text",side_effect=["3221225472","200000 100000"]):
            t.require_gate_resources(expected_memory_bytes=3221225472)
        with patch.object(t.Path,"is_file",return_value=True), \
             patch.object(t.Path,"read_text",return_value="4294967296"),self.assertRaises(PermissionError):
            t.require_gate_resources(expected_memory_bytes=4294967296)
        with patch.object(t.Path,"read_text",side_effect=["oom 0\noom_kill 0\n","1234"]):
            self.assertEqual(t.gate_memory_observation(limit_bytes=3221225472)["limit_bytes"],3221225472)

    def test_fold2_3g_exception_requires_new_step_and_its_own_2g_oom(self):
        evidence = dict(step="9D.1c", retry_ordinal=1, prior_container="tlcn-ml-9d1c-fixture-2g",
                        previous_limit_bytes=2147483648, image_id=self.protocol["resources"]["image_id"],
                        implementation_provenance_version=2,
                        implementation_files_sha256={name:t.sha(Path(t.__file__).with_name(name))
                                                     for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                        implementation_sha256=t.sha(t.__file__), protocol_sha256=t.sha(ROOT/"ml/config/tabular_protocol.yaml"),
                        exit_code=1, docker_oom_killed=True, cgroup_oom_kill=0, resource_headroom_verified=True)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_2"),2147483648)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence)),3221225472)
        for change in (dict(step="9D.1b"),dict(prior_container="tlcn-ml-9d1b-old-2g"),dict(exit_code=0),
                       dict(docker_oom_killed=False),dict(resource_headroom_verified=False),dict(retry_ordinal=2),
                       dict(previous_limit_bytes=3221225472)):
            with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_2",json.dumps({**evidence,**change}))
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_1",json.dumps(evidence))

    def test_xgboost_3g_exception_requires_its_own_scope_algorithm_and_oom(self):
        evidence=dict(step="9D.2a",algorithm="xgboost",retry_ordinal=1,prior_container="tlcn-ml-9d2a-fixture-2g",
                      previous_limit_bytes=2147483648,image_id=self.protocol["resources"]["image_id"],
                      implementation_provenance_version=2,
                      implementation_files_sha256={name:t.sha(Path(t.__file__).with_name(name))
                                                   for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                      implementation_sha256=t.sha(t.__file__),protocol_sha256=t.sha(ROOT/"ml/config/tabular_protocol.yaml"),
                      exit_code=1,docker_oom_killed=True,cgroup_oom_kill=0,resource_headroom_verified=True)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_1",json.dumps(evidence),algorithm="xgboost"),3221225472)
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_1",json.dumps(evidence))
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="xgboost")
        for change in (dict(algorithm="random_forest"),dict(step="9D.1b"),dict(prior_container="tlcn-ml-9d1b-old-2g"),
                       dict(exit_code=0),dict(docker_oom_killed=False),dict(resource_headroom_verified=False),dict(retry_ordinal=2)):
            with self.assertRaises(PermissionError):
                t.gate_execution_memory(self.protocol,"fold_1",json.dumps({**evidence,**change}),algorithm="xgboost")

    def test_xgboost_fold2_retry_requires_own_verified_oom_not_fold1_evidence(self):
        evidence=dict(step="9D.2b",algorithm="xgboost",retry_ordinal=1,prior_container="tlcn-ml-9d2b-fixture-2g",
                      previous_limit_bytes=2147483648,image_id=self.protocol["resources"]["image_id"],
                      implementation_provenance_version=2,
                      implementation_files_sha256={name:t.sha(Path(t.__file__).with_name(name))
                                                   for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                      implementation_sha256=t.sha(t.__file__),protocol_sha256=t.sha(ROOT/"ml/config/tabular_protocol.yaml"),
                      exit_code=1,docker_oom_killed=True,cgroup_oom_kill=0,resource_headroom_verified=True)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_2",algorithm="xgboost"),2147483648)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="xgboost"),3221225472)
        for change in (dict(step="9D.2a"),dict(prior_container="tlcn-ml-9d2a-old-2g"),dict(algorithm="random_forest"),
                       dict(exit_code=0),dict(docker_oom_killed=False),dict(resource_headroom_verified=False),
                       dict(retry_ordinal=2),dict(previous_limit_bytes=3221225472),dict(implementation_sha256="0"*64)):
            with self.assertRaises(PermissionError):
                t.gate_execution_memory(self.protocol,"fold_2",json.dumps({**evidence,**change}),algorithm="xgboost")
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_1",json.dumps(evidence),algorithm="xgboost")
        with self.assertRaises(PermissionError):t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence))


    def test_factory_oom_evidence_requires_versioned_complete_implementation(self):
        evidence=dict(step="9D.4b",algorithm="mlp",retry_ordinal=1,prior_container="tlcn-ml-9d4b-fixture-2g",
                      previous_limit_bytes=2147483648,image_id=self.protocol["resources"]["image_id"],
                      implementation_sha256=t.sha(t.__file__),
                      implementation_provenance_version=2,
                      implementation_files_sha256={name:t.sha(Path(t.__file__).with_name(name))
                                                   for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                      protocol_sha256=t.sha(ROOT/"ml/config/tabular_protocol.yaml"),
                      exit_code=1,docker_oom_killed=True,cgroup_oom_kill=0,resource_headroom_verified=True)
        self.assertEqual(t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="mlp"),3221225472)
        for missing in ("implementation_provenance_version","implementation_files_sha256"):
            legacy=copy.deepcopy(evidence);legacy.pop(missing)
            with self.assertRaises(PermissionError):
                t.gate_execution_memory(self.protocol,"fold_2",json.dumps(legacy),algorithm="mlp")
        for version in (1,True,2.0,None):
            with self.assertRaises(PermissionError):
                t.gate_execution_memory(self.protocol,"fold_2",json.dumps({**evidence,"implementation_provenance_version":version}),algorithm="mlp")
        for files in ({"train_models.py":evidence["implementation_sha256"]},
                      {name:digest for name,digest in evidence["implementation_files_sha256"].items() if name!="resource_monitor.py"},
                      {**evidence["implementation_files_sha256"],"resource_monitor.py":"0"*64},
                      {name:digest for name,digest in evidence["implementation_files_sha256"].items() if name!="tabular_protocol.py"},
                      {**evidence["implementation_files_sha256"],"tabular_protocol.py":"0"*64},
                      {**evidence["implementation_files_sha256"],"model_factory.py":"0"*64},
                      {**evidence["implementation_files_sha256"],"train_models.py":"0"*64},
                      {**evidence["implementation_files_sha256"],"extra.py":"0"*64},None):
            with self.assertRaises(PermissionError):
                t.gate_execution_memory(self.protocol,"fold_2",json.dumps({**evidence,"implementation_files_sha256":files}),algorithm="mlp")
        actual_sha=t.sha
        def changed_factory(path):
            return "0"*64 if Path(path).name=="model_factory.py" else actual_sha(path)
        with patch.object(t,"sha",side_effect=changed_factory),self.assertRaises(PermissionError):
            t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="mlp")
        def changed_protocol(path):
            return "0"*64 if Path(path).name=="tabular_protocol.py" else actual_sha(path)
        with patch.object(t,"sha",side_effect=changed_protocol),self.assertRaises(PermissionError):
            t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="mlp")
        def changed_monitor(path):
            return "0"*64 if Path(path).name=="resource_monitor.py" else actual_sha(path)
        with patch.object(t,"sha",side_effect=changed_monitor),self.assertRaises(PermissionError):
            t.gate_execution_memory(self.protocol,"fold_2",json.dumps(evidence),algorithm="mlp")


class ProtocolExtractionTests(unittest.TestCase):
    """9E.2b: protocol/YAML and compatibility only; no estimator construction fit."""

    @classmethod
    def setUpClass(cls):
        cls.protocol = t.load_tabular_protocol(ROOT)

    def bindings(self):
        return dict(candidate_spec=t.protocol_spec, spec_type=t.ModelSpec,
                    algorithms=t.ALGORITHMS, feature_sets=t.FEATURE_SETS,
                    experiment_id=t.EXPERIMENT_ID, split_manifest_sha256=p.STEP6B_SPLIT_MANIFEST_SHA256,
                    required_params=t.REQUIRED_PARAMS, optional_params=t.OPTIONAL_PARAMS)

    def test_valid_yaml_loading_and_validation_return_identity(self):
        import tabular_protocol as module
        import yaml
        protocol=copy.deepcopy(self.protocol)
        with patch.object(t,"make_estimator",side_effect=AssertionError("protocol must not construct estimator")):
            self.assertIs(t.validate_tabular_protocol(protocol),protocol)
            self.assertIs(module.validate_tabular_protocol(protocol,**self.bindings()),protocol)
            self.assertEqual(t.load_tabular_protocol(),protocol)
        with tempfile.TemporaryDirectory(prefix="tlcn-protocol-yaml-fixture-") as temporary:
            root=Path(temporary);directory=root/"ml/config";directory.mkdir(parents=True)
            (directory/"tabular_protocol.yaml").write_text(yaml.safe_dump(protocol,sort_keys=False),encoding="utf-8")
            self.assertEqual(t.load_tabular_protocol(root),protocol)
            self.assertEqual(module.load_tabular_protocol(root,validator=t.validate_tabular_protocol),protocol)

    def test_public_signatures_modelspec_and_protocol_spec_identity(self):
        import inspect
        import evaluate_models
        self.assertEqual(str(inspect.signature(t.validate_tabular_protocol)),"(protocol)")
        self.assertEqual(inspect.signature(t.load_tabular_protocol).parameters["project_root"].default,t.PROJECT_ROOT)
        self.assertEqual(list(inspect.signature(t.protocol_spec).parameters),
                         ["protocol","algorithm","candidate_id","feature_set","horizon"])
        self.assertEqual(t.ModelSpec.__module__,"train_models")
        self.assertIs(evaluate_models.trainer.ModelSpec,t.ModelSpec)
        identities=set()
        for algorithm,panel in self.protocol["algorithms"].items():
            for candidate in panel["candidates"]:
                for feature_set in t.FEATURE_SETS:
                    for horizon in t.HORIZONS:
                        spec=t.protocol_spec(self.protocol,algorithm,candidate["id"],feature_set,horizon)
                        self.assertIs(type(spec),t.ModelSpec)
                        self.assertEqual(spec.hyperparameters,{**panel["fixed"],**candidate["parameters"]})
                        self.assertEqual(spec.seed,panel["seed"])
                        for fold in self.protocol["folds"]:
                            identities.add((algorithm,candidate["id"],feature_set,horizon,fold["id"]))
        self.assertEqual(len(identities),144);self.assertEqual(len(t.model_matrix()),36)
        for candidate in ("unknown_candidate",""):
            with self.assertRaisesRegex(ValueError,"Unknown/duplicate"):
                t.protocol_spec(self.protocol,"mlp",candidate,"minimal",1)

    def test_trainer_callbacks_are_resolved_at_call_time(self):
        import tabular_protocol as module
        original_spec=t.protocol_spec;original_validate=t.validate_tabular_protocol
        with patch.object(t,"protocol_spec",wraps=original_spec) as candidate:
            t.validate_tabular_protocol(self.protocol)
        self.assertEqual(candidate.call_count,8)
        with patch.object(t,"validate_tabular_protocol",wraps=original_validate) as validator:
            loaded=t.load_tabular_protocol(ROOT)
        validator.assert_called_once_with(loaded)
        with patch.object(t,"protocol_spec",side_effect=ValueError("candidate patch observed")):
            with self.assertRaisesRegex(ValueError,"candidate patch observed"):
                t.validate_tabular_protocol(self.protocol)
        with patch.object(t,"validate_tabular_protocol",side_effect=ValueError("validator patch observed")):
            with self.assertRaisesRegex(ValueError,"validator patch observed"):
                t.load_tabular_protocol(ROOT)
        with patch.object(module,"validate_tabular_protocol",return_value="fixture") as implementation:
            self.assertEqual(t.validate_tabular_protocol(self.protocol),"fixture")
        self.assertIs(implementation.call_args.kwargs["candidate_spec"],t.protocol_spec)
        self.assertIs(implementation.call_args.kwargs["spec_type"],t.ModelSpec)
        with patch.object(module,"load_tabular_protocol",return_value="fixture") as implementation:
            self.assertEqual(t.load_tabular_protocol(ROOT),"fixture")
        self.assertIs(implementation.call_args.kwargs["validator"],t.validate_tabular_protocol)

    def test_missing_invalid_callbacks_and_wrong_spec_result_fail_closed(self):
        import tabular_protocol as module
        with self.assertRaises(TypeError):module.validate_tabular_protocol(self.protocol)
        with self.assertRaises(TypeError):module.load_tabular_protocol(ROOT)
        for callback in (None,False,"not callable"):
            with self.assertRaises(TypeError):
                module.validate_tabular_protocol(self.protocol,**{**self.bindings(),"candidate_spec":callback})
            with patch.object(module.Path,"read_text") as read,self.assertRaises(TypeError):
                module.load_tabular_protocol(ROOT,validator=callback)
            read.assert_not_called()
        with self.assertRaises(TypeError):
            module.validate_tabular_protocol(self.protocol,**{**self.bindings(),"spec_type":None})
        for callback in (lambda *args:None,lambda *args:types.SimpleNamespace(hyperparameters={})):
            with self.assertRaisesRegex(TypeError,"ModelSpec type"):
                module.validate_tabular_protocol(self.protocol,**{**self.bindings(),"candidate_spec":callback})
        for callback in (lambda value:None,lambda value:copy.deepcopy(value)):
            with self.assertRaisesRegex(ValueError,"same validated protocol"):
                module.load_tabular_protocol(ROOT,validator=callback)

    def test_invalid_protocol_mutations_are_rejected_by_public_and_module_apis(self):
        import tabular_protocol as module
        cases=[
            (("schema_version",),2),(("protocol_id",),"other"),(("experiment_id",),"primary"),(("seed",),7),
            (("split_manifest_sha256",),"0"*64),(("folds",0,"fit_start"),"2020-01-01"),
            (("folds",1,"tune_start"),"2024-01-01"),(("scope","target_years"),[2021,2022,2024]),
            (("scope","horizons"),[1,3]),(("scope","feature_sets"),["minimal","core14","extended"]),
            (("scope","timezone"),"UTC"),(("scope","assignment"),"forecast_origin"),
            (("boundary","purge_fit_tail_hours"),0),(("boundary","tune_embargo_hours"),1),
            (("preprocessing","official_full_train_states_in_cv"),"allowed"),(("preprocessing","indicators_scaled"),True),
            (("resources","cpu_limit"),4),(("resources","memory_limit_mib"),3072),
            (("resources","concurrency"),2),(("resources","spark_master"),"local[*]"),
            (("resources","gpu"),"allowed"),(("resources","spark_session_timezone"),"Asia/Ho_Chi_Minh"),
            (("resources","per_fit_wall_seconds"),3600),(("selection","primary"),"validation_rmse"),
            (("selection","secondary"),"r2"),(("selection","fold_weighting"),"weighted"),
            (("selection","required_coverage"),0.9),(("selection","require_success_all_folds"),False),
            (("selection","rmse_tie_absolute_tolerance"),0.01),(("selection","mae_tie_absolute_tolerance"),0.01),
            (("budget","cv_estimator_fits"),143),(("budget","final_train_fits"),35),
            (("pilot","fit_prefix_rows_max"),2049),(("pilot","scores_eligible_for_selection"),True),
            (("final_training","train_plus_validation_refit"),"allowed"),(("final_training","test_2025"),"unlocked"),
            (("algorithms","svr","seed"),42),
            (("algorithms","random_forest","candidates",0,"parameters","maxDepth"),11),
            (("algorithms","random_forest","candidates",0,"parameters","numTrees"),151),
            (("algorithms","xgboost","device"),"cuda"),(("algorithms","xgboost","fixed","n_jobs"),3),
            (("algorithms","xgboost","candidates",0,"parameters","subsample"),1.1),
            (("algorithms","svr","fixed","kernel"),"linear"),(("algorithms","svr","fixed","cache_size"),128),
            (("algorithms","mlp","fixed","shuffle"),True),(("algorithms","mlp","fixed","early_stopping"),True),
            (("algorithms","mlp","fixed","solver"),"lbfgs"),
            (("algorithms","mlp","candidates",0,"parameters","hidden_layer_sizes"),[97]),
            (("algorithms","mlp","candidates",0,"parameters","alpha"),0),
        ]
        for path,value in cases:
            with self.subTest(path=path,value=value):
                changed=copy.deepcopy(self.protocol);parent=changed
                for part in path[:-1]:parent=parent[part]
                parent[path[-1]]=value
                with self.assertRaises(ValueError) as public:t.validate_tabular_protocol(changed)
                with self.assertRaises(ValueError) as direct:module.validate_tabular_protocol(changed,**self.bindings())
                self.assertEqual(str(public.exception),str(direct.exception))

    def test_candidate_structure_and_unknown_parameters_remain_fail_closed(self):
        mutations=[]
        changed=copy.deepcopy(self.protocol);changed["algorithms"].pop("svr");mutations.append(changed)
        changed=copy.deepcopy(self.protocol);changed["algorithms"]["lstm"]={};mutations.append(changed)
        changed=copy.deepcopy(self.protocol);changed["algorithms"]["mlp"]["candidates"].append(copy.deepcopy(changed["algorithms"]["mlp"]["candidates"][0]));mutations.append(changed)
        changed=copy.deepcopy(self.protocol);changed["algorithms"]["mlp"]["candidates"][1]["id"]="mlp_small";mutations.append(changed)
        changed=copy.deepcopy(self.protocol);changed["algorithms"]["svr"]["candidates"][0]["parameters"]["unknown"]=1;mutations.append(changed)
        changed=copy.deepcopy(self.protocol);changed["algorithms"]["random_forest"]["candidates"][0]["parameters"]["maxBins"]=32;mutations.append(changed)
        changed=copy.deepcopy(self.protocol);changed["algorithms"]["xgboost"]["candidates"][0]["parameters"]["learning_rate"]=float("nan");mutations.append(changed)
        for changed in mutations:
            with self.assertRaises(ValueError):t.validate_tabular_protocol(changed)
        for horizon in (0,2,2025):
            with self.assertRaises(ValueError):t.protocol_spec(self.protocol,"svr","svr_regularized","minimal",horizon)
        with self.assertRaises(ValueError):t.protocol_spec(self.protocol,"svr","svr_regularized","core14",1)

    def test_yaml_and_input_error_contracts_remain_observable(self):
        import yaml
        with tempfile.TemporaryDirectory(prefix="tlcn-protocol-errors-fixture-") as temporary:
            root=Path(temporary);directory=root/"ml/config";directory.mkdir(parents=True)
            path=directory/"tabular_protocol.yaml"
            with self.assertRaises(FileNotFoundError):t.load_tabular_protocol(root)
            path.write_text("[unfinished",encoding="utf-8")
            with self.assertRaises(yaml.YAMLError):t.load_tabular_protocol(root)
            path.write_text("",encoding="utf-8")
            with self.assertRaises(AttributeError):t.load_tabular_protocol(root)
            path.write_text("schema_version: 99",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Unsupported protocol identity"):t.load_tabular_protocol(root)
        for protocol in (None,[]):
            with self.assertRaises(AttributeError):t.validate_tabular_protocol(protocol)

    def test_leaf_import_orders_cli_and_factory_identity(self):
        import ast,subprocess
        path=ROOT/"ml/src/tabular_protocol.py";tree=ast.parse(path.read_text())
        self.assertEqual([node.name for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef))],
                         ["validate_tabular_protocol","load_tabular_protocol"])
        leaf="import sys;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");import tabular_protocol;assert not {'train_models','model_factory','preprocessing','common','pyspark','sklearn','xgboost'}.intersection(sys.modules)"
        subprocess.run([sys.executable,"-B","-c",leaf],check=True,capture_output=True,text=True)
        for order in (("tabular_protocol","train_models","evaluate_models"),("evaluate_models","train_models","tabular_protocol")):
            script=("import sys,importlib;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");"+
                    "mods=[importlib.import_module(name) for name in "+repr(order)+"];"+
                    "import train_models as t,tabular_protocol as p,evaluate_models as e,model_factory as f;"+
                    "assert t._tabular_protocol is p and t._model_factory is f and e.trainer is t;"+
                    "assert t.ModelSpec.__module__=='train_models'")
            subprocess.run([sys.executable,"-B","-c",script],check=True,capture_output=True,text=True)
        for mode in ([],["--prepare-controlled-pilot"],["--prepare-full-fold-resource-gate"]):
            result=subprocess.run([sys.executable,"-B",str(ROOT/"ml/src/train_models.py"),*mode,"--help"],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(t._estimator_implementation_sha256(),
                         {name:t.sha(ROOT/"ml/src"/name) for name in ("train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")})



@unittest.skipUnless(os.environ.get("TLCN_RUN_PROTOCOL_SPARK") == "1", "Explicit isolated Spark fixture test")
class ProtocolSparkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession
        TemporalProtocolTests.setUpClass()
        cls.helper = TemporalProtocolTests(methodName="runTest")
        cls.spark = (SparkSession.builder.master("local[2]").appName("TLCN-9B2-Synthetic-CV")
                     .config("spark.sql.session.timeZone", "UTC").config("spark.sql.shuffle.partitions", "2")
                     .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()
        TemporalProtocolTests.tearDownClass()

    def test_rf_fold_input_dynamic_dimension_and_key_alignment(self):
        with self.helper.state() as state:
            stages = []
            def observe(stage):
                stages.append(t.memory_checkpoint(stage, self.spark))
            model, metrics = t.fit_cv_candidate(state, self.helper.candidate("random_forest"), spark=self.spark,
                                                roundtrip=True, on_stage=observe)
            self.assertEqual(model.numFeatures, 10)
            self.assertEqual(model.getNumTrees, 100)
            self.assertEqual(metrics["n_evaluated"], len(state.fold["tune"]))
            self.assertEqual(metrics["cohort_digest"], state.fold["cohort_digest"])
            self.assertEqual(metrics["coverage"], 1.0)
            self.assertEqual(metrics["roundtrip"], "PASS")
            self.assertEqual([item["stage"] for item in stages], ["after_transformation", "after_rf_input_preparation",
                                                                  "before_estimator_construction", "before_estimator_fit", "after_estimator_fit"])
            self.assertTrue(all(item["python_rss_bytes"] > 0 for item in stages))
            self.assertTrue(all(item["limit_bytes"] == 2147483648 for item in stages))

    def test_projected_rf_spark_vectors_targets_and_order_match_wide_reference(self):
        with self.helper.projected_source_fixture() as (source, wide, _):
            extended = replace(source.contract, feature_set="extended",
                               feature_names=tuple(source.contract.split_manifest["feature_sets"]["extended"]))
            legacy = t.CVTrainSource(extended, wide, t._frame_digest(wide), t._CV_TRAIN_PROOF)
            before = t.FoldPreprocessing(legacy, self.helper.protocol, "fold_1", "minimal")
            after = t.FoldPreprocessing(source, self.helper.protocol, "fold_1", "minimal")
            spec = self.helper.candidate("random_forest")
            fit_meta, old_fit = before.transform(spec, partition="fit")
            tune_meta, old_tune = before.transform(spec, partition="tune")
            new_fit_meta, new_fit = after.transform(spec, partition="fit")
            new_tune_meta, new_tune = after.transform(spec, partition="tune")
            pd.testing.assert_frame_equal(fit_meta, new_fit_meta)
            pd.testing.assert_frame_equal(tune_meta, new_tune_meta)
            train, tune = t.prepare_rf_inputs(self.spark, new_fit_meta, new_tune_meta, new_fit, new_tune)
            train_rows, tune_rows = train.collect(), tune.collect()
            self.assertEqual(train.columns, ["target_water_level", "features"])
            self.assertEqual(tune.columns, ["_row", "features"])
            np.testing.assert_array_equal(np.array([row.features.toArray() for row in train_rows]), old_fit)
            np.testing.assert_array_equal(np.array([row.features.toArray() for row in tune_rows]), old_tune)
            np.testing.assert_array_equal([row.target_water_level for row in train_rows], fit_meta.target_water_level)
            self.assertEqual([row._row for row in tune_rows], list(range(len(tune_meta))))


if __name__ == "__main__": unittest.main()
