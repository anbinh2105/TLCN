"""Synthetic tests for the two-runtime, memory-only Validation handoff."""
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

from ml.final_v1 import cohort
from ml.validation_v1 import two_stage_validation as two
from ml.final_v1.policy import ContractError


def _fixture(algorithm="xgboost"):
    h = 1
    frame = pd.DataFrame({
        "location_id": ["CAN_THO_URBAN_CENTER"] * 2,
        "forecast_origin": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00"]).astype("datetime64[ns]"),
        "horizon_hours": [h, h],
        "feature_cutoff_time": pd.to_datetime(["2023-12-31 23:00", "2024-01-01 00:00"]).astype("datetime64[ns]"),
        "target_time": pd.to_datetime(["2024-01-01 01:00", "2024-01-01 02:00"]).astype("datetime64[ns]"),
        "target_water_level": [1.25, 2.5],
        "target_usable": [True, True], "target_is_valid": [True, True],
        "experiment_id": [cohort.EXPERIMENT] * 2, "split": ["validation"] * 2,
        "feature_a": [0.0, 1.0], "feature_a__missing": [0.0, 0.0],
    })
    frame.insert(0, "_row_order", [0, 1])
    rows = two._boundary_rows(frame, h)
    membership = cohort.membership_digest(rows)
    candidate = {"random_forest": "rf_medium", "xgboost": "xgb_regularized",
                 "svr": "svr_regularized", "mlp": "mlp_regularized"}[algorithm]
    task = {"id": f"{algorithm}__minimal__1", "algorithm": algorithm,
            "feature_set": "minimal", "horizon": 1, "candidate_id": candidate}
    context = {"final_run_id": "final_v1_cohorts_002", "validation_membership_sha256": membership,
               "validation_rows": 2, "cohort_content_sha256": "c" * 64,
               "cohort_manifest_sha256": "d" * 64, "feature_names": ["feature_a"]}
    state_binding = {"sha256": "a" * 64, "manifest_file_sha256": "b" * 64,
                     "context": context, "transformed_feature_order": ["feature_a", "feature_a__missing"]}
    plan = SimpleNamespace(sha256="e" * 64,
        body={"final_run_id": context["final_run_id"], "tasks": [task],
              "states": {"minimal/1": state_binding}, "historical": {"source": "synthetic"},
              "implementation": {"files": ["synthetic"]}})
    proof = {"directory": rf"C:\synthetic\ml\models\final_runs\final_v1_train_001\models\{algorithm}\minimal\horizon_1h",
             "metadata_sha256": "f" * 64, "model_inventory_sha256": "1" * 64}
    status = {"verified_artifacts": {task["id"]: proof}}
    columns = ["_row_order"] + two.prep.prep.SAMPLE_COLUMNS + state_binding["transformed_feature_order"]
    table = pa.Table.from_pandas(frame[columns], preserve_index=False)
    core = dict(
        schema_name="tlcn.final_validation_arrow_handoff", schema_version=1,
        training_run_id=two.TRAINING_RUN_ID, final_run_id=context["final_run_id"],
        task_id=task["id"], candidate_id=task["candidate_id"], algorithm=algorithm,
        feature_set="minimal", horizon=1, location="CAN_THO_URBAN_CENTER", plan_sha256=plan.sha256,
        checkpoint_sha256=None, frozen_selection_sha256=two.FROZEN_SELECTION_SHA256,
        historical_references=plan.body["historical"],
        final_implementation=plan.body["implementation"], split_manifest_sha256=two.SPLIT_SHA256,
        validation_source_files=[{"path": f"{cohort.EXPERIMENT}/validation/horizon_1h/part-000.parquet",
                                  "sha256": "2" * 64}],
        validation_membership_sha256=membership,
        source_ordered_row_keys_sha256=two._ordered_key_digest(frame),
        ordered_row_keys_sha256=two._ordered_key_digest(frame), row_count=2,
        sample_columns=two.prep.prep.SAMPLE_COLUMNS,
        feature_order=state_binding["transformed_feature_order"], feature_set_features=["feature_a"],
        preprocessing_state_sha256=state_binding["sha256"],
        preprocessing_manifest_sha256=state_binding["manifest_file_sha256"],
        preprocessing_runtime={"python": "3.12.10", "numpy": "2.5.4", "sklearn": "1.9.1"},
        cohort_content_sha256=context["cohort_content_sha256"],
        cohort_manifest_sha256=context["cohort_manifest_sha256"],
        model_metadata_sha256=proof["metadata_sha256"], model_artifact_proof=proof,
        transformed_view="standardized" if algorithm in ("svr", "mlp") else "unscaled", split="validation",
        target_interval=["2024-01-01T00:00:00", "2025-01-01T00:00:00"],
        pyarrow_writer_version=pa.__version__)
    return frame, table, core, plan, status, task


def _worker_status(status, checkpoint, task):
    proof = dict(status["verified_artifacts"][task["id"]])
    proof["directory"] = str(two.final._model_path(checkpoint.parent, task))
    return {"verified_artifacts": {task["id"]: proof}}


class TwoStageHandoffTests(unittest.TestCase):
    def _integrated_stage_a_fixture(self, algorithm):
        """Build a valid in-memory frozen state and Validation table; no fitting or source rows."""
        from ml.final_v1 import final_preprocessing_runner as prep
        from ml.final_v1.policy import canonical_json, digest

        root = two.ROOT
        config = two.validation._frozen_preprocessing_config(root)
        names = list(config.names("minimal", 1))
        frame = pd.DataFrame({
            "location_id": ["CAN_THO_URBAN_CENTER"] * 3,
            "forecast_origin": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00"]),
            "horizon_hours": [1, 1, 1],
            "feature_cutoff_time": pd.to_datetime(["2023-12-31 23:00", "2024-01-01 00:00", "2024-01-01 01:00"]),
            "target_time": pd.to_datetime(["2024-01-01 01:00", "2024-01-01 02:00", "2024-01-01 03:00"]),
            "target_water_level": [1.0, 2.0, 4.0],
            "target_usable": [True] * 3, "target_is_valid": [True] * 3,
            "experiment_id": [cohort.EXPERIMENT] * 3, "split": ["validation"] * 3,
        })
        for index, name in enumerate(names):
            frame[name] = [float(index + 1), np.nan if index == 0 else float(index + 2), float(index + 3)]
        rows = two._boundary_rows(frame, 1)
        membership = cohort.membership_digest(rows)
        context_payload = dict(
            schema_name="tlcn.final_preprocessing_input", schema_version=1,
            final_run_id=two.COHORT_RUN_ID, horizon=1, feature_set="minimal", fit_rows=5,
            fit_split="train", feature_names=names,
            feature_manifest_sha256=config.feature_sha256, protocol_sha256=config.protocol_sha256,
            config_sha256=config.sha256, cohort_content_sha256="c" * 64,
            cohort_manifest_sha256="d" * 64, table_snapshot_sha256="e" * 64,
            cohort_membership_sha256="f" * 64, validation_membership_sha256=membership,
            validation_rows=len(frame), validation_minimum_cutoff="2023-12-31T23:00:00",
            latest_fit_target="2023-12-31T22:00:00", policy_sha256="a" * 64,
            frozen_selection_sha256=two.FROZEN_SELECTION_SHA256,
            historical_engine_files=prep._engine_identity(),
            runner_source_sha256=prep.sha(Path(prep.__file__).read_bytes()),
            scope="SYNTHETIC_FIXTURE")
        context = prep.FitContext(canonical_json(context_payload).encode())
        indicator_names = names[:1]
        state_payload = dict(
            schema_name="tlcn.final_preprocessing_state", schema_version=1,
            context=context_payload, context_sha256=context.sha256, policy=prep.prep.STATE_POLICY,
            runtime=prep._runtime(), fit_split="train", fit_rows=5, raw_feature_order=names,
            train_missing_counts=[1] + [0] * (len(names) - 1),
            indicator_feature_names=indicator_names, indicator_count=1,
            transformed_feature_order=names + [indicator_names[0] + "__missing"],
            transformed_dimension=len(names) + 1,
            medians=[float(i + 1) for i in range(len(names))],
            scaler=dict(mean=[0.0] * len(names), variance=[1.0] * len(names),
                        scale=[1.0] * len(names), fit_rows=5),
            constant_train_features=[])
        state_payload["payload_sha256"] = digest(state_payload)
        state = prep.FinalPreprocessingState(canonical_json(state_payload).encode(), context)
        state.validate()
        candidate = {"random_forest": "rf_medium", "xgboost": "xgb_regularized",
                     "svr": "svr_regularized", "mlp": "mlp_regularized"}[algorithm]
        task = dict(id=f"{algorithm}__minimal__1", algorithm=algorithm,
                    feature_set="minimal", horizon=1, candidate_id=candidate)
        state_binding = dict(sha256="1" * 64, manifest_file_sha256="2" * 64,
            context=context_payload, transformed_feature_order=state_payload["transformed_feature_order"])
        proof = dict(directory=rf"C:\synthetic\ml\models\final_runs\{two.TRAINING_RUN_ID}\models\{algorithm}\minimal\horizon_1h",
                     metadata_sha256="3" * 64, model_inventory_sha256="4" * 64)
        plan = SimpleNamespace(sha256="5" * 64, body=dict(
            final_run_id=two.COHORT_RUN_ID, tasks=[task], states={"minimal/1": state_binding},
            historical={"source_identity": "synthetic", "split_manifest_sha256": two.SPLIT_SHA256},
            implementation={"files": ["synthetic"]}))
        status = {"verified_artifacts": {task["id"]: proof}}
        source = f"{cohort.EXPERIMENT}/validation/horizon_1h/part-000.parquet"
        contract = SimpleNamespace(split_manifest_sha256=two.SPLIT_SHA256,
            split_manifest={"output_sha256": {source: "6" * 64}})
        return root, config, frame, context, state, task, state_binding, plan, status, contract, source

    def test_prepare_handoff_integrates_real_frozen_transform_without_fit(self):
        from ml.final_v1 import final_preprocessing_runner as prep

        for algorithm in ("random_forest", "xgboost", "svr", "mlp"):
            (root, config, frame, context, state, task, binding, plan, status,
             contract, source) = self._integrated_stage_a_fixture(algorithm)
            with tempfile.TemporaryDirectory() as temp:
                checkpoint = Path(temp) / "checkpoint.sqlite3"
                checkpoint.write_bytes(b"synthetic-checkpoint")
                with patch.object(two.validation, "_checkpoint_plan", return_value=(checkpoint, status, plan)), \
                     patch.object(two.validation, "_load_state", return_value=state), \
                     patch.object(two.validation, "_read_validation", return_value=(frame, contract)):
                    raw = two.prepare_handoff(root, algorithm=algorithm, feature_set="minimal", horizon=1)
                if algorithm == "xgboost":
                    class SyntheticModel:
                        def predict(self, matrix): return np.asarray([1.1, 2.1, 3.1])[:len(matrix)]
                    with patch.object(two.validation, "_checkpoint_plan",
                                      return_value=(checkpoint, _worker_status(status, checkpoint, task), plan)), \
                         patch.object(two.validation, "_load_model", return_value=(SyntheticModel(), {"metadata_sha256": "9" * 64})), \
                         patch.object(two, "_projected_validation_roster", return_value={source: "6" * 64}), \
                         patch.dict(two.os.environ, {"TLCN_VALIDATION_HOST_PROJECT_ROOT": r"C:\synthetic"}):
                        result = two.worker_evaluate(raw, algorithm=algorithm, feature_set="minimal", horizon=1)
                    self.assertEqual(result["metrics"]["n_evaluated"], 3)
                    self.assertEqual(result["metrics"]["n_eligible"], 3)
                    self.assertEqual(result["metrics"]["coverage"], 1.0)
                    self.assertAlmostEqual(result["metrics"]["mae"], 1.1 / 3)
                    self.assertAlmostEqual(result["metrics"]["rmse"], ((0.1**2 + 0.1**2 + 0.9**2) / 3) ** 0.5)
                    self.assertAlmostEqual(result["metrics"]["r2"], 1 - 0.83 / (14 / 3))
                    self.assertFalse(result["predictions_written"])
                    self.assertFalse(result["test_accessed"])
                    self.assertEqual(result["model_metadata_sha256"], "3" * 64)
            header, table = two._decode(raw)
            self.assertEqual(header["row_count"], len(frame))
            self.assertEqual(table.column_names, ["_row_order"] + prep.prep.SAMPLE_COLUMNS + binding["transformed_feature_order"])
            transformed = table.to_pandas()
            self.assertEqual(transformed["_row_order"].tolist(), [0, 1, 2])
            self.assertEqual(transformed["target_water_level"].tolist(), frame["target_water_level"].tolist())
            self.assertEqual(transformed[binding["transformed_feature_order"][-1]].tolist(), [0.0, 1.0, 0.0])
            self.assertEqual(header["validation_source_files"], [{"path": source, "sha256": "6" * 64}])

    def test_worker_runs_synthetic_inference_and_metrics_for_all_algorithms(self):
        class PredictModel:
            def predict(self, matrix):
                return np.asarray([1.2, 2.4][:len(matrix)], dtype=float)

        class Scored:
            def __init__(self, rows): self.rows = rows
            def select(self, *_): return self
            def toPandas(self): return pd.DataFrame(self.rows, columns=["_row", "prediction"])

        class FakeSpark:
            def __init__(self): self.sparkContext = SimpleNamespace(setLogLevel=lambda *_: None)
            def createDataFrame(self, rows, _): self.rows = rows; return rows
            def stop(self): self.stopped = True

        class Builder:
            def master(self, *_): return self
            def appName(self, *_): return self
            def config(self, *_): return self
            def getOrCreate(self): return FakeSpark()

        class RandomForestModel:
            def transform(self, rows):
                return Scored([(row[0], value) for row, value in zip(rows, (1.2, 2.4))])

        pyspark = ModuleType("pyspark")
        pyspark_sql = ModuleType("pyspark.sql")
        pyspark_sql.SparkSession = SimpleNamespace(builder=Builder())
        pyspark_ml = ModuleType("pyspark.ml")
        pyspark_linalg = ModuleType("pyspark.ml.linalg")
        pyspark_linalg.Vectors = SimpleNamespace(dense=lambda values: list(values))
        for algorithm in ("random_forest", "xgboost", "svr", "mlp"):
            _, table, core, plan, status, task = _fixture(algorithm)
            with tempfile.TemporaryDirectory() as temp:
                checkpoint = Path(temp) / "checkpoint.sqlite3"
                checkpoint.write_bytes(b"synthetic-checkpoint")
                core["checkpoint_sha256"] = two._sha(checkpoint.read_bytes())
                raw = two._encode(core, table)
                fake_model = RandomForestModel() if algorithm == "random_forest" else PredictModel()
                modules = {"pyspark": pyspark, "pyspark.sql": pyspark_sql,
                           "pyspark.ml": pyspark_ml, "pyspark.ml.linalg": pyspark_linalg}
                with patch.dict(sys.modules, modules), \
                     patch.object(two.validation, "_checkpoint_plan",
                                  return_value=(checkpoint, _worker_status(status, checkpoint, task), plan)), \
                     patch.object(two.validation, "_load_model", return_value=(fake_model, {"metadata_sha256": "9" * 64})), \
                     patch.object(two, "_projected_validation_roster", return_value={
                         f"{cohort.EXPERIMENT}/validation/horizon_1h/part-000.parquet": "2" * 64}), \
                     patch.dict(two.os.environ, {"TLCN_VALIDATION_HOST_PROJECT_ROOT": r"C:\synthetic"}):
                    result = two.worker_evaluate(raw, algorithm=algorithm, feature_set="minimal", horizon=1)
            self.assertEqual(result["metrics"]["n_evaluated"], 2)
            self.assertEqual(result["metrics"]["n_eligible"], 2)
            self.assertEqual(result["metrics"]["coverage"], 1.0)
            self.assertAlmostEqual(result["metrics"]["mae"], 0.075)
            self.assertEqual(result["split"], "validation_2024")
            self.assertFalse(result["test_accessed"])
            self.assertEqual(result["model_metadata_sha256"], "f" * 64)

    def test_synthetic_handoff_round_trip_binds_provenance_schema_and_order(self):
        frame, table, core, plan, status, task = _fixture()
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint.sqlite3"
            checkpoint.write_bytes(b"synthetic-checkpoint")
            core["checkpoint_sha256"] = two._sha(checkpoint.read_bytes())
            raw = two._encode(core, table)
            header, decoded = two._decode(raw)
            with patch.object(two, "_projected_validation_roster", return_value={
                    f"{cohort.EXPERIMENT}/validation/horizon_1h/part-000.parquet": "2" * 64}), \
                 patch.dict(two.os.environ, {"TLCN_VALIDATION_HOST_PROJECT_ROOT": r"C:\synthetic"}):
                checked = two._validate_handoff(header, decoded, plan=plan,
                                                 status=_worker_status(status, checkpoint, task),
                                                 checkpoint=checkpoint, task=task)
        self.assertEqual(checked["_row_order"].tolist(), [0, 1])
        self.assertEqual(checked["target_water_level"].tolist(), [1.25, 2.5])
        self.assertEqual(header["row_count"], 2)

    def test_tampered_arrow_payload_fails_before_inference(self):
        _, table, core, *_ = _fixture()
        raw = two._encode(core, table)
        tampered = raw[:-1] + bytes([raw[-1] ^ 1])
        with self.assertRaisesRegex(ContractError, "payload checksum"):
            two._decode(tampered)

    def test_reordered_rows_fail_even_when_envelope_is_rehashed(self):
        frame, table, core, plan, status, task = _fixture()
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint.sqlite3"
            checkpoint.write_bytes(b"synthetic-checkpoint")
            core["checkpoint_sha256"] = two._sha(checkpoint.read_bytes())
            reordered = table.take(pa.array([1, 0], type=pa.int64()))
            header, decoded = two._decode(two._encode(core, reordered))
            with patch.object(two, "_projected_validation_roster", return_value={
                    f"{cohort.EXPERIMENT}/validation/horizon_1h/part-000.parquet": "2" * 64}), \
                 patch.dict(two.os.environ, {"TLCN_VALIDATION_HOST_PROJECT_ROOT": r"C:\synthetic"}):
                with self.assertRaisesRegex(ContractError, "row order"):
                    two._validate_handoff(header, decoded, plan=plan,
                                          status=_worker_status(status, checkpoint, task),
                                          checkpoint=checkpoint, task=task)

    def test_wrong_task_horizon_or_transformation_view_fails(self):
        _, table, core, plan, status, task = _fixture()
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint.sqlite3"
            checkpoint.write_bytes(b"synthetic-checkpoint")
            core["checkpoint_sha256"] = two._sha(checkpoint.read_bytes())
            header, decoded = two._decode(two._encode(dict(core, horizon=3), table))
            with self.assertRaisesRegex(ContractError, "identity mismatch"):
                two._validate_handoff(header, decoded, plan=plan, status=status,
                                      checkpoint=checkpoint, task=task)

    def test_four_algorithms_keep_their_frozen_scaling_views(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint.sqlite3"
            checkpoint.write_bytes(b"synthetic-checkpoint")
            for algorithm in ("random_forest", "xgboost", "svr", "mlp"):
                _, table, core, plan, status, task = _fixture(algorithm)
                core["checkpoint_sha256"] = two._sha(checkpoint.read_bytes())
                raw = two._encode(core, table)
                header, decoded = two._decode(raw)
                with self.subTest(algorithm=algorithm), patch.object(two, "_projected_validation_roster", return_value={
                        f"{cohort.EXPERIMENT}/validation/horizon_1h/part-000.parquet": "2" * 64}), \
                     patch.dict(two.os.environ, {"TLCN_VALIDATION_HOST_PROJECT_ROOT": r"C:\synthetic"}):
                    two._validate_handoff(header, decoded, plan=plan,
                                         status=_worker_status(status, checkpoint, task),
                                         checkpoint=checkpoint, task=task)

    def test_inference_mounts_exclude_all_split_and_preprocessing_data(self):
        with tempfile.TemporaryDirectory() as temp:
            projected = Path(temp) / "projection"
            (projected / "ml").mkdir(parents=True)
            mounts = two._inference_mounts(two.ROOT, projected)
        targets = {target for _, target in mounts}
        self.assertFalse(any("/data/splits/" in target or "/preprocessing/" in target
                             or "/test/" in target.lower() for target in targets))
        self.assertIn(f"/opt/project/ml/models/final_runs/{two.TRAINING_RUN_ID}", targets)

    def test_stage_a_runtime_mismatch_fails_before_docker_or_validation_read(self):
        with patch.object(two.prep, "_runtime", return_value={"python": "wrong"}), \
             patch.object(two.docker, "_windows_available_memory", side_effect=AssertionError("too late")), \
             patch.object(two, "prepare_handoff", side_effect=AssertionError("must not read rows")):
            with self.assertRaisesRegex(ContractError, "Stage A Python"):
                two.run_one(algorithm="xgboost", feature_set="minimal", horizon=1)

    def test_wall_clock_unit_upcast_is_exact_and_timezone_is_rejected(self):
        frame, *_ = _fixture()
        original = frame.copy()
        for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
            frame[name] = frame[name].astype("datetime64[us]")
        converted = two._wall_clock_ns(frame)
        self.assertEqual(converted["target_time"].astype("datetime64[us]").tolist(),
                         frame["target_time"].tolist())
        self.assertEqual(original["target_time"].tolist(), converted["target_time"].tolist())
        frame["target_time"] = pd.to_datetime(frame["target_time"], utc=True)
        with self.assertRaisesRegex(ContractError, "timezone-aware"):
            two._wall_clock_ns(frame)


if __name__ == "__main__":
    unittest.main()
