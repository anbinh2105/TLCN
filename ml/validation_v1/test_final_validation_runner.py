"""Synthetic-only tests for the Final V1 Validation runner; no split I/O."""
from pathlib import Path
from pathlib import PurePosixPath
from types import SimpleNamespace
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from ml.validation_v1 import final_validation_runner as vr
from ml.final_v1.policy import ContractError


class ValidationBoundaryTests(unittest.TestCase):
    def test_docker_projection_reproduces_and_adapts_windows_confirmation_root(self):
        from ml.final_v1 import local_training_execution as local

        task = {"id": "xgboost__minimal__1", "algorithm": "xgboost",
                "feature_set": "minimal", "horizon": 1}
        body = {"final_run_id": "final_v1_cohorts_002", "tasks": [task],
                "states": {"minimal/1": {"sha256": "state-sha"}},
                "fixture_only": False, "historical": {}, "selection_reference": {},
                "implementation": {}, "resources": {}}

        class SyntheticPlan:
            raw = b"synthetic-plan"
            sha256 = "synthetic-plan-sha"
            def validate(self):
                return body

        plan = SyntheticPlan()
        with patch.object(vr.final, "Path", PurePosixPath), \
             patch.object(local, "Path", PurePosixPath), \
             patch.object(vr.final, "TrainingPlan", SyntheticPlan):
            claim = local.scope(PurePosixPath("/opt/project"), plan, vr.TRAINING_RUN_ID,
                max_new_fits=1, task_ids=[task["id"]])
            claim["root"] = r"D:\TLCN"
            answers = local._answers(claim, iter((
                "APPROVE FINAL TRAINING final_v1_train_001",
                "FIT 1 FROZEN FINAL MODELS ONLY",
            )).__next__, lambda _: None)
            evidence = dict(scope=claim, scope_sha256=vr.final.digest(claim), operator="synthetic",
                pid=123, session_nonce="a" * 32, confirmed_at=datetime.now(timezone.utc).isoformat(),
                confirmations=answers, evidence_kind="LOCAL_CONSOLE_CONFIRMATION_NOT_DIGITAL_SIGNATURE")
            raw = vr.final.canonical_json([dict(previous_sha256="0" * 64, evidence=evidence,
                sha256=vr.final.digest(dict(previous_sha256="0" * 64, evidence=evidence)))])
            checkpoint = PurePosixPath("/opt/project/ml/models/final_runs/final_v1_train_001/checkpoint.sqlite3")

            # This is the exact cross-platform failure from the existing validator.
            with self.assertRaisesRegex(ContractError, "Canonical project root required"):
                local.validate_confirmation_history(raw, plan, checkpoint, None)

            checked = vr._portable_operator_history(raw, plan, checkpoint, r"D:\TLCN",
                mounted_root=PurePosixPath("/opt/project"))
            self.assertEqual(checked[0]["evidence"]["scope"]["root"], r"D:\TLCN")

            tampered = dict(evidence, scope=dict(claim, root=r"E:\OTHER"))
            bad_raw = vr.final.canonical_json([dict(previous_sha256="0" * 64, evidence=tampered,
                sha256=vr.final.digest(dict(previous_sha256="0" * 64, evidence=tampered)))])
            with self.assertRaisesRegex(ContractError, "different host project root"):
                vr._portable_operator_history(bad_raw, plan, checkpoint, r"D:\TLCN",
                    mounted_root=PurePosixPath("/opt/project"))

    def test_checkpoint_plan_uses_verified_checkpoint_without_cv_preflight(self):
        plan_body = {"final_run_id": "final_v1_cohorts_002"}
        plan_raw = vr.final.canonical_json(plan_body)
        status = {"counts": {"SUCCESS": 36}, "plan_sha256": "plan-sha"}

        class ReadOnlyConnection:
            def __init__(self):
                self.calls = []
            def execute(self, sql):
                self.calls.append(sql)
                if sql == "SELECT key,value FROM meta":
                    return [("plan", plan_raw), ("plan_sha", "plan-sha")]
                return []
            def close(self):
                pass

        connection = ReadOnlyConnection()
        plan = SimpleNamespace(sha256="plan-sha", validate=lambda: None)
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "ml/models/final_runs/final_v1_train_001/checkpoint.sqlite3"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            with patch.object(vr.final, "checkpoint_status", return_value=status), \
                 patch.object(vr.final.sqlite3, "connect", return_value=connection), \
                 patch.object(vr.final, "TrainingPlan", return_value=plan) as training_plan, \
                 patch.object(vr.final, "production_plan", side_effect=AssertionError("must not inspect CV splits")):
                got_checkpoint, got_status, got_plan = vr._checkpoint_plan(temp, vr.TRAINING_RUN_ID)
        self.assertEqual(got_checkpoint, checkpoint)
        self.assertIs(got_status, status)
        self.assertIs(got_plan, plan)
        training_plan.assert_called_once_with(plan_raw.encode("utf-8"))
        self.assertIn("PRAGMA query_only=ON", connection.calls)

    def test_load_state_reads_fit_split_from_manifest_context(self):
        root = Path("D:/synthetic-project")
        fit_context = {"fit_split": "train", "feature_set": "minimal", "horizon": 1}
        binding = {
            "manifest_file_sha256": None,
            "sha256": "a" * 64,
            "context": fit_context,
        }
        manifest = {
            "schema_name": "tlcn.final_preprocessing_state_manifest",
            "schema_version": 1,
            "context": fit_context,
            "state_sha256": binding["sha256"],
            "readback": "PASS",
        }
        manifest["manifest_sha256"] = vr.final.digest(manifest)
        manifest_raw = vr.final.canonical_json(manifest).encode("utf-8")
        binding["manifest_file_sha256"] = vr.prep.sha(manifest_raw)
        plan = SimpleNamespace(body={
            "final_run_id": "synthetic_final_run",
            "states": {"minimal/1": binding},
        })
        expected_state = object()

        def read(path):
            return b"synthetic-state-bytes" if Path(path).name == vr.prep.STATE_NAME else manifest_raw

        with patch.object(vr.final, "read", side_effect=read), \
             patch.object(vr.prep, "load_state_bytes", return_value=expected_state) as load_state:
            state = vr._load_state(root, plan, "minimal", 1)

        self.assertIs(state, expected_state)
        load_state.assert_called_once()

    def test_load_state_rejects_non_train_fit_split_in_context(self):
        root = Path("D:/synthetic-project")
        fit_context = {"fit_split": "validation", "feature_set": "minimal", "horizon": 1}
        binding = {
            "manifest_file_sha256": None,
            "sha256": "b" * 64,
            "context": fit_context,
        }
        manifest = {
            "schema_name": "tlcn.final_preprocessing_state_manifest",
            "schema_version": 1,
            "context": fit_context,
            "state_sha256": binding["sha256"],
            "readback": "PASS",
        }
        manifest["manifest_sha256"] = vr.final.digest(manifest)
        manifest_raw = vr.final.canonical_json(manifest).encode("utf-8")
        binding["manifest_file_sha256"] = vr.prep.sha(manifest_raw)
        plan = SimpleNamespace(body={
            "final_run_id": "synthetic_final_run",
            "states": {"minimal/1": binding},
        })

        def read(path):
            return b"synthetic-state-bytes" if Path(path).name == vr.prep.STATE_NAME else manifest_raw

        with patch.object(vr.final, "read", side_effect=read), \
             patch.object(vr.prep, "load_state_bytes", return_value=object()):
            with self.assertRaises(ContractError):
                vr._load_state(root, plan, "minimal", 1)

    def test_validation_contract_authenticates_only_requested_validation_horizon(self):
        root = Path("D:/synthetic-project")
        path = root / "ml/data/splits" / vr.prep.prep.EXPERIMENT_ID / "validation/horizon_3h"
        contract = SimpleNamespace(project_root=root, split_manifest_sha256=vr.SPLIT_SHA256)
        with patch.object(vr.prep.prep, "resolve_preprocessing_contract", return_value=contract) as resolve, \
             patch.object(vr.prep.prep, "verify_split_integrity", return_value=path) as verify:
            got, got_path = vr._validation_contract(root, 3)
        resolve.assert_called_once_with(root, feature_set="extended", horizon=3)
        verify.assert_called_once_with(contract, "validation")
        self.assertIs(got, contract)
        self.assertEqual(got_path, path)

    def test_rejects_non_validation_or_unsupported_horizon_before_split_access(self):
        with patch.object(vr.prep.prep, "resolve_preprocessing_contract") as resolve:
            for horizon in (0, 2, 2025, True):
                with self.subTest(horizon=horizon), self.assertRaises(ContractError):
                    vr._validation_contract(Path("D:/synthetic-project"), horizon)
            resolve.assert_not_called()

    def test_rejects_path_outside_exact_validation_namespace(self):
        root = Path("D:/synthetic-project")
        contract = SimpleNamespace(project_root=root, split_manifest_sha256=vr.SPLIT_SHA256)
        test_path = root / "ml/data/splits" / vr.prep.prep.EXPERIMENT_ID / "test/horizon_1h"
        with patch.object(vr.prep.prep, "resolve_preprocessing_contract", return_value=contract), \
             patch.object(vr.prep.prep, "verify_split_integrity", return_value=test_path):
            with self.assertRaises(ContractError):
                vr._validation_contract(root, 1)

    def test_metrics_cover_all_synthetic_2024_validation_rows(self):
        frame = pd.DataFrame({
            "location_id": ["CAN_THO_URBAN_CENTER", "CAN_THO_URBAN_CENTER"],
            "forecast_origin": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00"]),
            "horizon_hours": [1, 1],
            "feature_cutoff_time": pd.to_datetime(["2023-12-31 23:00", "2024-01-01 00:00"]),
            "target_time": pd.to_datetime(["2024-01-01 01:00", "2024-01-01 02:00"]),
            "target_water_level": [1.0, 3.0], "target_usable": [True, True],
            "target_is_valid": [True, True], "experiment_id": [vr.prep.prep.EXPERIMENT_ID]*2,
            "split": ["validation", "validation"], "prediction": [2.0, 2.0],
        })
        metrics = vr.evaluation.regression_metrics(frame, horizon=1, n_eligible=2)
        self.assertEqual(metrics["n_evaluated"], 2)
        self.assertEqual(metrics["n_eligible"], 2)
        self.assertEqual(metrics["coverage"], 1.0)
        self.assertEqual(metrics["mae"], 1.0)
        self.assertEqual(metrics["rmse"], 1.0)
        self.assertEqual(metrics["r2"], 0.0)

    def test_cli_requires_explicit_validation_opt_in(self):
        with patch.object(vr, "evaluate_one", side_effect=AssertionError("must not evaluate")):
            with self.assertRaises(SystemExit):
                vr.main(["--training-run-id", vr.TRAINING_RUN_ID, "--algorithm", "xgboost",
                         "--feature-set", "minimal", "--horizon", "1"])


if __name__ == "__main__":
    unittest.main()
