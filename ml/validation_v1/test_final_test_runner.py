"""Synthetic-only tests for the guarded Final V1 Test runner entrypoint."""

import json
import hashlib
import getpass
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml.final_v1.policy import ContractError, digest
from ml.final_v1.cohort import BoundaryRow, membership_digest
from ml.final_v1 import final_preprocessing_runner as frozen_preprocessing
from ml.validation_v1 import final_test_runner as runner
from ml.validation_v1 import test_contract as tc
from ml.validation_v1 import test_source_adapter as adapter
from ml.validation_v1 import two_stage_validation as two
from ml.validation_v1.test_test_contract import synthetic_roster, synthetic_selection
from ml.validation_v1.test_test_source_adapter import synthetic_gold
SAMPLE_COLUMNS = frozen_preprocessing.prep.SAMPLE_COLUMNS


def synthetic_documents():
    selection = synthetic_selection()
    bindings = [
        {"task_id": task_id, "state_sha256": f"{h:064x}",
         "state_manifest_sha256": f"{20 + h:064x}"}
        for _, _, h, task_id in tc.EXPECTED_TASKS
    ]
    with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
        envelope = tc.build_contract(
            selection_payload=selection["payload"], selection_sha256=selection["sha256"],
            training_checkpoint_sha256="a" * 64, training_plan_sha256="b" * 64,
            preprocessing_bindings=bindings, test_source_roster=synthetic_roster(),
            test_membership_sha256_by_horizon={str(h): f"{30 + h:064x}" for h in tc.HORIZONS},
            test_rows_by_horizon={str(h): 1000 + h for h in tc.HORIZONS},
            test_source_manifest_sha256="f" * 64)
        approval = {
            "schema_name": tc.APPROVAL_SCHEMA, "schema_version": tc.APPROVAL_VERSION,
            "status": "APPROVED", "approval_id": "synthetic-only",
            "provider_id": "synthetic-only", "evidence_sha256": "c" * 64,
            "scope": {
                "experiment_id": tc.EXPERIMENT_ID, "test_run_id": tc.TEST_RUN_ID,
                "split": "test", "target_year": tc.TEST_YEAR,
                "selection_manifest_sha256": selection["sha256"],
                "training_run_id": tc.TRAINING_RUN_ID,
                "training_checkpoint_sha256": "a" * 64,
                "training_plan_sha256": "b" * 64,
                "source_root": tc.TEST_SOURCE_ROOT.as_posix(),
                "selected_task_ids": [item[3] for item in tc.EXPECTED_TASKS],
            },
        }
    return selection, envelope, approval


class FinalTestRunnerTests(unittest.TestCase):
    def test_recovery_progress_skips_persisted_success_and_runs_next_cell_only(self):
        recovery_dir = Path(tempfile.mkdtemp(prefix="tlcn-recovery-progress-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(recovery_dir, ignore_errors=True))
        def successful_cell(task):
            algorithm, feature_set, horizon, task_id = task
            return {"task_id": task_id, "algorithm": algorithm,
                "feature_set": feature_set, "horizon": horizon, "status": "SUCCESS",
                "prediction_sha256": "1" * 64, "ordered_row_keys_sha256": "2" * 64,
                "transformed_payload_sha256": "3" * 64,
                "model_metadata_sha256": "4" * 64,
                "preprocessing_state_sha256": "5" * 64,
                "docker_image_id": runner.docker.IMAGE_ID,
                "metrics": {"mae": 0.1, "rmse": 0.2, "r2": 0.9,
                            "n_samples": 8506}}

        task1, task2, task3 = tc.EXPECTED_TASKS
        base = {"test_run_id": tc.NEW_TEST_RUN_ID, "recovery_id": "recovery_001",
            "source_dataset_manifest_file_sha256": "a" * 64,
            "canonical_test_split_manifest_file_sha256": "b" * 64,
            "selection_manifest_sha256": "c" * 64,
            "training_checkpoint_sha256": "d" * 64,
            "training_plan_sha256": "e" * 64,
            "cells": [successful_cell(task1), {"task_id": task2[3],
                "status": "FAILED", "error_type": "ContractError",
                "error": "BLOCKED_RAM: 3920 MiB available; 4096 MiB required"}]}
        counts = {"1": 8506, "3": 8506, "6": 8506}
        completed, candidate = runner._recovery_cell_progress(
            recovery_dir, base, sample_counts=counts)
        self.assertEqual([t[3] for t in completed], [task1[3]])
        self.assertEqual(candidate, (task2, 1))

        attempt = recovery_dir / "cells" / task2[3] / "attempt_0001"
        attempt.mkdir(parents=True)
        approval = {"schema_name": "tlcn.local_materialized_test_recovery_cell_approval",
            "status": "APPROVED_FOR_SINGLE_CELL_ATTEMPT",
            "cell_scope": {"task_id": task2[3], "attempt_id": attempt.name}}
        approval_path = attempt / "cell_approval.json"
        approval_path.write_text(json.dumps(approval), encoding="utf-8")
        approval_sha = hashlib.sha256(approval_path.read_bytes()).hexdigest()
        started = {"task_id": task2[3], "attempt_id": attempt.name,
                   "cell_approval_sha256": approval_sha}
        runner._write_recovery_evidence(attempt / "attempt_started.json", started)
        inference = {"task_id": task2[3], "attempt_id": attempt.name,
            "cell_approval_sha256": approval_sha,
            "source_dataset_manifest_file_sha256": base["source_dataset_manifest_file_sha256"],
            "canonical_test_split_manifest_file_sha256": base[
                "canonical_test_split_manifest_file_sha256"]}
        inference_path = attempt / "inference_started.json"
        runner._write_recovery_evidence(inference_path, inference)
        cell = successful_cell(task2)
        receipt = {"schema_name": "tlcn.materialized_test_recovery_cell_result",
            "recovery_id": "recovery_001", "attempt_id": attempt.name,
            "cell_approval_sha256": approval_sha,
            "inference_started_sha256": hashlib.sha256(inference_path.read_bytes()).hexdigest(),
            "source_dataset_manifest_file_sha256": base["source_dataset_manifest_file_sha256"],
            "canonical_test_split_manifest_file_sha256": base[
                "canonical_test_split_manifest_file_sha256"],
            "selection_manifest_sha256": base["selection_manifest_sha256"],
            "training_checkpoint_sha256": base["training_checkpoint_sha256"],
            "training_plan_sha256": base["training_plan_sha256"], "cell": cell}
        runner._write_recovery_evidence(attempt / "cell_result.json", receipt)
        with self.assertRaisesRegex(ContractError, "no overwrite"):
            runner._write_recovery_evidence(attempt / "cell_result.json", receipt)
        completed, candidate = runner._recovery_cell_progress(
            recovery_dir, base, sample_counts=counts)
        self.assertEqual([t[3] for t in completed], [task1[3], task2[3]])
        self.assertEqual(candidate, (task3, 1))
        self.assertNotIn(task1, [candidate[0]])

    def test_recovery_progress_blocks_attempt_with_inference_started_no_receipt(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-recovery-interrupted-") as temp:
            recovery_dir = Path(temp)
            task1, task2, _task3 = tc.EXPECTED_TASKS
            cell1 = {"task_id": task1[3], "algorithm": task1[0],
                "feature_set": task1[1], "horizon": task1[2], "status": "SUCCESS",
                "prediction_sha256": "1" * 64, "ordered_row_keys_sha256": "2" * 64,
                "transformed_payload_sha256": "3" * 64,
                "model_metadata_sha256": "4" * 64,
                "preprocessing_state_sha256": "5" * 64,
                "docker_image_id": runner.docker.IMAGE_ID,
                "metrics": {"mae": .1, "rmse": .2, "r2": .9, "n_samples": 8506}}
            base = {"cells": [cell1], "source_dataset_manifest_file_sha256": "a" * 64,
                "canonical_test_split_manifest_file_sha256": "b" * 64}
            attempt = recovery_dir / "cells" / task2[3] / "attempt_0001"
            attempt.mkdir(parents=True)
            approval = {"schema_name": "tlcn.local_materialized_test_recovery_cell_approval",
                "status": "APPROVED_FOR_SINGLE_CELL_ATTEMPT",
                "cell_scope": {"task_id": task2[3], "attempt_id": attempt.name}}
            ap = attempt / "cell_approval.json"; ap.write_text(json.dumps(approval))
            sha = hashlib.sha256(ap.read_bytes()).hexdigest()
            runner._write_recovery_evidence(attempt / "attempt_started.json",
                {"task_id": task2[3], "attempt_id": attempt.name,
                 "cell_approval_sha256": sha})
            runner._write_recovery_evidence(attempt / "inference_started.json",
                {"task_id": task2[3], "attempt_id": attempt.name,
                 "cell_approval_sha256": sha,
                 "source_dataset_manifest_file_sha256": "a" * 64,
                 "canonical_test_split_manifest_file_sha256": "b" * 64})
            with self.assertRaisesRegex(ContractError, "manual reconciliation"):
                runner._recovery_cell_progress(recovery_dir, base,
                    sample_counts={"1": 8506, "3": 8506, "6": 8506})

    def test_local_cell_recovery_confirmation_binds_task_and_dataset(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-recovery-cell-approval-") as temp:
            root = Path(temp); run_id = tc.NEW_TEST_RUN_ID
            scope = {"experiment_id": tc.EXPERIMENT_ID, "test_run_id": run_id,
                "split": "test", "target_year": tc.TEST_YEAR,
                "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                "training_run_id": tc.TRAINING_RUN_ID,
                "training_checkpoint_sha256": "a" * 64, "training_plan_sha256": "b" * 64,
                "source_root": tc.TEST_SOURCE_ROOT.as_posix(),
                "selected_task_ids": [x[3] for x in tc.EXPECTED_TASKS],
                "previous_test_run_id": tc.PREVIOUS_TEST_RUN_ID,
                "previous_test_run_status": tc.PREVIOUS_TEST_RUN_STATUS}
            approval_path = root / tc.approval_evidence_path(run_id)
            approval_path.parent.mkdir(parents=True)
            original = {"schema_name": "tlcn.local_test_access_approval",
                "schema_version": 1, "status": "APPROVED_FOR_SINGLE_PROCESS_EXECUTION",
                "scope": scope, "scope_sha256": digest(scope), "operator": getpass.getuser(),
                "pid": os.getpid(), "session_nonce": "1" * 32,
                "confirmed_at": "2026-11-23T00:00:00+00:00",
                "confirmations": [tc.approval_phrase_1(run_id), tc.APPROVAL_PHRASE_2,
                                  tc.new_run_phrase(run_id)],
                "evidence_kind": "LOCAL_INTERACTIVE_CONFIRMATION_NOT_DIGITAL_SIGNATURE"}
            approval_path.write_text(json.dumps(original), encoding="utf-8")
            original_sha = hashlib.sha256(approval_path.read_bytes()).hexdigest()
            recovery_scope = {"recovery_id": "recovery_001", "test_run_id": run_id,
                "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                "original_approval_sha256": original_sha,
                "canonical_test_split_manifest_file_sha256": "b" * 64,
                "content_sha256_by_horizon": {str(h): f"{h}" * 64 for h in tc.HORIZONS},
                "membership_sha256_by_horizon": {str(h): f"{h+3}" * 64 for h in tc.HORIZONS}}
            recovery_dir = root / "ml/models/final_test_runs" / run_id / "recovery_001"
            recovery_dir.mkdir(parents=True)
            recovery_approval_path = recovery_dir / "recovery_approval.json"
            recovery_approval = {"schema_name": "tlcn.local_materialized_test_recovery_approval",
                "status": "APPROVED_FOR_SINGLE_RECOVERY_PROCESS",
                "recovery_scope": recovery_scope, "recovery_scope_sha256": digest(recovery_scope),
                "original_approval_sha256": original_sha, "operator": getpass.getuser(),
                "session_nonce": "2" * 32}
            recovery_approval_path.write_text(json.dumps(recovery_approval), encoding="utf-8")
            task = tc.EXPECTED_TASKS[1]
            attempt_dir = recovery_dir / "cells" / task[3] / "attempt_0001"
            phrases = tc.recovery_cell_confirmation_phrases(run_id, task[3], "b" * 64)
            with patch.object(tc, "_canonical_project_root", return_value=root), \
                 patch.object(tc, "_require_interactive_console"):
                session = tc.LocalTestApprovalSession._continue_materialized_cell(
                    root, scope, recovery_scope, recovery_approval_path, task, attempt_dir,
                    reader=iter(phrases).__next__, writer=lambda _value: None)
                grant = tc.authorize_test_access(project_root=root, operator_session=session,
                                                  source_scope_sha256=digest(scope))
                tc.require_test_access_grant(grant, run_id=run_id,
                    selection_sha256=tc.SELECTION_PAYLOAD_SHA256,
                    source_roster_sha256=digest(scope))
            self.assertTrue((attempt_dir / "cell_approval.json").is_file())

    def test_production_worker_interface_binds_all_three_frozen_tasks(self):
        tasks = (
            ("xgboost", "core", 1, "xgboost__core__1"),
            ("svr", "core", 3, "svr__core__3"),
            ("svr", "core", 6, "svr__core__6"),
        )

        def docker_reply(command, *, input, **_kwargs):
            handoff_header, _ = two._decode_envelope(input)
            payload = {
                "task_id": handoff_header["task_id"],
                "test_run_id": handoff_header["test_run_id"],
                "row_count": handoff_header["row_count"],
                "metrics": {"n_samples": handoff_header["row_count"],
                            "mae": 0.1, "rmse": 0.2, "r2": 0.9},
                "test_accessed": True, "fit_or_tuning": False,
                "ordered_row_keys_sha256": handoff_header["ordered_row_keys_sha256"],
                "transformed_payload_sha256": handoff_header["ipc_sha256"],
            }
            stdout = b"TLCN_FINAL_TEST_RESULT:" + json.dumps(payload).encode("utf-8") + b"\n"
            return runner.subprocess.CompletedProcess(command, 0, stdout=stdout, stderr=b"")

        for task in tasks:
            algorithm, feature_set, horizon, task_id = task
            origins = pd.to_datetime(["2025-01-01T00:00:00", "2025-01-01T01:00:00"])
            frame = pd.DataFrame({
                "location_id": ["CAN_THO_URBAN_CENTER"] * 2,
                "forecast_origin": origins,
                "horizon_hours": [horizon, horizon],
                "target_time": origins + pd.Timedelta(hours=horizon),
                "x": [0.25, 0.5],
            })
            header = {"task_id": task_id, "test_run_id": tc.TEST_RUN_ID,
                      "split": "test", "target_year": 2025}
            use_worker = lambda **kwargs: runner._docker_predict_one(
                Path.cwd(), **kwargs, runner=docker_reply)
            with self.subTest(task=task), \
                 patch.object(runner, "_require_ram_gate", return_value=8192), \
                 patch.object(runner.docker, "_docker_value",
                              side_effect=[str(runner.MEMORY_BYTES), runner.docker.IMAGE_ID]), \
                 patch.object(runner, "_copy_test_projection"), \
                 patch.object(runner, "_test_docker_command", return_value=["docker", "run"]):
                result = runner._dispatch_test_worker(use_worker,
                    algorithm=algorithm, feature_set=feature_set, horizon=horizon,
                    task=task, frame=frame, feature_order=["x"], header=header,
                    test_run_id=tc.TEST_RUN_ID)
            self.assertEqual(result["task_id"], task_id)
            self.assertEqual(result["metrics"]["n_samples"], len(frame))
            self.assertEqual(result["docker_image_id"], runner.docker.IMAGE_ID)

    def test_materialized_recovery_requires_new_scope_bound_confirmation_and_is_one_shot(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-materialized-recovery-approval-") as temp:
            root = Path(temp)
            run_id = tc.NEW_TEST_RUN_ID
            scope = {"experiment_id": tc.EXPERIMENT_ID, "test_run_id": run_id,
                "split": "test", "target_year": tc.TEST_YEAR,
                "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                "training_run_id": tc.TRAINING_RUN_ID,
                "training_checkpoint_sha256": "a" * 64,
                "training_plan_sha256": "b" * 64,
                "source_root": tc.TEST_SOURCE_ROOT.as_posix(),
                "selected_task_ids": [task[3] for task in tc.EXPECTED_TASKS],
                "previous_test_run_id": tc.PREVIOUS_TEST_RUN_ID,
                "previous_test_run_status": tc.PREVIOUS_TEST_RUN_STATUS}
            namespace = root / tc.approval_evidence_path(run_id).parent
            namespace.mkdir(parents=True)
            approval = {"schema_name": "tlcn.local_test_access_approval",
                "schema_version": 1, "status": "APPROVED_FOR_SINGLE_PROCESS_EXECUTION",
                "scope": scope, "scope_sha256": digest(scope),
                "operator": getpass.getuser(), "pid": os.getpid(),
                "session_nonce": "1" * 32, "confirmed_at": "2026-11-23T00:00:00+00:00",
                "confirmations": [tc.approval_phrase_1(run_id), tc.APPROVAL_PHRASE_2,
                                  tc.new_run_phrase(run_id)],
                "evidence_kind": "LOCAL_INTERACTIVE_CONFIRMATION_NOT_DIGITAL_SIGNATURE"}
            approval_path = root / tc.approval_evidence_path(run_id)
            approval_path.write_text(json.dumps(approval), encoding="utf-8")
            recovery_scope = {
                "schema_name": "tlcn.materialized_test_recovery_scope",
                "recovery_id": "recovery_001", "test_run_id": run_id, "test_year": 2025,
                "selected_task_ids": [task[3] for task in tc.EXPECTED_TASKS],
                "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                "training_checkpoint_sha256": "a" * 64,
                "training_plan_sha256": "b" * 64,
                "original_approval_sha256": hashlib.sha256(approval_path.read_bytes()).hexdigest(),
                "source_start_marker_sha256": "c" * 64,
                "failed_result_sha256": "d" * 64,
                "source_dataset_manifest_file_sha256": "e" * 64,
                "source_dataset_manifest_payload_sha256": "f" * 64,
                "canonical_test_split_manifest_file_sha256": "0" * 64,
                "content_sha256_by_horizon": {str(h): f"{h}" * 64 for h in tc.HORIZONS},
                "membership_sha256_by_horizon": {str(h): f"{h+3}" * 64 for h in tc.HORIZONS},
                "rows_by_horizon": {str(h): 8760 for h in tc.HORIZONS},
                "eligible_rows_by_horizon": {str(h): 8506 for h in tc.HORIZONS}}
            p1, p2 = tc.recovery_confirmation_phrases(
                run_id, recovery_scope["canonical_test_split_manifest_file_sha256"])
            answers = iter((p1, p2))
            with patch.object(tc, "_canonical_project_root", return_value=root), \
                 patch.object(tc, "_require_interactive_console"):
                session = tc.LocalTestApprovalSession._recover_materialized(
                    root, scope, recovery_scope, reader=lambda: next(answers), writer=lambda _s: None)
                grant = tc.authorize_test_access(project_root=root,
                    operator_session=session, source_scope_sha256=digest(scope))
                tc.require_test_access_grant(grant, run_id=run_id,
                    selection_sha256=tc.SELECTION_PAYLOAD_SHA256,
                    source_roster_sha256=digest(scope))
                with self.assertRaisesRegex(ContractError, "already exists"):
                    tc.LocalTestApprovalSession._recover_materialized(
                        root, scope, recovery_scope, reader=lambda: next(answers), writer=lambda _s: None)

    def test_materialized_recovery_rejects_wrong_manifest_confirmation_before_writing(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-materialized-recovery-refusal-") as temp:
            root = Path(temp); run_id = tc.NEW_TEST_RUN_ID
            scope = {"experiment_id": tc.EXPERIMENT_ID, "test_run_id": run_id,
                "split": "test", "target_year": tc.TEST_YEAR,
                "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                "training_run_id": tc.TRAINING_RUN_ID,
                "training_checkpoint_sha256": "a" * 64, "training_plan_sha256": "b" * 64,
                "source_root": tc.TEST_SOURCE_ROOT.as_posix(),
                "selected_task_ids": [task[3] for task in tc.EXPECTED_TASKS],
                "previous_test_run_id": tc.PREVIOUS_TEST_RUN_ID,
                "previous_test_run_status": tc.PREVIOUS_TEST_RUN_STATUS}
            namespace = root / tc.approval_evidence_path(run_id).parent; namespace.mkdir(parents=True)
            approval = {"schema_name": "tlcn.local_test_access_approval",
                "schema_version": 1, "status": "APPROVED_FOR_SINGLE_PROCESS_EXECUTION",
                "scope": scope, "scope_sha256": digest(scope), "operator": getpass.getuser(),
                "pid": os.getpid(), "session_nonce": "2" * 32,
                "confirmed_at": "2026-11-23T00:00:00+00:00",
                "confirmations": [tc.approval_phrase_1(run_id), tc.APPROVAL_PHRASE_2,
                                  tc.new_run_phrase(run_id)],
                "evidence_kind": "LOCAL_INTERACTIVE_CONFIRMATION_NOT_DIGITAL_SIGNATURE"}
            (root / tc.approval_evidence_path(run_id)).write_text(json.dumps(approval), encoding="utf-8")
            recovery_scope = {
                "schema_name": "tlcn.materialized_test_recovery_scope",
                "recovery_id": "recovery_001", "test_run_id": run_id, "test_year": 2025,
                "selected_task_ids": [task[3] for task in tc.EXPECTED_TASKS],
                "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                "training_checkpoint_sha256": "a" * 64, "training_plan_sha256": "b" * 64,
                "original_approval_sha256": hashlib.sha256((root / tc.approval_evidence_path(run_id)).read_bytes()).hexdigest(),
                "source_start_marker_sha256": "c" * 64, "failed_result_sha256": "d" * 64,
                "source_dataset_manifest_file_sha256": "e" * 64,
                "source_dataset_manifest_payload_sha256": "f" * 64,
                "canonical_test_split_manifest_file_sha256": "1" * 64,
                "content_sha256_by_horizon": {str(h): f"{h}" * 64 for h in tc.HORIZONS},
                "membership_sha256_by_horizon": {str(h): f"{h+3}" * 64 for h in tc.HORIZONS},
                "rows_by_horizon": {str(h): 8760 for h in tc.HORIZONS},
                "eligible_rows_by_horizon": {str(h): 8506 for h in tc.HORIZONS}}
            p1, _ = tc.recovery_confirmation_phrases(
                run_id, recovery_scope["canonical_test_split_manifest_file_sha256"])
            with patch.object(tc, "_canonical_project_root", return_value=root), \
                 patch.object(tc, "_require_interactive_console"):
                with self.assertRaisesRegex(ContractError, "did not approve inference"):
                    tc.LocalTestApprovalSession._recover_materialized(
                        root, scope, recovery_scope,
                        reader=iter((p1, "INFER WRONG DATASET" )).__next__, writer=lambda _s: None)
            self.assertFalse((namespace / "recovery_001").exists())

    def test_recovery_loader_validates_synthetic_canonical_split_without_gold(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-recovery-canonical-split-") as temp:
            root = Path(temp)
            split_root = root / "ml/data/splits" / tc.EXPERIMENT_ID / "test"
            split_root.mkdir(parents=True)
            frames = []
            horizons = {}
            content_sha, member_sha, rows = {}, {}, {}
            for horizon in tc.HORIZONS:
                origins = pd.to_datetime(["2025-01-02T00:00:00", "2025-01-02T01:00:00"])
                frame = pd.DataFrame({
                    "location_id": ["CAN_THO_URBAN_CENTER"] * 2,
                    "forecast_origin": origins, "horizon_hours": [horizon] * 2,
                    "feature_cutoff_time": origins - pd.Timedelta(hours=1),
                    "target_time": origins + pd.Timedelta(hours=horizon),
                    "target_water_level": [1.0, 1.2], "target_usable": [True, True],
                    "target_is_valid": [True, True], "split": ["test", "test"],
                    "experiment_id": [tc.EXPERIMENT_ID] * 2, "predictor": [0.1, 0.2]})
                target_dir = split_root / f"horizon_{horizon}h"; target_dir.mkdir()
                parquet = target_dir / "content.parquet"
                frame.to_parquet(parquet, index=False, engine="pyarrow")
                sha = hashlib.sha256(parquet.read_bytes()).hexdigest()
                membership, count = adapter._membership_for_horizon(frame, horizon)
                key = str(horizon); content_sha[key] = sha; member_sha[key] = membership; rows[key] = count
                horizons[key] = {"path": f"horizon_{horizon}h/content.parquet",
                    "rows": count, "columns": len(frame.columns),
                    "content_sha256": sha, "membership_sha256": membership}
                frames.append(frame)
            all_rows = pd.concat(frames, ignore_index=True)
            eval_membership, eval_rows = adapter._evaluated_membership_by_horizon(all_rows)
            roster = [{"path": "synthetic-only/no-gold-read", "sha256": "a" * 64,
                       "size_bytes": 1}]
            roster_sha = digest(roster)
            payload = {"schema_name": "tlcn.final_test_split_manifest", "schema_version": 1,
                "status": "MATERIALIZED_LOCKED_READBACK_VERIFIED",
                "experiment_id": tc.EXPERIMENT_ID, "test_run_id": tc.NEW_TEST_RUN_ID,
                "split": "test", "target_year": 2025, "test_access_status": "LOCKED",
                "training_validation_model_selection_access": "FORBIDDEN", "horizons": horizons}
            envelope = {"payload": payload, "sha256": digest(payload)}
            manifest_path = split_root / "test_split_manifest.json"
            manifest_path.write_text(json.dumps(envelope), encoding="utf-8")
            manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            source_manifest = {"source_roster": roster, "source_roster_sha256": roster_sha,
                "horizons": {str(h): {"columns": list(frames[i].columns),
                    "rows": rows[str(h)]} for i, h in enumerate(tc.HORIZONS)}}
            scope = {"test_run_id": tc.NEW_TEST_RUN_ID,
                     "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256}
            recovery_scope = {"canonical_test_split_manifest_file_sha256": manifest_sha,
                "content_sha256_by_horizon": content_sha,
                "membership_sha256_by_horizon": member_sha,
                "rows_by_horizon": rows,
                "eligible_rows_by_horizon": eval_rows}
            prepared = {"root": root, "scope": scope, "recovery_scope": recovery_scope,
                "canonical_manifest_path": manifest_path, "canonical_manifest": payload,
                "source_manifest": source_manifest}
            grant = tc._TestAccessGrant(tc.NEW_TEST_RUN_ID, tc.SELECTION_PAYLOAD_SHA256,
                                        digest(scope), os.getpid(), tc._GRANT_TOKEN)
            result, evidence = runner._load_canonical_test_split(prepared=prepared, grant=grant)
            self.assertEqual(len(result), 6)
            self.assertEqual(evidence.rows_by_horizon, rows)
            self.assertEqual(evidence.evaluated_rows_by_horizon, eval_rows)
            self.assertEqual(list(result.columns), list(frames[0].columns))

    def test_synthetic_exact_control_bindings_validate_but_do_not_grant_access(self):
        selection, test_contract, approval = synthetic_documents()
        with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
            result = runner.validate_control_documents(
                selection_envelope=selection, contract_envelope=test_contract,
                approval_manifest=approval, test_run_id=tc.TEST_RUN_ID)
            self.assertEqual(result["selection_sha256"], selection["sha256"])
            with self.assertRaisesRegex(ContractError, "TRUSTED_TEST_APPROVAL_PROVIDER_NOT_PROVISIONED"):
                tc.authorize_test_access(project_root=Path("synthetic-root"))

    def test_missing_approval_wrong_run_and_selection_checksum_fail_closed(self):
        selection, test_contract, approval = synthetic_documents()
        with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
            with self.assertRaises(ContractError):
                runner.validate_control_documents(
                    selection_envelope=selection, contract_envelope=test_contract,
                    approval_manifest=None, test_run_id=tc.TEST_RUN_ID)
            with self.assertRaises(ContractError):
                runner.validate_control_documents(
                    selection_envelope=selection, contract_envelope=test_contract,
                    approval_manifest=approval, test_run_id="different-run")
            corrupt_selection = {**selection, "sha256": "0" * 64}
            with self.assertRaises(ContractError):
                runner.validate_control_documents(
                    selection_envelope=corrupt_selection, contract_envelope=test_contract,
                    approval_manifest=approval, test_run_id=tc.TEST_RUN_ID)

    def test_wrong_frozen_cell_source_claim_or_approval_scope_fails(self):
        selection, test_contract, approval = synthetic_documents()
        with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
            bad_cell_payload = dict(test_contract["payload"])
            bad_cell_payload["selected_cells"] = [dict(x) for x in bad_cell_payload["selected_cells"]]
            bad_cell_payload["selected_cells"][0]["feature_set"] = "minimal"
            bad_cell = {"payload": bad_cell_payload, "sha256": digest(bad_cell_payload)}
            with self.assertRaises(ContractError):
                runner.validate_control_documents(
                    selection_envelope=selection, contract_envelope=bad_cell,
                    approval_manifest=approval, test_run_id=tc.TEST_RUN_ID)

            bad_source_payload = dict(test_contract["payload"])
            bad_source_payload["test_source"] = dict(bad_source_payload["test_source"])
            bad_source_payload["test_source"]["status"] = "NOT_AUTHENTICATED"
            bad_source = {"payload": bad_source_payload, "sha256": digest(bad_source_payload)}
            with self.assertRaises(ContractError):
                runner.validate_control_documents(
                    selection_envelope=selection, contract_envelope=bad_source,
                    approval_manifest=approval, test_run_id=tc.TEST_RUN_ID)

            wrong_scope = {**approval, "scope": {**approval["scope"], "split": "validation"}}
            with self.assertRaises(ContractError):
                runner.validate_control_documents(
                    selection_envelope=selection, contract_envelope=test_contract,
                    approval_manifest=wrong_scope, test_run_id=tc.TEST_RUN_ID)

    def test_preflight_requires_canonical_root_before_any_source_reader(self):
        touched = []
        with tempfile.TemporaryDirectory(prefix="tlcn-test-runner-synthetic-") as temp:
            with patch.object(runner.adapter, "gold_source_loader",
                              side_effect=lambda *_: touched.append(True)):
                with self.assertRaisesRegex(ContractError, "Canonical project root"):
                    runner.preflight(project_root=Path(temp), test_run_id=tc.TEST_RUN_ID)
        self.assertEqual(touched, [])

    def test_public_data_and_inference_adapters_reject_forged_grant_first(self):
        class UntouchableFrame:
            @property
            def columns(self):
                raise AssertionError("frame was inspected before access authorization")

        payload = {"test_run_id": tc.TEST_RUN_ID,
                   "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                   "test_source": {"roster_sha256": "a" * 64}}
        with self.assertRaisesRegex(ContractError, "verified Test access grant"):
            runner.transform_authorized_test_frame(
                UntouchableFrame(), grant={"approval": True}, contract_payload=payload,
                algorithm="xgboost", feature_set="core", horizon=1,
                state=object(), config=object())
        with self.assertRaisesRegex(ContractError, "verified Test access grant"):
            runner.predict_authorized_test_batch(
                UntouchableFrame(), grant={"approval": True}, contract_payload=payload,
                model=object(), feature_order=["x"], horizon=1)

    def test_metrics_and_terminal_comparison_are_deterministic(self):
        metrics = runner.calculate_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
        self.assertAlmostEqual(metrics["mae"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["rmse"], (1.0 / 3.0) ** 0.5)
        self.assertAlmostEqual(metrics["r2"], 0.5)
        self.assertEqual(metrics["n_samples"], 3)
        table = runner.format_comparison([{
            "horizon": "+1h", "model": "XGBoost / Core", "validation_mae": 0.08,
            "validation_rmse": 0.1, "validation_r2": 0.9,
            "test_rmse": 0.2, "test_mae": 0.15, "test_r2": 0.8, "test_samples": 3,
        }])
        self.assertIn("HORIZON | MODEL | VALID MAE | VALID RMSE | VALID R2", table)
        self.assertIn("XGBoost / Core", table)

    def test_synthetic_transform_predict_metrics_for_exact_three_selected_tasks(self):
        selection, contract_envelope, _ = synthetic_documents()
        contract_payload = contract_envelope["payload"]

        class Config:
            sha256 = "d" * 64

            @staticmethod
            def names(feature_set, horizon):
                return ["rainfall"]

        class FakeModel:
            def predict(self, matrix):
                return np.full(matrix.shape[0], 2.0)

        for algorithm, feature_set, horizon, _task in tc.EXPECTED_TASKS:
            origin_values = [pd.Timestamp(f"2025-01-01 00:00:00"),
                             pd.Timestamp(f"2025-01-01 01:00:00")]
            frame = pd.DataFrame({
                "location_id": ["CAN_THO_URBAN_CENTER"] * 2,
                "forecast_origin": origin_values,
                "horizon_hours": [horizon] * 2,
                "feature_cutoff_time": [x - pd.Timedelta(hours=1) for x in origin_values],
                "target_time": [x + pd.Timedelta(hours=horizon) for x in origin_values],
                "target_water_level": [1.5, 2.5], "target_usable": [True, True],
                "target_is_valid": [True, True], "experiment_id": [tc.EXPERIMENT_ID] * 2,
                "split": ["test", "test"], "rainfall": [np.nan, 3.0],
            })[SAMPLE_COLUMNS + ["rainfall"]]
            rows = [BoundaryRow(
                location_id="CAN_THO_URBAN_CENTER", forecast_origin=x.to_pydatetime(),
                horizon_hours=horizon, target_time=(x + pd.Timedelta(hours=horizon)).to_pydatetime(),
                feature_cutoff_time=(x - pd.Timedelta(hours=1)).to_pydatetime(),
                target_is_valid=True, target_usable=True, split="test",
                experiment_id=tc.EXPERIMENT_ID) for x in origin_values]
            membership = membership_digest(rows)
            contract_payload["test_source"]["membership_sha256_by_horizon"][str(horizon)] = membership
            state_payload = {
                "fit_split": "train", "raw_feature_order": ["rainfall"],
                "medians": [1.0], "scaler": {"mean": [2.0], "scale": [1.0]},
                "indicator_feature_names": ["rainfall"],
                "transformed_feature_order": ["rainfall", "rainfall__missing"],
                "policy": {"model_scaling": {"xgboost": False, "svr": True}},
                "context": {"fit_split": "train", "feature_set": feature_set,
                            "horizon": horizon, "config_sha256": Config.sha256,
                            "feature_names": ["rainfall"]},
            }
            with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
                transformed = runner._transform_test_frame(
                    frame, state_payload=state_payload, config=Config(),
                    algorithm=algorithm, feature_set=feature_set, horizon=horizon,
                    contract_payload=contract_payload)
            self.assertEqual(transformed["rainfall"].tolist(), [(-1.0 if algorithm == "svr" else 1.0),
                                                                 (1.0 if algorithm == "svr" else 3.0)])
            self.assertEqual(transformed["rainfall__missing"].tolist(), [1.0, 0.0])
            result = runner._predict_and_score_test_batch(
                transformed, model=FakeModel(),
                feature_order=["rainfall", "rainfall__missing"], horizon=horizon)
            self.assertEqual(result["metrics"]["n_samples"], 2)
            self.assertTrue(np.isfinite(result["predictions"]).all())
            self.assertFalse(result["persisted"])

    def test_adapter_runner_transform_predict_metrics_end_to_end_synthetic(self):
        raw = synthetic_gold("2024-12-24 00:00:00", 24 * 12)
        experiment, gold_contract = adapter.feature_engine.load_configuration(adapter._PROJECT_ROOT)
        core = adapter.load_core_feature_order()
        samples = adapter.build_test_samples(raw, gold_contract=gold_contract,
            experiment_config=experiment, core_feature_order=core, timestamp_mode="local_naive")
        memberships, counts = adapter._membership_by_horizon(samples)
        evaluated_memberships, evaluated_counts = adapter._evaluated_membership_by_horizon(samples)
        roster = ({"path": "ml/data/gold/ml_hourly_parquet/synthetic/part.parquet",
                   "sha256": "a" * 64, "size_bytes": 123},)
        evidence = adapter.TestFeatureEvidence(samples, roster, digest(list(roster)),
            memberships, counts, evaluated_memberships, evaluated_counts)
        selection = synthetic_selection()
        for item in selection["payload"]["approved_selection"]:
            item["validation_metrics"] = {"mae": 0.1, "rmse": 0.2, "r2": 0.8}
        selection["sha256"] = digest(selection["payload"])
        frozen = {"training_checkpoint_sha256": "a" * 64,
                  "training_plan_sha256": "b" * 64,
                  "verified_selected": [{"task_id": task_id,
                    "preprocessing_state_sha256": f"{h:064x}",
                    "preprocessing_state_manifest_sha256": f"{20+h:064x}"}
                    for _a, _f, h, task_id in tc.EXPECTED_TASKS]}
        with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
            payload = runner._runtime_contract(evidence, selection_payload=selection["payload"],
                selection_sha256=selection["sha256"], frozen=frozen,
                approval_scope_sha256="c" * 64)
            class Config:
                sha256 = "d" * 64
                @staticmethod
                def names(feature_set, horizon):
                    return list(core)
            class FakeModel:
                def predict(self, matrix):
                    return np.full(matrix.shape[0], 2.0)
            for algorithm, feature_set, horizon, _task in tc.EXPECTED_TASKS:
                part = samples.loc[samples["horizon_hours"].eq(horizon)
                    & samples["target_is_valid"].fillna(False)].reset_index(drop=True)
                state_payload = {"fit_split": "train", "raw_feature_order": list(core),
                    "medians": [0.0] * len(core),
                    "scaler": {"mean": [0.0] * len(core), "scale": [1.0] * len(core)},
                    "indicator_feature_names": [], "transformed_feature_order": list(core),
                    "policy": {"model_scaling": {"xgboost": False, "svr": True}},
                    "context": {"fit_split": "train", "feature_set": "core",
                        "horizon": horizon, "config_sha256": Config.sha256,
                        "feature_names": list(core)}}
                transformed = runner._transform_test_frame(part, state_payload=state_payload,
                    config=Config(), algorithm=algorithm, feature_set=feature_set,
                    horizon=horizon, contract_payload=payload)
                result = runner._predict_and_score_test_batch(transformed,
                    model=FakeModel(), feature_order=list(core), horizon=horizon)
                self.assertEqual(result["metrics"]["n_samples"], evaluated_counts[str(horizon)])
                self.assertTrue(np.isfinite(result["predictions"]).all())

    def test_authorized_test_dataset_materialize_readback_and_no_overwrite(self):
        raw = synthetic_gold("2024-12-24 00:00:00", 24 * 12)
        experiment, gold_contract = adapter.feature_engine.load_configuration(adapter._PROJECT_ROOT)
        samples = adapter.build_test_samples(raw, gold_contract=gold_contract,
            experiment_config=experiment, core_feature_order=adapter.load_core_feature_order(),
            timestamp_mode="local_naive")
        memberships, counts = adapter._membership_by_horizon(samples)
        evaluated_memberships, evaluated_counts = adapter._evaluated_membership_by_horizon(samples)
        roster = ({"path": "ml/data/gold/ml_hourly_parquet/synthetic/part.parquet",
                   "sha256": "a" * 64, "size_bytes": 123},)
        evidence = adapter.TestFeatureEvidence(samples, roster, digest(list(roster)),
            memberships, counts, evaluated_memberships, evaluated_counts)
        selection = synthetic_selection()
        frozen = {"training_checkpoint_sha256": "a" * 64,
                  "training_plan_sha256": "b" * 64,
                  "verified_selected": [{"task_id": task_id,
                    "preprocessing_state_sha256": f"{h:064x}",
                    "preprocessing_state_manifest_sha256": f"{20+h:064x}"}
                    for _a, _f, h, task_id in tc.EXPECTED_TASKS]}
        scope_sha = "d" * 64
        with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
            payload = runner._runtime_contract(evidence,
                selection_payload=selection["payload"],
                selection_sha256=selection["sha256"], frozen=frozen,
                approval_scope_sha256=scope_sha,
                test_run_id=tc.NEW_TEST_RUN_ID)
        grant = tc._TestAccessGrant(tc.NEW_TEST_RUN_ID, selection["sha256"],
                                    scope_sha, os.getpid(), tc._GRANT_TOKEN)
        with tempfile.TemporaryDirectory(prefix="tlcn-test-dataset-roundtrip-") as temp:
            namespace = Path(temp) / "ml/models/final_test_runs" / tc.NEW_TEST_RUN_ID
            namespace.mkdir(parents=True)
            with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
                result = adapter.materialize_test_dataset(evidence=evidence,
                    namespace=namespace, test_run_id=tc.NEW_TEST_RUN_ID,
                    selection_sha256=selection["sha256"], approval_scope_sha256=scope_sha,
                    grant=grant, contract_payload=payload)
                reread, manifest = adapter.load_materialized_test_dataset(
                    namespace=namespace, test_run_id=tc.NEW_TEST_RUN_ID,
                    selection_sha256=selection["sha256"], approval_scope_sha256=scope_sha,
                    grant=grant, contract_payload=payload)
            self.assertEqual(len(reread), len(samples))
            self.assertEqual(set(manifest["horizons"]), {"1", "3", "6"})
            self.assertEqual(len(result["manifest_sha256"]), 64)
            for horizon in tc.HORIZONS:
                self.assertEqual(manifest["horizons"][str(horizon)]["rows"], counts[str(horizon)])
                got, got_count = adapter._membership_for_horizon(reread, horizon)
                self.assertEqual((got, got_count),
                    (memberships[str(horizon)], counts[str(horizon)]))
            with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
                with self.assertRaisesRegex(ContractError, "destination already exists"):
                    adapter.materialize_test_dataset(evidence=evidence,
                        namespace=namespace, test_run_id=tc.NEW_TEST_RUN_ID,
                        selection_sha256=selection["sha256"], approval_scope_sha256=scope_sha,
                        grant=grant, contract_payload=payload)

    def test_synthetic_arrow_docker_worker_entrypoint_loads_and_predicts(self):
        task = {"id": "xgboost__core__1", "algorithm": "xgboost",
                "feature_set": "core", "horizon": 1}
        with tempfile.TemporaryDirectory(prefix="tlcn-test-worker-") as temp:
            checkpoint = Path(temp) / "final_v1_train_001" / "checkpoint.sqlite3"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"synthetic-checkpoint")
            model_dir = final_path = __import__("ml.final_v1.final_training_runner",
                fromlist=["_model_path"])._model_path(checkpoint.parent, task)
            model_dir.mkdir(parents=True)
            metadata_path = model_dir / "metadata.json"
            metadata_path.write_bytes(b"synthetic-metadata")
            metadata_sha = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
            frame = pd.DataFrame({
                "location_id": ["CAN_THO_URBAN_CENTER"] * 3,
                "forecast_origin": pd.date_range("2025-01-01", periods=3, freq="h"),
                "horizon_hours": [1] * 3,
                "feature_cutoff_time": pd.date_range("2024-12-31 23:00", periods=3, freq="h"),
                "target_time": pd.date_range("2025-01-01 01:00", periods=3, freq="h"),
                "target_water_level": [1.0, 2.0, 3.0], "target_usable": [True] * 3,
                "target_is_valid": [True] * 3, "experiment_id": [tc.EXPERIMENT_ID] * 3,
                "split": ["test"] * 3, "x": [0.1, 0.2, 0.3]})
            header = {"schema_name": "tlcn.final_test_handoff", "task_id": task["id"],
                "test_run_id": tc.TEST_RUN_ID, "target_year": 2025, "split": "test",
                "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                "feature_order": ["x"], "row_count": len(frame),
                "ordered_row_keys_sha256": runner._ordered_test_keys_sha(frame),
                "training_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "training_plan_sha256": "b" * 64, "model_metadata_sha256": metadata_sha,
                "preprocessing_state_sha256": "c" * 64,
                "source_roster_sha256": "d" * 64, "membership_sha256": "e" * 64}
            handoff = runner._encode_test_handoff(frame, header=header)
            class Plan:
                sha256 = "b" * 64
                body = {"tasks": [task], "states": {"core/1": {"sha256": "c" * 64}}}
            class FakeModel:
                def predict(self, matrix):
                    return np.array([1.1, 1.9, 3.2])
            with patch.object(runner.validation, "_checkpoint_plan",
                    return_value=(checkpoint, {}, Plan())), \
                 patch.object(runner.validation, "_load_model",
                    return_value=(FakeModel(), {"serialization": "xgboost_ubj"})):
                output = runner._worker_evaluate(handoff, algorithm="xgboost",
                    feature_set="core", horizon=1)
            self.assertEqual(output["metrics"]["n_samples"], 3)
            self.assertEqual(output["task_id"], task["id"])
            self.assertEqual(len(output["prediction_sha256"]), 64)

    def test_test_docker_command_is_pinned_isolated_and_read_only(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-test-docker-command-") as temp:
            root = Path(temp)
            for relative in ("ml/src", "ml/final_v1", "ml/validation_v1",
                             f"ml/models/final_runs/{tc.TRAINING_RUN_ID}"):
                (root / relative).mkdir(parents=True, exist_ok=True)
            projection = root / "projection"
            (projection / "ml").mkdir(parents=True)
            command = runner._test_docker_command(root, projection,
                algorithm="xgboost", feature_set="core", horizon=1)
            joined = " ".join(command)
            self.assertIn("--pull=never", command)
            self.assertIn("--network=none", command)
            self.assertIn("--read-only", command)
            self.assertIn("--memory=2g", command)
            self.assertIn("--memory-swap=2g", command)
            self.assertIn("--cpus=2", command)
            self.assertIn("/tmp:rw,exec,nosuid,nodev,size=256m", command)
            self.assertIn(runner.docker.IMAGE_ID, command)
            self.assertIn("/opt/ml-venv/bin/python", command)
            self.assertNotIn("/data/gold", joined.lower())
            self.assertNotIn("/data/splits", joined.lower())

    def test_runtime_probe_uses_validation_project_root_and_package_mounts(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-runtime-probe-command-") as temp:
            root = Path(temp)
            for relative in ("ml/src", "ml/final_v1", "ml/validation_v1",
                             f"ml/models/final_runs/{tc.TRAINING_RUN_ID}"):
                (root / relative).mkdir(parents=True, exist_ok=True)
            projection = root / "projection"
            (projection / "ml").mkdir(parents=True)
            command = runner._runtime_probe_docker_command(root, projection)
            joined = " ".join(command)
            self.assertIn("--workdir=/opt/project", command)
            self.assertIn("--network=none", command)
            self.assertIn("--read-only", command)
            self.assertIn("--pull=never", command)
            self.assertIn("--cpus=2", command)
            self.assertIn("--memory=2g", command)
            self.assertIn("--memory-swap=2g", command)
            self.assertIn("/opt/ml-venv/bin/python", command)
            self.assertIn("sys.path.insert(0,'/opt/project/ml/src')", joined)
            self.assertIn("import ml", joined)
            self.assertIn("final_test_runner", joined)
            self.assertIn("/opt/project/ml/final_v1", joined)
            self.assertIn("/opt/project/ml/validation_v1", joined)
            self.assertNotIn("/data/gold", joined.lower())
            self.assertNotIn("/data/splits", joined.lower())

    def test_test_projection_precreates_nested_readonly_bind_mount_targets(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-test-projection-mounts-") as temp:
            projection = Path(temp) / "projection"
            projection.mkdir()
            runner._copy_test_projection(Path(runner.ROOT), projection)
            ml = projection / "ml"
            for relative in ("src", "final_v1", "validation_v1",
                             f"models/final_runs/{tc.TRAINING_RUN_ID}"):
                target = ml / relative
                self.assertTrue(target.is_dir(), str(target))
                self.assertEqual(list(target.iterdir()), [], str(target))

    def test_resume_accepts_only_approval_only_namespace(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-test-resume-approval-only-") as temp:
            root = Path(temp)
            namespace = root / tc.APPROVAL_EVIDENCE_PATH.parent
            namespace.mkdir(parents=True)
            approval = namespace / tc.APPROVAL_EVIDENCE_PATH.name
            approval.write_text("synthetic approval evidence", encoding="utf-8")
            self.assertEqual(runner._require_approval_only_namespace(root), approval)

    def test_resume_refuses_namespace_with_test_started_or_result_evidence(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-test-resume-started-") as temp:
            root = Path(temp)
            namespace = root / tc.APPROVAL_EVIDENCE_PATH.parent
            namespace.mkdir(parents=True)
            (namespace / tc.APPROVAL_EVIDENCE_PATH.name).write_text("approval", encoding="utf-8")
            marker = namespace / runner.SOURCE_START_MARKER
            marker.write_text("started", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "recovery is prohibited"):
                runner._require_approval_only_namespace(root)

    def test_persisted_local_approval_must_match_current_exact_scope(self):
        scope = {"experiment_id": tc.EXPERIMENT_ID,
                 "test_run_id": tc.TEST_RUN_ID, "split": "test", "target_year": 2025,
                 "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                 "selected_task_ids": [item[3] for item in tc.EXPECTED_TASKS]}
        evidence = {"schema_name": "tlcn.local_test_access_approval", "schema_version": 1,
            "status": "APPROVED_FOR_SINGLE_PROCESS_EXECUTION", "scope": scope,
            "scope_sha256": digest(scope), "operator": getpass.getuser(), "pid": 1,
            "session_nonce": "a" * 32, "confirmed_at": "2026-11-23T00:00:00+00:00",
            "confirmations": [tc.APPROVAL_PHRASE_1, tc.APPROVAL_PHRASE_2],
            "evidence_kind": "LOCAL_INTERACTIVE_CONFIRMATION_NOT_DIGITAL_SIGNATURE"}
        self.assertIs(tc.validate_local_approval_evidence(
            evidence, scope, operator=getpass.getuser()), evidence)
        corrupted = {**evidence, "scope_sha256": "0" * 64}
        with self.assertRaisesRegex(ContractError, "does not match"):
            tc.validate_local_approval_evidence(corrupted, scope, operator=getpass.getuser())

    def test_preprocessing_sha_uses_verified_training_plan_binding(self):
        class Plan:
            body = {"states": {"core/1": {"sha256": "a" * 64}}}
        self.assertEqual(runner._verified_preprocessing_sha(
            Plan(), "xgboost__core__1", "core", 1, "a" * 64), "a" * 64)
        with self.assertRaisesRegex(ContractError, "Training Plan binding"):
            runner._verified_preprocessing_sha(
                Plan(), "xgboost__core__1", "core", 1, "b" * 64)

    def test_ram_gate_refuses_launch_below_host_reserve_threshold(self):
        with patch.object(runner.docker, "_windows_available_memory",
                          return_value=runner.MEMORY_BYTES + runner.HOST_RESERVE_BYTES - 1):
            with self.assertRaisesRegex(ContractError, "BLOCKED_RAM"):
                runner._require_ram_gate()


if __name__ == "__main__":
    unittest.main()
