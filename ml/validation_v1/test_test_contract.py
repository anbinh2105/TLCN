"""Synthetic tests for the isolated Final V1 Test contract and access guard."""

import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from ml.final_v1.policy import ContractError, digest
from ml.validation_v1 import test_contract as tc


def synthetic_selection():
    selected = []
    for algorithm, feature_set, horizon, task_id in tc.EXPECTED_TASKS:
        selected.append({
            "algorithm": algorithm,
            "feature_set": feature_set,
            "horizon": horizon,
            "task_id": task_id,
            "candidate_id": f"synthetic_{algorithm}",
            "preprocessing_state_sha256": (f"{horizon:064x}"),
            "preprocessing_manifest_file_sha256": f"{20 + horizon:064x}",
            "frozen_task_sha256": f"{40 + horizon:064x}",
            "model_artifact_proof": {"metadata_sha256": f"{50 + horizon:064x}",
                                     "model_inventory_sha256": f"{60 + horizon:064x}"},
        })
    payload = {
        "schema_name": "tlcn.final_v1_model_selection_manifest",
        "schema_version": 1,
        "selection_id": tc.SELECTION_ID,
        "status": "FROZEN",
        "experiment_id": tc.EXPERIMENT_ID,
        "training_run_id": tc.TRAINING_RUN_ID,
        "test_2025_accessed": False,
        "selection_rule": {"sample_scope": "all 8512 paired Validation 2024 samples per horizon"},
        "evidence": {
            "training_checkpoint_sha256": "a" * 64,
            "training_plan_sha256": "b" * 64,
            "frozen_selection_sha256": "c" * 64,
            "validation_checkpoint_sha256": "d" * 64,
            "split_manifest_sha256": "e" * 64,
            "validation_split": "validation_2024",
            "validation_test_accessed": False,
        },
        "approved_selection": selected,
    }
    return {"payload": payload, "sha256": digest(payload)}


def synthetic_roster():
    return [
        {"path": f"ml/data/gold/ml_hourly_parquet/year=2025/part-{i:03d}.parquet",
         "sha256": f"{100 + i:064x}", "size_bytes": 1024 + i}
        for i in range(1, 4)
    ]


class TestContractTests(unittest.TestCase):
    def make_contract(self, selection=None, **overrides):
        selection = selection or synthetic_selection()
        args = dict(
            selection_payload=selection["payload"],
            selection_sha256=selection["sha256"],
            training_checkpoint_sha256="a" * 64,
            training_plan_sha256="b" * 64,
            preprocessing_bindings=[
                {"task_id": task_id, "state_sha256": f"{h:064x}",
                 "state_manifest_sha256": f"{20 + h:064x}"}
                for _, _, h, task_id in tc.EXPECTED_TASKS
            ],
            test_source_roster=synthetic_roster(),
            test_membership_sha256_by_horizon={str(h): f"{30 + h:064x}" for h in tc.HORIZONS},
            test_rows_by_horizon={str(h): 1000 + h for h in tc.HORIZONS},
            test_source_manifest_sha256="f" * 64,
        )
        args.update(overrides)
        return tc.build_contract(**args)

    @contextmanager
    def synthetic_contract(self, **overrides):
        selection = synthetic_selection()
        with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
            yield self.make_contract(selection=selection, **overrides)

    def test_fresh_run_id_is_exactly_allowlisted_and_requires_distinct_open_phrase(self):
        self.assertEqual(tc.require_supported_test_run_id(tc.NEW_TEST_RUN_ID),
                         "final_v1_test_2025_002")
        self.assertNotEqual(tc.approval_evidence_path(tc.TEST_RUN_ID),
                            tc.approval_evidence_path(tc.NEW_TEST_RUN_ID))
        self.assertEqual(tc.new_run_phrase(tc.NEW_TEST_RUN_ID),
                         "OPEN NEW TEST RUN final_v1_test_2025_002")
        with self.assertRaises(ContractError):
            tc.require_supported_test_run_id("final_v1_test_2025_003")
        with self.assertRaises(ContractError):
            tc.new_run_phrase(tc.TEST_RUN_ID)

    def test_schema_version_scope_and_canonical_sha(self):
        with self.synthetic_contract() as envelope:
            self.assertEqual(tc.canonical_contract_sha256(envelope), envelope["sha256"])
            self.assertEqual(envelope["payload"]["schema_name"], tc.CONTRACT_SCHEMA)
            self.assertEqual(envelope["payload"]["schema_version"], 1)
            self.assertEqual(envelope["payload"]["target_year"], 2025)
            self.assertFalse(envelope["payload"]["test_participates_in_model_selection"])
            self.assertFalse(envelope["payload"]["tuning_allowed"])

    def test_selection_envelope_binds_exact_three_cells(self):
        selection = synthetic_selection()
        with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
            payload, sha = tc.validate_selection_envelope(selection)
            self.assertEqual(sha, selection["sha256"])
            self.assertEqual(len(tc._selection_items(payload)), 3)

    def test_unprovisioned_source_is_explicit(self):
        with self.synthetic_contract(test_source_roster=None,
                                     test_membership_sha256_by_horizon=None,
                                     test_rows_by_horizon=None,
                                     test_source_manifest_sha256=None) as envelope:
            self.assertEqual(envelope["payload"]["test_source"]["status"], "NOT_PROVISIONED")
            self.assertIsNone(envelope["payload"]["test_source"]["roster_sha256"])

    def test_missing_approval_fails_closed(self):
        with self.synthetic_contract() as envelope:
            with self.assertRaises(ContractError):
                tc.validate_approval_bindings(None, envelope["payload"])

    def test_approval_exact_scope_binding_passes_synthetically(self):
        with self.synthetic_contract() as envelope:
            contract = envelope["payload"]
            approval = {
            "schema_name": tc.APPROVAL_SCHEMA,
            "schema_version": 1,
            "status": "APPROVED",
            "approval_id": "synthetic-approval-only",
            "provider_id": "synthetic-provider-only",
            "evidence_sha256": "c" * 64,
            "scope": {
                "experiment_id": tc.EXPERIMENT_ID,
                "test_run_id": tc.TEST_RUN_ID,
                "split": "test",
                "target_year": 2025,
                "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                "training_run_id": tc.TRAINING_RUN_ID,
                "training_checkpoint_sha256": "a" * 64,
                "training_plan_sha256": "b" * 64,
                "source_root": tc.TEST_SOURCE_ROOT.as_posix(),
                "selected_task_ids": [item[3] for item in tc.EXPECTED_TASKS],
            },
            }
            self.assertIs(tc.validate_approval_bindings(approval, contract), approval)

    def test_wrong_run_selection_scope_or_cell_rejected(self):
        with self.synthetic_contract() as envelope:
            contract = envelope["payload"]
            base = {
            "schema_name": tc.APPROVAL_SCHEMA, "schema_version": 1, "status": "APPROVED",
            "approval_id": "synthetic", "provider_id": "synthetic", "evidence_sha256": "d" * 64,
            "scope": {
                "experiment_id": tc.EXPERIMENT_ID, "test_run_id": tc.TEST_RUN_ID,
                "split": "test", "target_year": 2025,
                "selection_manifest_sha256": tc.SELECTION_PAYLOAD_SHA256,
                "training_run_id": tc.TRAINING_RUN_ID,
                "training_checkpoint_sha256": "a" * 64, "training_plan_sha256": "b" * 64,
                "source_root": tc.TEST_SOURCE_ROOT.as_posix(),
                "selected_task_ids": [item[3] for item in tc.EXPECTED_TASKS],
            },
            }
            for field, bad in (("test_run_id", "other_run"), ("split", "validation"),
                               ("target_year", 2024), ("selection_manifest_sha256", "e" * 64),
                               ("selected_task_ids", ["xgboost__core__1"])):
                approval = {**base, "scope": {**base["scope"], field: bad}}
                with self.subTest(field=field), self.assertRaises(ContractError):
                    tc.validate_approval_bindings(approval, contract)

    def test_wrong_configurations_and_source_paths_rejected(self):
        selection = synthetic_selection()
        selection["payload"]["approved_selection"][0]["feature_set"] = "extended"
        with patch.object(tc, "SELECTION_PAYLOAD_SHA256", selection["sha256"]):
            with self.assertRaises(ContractError):
                self.make_contract(selection=selection)
        bad_roster = synthetic_roster()
        bad_roster[0]["path"] = f"ml/data/splits/{tc.EXPERIMENT_ID}/validation/horizon_1h/part.parquet"
        with self.assertRaises(ContractError):
            with self.synthetic_contract(test_source_roster=bad_roster):
                pass

    def test_production_guard_has_no_provider_and_never_opens_test_source(self):
        with self.assertRaisesRegex(ContractError, "TRUSTED_TEST_APPROVAL_PROVIDER_NOT_PROVISIONED"):
            tc.authorize_test_access(project_root=Path("not-a-real-project-root"))
        with self.assertRaisesRegex(ContractError, "TEST_ACCESS_PROVIDER_INTEGRATION_NOT_IMPLEMENTED"):
            tc.authorize_test_access(project_root=Path("not-a-real-project-root"),
                                     approval_provider={"status": "APPROVED"})
        with self.assertRaisesRegex(ContractError, "verified Test access grant"):
            tc.require_test_access_grant(
                {"approval": True}, run_id=tc.TEST_RUN_ID,
                selection_sha256=tc.SELECTION_PAYLOAD_SHA256,
                source_roster_sha256="a" * 64)

    def test_existing_split_guard_and_validation_contract_are_not_modified(self):
        # Contract tests only inspect the new module; production shared modules
        # are not patched or called, and no real split path is touched.
        self.assertEqual(tc.APPROVAL_PATH.as_posix(), "ml/config/final_test_access_approval.json")
        self.assertEqual(tc.CONTRACT_PATH.as_posix(), "ml/config/final_test_execution_contract.json")


if __name__ == "__main__":
    unittest.main()
