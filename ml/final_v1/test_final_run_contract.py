"""Synthetic in-memory manifests, requests and HMAC mock-provider evidence.

The mock provider is defined ONLY here. It is never configured as a production
provider; neither valid HMAC evidence nor any test decision grants execution.
No files, rows, checkpoints, production artifacts or provider services are read.
"""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import hmac
import json
import unittest
from unittest.mock import patch

from ml.final_v1 import final_run_contract as contract
from ml.final_v1.cohort import FileIdentity
from ml.final_v1.policy import ContractError, canonical_json, digest


NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


def synthetic_selection_body():
    cells = []
    mlp_index = 0
    for feature in contract.FEATURES:
        for horizon in (1, 3, 6):
            for algorithm in contract.ALGORITHMS:
                candidate = {"random_forest": "rf_medium", "xgboost": "xgb_regularized", "svr": "svr_regularized"}.get(algorithm)
                if algorithm == "mlp":
                    candidate = "mlp_small" if mlp_index < 4 else "mlp_regularized"
                    mlp_index += 1
                folds = []
                for fold in ("fold_1", "fold_2"):
                    key = (algorithm, feature, horizon, candidate, fold)
                    folds.append(dict(fold_id=fold,
                        task_id=f"{contract.EXPERIMENT}__{algorithm}__{feature}__{horizon}__{candidate}__{fold}",
                        attempt_id=digest(["synthetic attempt", key])[:32],
                        payload_sha256=digest(["synthetic payload", key]), status="SUCCESS", coverage=1.0))
                cells.append(dict(experiment_id=contract.EXPERIMENT, run_id=contract.HISTORICAL["cv_run_id"],
                    algorithm=algorithm, feature_set=feature, horizon_hours=horizon,
                    selected_candidate_id=candidate, eligibility="ELIGIBLE", selection_method="cv_runner.select_cell",
                    selection_split="train_temporal_cv_only", folds=folds))
    return dict(schema="tlcn.logical_selection_freeze", schema_version=1,
        experiment_id=contract.EXPERIMENT, run_id=contract.HISTORICAL["cv_run_id"],
        source_checkpoint_sha256=contract.HISTORICAL["cv_checkpoint_sha256"], selections=cells,
        provenance=dict(protocol_sha256=contract.HISTORICAL["historical_protocol_sha256"],
            source_identity_sha256=contract.HISTORICAL["source_identity_sha256"], image_id=contract.HISTORICAL["image_id"],
            feature_manifest_sha256=contract.HISTORICAL["feature_manifest_sha256"],
            split_manifest_sha256=contract.HISTORICAL["split_manifest_sha256"]))


def selection_fixture(body=None):
    body = body if body is not None else synthetic_selection_body()
    raw = canonical_json(body).encode("utf-8")
    return contract.SyntheticSelectionEvidence(raw, hashlib.sha256(raw).hexdigest())


@lru_cache(maxsize=1)
def manifest_fixture():
    # This additional file SHA is an explicit fixture identity, not a claim that
    # this test authenticated runtime source. Actual aggregate hashes are audited
    # separately, without changing these synthetic-only fixtures.
    files = tuple(FileIdentity(p, s) for p, s in contract.PINNED_SOURCE_FILES) + (
        FileIdentity("ml/final_v1/final_run_contract.py", digest("synthetic final_run_contract source")),)
    return contract.build_manifest(final_run_id="final_v1_synthetic_design", selection_evidence=selection_fixture(),
                                   implementation_files=files)


def request_fixture(operation="FINAL_COHORT_MATERIALIZE", horizon=1, **changes):
    options = {}
    if operation in ("FINAL_MODEL_FIT", "VALIDATION_EVALUATION"):
        options = dict(feature_set="extended", algorithm="mlp")
    elif operation == "FINAL_PREPROCESSING_FIT":
        options = dict(feature_set="extended")
    request = contract.build_request(manifest_fixture(), request_id="synthetic-request-1",
                                     operation=operation, horizon=horizon, **options)
    return replace(request, **changes)


class MockProvider:
    provider_id = "synthetic-hmac-provider-v1"
    synthetic_only = True

    def __init__(self):
        self._key = b"synthetic-only-test-key-not-a-production-authority"
        self.revoked = set()
        self.authentication_calls = 0

    def tag(self, evidence):
        body = canonical_json(evidence.payload(include_auth_tag=False)).encode("utf-8")
        return hmac.new(self._key, body, hashlib.sha256).hexdigest()

    def issue(self, request, **changes):
        evidence = contract.ApprovalEvidence("synthetic-evidence-1", self.provider_id,
            request.request_id, request.sha256, canonical_json(request.payload()).encode("utf-8"),
            "2026-11-20T00:00:00Z", "2026-11-21T00:00:00Z", False, "")
        evidence = replace(evidence, **changes)
        return replace(evidence, auth_tag=self.tag(evidence))

    def authenticate(self, evidence):
        self.authentication_calls += 1
        return hmac.compare_digest(self.tag(evidence), evidence.auth_tag)

    def is_revoked(self, evidence_id):
        return evidence_id in self.revoked


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.m = manifest_fixture()

    def test_valid_manifest_schema_and_artifacts_not_created(self):
        value = self.m.payload()
        self.assertEqual((value["schema_name"], value["schema_version"]), ("tlcn.final_run_manifest", 1))
        self.assertEqual(value["lifecycle"], "LOGICAL_DESIGN_ONLY")
        self.assertEqual(value["selections"]["cells"], 36)
        self.assertEqual(value["selections"]["candidate_distribution"], contract.DISTRIBUTION)
        self.assertEqual(value["selections"]["status"], "SYNTHETIC_FIXTURE_NOT_AUTHENTICATED_FREEZE")
        self.assertFalse(value["execution"]["execution_ready"])
        self.assertTrue(all(a["status"] == "NOT_CREATED" and a["sha256"] is None for a in value["future_artifacts"]))

    def test_actual_authenticated_selection_api_rejects_synthetic_evidence(self):
        with self.assertRaises(ContractError):
            contract.FrozenSelectionEvidence(self.m.selection_evidence.canonical_raw).validate()

    def test_missing_frozen_evidence_cannot_self_assert_36_cells(self):
        with self.assertRaises(ContractError):
            replace(self.m, selection_evidence=None).validate()

    def test_selection_checksum_mismatch(self):
        with self.assertRaises(ContractError):
            replace(self.m, selection_evidence=replace(self.m.selection_evidence, fixture_sha256="0"*64)).validate()

    def test_36_cells_required_even_with_rehashed_fixture(self):
        b = synthetic_selection_body()
        b["selections"].pop()
        with self.assertRaises(ContractError):
            replace(self.m, selection_evidence=selection_fixture(b)).validate()

    def test_duplicate_selection_cell_rejected(self):
        b = synthetic_selection_body()
        b["selections"][1] = b["selections"][0]
        with self.assertRaises(ContractError):
            replace(self.m, selection_evidence=selection_fixture(b)).validate()

    def test_wrong_candidate_no_reselection(self):
        b = synthetic_selection_body()
        b["selections"][0]["selected_candidate_id"] = "rf_small"
        with self.assertRaises(ContractError):
            replace(self.m, selection_evidence=selection_fixture(b)).validate()

    def test_input_order_independence(self):
        plans = tuple(replace(p, source_files=tuple(reversed(p.source_files))) for p in reversed(self.m.plan_references))
        other = replace(self.m, plan_references=plans, implementation_files=tuple(reversed(self.m.implementation_files)),
                        requested_operations=tuple(reversed(self.m.requested_operations)),
                        future_artifacts=tuple(reversed(self.m.future_artifacts)))
        self.assertEqual(self.m.sha256, other.sha256)

    def test_canonical_digest_independently_reproduced(self):
        raw = json.dumps(self.m.payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                         allow_nan=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.m.sha256)
        self.assertEqual(raw, self.m.canonical_bytes())
        self.assertFalse(raw.endswith(b"\n"))

    def test_immutable_manifest_and_payload(self):
        with self.assertRaises(FrozenInstanceError):
            self.m.lifecycle = "APPROVED"
        b = self.m.payload()
        b["historical"].clear()
        self.m.validate()

    def test_exact_three_plan_references_and_counts(self):
        refs = self.m.payload()["plan_only_references"]
        self.assertEqual([p["horizon"] for p in refs], [1, 3, 6])
        self.assertEqual([p["retained"] for p in refs], [22133, 22131, 22128])
        self.assertEqual([p["excluded"] for p in refs], [1, 3, 6])
        self.assertTrue(all(p["original_train"] == 22134 and p["validation"] == 8512 for p in refs))

    def test_missing_membership_source_reference(self):
        plans = (replace(self.m.plan_references[0], source_files=()),)+self.m.plan_references[1:]
        with self.assertRaises(ContractError):
            replace(self.m, plan_references=plans).validate()

    def test_wrong_boundary_and_count_rejected(self):
        for changes in (dict(cutoff="2024-01-01T00:00:00"), dict(retained=22134), dict(excluded=True)):
            plans = (replace(self.m.plan_references[0], **changes),)+self.m.plan_references[1:]
            with self.assertRaises(ContractError):
                replace(self.m, plan_references=plans).validate()

    def test_fake_content_model_state_sha(self):
        for branch in ("cohorts", "preprocessing", "models"):
            artifacts = tuple(replace(a, status="MATERIALIZED_VERIFIED", sha256="a"*64) if a.branch == branch else a
                              for a in self.m.future_artifacts)
            with self.assertRaises(ContractError):
                replace(self.m, future_artifacts=artifacts).validate()

    def test_wrong_source_checkpoint_authorization(self):
        for key in ("cv_checkpoint_sha256", "source_identity_sha256", "frozen_selection_sha256"):
            refs = tuple((k, "0"*64 if k == key else v) for k, v in self.m.historical)
            with self.assertRaises(ContractError):
                replace(self.m, historical=refs).validate()
        with self.assertRaises(ContractError):
            replace(self.m, materialization_authorization_sha256="0"*64).validate()

    def test_valid_canonical_bytes_and_rehashed_tamper_rejected(self):
        contract.validate_manifest_bytes(self.m.canonical_bytes(), expected=self.m)
        b = self.m.payload()
        b["plan_only_references"][0]["plan_sha256"] = "0"*64
        with self.assertRaises(ContractError):
            contract.validate_manifest_bytes(canonical_json(b).encode("utf-8"), expected=self.m)

    def test_input_not_mutated(self):
        before = deepcopy(self.m)
        self.m.validate()
        self.m.canonical_bytes()
        self.assertEqual(before, self.m)

    def test_no_filesystem_checkpoint_or_network_io(self):
        with patch("builtins.open", side_effect=AssertionError("Filesystem I/O")), \
                patch("os.open", side_effect=AssertionError("Filesystem I/O")), \
                patch("socket.socket", side_effect=AssertionError("Network I/O")), \
                patch("sqlite3.connect", side_effect=AssertionError("Checkpoint I/O")):
            self.m.validate()
            req = request_fixture()
            self.assertEqual(contract.verify_contract(req, self.m).status, "CONTRACT_VALIDATED")
            self.assertFalse(contract.verify_production(req, self.m).execution_permitted)


def wrong_run_case(value):
    def test(self):
        with self.assertRaises(ContractError):
            contract.validate_run_id(value)
    return test


for i, value in enumerate(("", "..", "../final_v1_x", "D:/TLCN", "final_v1_a/b", "final_v1_a\\b", "final_v1_a:b",
                          "final_v1_a.", "final_v1_a ", "tabular_cv_v1", "UNASSIGNED", "final_v1_", "CON", "NUL", "COM1", "LPT9")):
    setattr(ManifestTests, f"test_invalid_run_id_{i}", wrong_run_case(value))


class RequestVerifierTests(unittest.TestCase):
    def setUp(self):
        self.m = manifest_fixture()
        self.r = request_fixture()
        self.provider = MockProvider()

    def simulated(self, request=None, evidence=None, provider=None, **kwargs):
        request = request if request is not None else self.r
        evidence = evidence if evidence is not None else self.provider.issue(request)
        return contract.verify_simulated(request, self.m, evidence=evidence,
            provider=provider if provider is not None else self.provider, now=kwargs.pop("now", NOW), **kwargs)

    def test_valid_mock_evidence_never_execution_permission(self):
        result = self.simulated()
        self.assertEqual(result.status, "CONTRACT_VALIDATED")
        self.assertFalse(result.execution_permitted)
        self.assertIsNotNone(result.evidence_identity)
        self.assertNotEqual(result.evidence_identity, result.request_sha256)

    def test_all_six_granular_operations_and_three_horizons(self):
        for operation, stage in contract.OPERATIONS:
            for h in (1, 3, 6):
                req = request_fixture(operation, h)
                self.assertEqual(req.stage, stage)
                self.assertEqual(self.simulated(request=req).status, "CONTRACT_VALIDATED")

    def test_request_canonical_sha(self):
        raw = json.dumps(self.r.payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.r.sha256)

    def test_request_and_manifest_not_mutated(self):
        e = self.provider.issue(self.r)
        before = deepcopy((self.r, self.m, e))
        self.simulated(evidence=e)
        self.assertEqual(before, (self.r, self.m, e))

    def test_missing_production_evidence(self):
        result = contract.verify_production(self.r, self.m)
        self.assertEqual(result.status, "APPROVAL_NOT_PROVISIONED")
        self.assertFalse(result.execution_permitted)

    def test_missing_trusted_production_provider(self):
        result = contract.verify_production(self.r, self.m, evidence=self.provider.issue(self.r))
        self.assertEqual(result.status, "PRODUCTION_PROVIDER_NOT_IMPLEMENTED")
        self.assertEqual(result.reason, "TRUSTED_PRODUCTION_APPROVAL_PROVIDER_NOT_IMPLEMENTED")

    def test_mock_provider_never_production_fallback(self):
        result = contract.verify_production(self.r, self.m, evidence=self.provider.issue(self.r), provider=self.provider)
        self.assertEqual(result.status, "APPROVAL_REJECTED")
        self.assertEqual(self.provider.authentication_calls, 0)

    def test_bool_string_dict_request_or_manifest_is_not_evidence(self):
        for value in (True, "STEP 9F.7g", self.r.sha256, {"approved": True}, self.r, self.m):
            result = contract.verify_production(self.r, self.m, evidence=value)
            self.assertEqual(result.status, "APPROVAL_REJECTED")
            self.assertFalse(result.execution_permitted)

    def test_manifest_not_training_approval(self):
        r = request_fixture("FINAL_MODEL_FIT")
        self.assertFalse(contract.verify_contract(r, self.m).execution_permitted)
        self.assertFalse(contract.verify_production(r, self.m, evidence=self.m).execution_permitted)

    def test_synthetic_decision_cannot_escalate(self):
        result = self.simulated()
        with self.assertRaises(ContractError):
            replace(result, execution_permitted=True)
        with self.assertRaises(ContractError):
            replace(result, status="APPROVED_FOR_EXECUTION")
        self.assertFalse(contract.verify_production(self.r, self.m, evidence=result).execution_permitted)

    def test_unknown_operation_and_test_access(self):
        for operation in ("TEST_2025_READ", "TEST_EVALUATION", "UNKNOWN", "ALL_OPERATIONS"):
            result = contract.verify_contract(replace(self.r, operation=operation), self.m)
            self.assertEqual(result.status, "APPROVAL_REJECTED")

    def test_wrong_run_horizon_location(self):
        for changes in (dict(final_run_id="final_v1_other"), dict(horizon=2), dict(horizon=True), dict(location="OTHER")):
            self.assertEqual(contract.verify_contract(replace(self.r, **changes), self.m).status, "APPROVAL_REJECTED")

    def test_wrong_policy_source_plan_and_frozen_identity(self):
        for key in ("manifest_sha256", "frozen_selection_sha256", "policy_sha256", "authorization_sha256",
                    "plan_sha256", "source_identity_sha256", "implementation_sha256"):
            result = contract.verify_contract(replace(self.r, **{key: "0"*64}), self.m)
            self.assertEqual(result.status, "APPROVAL_REJECTED")

    def test_wrong_stage_artifact_and_fake_content(self):
        for changes in (dict(stage="MODEL_FIT"), dict(artifact_kind="model"), dict(existing_artifact_sha256="0"*64)):
            self.assertEqual(contract.verify_contract(replace(self.r, **changes), self.m).status, "APPROVAL_REJECTED")

    def test_old_approval_not_reused_for_different_valid_request(self):
        e = self.provider.issue(self.r)
        for req in (request_fixture(horizon=3), request_fixture("FINAL_COHORT_PUBLISH"),
                    replace(self.r, request_id="synthetic-request-2")):
            self.assertEqual(self.simulated(request=req, evidence=e).status, "APPROVAL_REJECTED")
        # A separately valid other run is likewise outside signed claims.
        other = contract.build_manifest(final_run_id="final_v1_other", selection_evidence=self.m.selection_evidence,
                                         implementation_files=self.m.implementation_files)
        req = contract.build_request(other, request_id="other-request", operation="FINAL_COHORT_MATERIALIZE", horizon=1)
        self.assertEqual(contract.verify_simulated(req, other, evidence=e, provider=self.provider, now=NOW).status, "APPROVAL_REJECTED")

    def test_signed_evidence_exact_destination_and_constraints(self):
        e = self.provider.issue(self.r)
        claims = self.r.payload()
        claims["destination"] = claims["destination"]+"/other"
        bad = self.provider.issue(self.r, approved_claims=canonical_json(claims).encode("utf-8"))
        self.assertEqual(self.simulated(evidence=bad).status, "APPROVAL_REJECTED")
        larger = replace(self.r, constraints=replace(self.r.constraints, memory_bytes=4*1024**3))
        self.assertEqual(self.simulated(request=larger, evidence=e).status, "APPROVAL_REJECTED")

    def test_rehashed_request_not_approval(self):
        req = replace(self.r, request_id="tampered-request")
        evidence = self.provider.issue(self.r)
        forged = replace(evidence, request_id=req.request_id, request_sha256=req.sha256,
                         approved_claims=canonical_json(req.payload()).encode("utf-8"))
        forged = replace(forged, auth_tag=digest(forged.payload(include_auth_tag=False)))
        self.assertEqual(self.simulated(request=req, evidence=forged).status, "APPROVAL_REJECTED")

    def test_self_issued_or_wrong_provider_rejected(self):
        e = self.provider.issue(self.r)
        self.assertEqual(self.simulated(evidence=replace(e, provider_id="caller-self-issued")).status, "APPROVAL_REJECTED")
        self.assertEqual(self.simulated(evidence=replace(e, auth_tag="0"*64)).status, "APPROVAL_REJECTED")
        other = MockProvider()
        other.provider_id = "other-provider"
        self.assertEqual(self.simulated(evidence=e, provider=other).status, "APPROVAL_REJECTED")

    def test_unknown_evidence_state(self):
        self.assertEqual(self.simulated(evidence=self.provider.issue(self.r, state="UNKNOWN")).status, "APPROVAL_REJECTED")

    def test_provider_failure_is_rejected_without_fallback(self):
        class FailingProvider(MockProvider):
            def authenticate(self, evidence):
                raise OSError("synthetic provider unavailable")
        result = self.simulated(evidence=self.provider.issue(self.r), provider=FailingProvider())
        self.assertEqual(result.status, "APPROVAL_REJECTED")
        self.assertFalse(result.execution_permitted)

    def test_expired_not_yet_valid_and_revoked(self):
        for changes in (dict(expires_at="2026-11-20T12:00:00Z"), dict(valid_from="2026-11-21T00:00:00Z")):
            self.assertEqual(self.simulated(evidence=self.provider.issue(self.r, **changes)).status, "APPROVAL_REJECTED")
        self.provider.revoked.add("synthetic-evidence-1")
        self.assertEqual(self.simulated().status, "APPROVAL_REJECTED")

    def test_naive_verification_clock_rejected(self):
        self.assertEqual(self.simulated(now=NOW.replace(tzinfo=None)).status, "APPROVAL_REJECTED")

    def test_one_time_replay_and_missing_durable_consumption_fail_closed(self):
        e = self.provider.issue(self.r, one_time=True)
        class FakeLedger:
            persistent = True  # A caller boolean is not durable authenticated storage.
            calls = 0
            def consume(self, *args):
                self.calls += 1
                return True
        ledger = FakeLedger()
        for supplied in (None, ledger, {"consumed": False}):
            for _ in range(2):
                result = self.simulated(evidence=e, consumption=supplied)
                self.assertEqual(result.status, "APPROVAL_REJECTED")
                self.assertIn("PERSISTENT_CONSUMPTION_NOT_IMPLEMENTED", result.reason)
                self.assertFalse(result.execution_permitted)
        self.assertEqual(ledger.calls, 0)

    def test_production_verifier_does_not_call_provider_or_io(self):
        with patch("builtins.open", side_effect=AssertionError("I/O")), \
                patch("os.open", side_effect=AssertionError("I/O")), \
                patch("socket.socket", side_effect=AssertionError("Network")), \
                patch("sqlite3.connect", side_effect=AssertionError("Checkpoint")):
            result = contract.verify_production(self.r, self.m, evidence=self.provider.issue(self.r), provider=self.provider)
            self.assertFalse(result.execution_permitted)
        self.assertEqual(self.provider.authentication_calls, 0)


def wrong_destination_case(value):
    def test(self):
        result = contract.verify_contract(replace(self.r, destination=value), self.m)
        self.assertEqual(result.status, "APPROVAL_REJECTED")
    return test


for i, value in enumerate(("../models", "D:/TLCN/ml/models", "ml/models/cv_runs/tabular_cv_v1", "ml/src",
                          f"ml/data/splits/{contract.EXPERIMENT}/test/horizon_1h", "ml/models/preprocessing",
                          "ml/models/final_runs/final_v1_other/cohorts/horizon_1h/content.parquet")):
    setattr(RequestVerifierTests, f"test_wrong_destination_{i}", wrong_destination_case(value))


if __name__ == "__main__":
    unittest.main()
