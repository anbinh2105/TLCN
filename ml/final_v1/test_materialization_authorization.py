"""Contract/synthetic tests only; no real feature/target reads or production I/O."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from ml.final_v1 import materialization_authorization as auth
from ml.final_v1 import cohort_publication as publication
from ml.final_v1.authorization import FinalPlanOnlyAuthorization
from ml.final_v1.policy import ContractError, HISTORICAL_ITEMS, LOCATION, FinalBoundaryPolicy, digest
from ml.final_v1.test_cohort_publication import synthetic_manifest


def bindings():
    return auth.ObservedBindings(HISTORICAL_ITEMS, auth.COMPONENTS)


def reference_request(horizon=1):
    ref = next(x for x in auth.KNOWN_PLANS if x.horizon == horizon)
    run = "final_v1_future_example"
    return auth.ReferenceRequest(run, ref, auth.destination_for(run, horizon))


def synthetic_request(operation, manifest, *, staging=None):
    plan = manifest.evidence.authorized_plan.plan
    content = manifest.payload()
    return auth.SyntheticRequest(
        operation, manifest.final_run_id, plan.contract.horizon, LOCATION,
        plan.plan_sha256, plan.retained_membership_sha256, auth._source_sha(manifest), manifest.sha256,
        auth.destination_for(manifest.final_run_id, plan.contract.horizon, synthetic=True),
        "PLAN_ONLY" if manifest.content is None else "MATERIALIZED_VERIFIED",
        staging_path=None if staging is None else str(staging),
        content_sha256=content["cohort"]["content_sha256"],
        artifact_inventory_sha256=content["artifact_inventory_sha256"])


@contextmanager
def session(horizon=1):
    contract = auth.MaterializationPublicationAuthorization()
    workspace = publication.SyntheticWorkspace()
    try:
        s = auth.SyntheticAuthorizationSession(contract, expected_sha256=contract.sha256,
                observed=bindings(), workspace=workspace, plan_manifest=synthetic_manifest(horizon))
        yield s, workspace, synthetic_manifest(horizon)
    finally:
        workspace.cleanup_fixture()
        if workspace.root.exists():
            raise AssertionError("Owned synthetic fixture cleanup incomplete")


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.a = auth.MaterializationPublicationAuthorization()
        self.sha = self.a.sha256

    def check(self, request=None, **changes):
        args = dict(expected_sha256=self.sha, observed=bindings())
        args.update(changes)
        return self.a.check_reference(request or reference_request(), **args)

    def test_schema_version_scope_and_reference(self):
        p = self.a.payload()
        self.assertEqual((p["schema_name"], p["schema_version"]),
                         ("tlcn.final_materialization_publication_authorization", 1))
        self.assertEqual(p["authorization_id"], "final_cohort_materialization_publication_v1")
        self.assertEqual(p["approval_scope"], "CONTRACT_IMPLEMENTATION_SYNTHETIC_TESTS_ONLY")
        self.assertEqual(p["approval_reference"],
                         "TLCN ML V1 STEP 9F.7f user approval — contract and synthetic tests only.")
        self.assertEqual(p["production_approval_verifier"], "NOT_IMPLEMENTED")
        self.assertEqual(p["production_integration"], "NOT_IMPLEMENTED")
        self.assertFalse(p["production_execution_authorized"])

    def test_all_three_exact_plan_references(self):
        for h in (1, 3, 6):
            result = self.check(reference_request(h))
            self.assertEqual(result, "REFERENCE_BINDINGS_MATCH_ONLY_NOT_SOURCE_AUTHENTICATION_OR_EXECUTION")
        self.assertEqual(tuple((x.horizon, x.plan_sha256) for x in auth.KNOWN_PLANS), publication.REAL_PLAN_REFERENCES)

    def test_exact_destination_namespace(self):
        self.assertEqual(auth.destination_for("final_v1_future_example", 6),
                         "ml/models/final_runs/final_v1_future_example/cohorts/horizon_6h")

    def test_canonical_sha_independent_reproduction(self):
        raw = json.dumps(self.a.payload(), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
        self.assertEqual(self.sha, hashlib.sha256(raw).hexdigest())
        self.assertEqual(raw.decode("utf-8"), self.a.canonical())
        self.assertEqual(self.sha, auth.MaterializationPublicationAuthorization().sha256)
        self.assertNotIn("authorization_sha256", self.a.payload())
        self.assertFalse(raw.endswith(b"\n"))

    def test_immutable_contract_and_payload_copy(self):
        with self.assertRaises(FrozenInstanceError):
            self.a.production_execution_authorized = True
        value = self.a.payload()
        value["historical"].clear()
        value["known_plan_references"].clear()
        self.assertEqual(self.a.sha256, self.sha)

    def test_reference_checks_have_no_filesystem_network_or_database_io(self):
        with patch("builtins.open", side_effect=AssertionError("File I/O")), \
                patch("os.open", side_effect=AssertionError("File I/O")), \
                patch("os.lstat", side_effect=AssertionError("Filesystem I/O")), \
                patch("socket.socket", side_effect=AssertionError("Network")), \
                patch("sqlite3.connect", side_effect=AssertionError("Checkpoint")):
            self.check()
            with self.assertRaises(ContractError):
                self.a.authorize_production("production_materialization", expected_sha256=self.sha,
                                             observed=bindings(), request=reference_request(), approval=True)

    def test_old_publisher_rejects_new_contract_before_io(self):
        with patch.object(publication, "_kernel", side_effect=AssertionError("Unexpected filesystem")):
            with self.assertRaises(ContractError):
                publication.publish_final_cohort(authorization=self.a, expected_sha256=self.sha,
                    bindings=bindings(), policy=FinalBoundaryPolicy(), horizon=1, location=LOCATION)
            with self.assertRaises(ContractError):
                publication.publish_final_cohort(authorization=FinalPlanOnlyAuthorization(),
                    expected_sha256=publication.AUTHORIZATION_SHA256,
                    bindings=synthetic_manifest().bindings, policy=FinalBoundaryPolicy(), horizon=1, location=LOCATION)

    def test_no_boolean_or_string_can_grant_production(self):
        for approval in (True, "APPROVED", auth.APPROVAL_REFERENCE, {"production_authorized": True}):
            with self.assertRaisesRegex(ContractError, "NOT_IMPLEMENTED"):
                self.a.authorize_production("production_publication", expected_sha256=self.sha,
                                             observed=bindings(), request=reference_request(), approval=approval)

    def test_no_test_mode_argument(self):
        with self.assertRaises(TypeError):
            self.a.authorize_production("production_publication", expected_sha256=self.sha,
                                         observed=bindings(), test_mode=True)

    def test_wrong_authorization_digest(self):
        with self.assertRaises(ContractError):
            self.check(expected_sha256="0"*64)

    def test_missing_runtime_bindings(self):
        with self.assertRaises(ContractError):
            self.check(observed=None)

    def test_wrong_plan_digest(self):
        req = reference_request()
        with self.assertRaises(ContractError):
            self.check(replace(req, reference=replace(req.reference, plan_sha256="0"*64)))

    def test_wrong_membership_even_if_structurally_valid(self):
        req = reference_request()
        with self.assertRaises(ContractError):
            self.check(replace(req, reference=replace(req.reference, retained_membership_sha256="0"*64)))

    def test_wrong_source_binding(self):
        req = reference_request()
        with self.assertRaises(ContractError):
            self.check(replace(req, reference=replace(req.reference, train_source_binding_sha256="0"*64)))

    def test_wrong_horizon(self):
        req = reference_request()
        with self.assertRaises(ContractError):
            self.check(replace(req, reference=replace(req.reference, horizon=2)))

    def test_bool_horizon_rejected(self):
        req = reference_request()
        with self.assertRaises(ContractError):
            self.check(replace(req, reference=replace(req.reference, horizon=True)))

    def test_wrong_location_or_test_split(self):
        for changes in (dict(location="OTHER"), dict(split_roles=("test",)), dict(artifact_kind="MODEL")):
            with self.assertRaises(ContractError):
                self.check(replace(reference_request(), **changes))

    def test_plan_cannot_claim_materialized_without_content(self):
        with self.assertRaisesRegex(ContractError, "content SHA"):
            self.check(replace(reference_request(), lifecycle="MATERIALIZED_VERIFIED"))

    def test_valid_sha_strings_do_not_fake_materialization_proof(self):
        with self.assertRaisesRegex(ContractError, "verifier NOT_IMPLEMENTED"):
            self.check(replace(reference_request(), lifecycle="MATERIALIZED_VERIFIED",
                               content_sha256="a"*64, artifact_inventory_sha256="b"*64))

    def test_plan_cannot_have_invented_content_sha(self):
        with self.assertRaises(ContractError):
            self.check(replace(reference_request(), content_sha256="a"*64))

    def test_lifecycle_does_not_grant_training(self):
        for state in ("PUBLISHED", "APPROVED_FOR_FINAL_TRAINING", "UNKNOWN"):
            with self.assertRaises(ContractError):
                self.check(replace(reference_request(), lifecycle=state))

    def test_inputs_not_mutated(self):
        req = reference_request()
        original = deepcopy((self.a, req, bindings()))
        self.check(req)
        self.assertEqual(original, (self.a, req, bindings()))

    def test_rehashed_nested_bool_semantics_rejected(self):
        changed = replace(self.a, known_plans=(replace(auth.KNOWN_PLANS[0], horizon=True),)+auth.KNOWN_PLANS[1:])
        with self.assertRaises(ContractError):
            changed.validate(expected_sha256="0"*64, observed=bindings())


def tamper_case(field, value):
    def test(self):
        body = self.a.payload()
        body[field] = value
        changed = replace(self.a, **{field: value})
        with self.assertRaises(ContractError):
            changed.validate(expected_sha256=digest(body), observed=bindings())
    return test


for _key, _value in (
    ("schema_name", "other"), ("schema_version", 2), ("authorization_id", "other"),
    ("authorization_version", 2), ("approval_reference", "APPROVED"), ("approval_scope", "PRODUCTION"),
    ("experiment_id", "other"), ("historical", ()), ("components", ()), ("known_plans", ()),
    ("horizons", (1,)), ("locations", ("OTHER",)), ("destination_template", "ml/models/cv_runs"),
    ("permitted_categories", auth.ALLOWED+("production_publication",)), ("denied_operations", ()),
    ("production_approval_verifier", "TRUST_CALLER"), ("production_integration", "IMPLEMENTED"),
    ("production_execution_authorized", True),
):
    setattr(ContractTests, "test_rehashed_authorization_tamper_"+_key, tamper_case(_key, _value))


def component_case(key):
    def test(self):
        changed = tuple((k, "0"*64 if k == key else v) for k, v in auth.COMPONENTS)
        with self.assertRaises(ContractError):
            self.check(observed=auth.ObservedBindings(HISTORICAL_ITEMS, changed))
    return test


for _key, _ in auth.COMPONENTS:
    setattr(ContractTests, "test_wrong_observed_"+_key, component_case(_key))


def historical_case(key):
    def test(self):
        changed = tuple((k, "0"*64 if k == key else v) for k, v in HISTORICAL_ITEMS)
        with self.assertRaises(ContractError):
            self.check(observed=auth.ObservedBindings(changed, auth.COMPONENTS))
    return test


for _key, _ in HISTORICAL_ITEMS:
    setattr(ContractTests, "test_wrong_historical_"+_key, historical_case(_key))


def destination_case(value):
    def test(self):
        with self.assertRaises(ContractError):
            self.check(replace(reference_request(), destination=value))
    return test


for _index, _value in enumerate((
    "ml/models/cv_runs/tabular_cv_v1", f"ml/data/splits/{publication.EXPERIMENT}/train/horizon_1h",
    f"ml/data/splits/{publication.EXPERIMENT}/validation/horizon_1h", "ml/src", "ml/models/preprocessing",
    f"ml/data/splits/{publication.EXPERIMENT}/test/horizon_1h", "../ml/models/final_runs",
    "D:/TLCN/ml/models/final_runs/anything", "Z:/elsewhere", "ml/models/final_runs/other/cohorts/horizon_1h",
    "ml/models/final_runs/final_v1_future_example/cohorts/horizon_6h",
    "ml/models/final_runs/final_v1_future_example/cohorts/horizon_1h/",
)):
    setattr(ContractTests, f"test_wrong_destination_{_index}", destination_case(_value))


def denied_operation_case(operation):
    def test(self):
        with self.assertRaises(ContractError):
            self.a.authorize_production(operation, expected_sha256=self.sha, observed=bindings(), request=reference_request())
    return test


for _operation in auth.DENIED+("unknown_action",):
    setattr(ContractTests, "test_denied_"+_operation, denied_operation_case(_operation))


class SyntheticSessionTests(unittest.TestCase):
    def test_positive_materialization_request_three_horizons(self):
        for h in (1, 3, 6):
            with session(h) as (s, w, m):
                request = synthetic_request("simulate_materialization", m)
                before = deepcopy((m, request))
                permit = s.authorize(request, manifest=m)
                self.assertFalse(permit.production_authorized)
                self.assertFalse(permit.approved_for_final_training)
                self.assertEqual(permit.logical_destination, request.destination)
                self.assertEqual(before, (m, request))
                self.assertFalse((w.root/"final_only").exists())  # Authorization made no staging writes.

    def test_independent_authorization_before_old_synthetic_publisher(self):
        with session() as (s, w, m):
            s.authorize(synthetic_request("simulate_materialization", m), manifest=m)
            checks = []
            def hook(event, path):
                if event == "after_verify":
                    verified = w._verify(path, m, with_manifest=True)
                    req = synthetic_request("simulate_publication", verified, staging=path)
                    checks.append(s.authorize(req, manifest=verified))
            result = w.publish(m, inject=hook)
            self.assertEqual(len(checks), 1)
            self.assertEqual(result.status, "PUBLISHED_UNCOMMITTED")
            self.assertFalse(checks[0].production_authorized)
            self.assertEqual(w.inspect(m), "ORPHAN_OUTPUT")

    def test_stage_duplicate_rejected(self):
        with session() as (s, w, m):
            req = synthetic_request("simulate_materialization", m)
            s.authorize(req, manifest=m)
            with self.assertRaisesRegex(ContractError, "Duplicate"):
                s.authorize(req, manifest=m)

    def test_concurrent_duplicate_requests_one_permit(self):
        with session() as (s, w, m):
            req = synthetic_request("simulate_materialization", m)
            barrier = threading.Barrier(2)
            def attempt():
                barrier.wait(timeout=10)
                try:
                    return s.authorize(req, manifest=m)
                except ContractError as exc:
                    return exc
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: attempt(), range(2)))
            self.assertEqual(sum(type(x) is auth.SyntheticPermit for x in results), 1)
            self.assertEqual(sum(isinstance(x, ContractError) for x in results), 1)
            self.assertFalse((w.root/"final_only").exists())

    def test_publication_duplicate_rejected_before_rename(self):
        with session() as (s, w, m):
            s.authorize(synthetic_request("simulate_materialization", m), manifest=m)
            def hook(event, path):
                if event == "after_verify":
                    verified = w._verify(path, m, with_manifest=True)
                    req = synthetic_request("simulate_publication", verified, staging=path)
                    s.authorize(req, manifest=verified)
                    with self.assertRaisesRegex(ContractError, "Duplicate"):
                        s.authorize(req, manifest=verified)
            self.assertEqual(w.publish(m, inject=hook).status, "PUBLISHED_UNCOMMITTED")

    def test_missing_source_authentication(self):
        with session() as (s, w, m):
            with self.assertRaises(ContractError):
                auth.SyntheticAuthorizationSession(s.authorization, expected_sha256=s.expected_sha256,
                    observed=bindings(), workspace=w, plan_manifest=None)

    def test_invalid_request_rejected_before_filesystem(self):
        with session() as (s, w, m):
            req = replace(synthetic_request("simulate_materialization", m), source_evidence_sha256="0"*64)
            with patch("builtins.open", side_effect=AssertionError("Unexpected I/O")), \
                    patch("os.lstat", side_effect=AssertionError("Unexpected I/O")), \
                    patch("os.open", side_effect=AssertionError("Unexpected I/O")):
                with self.assertRaises(ContractError):
                    s.authorize(req, manifest=m)

    def test_existing_destination_rejected(self):
        with session() as (s, w, m):
            receipt = w.publish(m)
            before = {p.name: p.read_bytes() for p in Path(receipt.destination).iterdir()}
            with self.assertRaisesRegex(ContractError, "Existing destination"):
                s.authorize(synthetic_request("simulate_materialization", m), manifest=m)
            self.assertEqual(before, {p.name: p.read_bytes() for p in Path(receipt.destination).iterdir()})

    def test_junction_escape_rejected(self):
        with tempfile.TemporaryDirectory(prefix="tlcn_mat_auth_escape_fixture_") as temp:
            target = Path(temp)
            (target/"sentinel.bin").write_bytes(b"synthetic")
            with session() as (s, w, m):
                import _winapi
                _winapi.CreateJunction(str(target), str(w.root/"final_only"))
                with self.assertRaises(ContractError):
                    s.authorize(synthetic_request("simulate_materialization", m), manifest=m)
                self.assertEqual([p.name for p in target.iterdir()], ["sentinel.bin"])

    def test_missing_content_sha_and_fake_content_sha(self):
        with session() as (s, w, m):
            s.authorize(synthetic_request("simulate_materialization", m), manifest=m)
            checked = []
            def hook(event, path):
                if event == "after_verify":
                    verified = w._verify(path, m, with_manifest=True)
                    req = synthetic_request("simulate_publication", verified, staging=path)
                    for changes in (dict(content_sha256=None), dict(content_sha256="0"*64),
                                    dict(artifact_inventory_sha256="0"*64)):
                        with self.assertRaises(ContractError):
                            s.authorize(replace(req, **changes), manifest=verified)
                    checked.append(s.authorize(req, manifest=verified))
            w.publish(m, inject=hook)
            self.assertEqual(len(checked), 1)

    def test_cross_volume_and_wrong_staging_identity(self):
        with session() as (s, w, m):
            s.authorize(synthetic_request("simulate_materialization", m), manifest=m)
            def hook(event, path):
                if event == "after_verify":
                    verified = w._verify(path, m, with_manifest=True)
                    req = synthetic_request("simulate_publication", verified, staging=path)
                    for bad in ("Z:/arbitrary/.staging-"+"a"*32, "D:/TLCN/ml/models/cv_runs", str(path.parent/"other")):
                        with self.assertRaises(ContractError):
                            s.authorize(replace(req, staging_path=bad), manifest=verified)
                    s.authorize(req, manifest=verified)
            w.publish(m, inject=hook)

    def test_actual_content_tampering_not_hidden_by_claimed_sha(self):
        with session() as (s, w, m):
            s.authorize(synthetic_request("simulate_materialization", m), manifest=m)
            def hook(event, path):
                if event == "after_verify":
                    verified = w._verify(path, m, with_manifest=True)
                    req = synthetic_request("simulate_publication", verified, staging=path)
                    (path/publication.CONTENT_NAME).write_bytes(b"tampered synthetic content")
                    with self.assertRaises(ContractError):
                        s.authorize(req, manifest=verified)
            with self.assertRaises(publication.PublicationFailure):
                w.publish(m, inject=hook)

    def test_unknown_lifecycle_and_invalid_transition(self):
        with session() as (s, w, m):
            req = synthetic_request("simulate_materialization", m)
            for state in ("UNKNOWN", "MATERIALIZED_VERIFIED", "PUBLISHED", "APPROVED_FOR_FINAL_TRAINING"):
                with self.assertRaises(ContractError):
                    s.authorize(replace(req, lifecycle=state), manifest=m)
            with self.assertRaises(ContractError):
                s.authorize(synthetic_request("simulate_publication", m), manifest=m)


def wrong_synthetic_case(field, value):
    def test(self):
        with session() as (s, w, m):
            req = synthetic_request("simulate_materialization", m)
            with self.assertRaises(ContractError):
                s.authorize(replace(req, **{field: value}), manifest=m)
    return test


for _key, _value in (("operation", "unknown"), ("operation", "model_fit"), ("horizon", 2),
                     ("horizon", True), ("location", "OTHER"), ("final_run_id", "tabular_cv_v1"),
                     ("plan_sha256", "0"*64), ("membership_sha256", "0"*64),
                     ("source_evidence_sha256", "0"*64), ("manifest_sha256", "0"*64),
                     ("artifact_kind", "MODEL"), ("destination", "ml/models/cv_runs"),
                     ("destination", "../test"), ("destination", "ml/data/splits/test")):
    _suffix = str(_value).replace("/", "_").replace(":", "_").replace(".", "_")[:20]
    setattr(SyntheticSessionTests, "test_wrong_request_"+_key+"_"+_suffix, wrong_synthetic_case(_key, _value))


if __name__ == "__main__":
    unittest.main()
