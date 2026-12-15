"""Synthetic in-memory authorization tests; no production rows or file writes."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import unittest
from unittest.mock import patch

from ml.final_v1 import authorization as module
from ml.final_v1.authorization import (
    ALLOWED_ACTIONS, DENIED_ACTIONS, PLANNER_FILES, PLANNER_SHA256, POLICY_SHA256,
    AuthorizedPlan, FinalPlanOnlyAuthorization, PlanningBindings,
    plan_authorized_metadata, validate_authorized_plan,
)
from ml.final_v1.cohort import FileIdentity, plan_cohort, validate_plan
from ml.final_v1.policy import (
    APPROVAL_SCOPE, ContractError, EXPERIMENT, HISTORICAL_ITEMS, LOCATION,
    FinalBoundaryPolicy, digest,
)
from ml.final_v1.test_cohort import fixture


def inputs(horizon=1):
    """Reuse synthetic rows, bind to pinned code identities, not real data."""
    c, tr, va, policy = fixture(horizon)
    c = replace(c, final_implementation_files=tuple(FileIdentity(*x) for x in PLANNER_FILES),
                final_implementation_sha256=PLANNER_SHA256)
    return c, tr, va, policy


class AuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.auth = FinalPlanOnlyAuthorization()
        self.sha = self.auth.sha256
        self.bindings = PlanningBindings(HISTORICAL_ITEMS, "final_only_train_purge_v1", 1,
                                         POLICY_SHA256, PLANNER_SHA256)
        self.c, self.tr, self.va, self.policy = inputs()

    def request(self, action="plan_only", **changes):
        kwargs = dict(expected_sha256=self.sha, bindings=self.bindings, policy=self.policy,
                      horizon=1, location=LOCATION)
        kwargs.update(changes)
        return self.auth.authorize(action, **kwargs)

    def plan(self, **changes):
        args = dict(expected_sha256=self.sha, bindings=self.bindings, policy=self.policy)
        args.update(changes)
        return plan_authorized_metadata(self.auth, self.c, self.tr, self.va, **args)

    def read_path(self, split="train", horizon=1):
        return f"ml/data/splits/{EXPERIMENT}/{split}/horizon_{horizon}h/part-synthetic.parquet"

    def test_train_metadata_read(self):
        self.assertIsNone(self.request("metadata_read", split="train", path=self.read_path()))

    def test_validation_metadata_read(self):
        self.assertIsNone(self.request("metadata_read", split="validation",
                                      path=self.read_path("validation")))

    def test_all_pure_actions(self):
        for action in ALLOWED_ACTIONS[1:]:
            self.assertIsNone(self.request(action))

    def check_planner(self, horizon):
        self.c, self.tr, self.va, self.policy = inputs(horizon)
        result = self.plan()
        self.assertEqual(result.plan, plan_cohort(self.c, self.tr, self.va, policy=self.policy))
        validate_plan(result.plan)
        validate_authorized_plan(result, expected_sha256=self.sha, bindings=self.bindings)
        self.assertEqual(result.plan.policy.approval_scope, APPROVAL_SCOPE)
        self.assertEqual(result.plan.policy.sha256, POLICY_SHA256)
        self.assertEqual(result.plan.contract.final_implementation_sha256, PLANNER_SHA256)
        self.assertEqual((result.plan.retained_count, result.plan.excluded_count), (12-horizon, horizon))
        self.assertEqual(result.plan.effective_latest_train_target, result.plan.earliest_validation_cutoff)
        self.assertEqual(result.plan.validation_membership, self.va.rows)
        self.assertFalse(result.payload()["approved_for_execution"])
        self.assertEqual(result.payload()["source_authentication"], "NOT_VERIFIED_BY_AUTHORIZATION")

    def test_planner_compatibility_horizon_1(self):
        self.check_planner(1)

    def test_planner_compatibility_horizon_3(self):
        self.check_planner(3)

    def test_planner_compatibility_horizon_6(self):
        self.check_planner(6)

    def test_authorization_runs_before_planner(self):
        with patch.object(module, "plan_cohort", wraps=plan_cohort) as planner:
            with self.assertRaises(ContractError):
                self.plan(expected_sha256="0"*64)
            planner.assert_not_called()

    def test_missing_authorization_rejected_before_planner(self):
        with patch.object(module, "plan_cohort", wraps=plan_cohort) as planner:
            with self.assertRaises(ContractError):
                plan_authorized_metadata(None, self.c, self.tr, self.va,
                                         expected_sha256=self.sha, bindings=self.bindings, policy=self.policy)
            planner.assert_not_called()

    def test_original_policy_validation_is_enforced(self):
        changed = replace(self.policy, approval_scope="REAL_DATA")
        with self.assertRaisesRegex(ContractError, "scope mismatch"):
            self.plan(policy=changed)
        self.policy.validate()
        self.assertEqual(self.policy.approval_scope, APPROVAL_SCOPE)

    def test_planner_contract_approval_not_replaced(self):
        self.c = replace(self.c, approval_reference=self.auth.approval_reference)
        with self.assertRaisesRegex(ContractError, "approval mismatch"):
            self.plan()

    def test_pinned_file_roster_required_even_if_own_digest_is_consistent(self):
        self.c = replace(self.c, final_implementation_files=(FileIdentity("ml/final_v1/cohort.py", "0"*64),))
        self.c = replace(self.c, final_implementation_sha256=digest(self.c.implementation_payload()))
        with self.assertRaisesRegex(ContractError, "Planner implementation binding"):
            self.plan()

    def test_policy_v2_is_not_impersonated(self):
        with self.assertRaises(ContractError):
            self.plan(policy=replace(self.policy, policy_version=2))

    def test_authorization_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            self.auth.fitting_authorized = True

    def test_envelope_immutable(self):
        result = self.plan()
        with self.assertRaises(FrozenInstanceError):
            result.authorization_sha256 = "0"*64

    def test_payload_copy_cannot_mutate_authorization(self):
        p = self.auth.payload()
        p["historical"].clear()
        p["allowed_actions"].append("model_fit")
        self.assertEqual(self.auth.sha256, self.sha)

    def test_canonical_digest_independently_reproduced(self):
        encoded = json.dumps(self.auth.payload(), sort_keys=True, separators=(",", ":"),
                             ensure_ascii=True, allow_nan=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(encoded).hexdigest(), self.sha)
        self.assertEqual(encoded.decode("utf-8"), self.auth.canonical())
        self.assertNotIn("authorization_sha256", self.auth.payload())
        self.assertFalse(encoded.endswith(b"\n"))
        self.assertEqual(FinalPlanOnlyAuthorization().sha256, self.sha)

    def test_order_independent_plan_and_envelope_digest(self):
        result = self.plan()
        self.tr = replace(self.tr, rows=tuple(reversed(self.tr.rows)))
        self.va = replace(self.va, rows=tuple(reversed(self.va.rows)))
        self.c = replace(self.c, final_implementation_files=tuple(reversed(self.c.final_implementation_files)))
        self.assertEqual(self.plan().sha256, result.sha256)

    def test_inputs_not_mutated(self):
        before = deepcopy((self.auth, self.bindings, self.c, self.tr, self.va, self.policy))
        self.plan()
        self.assertEqual(before, (self.auth, self.bindings, self.c, self.tr, self.va, self.policy))

    def test_no_io_in_authorization_or_composition(self):
        with ExitStack() as stack:
            for name in ("builtins.open", "io.open", "os.open", "os.listdir", "os.scandir",
                         "pathlib.Path.read_bytes", "pathlib.Path.read_text", "pathlib.Path.write_bytes",
                         "pathlib.Path.write_text", "socket.socket", "subprocess.Popen", "sqlite3.connect"):
                stack.enter_context(patch(name, side_effect=AssertionError("Unexpected I/O")))
            self.request("metadata_read", split="train", path=self.read_path())
            self.plan()
            with self.assertRaises(ContractError):
                self.request("model_fit")

    def test_unknown_action(self):
        with self.assertRaises(ContractError):
            self.request("future_unapproved_action")

    def test_unknown_split(self):
        with self.assertRaises(ContractError):
            self.request("metadata_read", split="other", path=self.read_path())

    def test_test_split(self):
        with self.assertRaises(ContractError):
            self.request("metadata_read", split="test", path=self.read_path("test"))

    def test_no_implicit_file_access_from_plan_action(self):
        with self.assertRaises(ContractError):
            self.request("plan_only", split="train", path=self.read_path())

    def test_explicit_path_required(self):
        with self.assertRaises(ContractError):
            self.request("metadata_read", split="train")

    def test_missing_observed_bindings(self):
        with self.assertRaises(ContractError):
            self.plan(bindings=None)

    def test_missing_policy(self):
        with self.assertRaises(ContractError):
            self.plan(policy=None)

    def test_missing_expected_digest(self):
        with self.assertRaises(ContractError):
            self.plan(expected_sha256=None)

    def test_wrong_location(self):
        with self.assertRaises(ContractError):
            self.request(location="OTHER")

    def test_multiple_locations(self):
        with self.assertRaises(ContractError):
            self.request(location=(LOCATION, "OTHER"))

    def test_wrong_horizon(self):
        with self.assertRaises(ContractError):
            self.request(horizon=2)

    def test_bool_horizon_rejected(self):
        with self.assertRaises(ContractError):
            self.request(horizon=True)

    def test_bad_plan_checksum_not_accepted(self):
        p = self.plan()
        changed = replace(p, plan=replace(p.plan, plan_sha256="0"*64))
        with self.assertRaises(ContractError):
            validate_authorized_plan(changed, expected_sha256=self.sha, bindings=self.bindings)

    def test_rehashed_wrong_plan_semantics_not_accepted(self):
        p = self.plan()
        wrong = replace(p.plan, retained_count=p.plan.retained_count+1)
        wrong = replace(wrong, plan_sha256=digest(wrong.payload(include_checksum=False)))
        with self.assertRaises(ContractError):
            validate_authorized_plan(replace(p, plan=wrong), expected_sha256=self.sha, bindings=self.bindings)

    def test_envelope_digest_mismatch(self):
        p = replace(self.plan(), authorization_sha256="0"*64)
        with self.assertRaises(ContractError):
            validate_authorized_plan(p, expected_sha256=self.sha, bindings=self.bindings)

    def test_new_approval_not_claimed_to_be_signature_or_source_authentication(self):
        p = self.auth.payload()
        self.assertEqual(p["approval_reference"], "TLCN ML V1 STEP 9F.7d-A user approval")
        self.assertEqual(p["real_data_activation"], "SEPARATELY_APPROVED_FUTURE_STEP_REQUIRED")
        self.assertEqual(p["source_authentication"], "REQUIRED_SEPARATELY_NOT_PROVIDED_BY_AUTHORIZATION")
        self.assertEqual(p["output"], "IN_MEMORY_PLAN_ONLY")


# Independent test cases keep permission/version failures visible in unittest's
# counts, without production files, real metadata, or mutable schema fixtures.
def denied_action_case(action):
    def test(self):
        with self.assertRaises(ContractError):
            self.request(action)
    return test


for _action in DENIED_ACTIONS:
    setattr(AuthorizationTests, "test_denied_" + _action, denied_action_case(_action))


def changed_authorization_case(field, value):
    def test(self):
        changed = replace(self.auth, **{field: value})
        # Even a newly computed digest of modified semantics cannot authorize it.
        raw = self.auth.payload()
        raw[field] = value
        with self.assertRaises(ContractError):
            changed.validate(expected_sha256=digest(raw))
    return test


for _field, _value in (
    ("schema_name", "other"), ("schema_version", 2), ("authorization_version", 2),
    ("authorization_id", "other"), ("approval_reference", ""), ("approval_scope", "ALL"),
    ("authorized_workflow", "training"), ("real_data_activation", "AUTHORIZED_NOW"),
    ("historical", ()), ("policy_id", "other"), ("policy_version", 2),
    ("policy_sha256", "0"*64), ("planner_implementation_sha256", "0"*64),
    ("allowed_actions", ALLOWED_ACTIONS + ("model_fit",)), ("denied_actions", ()),
    ("approved_splits", ("train", "validation", "test")), ("horizons", (1,)),
    ("locations", ("OTHER",)), ("clock", "UTC"), ("target_valid_metadata_only", False),
    ("output", "MATERIALIZED"), ("materialization_authorized", True),
    ("fitting_authorized", True), ("evaluation_authorized", True),
    ("publication_authorized", True), ("checkpoint_mutation_authorized", True),
):
    setattr(AuthorizationTests, "test_tampered_" + _field, changed_authorization_case(_field, _value))


def historical_mismatch_case(key):
    def test(self):
        changed = tuple((k, "0"*64 if k == key else v) for k, v in HISTORICAL_ITEMS)
        with self.assertRaises(ContractError):
            self.plan(bindings=replace(self.bindings, historical=changed))
    return test


for _key, _ in HISTORICAL_ITEMS:
    setattr(AuthorizationTests, "test_observed_" + _key + "_mismatch", historical_mismatch_case(_key))


def planner_binding_case(field, value):
    def test(self):
        with self.assertRaises(ContractError):
            self.plan(bindings=replace(self.bindings, **{field: value}))
    return test


for _field, _value in (("policy_version", 2), ("policy_version", True),
                        ("policy_id", "other"), ("policy_sha256", "0"*64),
                        ("planner_implementation_sha256", "0"*64)):
    _suffix = "_bool" if _value is True else ""
    setattr(AuthorizationTests, "test_observed_" + _field + _suffix,
            planner_binding_case(_field, _value))


def wrong_path_case(path):
    def test(self):
        with self.assertRaises(ContractError):
            self.request("metadata_read", split="train", path=path)
    return test


for _index, _path in enumerate((
    f"ml/data/splits/{EXPERIMENT}/test/horizon_1h/part.parquet",
    f"ml/data/splits/{EXPERIMENT}/validation/horizon_1h/part.parquet",
    f"ml/data/splits/{EXPERIMENT}/train/horizon_6h/part.parquet",
    f"ml/data/splits/{EXPERIMENT}/train/horizon_1h/../test.parquet",
    f"ml/data/splits/{EXPERIMENT}/train/horizon_1h/subdir/part.parquet",
    f"ml/data/splits/{EXPERIMENT}/train/horizon_1h/part.csv",
    "D:/TLCN/ml/data/splits/test/part.parquet", "../test/part.parquet",
    "ml\\data\\splits\\test\\part.parquet",
)):
    setattr(AuthorizationTests, f"test_wrong_path_{_index}", wrong_path_case(_path))


if __name__ == "__main__":
    unittest.main()
