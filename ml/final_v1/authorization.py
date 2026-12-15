"""Versioned caller authorization; no I/O and no change to the V1 policy.

STEP 9F.7d-A authorizes this contract and synthetic tests only. Its allowed
actions describe a future, separately approved metadata workflow, not permission
to read production rows during this step. A future adapter must call authorize()
BEFORE I/O, then authenticate its exact files/schema/content independently.

Neither a matching digest nor an approval reference is a cryptographic signature
or source authentication. Python callers remain responsible for enforcing this
boundary. The unchanged V1 plan keeps its original approval/provenance; the
outer authorization describes the new caller, never a replacement V1 scope.
"""
from dataclasses import dataclass
from pathlib import PurePosixPath

from .policy import (ContractError, EXPERIMENT, HISTORICAL_ITEMS, LOCATION,
                     FinalBoundaryPolicy, canonical_json, digest)
from .cohort import (CLOCK_V1, FinalCohortContract, FinalCohortPlan,
                     plan_cohort, validate_plan)


AUTHORIZATION_ID = "final_real_data_plan_only_authorization_v1"
APPROVAL_REFERENCE = "TLCN ML V1 STEP 9F.7d-A user approval"
WORKFLOW = "authenticated_train_validation_metadata_plan_only"
POLICY_SHA256 = "3cf21ef0f3d8d4f88e61842935b63c9c349f80cc765ececfc2118689d75031bd"
PLANNER_SHA256 = "76286d5c02c8ead1d13eddb65b664bb4760beb04faccc011805edb96cd7fc1c4"
PLANNER_FILES = (
    ("ml/final_v1/cohort.py", "27e6d5f7a8e4823ca5df1265e3592779a764694a02b629454fba9e53f11a3481"),
    ("ml/final_v1/policy.py", "a7da17e41fa4909e0308a4c9d934371ea4cf68d73a2357a795878fd9c30bf2a0"),
)
ALLOWED_ACTIONS = ("metadata_read", "plan_only", "validate_plan", "verify_digests")
DENIED_ACTIONS = (
    "test_read", "data_write", "materialize", "purge_materialize",
    "preprocessing_fit", "model_fit", "model_predict", "evaluation",
    "artifact_publication", "checkpoint_mutation", "docker_execution",
    "mlflow_deployment", "serving_deployment",
)


def require(condition, message):
    if not condition:
        raise ContractError(message)


def same_typed(value, expected):
    """Reject bool/int aliases, mutable containers and non-schema objects."""
    return (type(value) is type(expected)
            and (len(value) == len(expected)
                 and all(same_typed(a, b) for a, b in zip(value, expected))
                 if type(value) is tuple else value == expected))


@dataclass(frozen=True)
class PlanningBindings:
    """Expected identities observed by the future caller; not file attestation."""
    historical: tuple
    policy_id: str
    policy_version: int
    policy_sha256: str
    planner_implementation_sha256: str


@dataclass(frozen=True)
class FinalPlanOnlyAuthorization:
    schema_name: str = "tlcn.final_plan_only_authorization"
    schema_version: int = 1
    authorization_id: str = AUTHORIZATION_ID
    authorization_version: int = 1
    approval_reference: str = APPROVAL_REFERENCE
    approval_scope: str = "AUTHORIZATION_IMPLEMENTATION_AND_SYNTHETIC_TESTS_ONLY"
    authorized_workflow: str = WORKFLOW
    real_data_activation: str = "SEPARATELY_APPROVED_FUTURE_STEP_REQUIRED"
    historical: tuple = HISTORICAL_ITEMS
    policy_id: str = "final_only_train_purge_v1"
    policy_version: int = 1
    policy_sha256: str = POLICY_SHA256
    planner_implementation_sha256: str = PLANNER_SHA256
    allowed_actions: tuple = ALLOWED_ACTIONS
    denied_actions: tuple = DENIED_ACTIONS
    approved_splits: tuple = ("train", "validation")
    horizons: tuple = (1, 3, 6)
    locations: tuple = (LOCATION,)
    clock: str = "published_business_wall_clock_Asia/Ho_Chi_Minh_naive"
    target_valid_metadata_only: bool = True
    output: str = "IN_MEMORY_PLAN_ONLY"
    materialization_authorized: bool = False
    fitting_authorized: bool = False
    evaluation_authorized: bool = False
    publication_authorized: bool = False
    checkpoint_mutation_authorized: bool = False

    def _validate_semantics(self):
        require(type(self) is FinalPlanOnlyAuthorization, "Exact authorization schema required")
        default = FinalPlanOnlyAuthorization()
        require(all(same_typed(getattr(self, name), getattr(default, name))
                    for name in self.__dataclass_fields__),
                "Authorization version/scope/approval/bindings/permissions mismatch")

    def payload(self):
        self._validate_semantics()
        # No self-checksum, runtime timestamp, source-read claim or execution claim.
        return dict(
            schema_name=self.schema_name, schema_version=self.schema_version,
            authorization_id=self.authorization_id,
            authorization_version=self.authorization_version,
            approval_reference=self.approval_reference, approval_scope=self.approval_scope,
            authorized_workflow=self.authorized_workflow,
            real_data_activation=self.real_data_activation,
            historical=dict(self.historical),
            policy=dict(policy_id=self.policy_id, policy_version=self.policy_version,
                        policy_sha256=self.policy_sha256),
            planner_implementation_sha256=self.planner_implementation_sha256,
            allowed_actions=list(self.allowed_actions), denied_actions=list(self.denied_actions),
            approved_splits=list(self.approved_splits), horizons=list(self.horizons),
            locations=list(self.locations), clock=self.clock,
            target_valid_metadata_only=self.target_valid_metadata_only, output=self.output,
            train_interval=["2021-01-01T00:00:00", "2024-01-01T00:00:00"],
            validation_interval=["2024-01-01T00:00:00", "2025-01-01T00:00:00"],
            materialization_authorized=self.materialization_authorized,
            fitting_authorized=self.fitting_authorized,
            evaluation_authorized=self.evaluation_authorized,
            publication_authorized=self.publication_authorized,
            checkpoint_mutation_authorized=self.checkpoint_mutation_authorized,
            source_authentication="REQUIRED_SEPARATELY_NOT_PROVIDED_BY_AUTHORIZATION",
            canonicalization="python_json_utf8_sorted_compact_ascii_no_nan_v1",
            checksum_algorithm="sha256",
        )

    @property
    def sha256(self):
        return digest(self.payload())

    def canonical(self):
        return canonical_json(self.payload())

    def validate(self, *, expected_sha256):
        self._validate_semantics()
        require(type(expected_sha256) is str and expected_sha256 == self.sha256,
                "Authorization digest mismatch")

    def authorize(self, action, *, expected_sha256, bindings, policy,
                  horizon, location, split=None, path=None):
        """Pure request check, to be called before any future metadata I/O.

        Path checking only bounds the permitted lexical namespace. Resolving
        paths/reparse points and verifying exact roster/checksum/schema belong
        to source authentication, not this permission check.
        """
        self.validate(expected_sha256=expected_sha256)
        require(type(policy) is FinalBoundaryPolicy, "Original V1 policy required")
        policy.validate()  # Never substituted, patched, skipped or relaxed.
        require((policy.policy_id, policy.policy_version, policy.sha256)
                == (self.policy_id, self.policy_version, self.policy_sha256),
                "Original policy binding mismatch")
        require(type(bindings) is PlanningBindings, "Complete observed bindings required")
        expected = PlanningBindings(self.historical, self.policy_id, self.policy_version,
                                    self.policy_sha256, self.planner_implementation_sha256)
        require(all(same_typed(getattr(bindings, name), getattr(expected, name))
                    for name in expected.__dataclass_fields__),
                "Observed source/policy/planner/checkpoint/freeze binding mismatch")
        require(type(action) is str and action in self.allowed_actions,
                "Unknown or denied action; no implicit permission escalation")
        require(type(horizon) is int and horizon in self.horizons, "Unsupported authorization horizon")
        require(type(location) is str and location in self.locations, "Unauthorized location")
        if action == "metadata_read":
            require(type(split) is str and split in self.approved_splits,
                    "Unknown/unapproved split; Test is prohibited")
            require(type(path) is str, "Explicit metadata source path required")
            p = PurePosixPath(path)
            prefix = f"ml/data/splits/{EXPERIMENT}/{split}/horizon_{horizon}h"
            require(not p.is_absolute() and ".." not in p.parts and "\\" not in path
                    and ":" not in path and p.as_posix() == path
                    and p.parent.as_posix() == prefix and p.suffix == ".parquet",
                    "Path outside approved split/horizon namespace")
        else:
            require(split is None and path is None, "In-memory actions grant no file access")
        return None


def _check_contract_binding(contract, authorization):
    require(type(contract) is FinalCohortContract, "Original V1 cohort contract required")
    require(contract.final_implementation_sha256 == authorization.planner_implementation_sha256,
            "Planner implementation binding mismatch")
    require(tuple(sorted((f.path, f.sha256) for f in contract.final_implementation_files))
            == PLANNER_FILES, "Pinned planner file roster mismatch")
    require(contract.historical.items == authorization.historical,
            "Historical source/freeze binding mismatch")


@dataclass(frozen=True)
class AuthorizedPlan:
    """Caller authorization envelope; does not relabel the historical V1 plan."""
    authorization: FinalPlanOnlyAuthorization
    authorization_sha256: str
    plan: FinalCohortPlan

    def payload(self):
        return dict(schema_name="tlcn.authorized_plan_only", schema_version=1,
                    authorization=self.authorization.payload(),
                    authorization_sha256=self.authorization_sha256,
                    plan=self.plan.payload(),
                    source_authentication="NOT_VERIFIED_BY_AUTHORIZATION",
                    materialized=False, approved_for_execution=False)

    @property
    def sha256(self):
        return digest(self.payload())


def plan_authorized_metadata(authorization, contract, train, validation, *,
                             expected_sha256, bindings, policy):
    """Pure composition only; actual adapter/authentication is NOT implemented."""
    require(type(authorization) is FinalPlanOnlyAuthorization, "Authorization required")
    require(type(contract) is FinalCohortContract, "Original V1 cohort contract required")
    authorization.authorize("plan_only", expected_sha256=expected_sha256, bindings=bindings,
                            policy=policy, horizon=contract.horizon,
                            location=LOCATION if contract.location_scope == (LOCATION,) else None)
    contract.validate(policy)
    _check_contract_binding(contract, authorization)
    plan = plan_cohort(contract, train, validation, policy=policy)
    result = AuthorizedPlan(authorization, expected_sha256, plan)
    validate_authorized_plan(result, expected_sha256=expected_sha256, bindings=bindings)
    return result


def validate_authorized_plan(value, *, expected_sha256, bindings):
    require(type(value) is AuthorizedPlan and type(value.plan) is FinalCohortPlan,
            "Exact authorized PLAN_ONLY envelope required")
    auth, plan = value.authorization, value.plan
    require(type(auth) is FinalPlanOnlyAuthorization, "Authorization required")
    require(type(plan.contract) is FinalCohortContract, "Original V1 cohort contract required")
    require(value.authorization_sha256 == expected_sha256, "Envelope authorization digest mismatch")
    for action in ("validate_plan", "verify_digests"):
        auth.authorize(action, expected_sha256=expected_sha256, bindings=bindings,
                       policy=plan.policy, horizon=plan.contract.horizon,
                       location=LOCATION if plan.contract.location_scope == (LOCATION,) else None)
    plan.contract.validate(plan.policy)
    _check_contract_binding(plan.contract, auth)
    require(plan.contract.clock == CLOCK_V1, "Published clock contract required")
    validate_plan(plan)  # Full unchanged V1 checksum, semantics and policy validation.
