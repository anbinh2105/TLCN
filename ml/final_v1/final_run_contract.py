"""Logical Final Run Manifest and approval verifier CONTRACTS V1; no I/O.

Approval request != authenticated approval evidence != execution permit.
There is NO trusted production provider, durable consumption implementation,
production registry lookup, or execution permit factory in this module.
The explicit synthetic verifier always returns execution_permitted=False.

Digests identify content, not signatures. Pinned CV/PLAN_ONLY references do not
prove fresh source authentication, materialization, namespace vacancy, resource
readiness, or permission to run. Those checks belong to future guarded adapters.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import PurePosixPath
import re

from .policy import EXPERIMENT, HISTORICAL_ITEMS, LOCATION, SUPERSESSIONS, ContractError, canonical_json, digest
from .cohort import FileIdentity
from .authorization import same_typed
from .materialization_authorization import KNOWN_PLANS, COMPONENTS, MaterializationPublicationAuthorization


HISTORICAL = dict(HISTORICAL_ITEMS)
MATERIALIZATION_AUTH_SHA = "cb204bcd33ae3546edcbad8ebcc2db0cdcc915a1e5a69a96cd778cab120b75a1"
PRIOR_IMPLEMENTATION_SHA = "f176c720af1752ea2459b966f273afc43dc2a7fcc45aa28cd1b2b434d1a610c8"
PINNED_SOURCE_FILES = (
    ("ml/final_v1/policy.py", "a7da17e41fa4909e0308a4c9d934371ea4cf68d73a2357a795878fd9c30bf2a0"),
    ("ml/final_v1/cohort.py", "27e6d5f7a8e4823ca5df1265e3592779a764694a02b629454fba9e53f11a3481"),
    ("ml/final_v1/authorization.py", "ef0ddeeff55362b13ce03b57e7c42c7c375888ce0665d39600626208c7a5d84e"),
    ("ml/final_v1/metadata_adapter.py", "03fd5c7490df324f167f601c4cbd7ddfcfc412687fa05903553e918c8e663a7a"),
    ("ml/final_v1/cohort_publication.py", "a926a8665683fbaccded35ca2b56ddf9c070b8aa3a3699e016ffe77a9244e791"),
    ("ml/final_v1/materialization_authorization.py", "cde238f7f396dbe679599e50be5c0bf4cdfb19ec73c60fef11e7cf24d951cd82"),
)
ALGORITHMS = ("random_forest", "xgboost", "svr", "mlp")
FEATURES = ("minimal", "core", "extended")
DISTRIBUTION = dict(rf_medium=9, xgb_regularized=9, svr_regularized=9, mlp_regularized=5, mlp_small=4)
OPERATIONS = (
    ("FINAL_COHORT_MATERIALIZE", "COHORT_MATERIALIZATION"),
    ("FINAL_COHORT_PUBLISH", "COHORT_PUBLICATION"),
    ("FINAL_PREPROCESSING_FIT", "PREPROCESSING"),
    ("FINAL_MODEL_FIT", "MODEL_FIT"),
    ("VALIDATION_EVALUATION", "VALIDATION"),
    ("FINAL_CHECKPOINT_MUTATION", "CHECKPOINT"),
)
FUTURE_BRANCHES = ("selection_manifest.json", "boundary_policy.json", "cohorts", "preprocessing",
                   "checkpoint.sqlite3", "models", "validation", "evidence")


def require(condition, message):
    if not condition:
        raise ContractError(message)


def sha(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None, "Missing/invalid SHA-256")


def decode(raw):
    require(type(raw) is bytes, "Immutable canonical UTF-8 bytes required")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result
    try:
        value = json.loads(raw, object_pairs_hook=unique,
                           parse_constant=lambda _: (_ for _ in ()).throw(ContractError("Nonfinite JSON")))
    except (ValueError, UnicodeError) as exc:
        raise ContractError("Invalid JSON") from exc
    require(type(value) is dict and canonical_json(value).encode("utf-8") == raw, "Noncanonical JSON")
    return value


def validate_run_id(value):
    require(type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value)
            and ".." not in value and value not in ("tabular_cv_v1", "UNASSIGNED"), "Invalid Final run ID")
    reserved = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
        f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)}
    require(value.upper() not in reserved, "Reserved Windows device name")
    require(value.startswith("final_v1_") and len(value) > len("final_v1_"), "Final-only run prefix required")


def run_root(run_id):
    validate_run_id(run_id)
    return f"ml/models/final_runs/{run_id}"


def canonical_path(path):
    require(type(path) is str and path != "", "Missing destination")
    p = PurePosixPath(path)
    require(not p.is_absolute() and p.as_posix() == path and ".." not in p.parts
            and "\\" not in path and ":" not in path, "Noncanonical/escaping destination")
    return p


def _selection_schema(body):
    require(body.get("schema") == "tlcn.logical_selection_freeze" and type(body.get("schema_version")) is int
            and body["schema_version"] == 1 and body.get("experiment_id") == EXPERIMENT
            and body.get("run_id") == HISTORICAL["cv_run_id"]
            and body.get("source_checkpoint_sha256") == HISTORICAL["cv_checkpoint_sha256"],
            "Frozen-selection historical binding mismatch")
    provenance = body.get("provenance")
    require(type(provenance) is dict, "Missing selection provenance")
    for field, historical in (("protocol_sha256", "historical_protocol_sha256"),
            ("source_identity_sha256", "source_identity_sha256"), ("image_id", "image_id"),
            ("feature_manifest_sha256", "feature_manifest_sha256"), ("split_manifest_sha256", "split_manifest_sha256")):
        require(provenance.get(field) == HISTORICAL[historical], "Frozen-selection provenance mismatch")
    rows = body.get("selections")
    require(type(rows) is list and len(rows) == 36, "Authenticated 36-cell selection evidence required")
    cells, candidates = set(), Counter()
    for row in rows:
        require(type(row) is dict and type(row.get("horizon_hours")) is int, "Invalid frozen cell identity")
        key = (row.get("algorithm"), row.get("feature_set"), row["horizon_hours"])
        require(key in {(a, f, h) for a in ALGORITHMS for f in FEATURES for h in (1, 3, 6)}
                and key not in cells, "Missing/duplicate/unknown frozen cell")
        require(row.get("experiment_id") == EXPERIMENT and row.get("run_id") == HISTORICAL["cv_run_id"]
                and row.get("eligibility") == "ELIGIBLE" and row.get("selection_method") == "cv_runner.select_cell"
                and row.get("selection_split") == "train_temporal_cv_only", "Unauthenticated/ineligible selection")
        candidate = row.get("selected_candidate_id")
        allowed = {"random_forest": ("rf_medium",), "xgboost": ("xgb_regularized",),
                   "svr": ("svr_regularized",), "mlp": ("mlp_small", "mlp_regularized")}
        require(candidate in allowed[key[0]], "Wrong frozen candidate reference; never reselect")
        folds = row.get("folds")
        require(type(folds) is list and len(folds) == 2 and all(type(x) is dict for x in folds)
                and {x.get("fold_id") for x in folds} == {"fold_1", "fold_2"},
                "Missing selected fold evidence")
        for fold in folds:
            sha(fold.get("payload_sha256"))
            require(type(fold.get("attempt_id")) is str and re.fullmatch("[0-9a-f]{32}", fold["attempt_id"]),
                    "Invalid selected attempt reference")
            expected_task = f"{EXPERIMENT}__{key[0]}__{key[1]}__{key[2]}__{candidate}__{fold['fold_id']}"
            require(fold.get("task_id") == expected_task and fold.get("status") == "SUCCESS"
                    and type(fold.get("coverage")) in (int, float) and fold["coverage"] == 1,
                    "Selected fold identity/status/coverage mismatch")
        cells.add(key)
        candidates[candidate] += 1
    require(dict(candidates) == DISTRIBUTION, "Frozen candidate distribution mismatch")
    return dict(candidates)


@dataclass(frozen=True)
class FrozenSelectionEvidence:
    canonical_raw: bytes

    def validate(self):
        require(type(self) is FrozenSelectionEvidence, "Exact authenticated freeze evidence required")
        require(type(self.canonical_raw) is bytes
                and hashlib.sha256(self.canonical_raw).hexdigest() == HISTORICAL["frozen_selection_sha256"],
                "Frozen selection checksum does not match authenticated checkpoint reference")
        return _selection_schema(decode(self.canonical_raw))


@dataclass(frozen=True)
class SyntheticSelectionEvidence:
    canonical_raw: bytes
    fixture_sha256: str

    def validate(self):
        require(type(self) is SyntheticSelectionEvidence, "Exact synthetic fixture type required")
        sha(self.fixture_sha256)
        require(type(self.canonical_raw) is bytes and hashlib.sha256(self.canonical_raw).hexdigest() == self.fixture_sha256
                and self.fixture_sha256 != HISTORICAL["frozen_selection_sha256"], "Synthetic evidence checksum/scope mismatch")
        return _selection_schema(decode(self.canonical_raw))


@dataclass(frozen=True)
class PlanAuditReference:
    horizon: int
    original_train: int
    retained: int
    excluded: int
    validation: int
    cutoff: str
    source_files: tuple

    def payload(self):
        plan = next(x for x in KNOWN_PLANS if x.horizon == self.horizon)
        return dict(**plan.payload(), original_train=self.original_train, retained=self.retained,
                    excluded=self.excluded, validation=self.validation,
                    earliest_validation_cutoff=self.cutoff, latest_retained_target=self.cutoff,
                    latest_original_train_target="2023-12-31T23:00:00",
                    location=LOCATION, boundary_predicate="latest_retained_target <= earliest_validation_cutoff",
                    boundary_reference_status="STEP_9F.7d-B_AUTHENTICATED_METADATA_REFERENCE",
                    source_files=[x.payload() for x in sorted(self.source_files, key=lambda x: x.path)])


# Counts/timestamps/files below are authenticated audit REFERENCES, not planner
# logic or newly computed cohorts. No real source files are opened here.
PLAN_REFERENCES = (
    PlanAuditReference(1, 22134, 22133, 1, 8512, "2023-12-31T22:00:00", (
        FileIdentity(f"ml/data/splits/{EXPERIMENT}/train/horizon_1h/part-00000-fb330400-4863-4408-8300-bce89818cbaa-c000.snappy.parquet", "794169faf0436d76d006bfd296026dc6229b706749fedf568e9ef4da081c050f"),
        FileIdentity(f"ml/data/splits/{EXPERIMENT}/validation/horizon_1h/part-00000-95d611ba-cec9-47c7-93ec-5944de0011d3-c000.snappy.parquet", "14ddc23f99a54b364bc1fa6869ac086298997c4343a1b21aca206233a7142570"))),
    PlanAuditReference(3, 22134, 22131, 3, 8512, "2023-12-31T20:00:00", (
        FileIdentity(f"ml/data/splits/{EXPERIMENT}/train/horizon_3h/part-00000-456b0827-2c0c-4dd2-9d1f-2a02b2e9838c-c000.snappy.parquet", "e8f82dbb6d1da6636af85fe4da915adb55e85836eb6bf88df2af2938d60d9348"),
        FileIdentity(f"ml/data/splits/{EXPERIMENT}/train/horizon_3h/part-00001-456b0827-2c0c-4dd2-9d1f-2a02b2e9838c-c000.snappy.parquet", "80256bbb1b1c79d5fb2e2eebe600288b52aa391be51e7c95fc9742e60aeaeb9e"),
        FileIdentity(f"ml/data/splits/{EXPERIMENT}/validation/horizon_3h/part-00000-1da124f9-7052-4974-a5e7-2ab195f78683-c000.snappy.parquet", "e8f82dbb6d1da6636af85fe4da915adb55e85836eb6bf88df2af2938d60d9348"),
        FileIdentity(f"ml/data/splits/{EXPERIMENT}/validation/horizon_3h/part-00001-1da124f9-7052-4974-a5e7-2ab195f78683-c000.snappy.parquet", "4f78927207e57c8e8f40602ba51a6223896d9b96af76cbc1dd0d53fb7fa25cb2"))),
    PlanAuditReference(6, 22134, 22128, 6, 8512, "2023-12-31T17:00:00", (
        FileIdentity(f"ml/data/splits/{EXPERIMENT}/train/horizon_6h/part-00000-f73da8b7-80f3-4d08-be87-5c48e3a86206-c000.snappy.parquet", "859fd5f00189afbc3daf341d5eba1940fe5da233d3ad9b15ef54375bd40de6df"),
        FileIdentity(f"ml/data/splits/{EXPERIMENT}/validation/horizon_6h/part-00000-c123d494-e076-423b-9cb8-892e60770a1e-c000.snappy.parquet", "ae7ada77ef230743bfe5aa549abb85992b7d00f091b94bc0d5fc1206b0bbb791"))),
)


def implementation_identity(files):
    require(type(files) is tuple and all(type(x) is FileIdentity for x in files), "Implementation roster required")
    pinned = dict(PINNED_SOURCE_FILES)
    require(len(files) == 7 and len({x.path for x in files}) == 7
            and {x.path for x in files} == set(pinned) | {"ml/final_v1/final_run_contract.py"}, "Final implementation roster mismatch")
    for f in files:
        f.validate()
        if f.path in pinned:
            require(f.sha256 == pinned[f.path], "Protected Final implementation mismatch")
    return digest(dict(schema_name="tlcn.final_implementation", schema_version=1,
                       files=[x.payload() for x in sorted(files, key=lambda x: x.path)]))


@dataclass(frozen=True)
class FutureArtifact:
    branch: str
    path: str
    status: str = "NOT_CREATED"
    sha256: None = None


@dataclass(frozen=True)
class FinalRunManifest:
    final_run_id: str
    selection_evidence: FrozenSelectionEvidence | SyntheticSelectionEvidence
    implementation_files: tuple
    plan_references: tuple = PLAN_REFERENCES
    historical: tuple = HISTORICAL_ITEMS
    component_references: tuple = COMPONENTS
    materialization_authorization_sha256: str = MATERIALIZATION_AUTH_SHA
    future_artifacts: tuple = ()
    requested_operations: tuple = tuple(x[0] for x in OPERATIONS)
    schema_name: str = "tlcn.final_run_manifest"
    schema_version: int = 1
    workflow_version: str = "final_v1_logical_design_1"
    lifecycle: str = "LOGICAL_DESIGN_ONLY"

    def validate(self):
        require(type(self) is FinalRunManifest and self.schema_name == "tlcn.final_run_manifest"
                and type(self.schema_version) is int and self.schema_version == 1
                and self.workflow_version == "final_v1_logical_design_1" and self.lifecycle == "LOGICAL_DESIGN_ONLY",
                "Manifest schema/workflow/lifecycle mismatch")
        validate_run_id(self.final_run_id)
        require(same_typed(self.historical, HISTORICAL_ITEMS) and same_typed(self.component_references, COMPONENTS)
                and self.materialization_authorization_sha256 == MATERIALIZATION_AUTH_SHA, "Historical/component binding mismatch")
        require(MaterializationPublicationAuthorization().sha256 == MATERIALIZATION_AUTH_SHA, "Authorization contract changed")
        require(type(self.selection_evidence) in (FrozenSelectionEvidence, SyntheticSelectionEvidence),
                "Authenticated frozen-selection evidence or explicit synthetic fixture required")
        self.selection_evidence.validate()
        implementation_identity(self.implementation_files)
        require(type(self.plan_references) is tuple and len(self.plan_references) == 3
                and all(type(x) is PlanAuditReference and type(x.horizon) is int for x in self.plan_references)
                and {x.horizon for x in self.plan_references} == {1, 3, 6}, "Missing/duplicate PLAN_ONLY references")
        for p in self.plan_references:
            expected = next(x for x in PLAN_REFERENCES if x.horizon == p.horizon)
            require(all(type(getattr(p, k)) is int for k in ("original_train", "retained", "excluded", "validation")),
                    "Typed cohort counts required")
            require(canonical_json(p.payload()) == canonical_json(expected.payload()), "PLAN_ONLY membership/count/source/boundary mismatch")
        require(type(self.requested_operations) is tuple and all(type(x) is str for x in self.requested_operations)
                and len(set(self.requested_operations)) == len(self.requested_operations)
                and bool(self.requested_operations) and set(self.requested_operations) <= set(dict(OPERATIONS)), "Unknown/duplicate requested operation")
        require(type(self.future_artifacts) is tuple and len(self.future_artifacts) == len(FUTURE_BRANCHES)
                and all(type(x) is FutureArtifact for x in self.future_artifacts)
                and {x.branch for x in self.future_artifacts} == set(FUTURE_BRANCHES), "Future artifact inventory required")
        for artifact in self.future_artifacts:
            require(artifact.path == run_root(self.final_run_id)+"/"+artifact.branch
                    and artifact.status == "NOT_CREATED" and artifact.sha256 is None, "Invented or escaping future artifact")

    def payload(self):
        self.validate()
        e = self.selection_evidence
        return dict(schema_name=self.schema_name, schema_version=self.schema_version, experiment_id=EXPERIMENT,
                    final_run_id=self.final_run_id, workflow_version=self.workflow_version, lifecycle=self.lifecycle,
                    historical=dict(self.historical), components=dict(self.component_references),
                    prior_final_implementation_sha256=PRIOR_IMPLEMENTATION_SHA,
                    final_implementation_sha256=implementation_identity(self.implementation_files),
                    final_implementation_files=[x.payload() for x in sorted(self.implementation_files, key=lambda x: x.path)],
                    final_only_supersessions=[dict(path=p, historical=a, final_only=b) for p, a, b in SUPERSESSIONS],
                    materialization_authorization_sha256=self.materialization_authorization_sha256,
                    selections=dict(authenticated_reference_sha256=HISTORICAL["frozen_selection_sha256"],
                        supplied_evidence_sha256=hashlib.sha256(e.canonical_raw).hexdigest(), cells=36,
                        candidate_distribution=e.validate(),
                        status="PINNED_FREEZE_AUTHENTICATED" if type(e) is FrozenSelectionEvidence else "SYNTHETIC_FIXTURE_NOT_AUTHENTICATED_FREEZE"),
                    plan_only_references=[x.payload() for x in sorted(self.plan_references, key=lambda x: x.horizon)],
                    source_authentication="HISTORICAL_REFERENCES_ONLY_FRESH_SOURCE_VERIFICATION_REQUIRED",
                    future_artifacts=[dict(branch=x.branch, path=x.path, status=x.status, sha256=x.sha256)
                                      for x in sorted(self.future_artifacts, key=lambda x: x.branch)],
                    execution=dict(allowed_stage="CONTRACT_ONLY_NO_PRODUCTION_EXECUTION",
                        requested_operations=sorted(self.requested_operations), approval_required=True,
                        approval_verification="TRUSTED_PRODUCTION_APPROVAL_PROVIDER_NOT_IMPLEMENTED",
                        persistent_consumption="NOT_IMPLEMENTED", namespace_vacancy="NOT_CHECKED",
                        ancestor_reparse_checks="FUTURE_EXECUTION_ADAPTER_REQUIRED", execution_ready=False,
                        test_2025="LOCKED"),
                    canonicalization="utf8_sorted_compact_ascii_no_nan_v1", checksum_algorithm="sha256")

    @property
    def sha256(self):
        return digest(self.payload())

    def canonical_bytes(self):
        return canonical_json(self.payload()).encode("utf-8")


def build_manifest(*, final_run_id, selection_evidence, implementation_files):
    artifacts = tuple(FutureArtifact(x, run_root(final_run_id)+"/"+x) for x in FUTURE_BRANCHES)
    m = FinalRunManifest(final_run_id, selection_evidence, implementation_files, future_artifacts=artifacts)
    m.validate()
    return m


def validate_manifest_bytes(raw, *, expected):
    require(type(expected) is FinalRunManifest, "Expected manifest required")
    require(canonical_json(decode(raw)) == canonical_json(expected.payload()), "Rehashed manifest semantics mismatch")


@dataclass(frozen=True)
class ExecutionConstraints:
    cpu: int = 2
    memory_bytes: int = 2147483648
    swap_bytes: int = 2147483648
    concurrency: int = 1
    spark_master: str = "local[2]"
    fit_timeout_seconds: int = 1800
    worker_timeout_seconds: int = 3600
    network: str = "none"
    source_read_only: bool = True
    resource_readiness: str = "FULL_TRAIN_UNVERIFIED_DESIGN_LIMITS_ONLY"

    def payload(self):
        require(type(self) is ExecutionConstraints and all(same_typed(getattr(self, k), getattr(ExecutionConstraints(), k))
                for k in self.__dataclass_fields__), "Execution limits changed; no implicit resource escalation")
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def artifact_for(manifest, operation, horizon, feature_set=None, algorithm=None):
    root = run_root(manifest.final_run_id)
    if operation in ("FINAL_MODEL_FIT", "VALIDATION_EVALUATION"):
        require(feature_set in FEATURES and algorithm in ALGORITHMS, "Exact algorithm/feature cell required")
    elif operation == "FINAL_PREPROCESSING_FIT":
        require(feature_set in FEATURES and algorithm is None, "Exact preprocessing feature set required")
    else:
        require(feature_set is None and algorithm is None, "Unexpected algorithm/feature scope")
    if operation == "FINAL_COHORT_MATERIALIZE":
        return "cohort_content", f"{root}/cohorts/horizon_{horizon}h/content.parquet"
    if operation == "FINAL_COHORT_PUBLISH":
        return "cohort_manifest", f"{root}/cohorts/horizon_{horizon}h"
    if operation == "FINAL_PREPROCESSING_FIT":
        return "preprocessing_state", f"{root}/preprocessing/{feature_set}/horizon_{horizon}h/state.json"
    if operation == "FINAL_MODEL_FIT":
        return "model_bundle", f"{root}/models/{algorithm}/{feature_set}/horizon_{horizon}h"
    if operation == "VALIDATION_EVALUATION":
        return "validation_metrics", f"{root}/validation/{algorithm}/{feature_set}/horizon_{horizon}h/metrics.json"
    require(operation == "FINAL_CHECKPOINT_MUTATION", "Unknown operation; Test is always prohibited")
    return "final_checkpoint", f"{root}/checkpoint.sqlite3"


@dataclass(frozen=True)
class ApprovalRequest:
    request_id: str
    final_run_id: str
    stage: str
    operation: str
    horizon: int
    location: str
    destination: str
    artifact_kind: str
    manifest_sha256: str
    frozen_selection_sha256: str
    policy_sha256: str
    authorization_sha256: str
    plan_sha256: str
    source_identity_sha256: str
    implementation_sha256: str
    constraints: ExecutionConstraints
    feature_set: str | None = None
    algorithm: str | None = None
    existing_artifact_sha256: None = None
    schema_name: str = "tlcn.execution_approval_request"
    schema_version: int = 1
    experiment_id: str = EXPERIMENT

    def validate(self, manifest):
        require(type(self) is ApprovalRequest and type(manifest) is FinalRunManifest, "Typed approval request/manifest required")
        manifest.validate()
        require(self.schema_name == "tlcn.execution_approval_request" and type(self.schema_version) is int
                and self.schema_version == 1 and self.experiment_id == EXPERIMENT, "Approval request schema mismatch")
        require(type(self.request_id) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", self.request_id), "Explicit request ID required")
        require(self.final_run_id == manifest.final_run_id and self.location == LOCATION
                and type(self.horizon) is int and self.horizon in (1, 3, 6), "Request run/horizon/location mismatch")
        require(self.operation in dict(OPERATIONS) and self.operation in manifest.requested_operations
                and self.stage == dict(OPERATIONS)[self.operation], "Unknown/wrong exact operation or stage")
        kind, destination = artifact_for(manifest, self.operation, self.horizon, self.feature_set, self.algorithm)
        canonical_path(self.destination)
        require((self.artifact_kind, self.destination) == (kind, destination) and self.existing_artifact_sha256 is None,
                "Wrong artifact identity/destination or fabricated existing content SHA")
        require(self.manifest_sha256 == manifest.sha256 and self.frozen_selection_sha256 == HISTORICAL["frozen_selection_sha256"]
                and self.policy_sha256 == dict(COMPONENTS)["policy_sha256"]
                and self.authorization_sha256 == MATERIALIZATION_AUTH_SHA
                and self.plan_sha256 == next(x.plan_sha256 for x in KNOWN_PLANS if x.horizon == self.horizon)
                and self.source_identity_sha256 == HISTORICAL["source_identity_sha256"]
                and self.implementation_sha256 == implementation_identity(manifest.implementation_files), "Approval request identity binding mismatch")
        require(type(self.constraints) is ExecutionConstraints, "Execution constraints required")
        self.constraints.payload()

    def payload(self):
        return {k: (self.constraints.payload() if k == "constraints" else getattr(self, k)) for k in self.__dataclass_fields__}

    @property
    def sha256(self):
        return digest(self.payload())


def build_request(manifest, *, request_id, operation, horizon, feature_set=None, algorithm=None):
    manifest.validate()
    require(operation in dict(OPERATIONS) and type(horizon) is int and horizon in (1, 3, 6), "Unknown operation/horizon")
    kind, destination = artifact_for(manifest, operation, horizon, feature_set, algorithm)
    r = ApprovalRequest(request_id, manifest.final_run_id, dict(OPERATIONS)[operation], operation, horizon, LOCATION,
                        destination, kind, manifest.sha256, HISTORICAL["frozen_selection_sha256"], dict(COMPONENTS)["policy_sha256"],
                        MATERIALIZATION_AUTH_SHA, next(x.plan_sha256 for x in KNOWN_PLANS if x.horizon == horizon),
                        HISTORICAL["source_identity_sha256"], implementation_identity(manifest.implementation_files),
                        ExecutionConstraints(), feature_set, algorithm)
    r.validate(manifest)
    return r


@dataclass(frozen=True)
class ApprovalEvidence:
    """Untrusted until provider authentication; SHA alone grants no authority."""
    evidence_id: str
    provider_id: str
    request_id: str
    request_sha256: str
    approved_claims: bytes
    valid_from: str
    expires_at: str
    one_time: bool
    auth_tag: str
    state: str = "GRANTED"
    schema_version: int = 1

    def payload(self, *, include_auth_tag=True):
        value = {k: (decode(self.approved_claims) if k == "approved_claims" else getattr(self, k))
                 for k in self.__dataclass_fields__ if include_auth_tag or k != "auth_tag"}
        return value

    @property
    def identity(self):
        return digest(self.payload())


@dataclass(frozen=True)
class ExecutionDecision:
    status: str
    reason: str
    request_sha256: str | None
    evidence_identity: str | None = None
    execution_permitted: bool = False
    persistent_consumption: str = "NOT_IMPLEMENTED"

    def __post_init__(self):
        require(self.status in ("CONTRACT_VALIDATED", "APPROVAL_NOT_PROVISIONED", "APPROVAL_REJECTED", "PRODUCTION_PROVIDER_NOT_IMPLEMENTED")
                and self.execution_permitted is False and self.persistent_consumption == "NOT_IMPLEMENTED",
                "A contract decision cannot become an execution permit")
        if self.request_sha256 is not None:
            sha(self.request_sha256)
        if self.evidence_identity is not None:
            sha(self.evidence_identity)


def _request_decision(request, manifest):
    try:
        require(type(request) is ApprovalRequest and type(manifest) is FinalRunManifest, "Typed contracts required")
        request.validate(manifest)
    except (ContractError, TypeError, ValueError, KeyError, AttributeError) as exc:
        return ExecutionDecision("APPROVAL_REJECTED", str(exc), None)
    return None


def verify_contract(request, manifest):
    bad = _request_decision(request, manifest)
    return bad or ExecutionDecision("CONTRACT_VALIDATED", "No approval or execution permit issued", request.sha256)


def verify_production(request, manifest, *, evidence=None, provider=None, consumption=None):
    """No provider registry is configured. Never calls caller-supplied providers."""
    bad = _request_decision(request, manifest)
    if bad:
        return bad
    if provider is not None:
        return ExecutionDecision("APPROVAL_REJECTED", "Caller-supplied/mock provider is not a trusted production provider", request.sha256)
    if evidence is None:
        return ExecutionDecision("APPROVAL_NOT_PROVISIONED", "No production approval evidence", request.sha256)
    if type(evidence) is not ApprovalEvidence:
        return ExecutionDecision("APPROVAL_REJECTED", "Request/string/bool/dict/synthetic permit is not authenticated approval evidence", request.sha256)
    return ExecutionDecision("PRODUCTION_PROVIDER_NOT_IMPLEMENTED", "TRUSTED_PRODUCTION_APPROVAL_PROVIDER_NOT_IMPLEMENTED", request.sha256)


def _approval_time(value):
    require(type(value) is str and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value),
            "Approval times require explicit UTC seconds; separate from naive data clocks")
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def verify_simulated(request, manifest, *, evidence, provider, now, consumption=None):
    """Mock provider interface only; no production fallback or state mutation.

    provider must expose provider_id, synthetic_only, authenticate(evidence),
    and is_revoked(evidence_id). Mock implementations live in tests, not here.
    A valid match returns CONTRACT_VALIDATED, NEVER an execution permit.
    One-time approvals fail closed: no durable consume/lock exists.
    """
    bad = _request_decision(request, manifest)
    if bad:
        return bad
    try:
        require(type(manifest.selection_evidence) is SyntheticSelectionEvidence, "Simulator accepts explicit synthetic manifests only")
        require(type(evidence) is ApprovalEvidence and type(evidence.schema_version) is int and evidence.schema_version == 1,
                "Typed approval evidence required")
        require(provider is not None and provider.synthetic_only is True
                and type(provider.provider_id) is str and evidence.provider_id == provider.provider_id,
                "Wrong/missing synthetic provider")
        require(type(evidence.evidence_id) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", evidence.evidence_id), "Evidence ID required")
        require(provider.authenticate(evidence) is True, "Evidence authentication failed")
        require(provider.is_revoked(evidence.evidence_id) is False, "Approval evidence revoked")
        require(evidence.state == "GRANTED" and type(evidence.one_time) is bool, "Unknown approval state/consumption semantics")
        require(evidence.request_id == request.request_id and evidence.request_sha256 == request.sha256
                and evidence.approved_claims == canonical_json(request.payload()).encode("utf-8"), "Exact request/run/operation/destination/identity scope mismatch")
        require(type(now) is datetime and now.tzinfo == timezone.utc, "Explicit UTC verification clock required")
        start, end = _approval_time(evidence.valid_from), _approval_time(evidence.expires_at)
        require(start < end and start <= now < end, "Expired or not-yet-valid approval")
        require(not evidence.one_time, "PERSISTENT_CONSUMPTION_NOT_IMPLEMENTED; no in-memory replay bypass")
        return ExecutionDecision("CONTRACT_VALIDATED", "Synthetic authenticated scope match only; no production authority", request.sha256, evidence.identity)
    except Exception as exc:
        # Untrusted synthetic-provider callbacks can raise arbitrary errors;
        # none may turn into a permissive decision or a production fallback.
        return ExecutionDecision("APPROVAL_REJECTED", str(exc), request.sha256)
