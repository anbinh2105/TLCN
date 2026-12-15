"""Final materialization/publication authorization CONTRACT V1, synthetic only.

This module issues NO production execution authority. A matching SHA or an
approval string is neither a signature nor source/content authentication.
Production approval verification and publisher integration are NOT_IMPLEMENTED.

Reference checks are pure. Synthetic permits are diagnostic records bound to
one owned publication rehearsal; they are not production bearer capabilities.
There is no caller-controlled test_mode, production grant factory, filesystem
writer, estimator, or checkpoint integration here. Existing modules stay intact.
"""
from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import threading

from .policy import EXPERIMENT, HISTORICAL_ITEMS, LOCATION, ContractError, FinalBoundaryPolicy, canonical_json, digest
from .authorization import same_typed, FinalPlanOnlyAuthorization
from . import cohort_publication as publication


AUTHORIZATION_ID = "final_cohort_materialization_publication_v1"
APPROVAL_REFERENCE = "TLCN ML V1 STEP 9F.7f user approval — contract and synthetic tests only."
APPROVAL_SCOPE = "CONTRACT_IMPLEMENTATION_SYNTHETIC_TESTS_ONLY"
PUBLICATION_SOURCE_SHA256 = "a926a8665683fbaccded35ca2b56ddf9c070b8aa3a3699e016ffe77a9244e791"
PUBLICATION_IMPLEMENTATION_SHA256 = "a4a9b7da2b8a21ca1c2339ea29d545de5bded099f3ad0036cd098b2ac74a80a3"
COMPONENTS = (
    ("policy_id", "final_only_train_purge_v1"), ("policy_version", 1),
    ("policy_sha256", publication.POLICY_SHA256), ("planner_sha256", publication.PLANNER_SHA256),
    ("metadata_authorization_sha256", publication.AUTHORIZATION_SHA256),
    ("metadata_adapter_sha256", publication.ADAPTER_SHA256),
    ("publication_source_sha256", PUBLICATION_SOURCE_SHA256),
    ("publication_implementation_sha256", PUBLICATION_IMPLEMENTATION_SHA256),
)
ALLOWED = ("validate_contract", "simulate_materialization", "simulate_publication")
DENIED = ("production_materialization", "production_publication", "read_real_values", "test_read",
          "preprocessing_fit", "model_fit", "prediction", "evaluation", "checkpoint_mutation",
          "rewrite_original_source", "rewrite_manifests", "overwrite", "cross_volume_fallback",
          "approve_final_training", "recover", "docker_execution")


def require(condition, message):
    if not condition:
        raise ContractError(message)


def _run(value, *, synthetic=False):
    prefix = "synthetic_" if synthetic else "final_v1_"
    require(type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value)
            and value.startswith(prefix) and value not in ("tabular_cv_v1", "UNASSIGNED"), "Wrong Final run ID")


def destination_for(final_run_id, horizon, *, synthetic=False):
    """Pure proposed namespace; this does not inspect or grant access to disk."""
    _run(final_run_id, synthetic=synthetic)
    require(type(horizon) is int and horizon in (1, 3, 6), "Wrong horizon")
    return f"ml/models/final_runs/{final_run_id}/cohorts/horizon_{horizon}h"


def _destination(value, run, horizon, *, synthetic=False):
    require(type(value) is str and value == destination_for(run, horizon, synthetic=synthetic),
            "Destination must match exact run/horizon namespace; no arbitrary paths")
    p = PurePosixPath(value)
    require(p.as_posix() == value and not p.is_absolute() and ".." not in p.parts
            and ":" not in value and "\\" not in value, "Non-canonical destination")


@dataclass(frozen=True)
class KnownPlanReference:
    """Previously authenticated references; no counts/results are calculated here."""
    horizon: int
    plan_sha256: str
    original_membership_sha256: str
    retained_membership_sha256: str
    excluded_membership_sha256: str
    validation_membership_sha256: str
    train_source_binding_sha256: str
    validation_source_binding_sha256: str

    def payload(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


# Audit references from STEP 9F.7d-B, not newly generated PLAN_ONLY outputs.
KNOWN_PLANS = (
    KnownPlanReference(1, "826ba4b68eff8a6eb29c43b4b123eea0883e37fe7398910e4facb73ccec9484f",
        "97c9b5c4d8f5ea08ad3ba7f634d163628c99c089b82ad4b6583b856239db47f6",
        "b72ea2a21cb75f0c5b9e0649fd2df1a140b4d8814c111fc928523d0440968a9b",
        "a5c03a058f5955e22c7ae75e4851fda045d781c2bf9078f7d780a2153c4b79c0",
        "3e30668fdd5f725a12b2680fa14a9a05e47b1e4cd19b1a579fd843b98ee5cd52",
        "70f6c08456d44dc97ae1dfab6e1c206b7fd5609e3310001971200c1b69a0cde7",
        "255f9fea6ad5b868006d54b130530e7154c04f8df9b0dfd9da78457de4bdbfb3"),
    KnownPlanReference(3, "feb342523f491a9d3a66cda0f5aad23b3bcadda1ebfdf2c695686d506c193900",
        "42f921e10fd09cc84c89e675ae840e98f5afddec05f574963a61bfd9958f9c31",
        "3bc47f3e67ffef9ae80057058b4c7424c5331a26fe5a3d733c676634343e156d",
        "9b141865d18ee77a91984da1325a42bf7693064ddcbb175fed808d31e9479816",
        "528f6eb86d81e622a44717aa1e5a6b6c2894e8885516d6f2636a27a2e53dc708",
        "a5394f297e43885d6e1ef68bd649ed4934dde0f320ee25c1d5270ffea1195993",
        "022f7fd78f5c3e4cc9cbad531abe22e82034234f6fda4cc494d7adad1cbcecfe"),
    KnownPlanReference(6, "39abb2a2d1db97c032e938f9fd19b73a70c45732b6ea60f95088fa6f6c07582d",
        "268739f8fbc6caf1f1facda028b042efd1e0d6825d5112befa776480acc0afa2",
        "77172b0ecb52e9ab0075abbbc0ad1a17a50d18a3d779f5dffeb827eea724610b",
        "5c84bdf905309ed8752944e9615a7c370534affcce8139df2cbeb8c007e64403",
        "73179b2b830f9a1d770335332d47657163bb9e2c2a63c84679c1ef8c17512846",
        "f3c42fd23c501f3318c2ff8dcd7f16efe84b37b65f8842ed4d9ca1ee214a5bdf",
        "1c4dcd679827d0137513326ccf52d9d26f0c4a0c7537535ded7da584a11ab842"),
)


@dataclass(frozen=True)
class ObservedBindings:
    historical: tuple
    components: tuple


@dataclass(frozen=True)
class ReferenceRequest:
    final_run_id: str
    reference: KnownPlanReference
    destination: str
    experiment_id: str = EXPERIMENT
    location: str = LOCATION
    split_roles: tuple = ("train", "validation_reference_only")
    artifact_kind: str = "FINAL_TRAIN_COHORT"
    lifecycle: str = "PLAN_ONLY"
    content_sha256: str | None = None
    artifact_inventory_sha256: str | None = None


@dataclass(frozen=True)
class MaterializationPublicationAuthorization:
    schema_name: str = "tlcn.final_materialization_publication_authorization"
    schema_version: int = 1
    authorization_id: str = AUTHORIZATION_ID
    authorization_version: int = 1
    approval_reference: str = APPROVAL_REFERENCE
    approval_scope: str = APPROVAL_SCOPE
    experiment_id: str = EXPERIMENT
    historical: tuple = HISTORICAL_ITEMS
    components: tuple = COMPONENTS
    known_plans: tuple = KNOWN_PLANS
    horizons: tuple = (1, 3, 6)
    locations: tuple = (LOCATION,)
    destination_template: str = "ml/models/final_runs/<final_run_id>/cohorts/horizon_<h>h"
    permitted_categories: tuple = ALLOWED
    denied_operations: tuple = DENIED
    production_approval_verifier: str = "NOT_IMPLEMENTED"
    production_integration: str = "NOT_IMPLEMENTED"
    production_execution_authorized: bool = False

    def _semantics(self):
        require(type(self) is MaterializationPublicationAuthorization, "Exact authorization schema required")
        default = MaterializationPublicationAuthorization()
        require(all(same_typed(getattr(self, k), getattr(default, k)) for k in self.__dataclass_fields__),
                "Authorization schema/scope/approval/provenance/permissions mismatch")
        require(type(self.known_plans) is tuple and len(self.known_plans) == len(KNOWN_PLANS)
                and all(type(a) is KnownPlanReference
                        and all(same_typed(getattr(a, k), getattr(b, k)) for k in b.__dataclass_fields__)
                        for a, b in zip(self.known_plans, KNOWN_PLANS)), "Exact typed PLAN_ONLY references required")
        FinalBoundaryPolicy().validate()
        require(FinalBoundaryPolicy().sha256 == publication.POLICY_SHA256
                and FinalPlanOnlyAuthorization().sha256 == publication.AUTHORIZATION_SHA256,
                "Historical policy/metadata authorization mismatch")

    def payload(self):
        self._semantics()
        return dict(
            schema_name=self.schema_name, schema_version=self.schema_version,
            authorization_id=self.authorization_id, authorization_version=self.authorization_version,
            approval_reference=self.approval_reference, approval_scope=self.approval_scope,
            experiment_id=self.experiment_id, historical=dict(self.historical), components=dict(self.components),
            known_plan_references=[x.payload() for x in sorted(self.known_plans, key=lambda x: x.horizon)],
            horizons=list(self.horizons), locations=list(self.locations),
            final_run_identity_rule="final_v1_<unique_id>; authenticated_run_manifest_required_before_execution",
            destination_template=self.destination_template,
            permitted_categories=list(self.permitted_categories), denied_operations=list(self.denied_operations),
            production_approval_verifier=self.production_approval_verifier,
            production_integration=self.production_integration,
            production_execution_authorized=self.production_execution_authorized,
            source_authentication_requirements=["pinned_original_manifest", "exact_file_roster_and_checksums",
                "schema_and_original_target_valid_rows", "exact_original_and_effective_membership",
                "boundary_and_clock_verification", "fresh_verification_before_use"],
            publication_requirements=["verified_content_sha", "verified_artifact_inventory_sha",
                "authenticated_run_manifest_and_exact_destination", "no_reparse_escape", "refuse_existing_destination",
                "same_volume_ntfs_no_replace", "no_automatic_retry", "orphan_requires_separate_reconciliation"],
            source_authentication="NOT_PERFORMED_BY_REFERENCE_COMPARISON",
            train_interval=["2021-01-01T00:00:00", "2024-01-01T00:00:00"],
            validation_role="2024_REFERENCE_BOUNDARY_ONLY_UNCHANGED", test_2025="LOCKED",
            clock="published_business_wall_clock_Asia/Ho_Chi_Minh_naive",
            approved_for_final_training=False, canonicalization="utf8_sorted_compact_ascii_no_nan_v1",
            checksum_algorithm="sha256")

    @property
    def sha256(self):
        return digest(self.payload())

    def canonical(self):
        return canonical_json(self.payload())

    def validate(self, *, expected_sha256, observed):
        self._semantics()
        require(type(expected_sha256) is str and expected_sha256 == self.sha256, "Authorization checksum mismatch")
        require(type(observed) is ObservedBindings
                and same_typed(observed.historical, self.historical)
                and same_typed(observed.components, self.components), "Observed historical/component binding mismatch")

    def check_reference(self, request, *, expected_sha256, observed):
        """Pure comparison to prior authenticated references, NOT execution approval."""
        self.validate(expected_sha256=expected_sha256, observed=observed)
        require(type(request) is ReferenceRequest, "Typed reference request required")
        r = request.reference
        require(type(r) is KnownPlanReference and type(r.horizon) is int and r.horizon in self.horizons,
                "Wrong horizon/reference")
        known = next(x for x in KNOWN_PLANS if x.horizon == r.horizon)
        require(all(same_typed(getattr(r, k), getattr(known, k)) for k in known.__dataclass_fields__),
                "PLAN_ONLY/membership/source binding mismatch")
        require(request.experiment_id == EXPERIMENT and request.location == LOCATION
                and same_typed(request.split_roles, ("train", "validation_reference_only"))
                and request.artifact_kind == "FINAL_TRAIN_COHORT", "Wrong experiment/location/split/artifact identity")
        _destination(request.destination, request.final_run_id, r.horizon)
        if request.lifecycle == "MATERIALIZED_VERIFIED":
            require(request.content_sha256 is not None and request.artifact_inventory_sha256 is not None,
                    "Materialized content SHA and inventory evidence required")
            raise ContractError("Production content authentication verifier NOT_IMPLEMENTED; SHA strings are not proof")
        require(request.lifecycle == "PLAN_ONLY" and request.content_sha256 is None
                and request.artifact_inventory_sha256 is None, "PLAN_ONLY cannot claim materialization or training approval")
        return "REFERENCE_BINDINGS_MATCH_ONLY_NOT_SOURCE_AUTHENTICATION_OR_EXECUTION"

    def authorize_production(self, operation, *, expected_sha256, observed, request=None, approval=None):
        """Always fail before filesystem access; a string/bool cannot grant authority."""
        self.validate(expected_sha256=expected_sha256, observed=observed)
        require(type(operation) is str, "Explicit operation required")
        raise ContractError("Production execution denied: approval verifier and integration NOT_IMPLEMENTED")


@dataclass(frozen=True)
class SyntheticRequest:
    operation: str
    final_run_id: str
    horizon: int
    location: str
    plan_sha256: str
    membership_sha256: str
    source_evidence_sha256: str
    manifest_sha256: str
    destination: str
    lifecycle: str
    artifact_kind: str = "SYNTHETIC_METADATA_COHORT_NOT_TRAINABLE"
    staging_path: str | None = None
    content_sha256: str | None = None
    artifact_inventory_sha256: str | None = None

    @property
    def sha256(self):
        return digest({name: getattr(self, name) for name in self.__dataclass_fields__})


@dataclass(frozen=True)
class SyntheticPermit:
    operation: str
    request_sha256: str
    authorization_sha256: str
    manifest_sha256: str
    logical_destination: str
    physical_fixture_destination: str
    scope: str = "ONE_OWNED_SYNTHETIC_SESSION_ONLY_NOT_A_PRODUCTION_CAPABILITY"
    production_authorized: bool = False
    approved_for_final_training: bool = False


def _source_sha(manifest):
    return digest(dict(train=manifest.evidence.original_train.identity.payload(),
                       validation=manifest.evidence.original_validation.identity.payload()))


class SyntheticAuthorizationSession:
    """Validate independently before the unchanged synthetic publisher's writes.

    In-memory one-shot reservations prevent accidental duplicate simulated
    requests in this session. They are NOT a persistent/concurrent production
    lock; the old publisher's NTFS no-clobber primitive remains authoritative.
    No production path or caller-selected test_mode is accepted.
    """
    def __init__(self, authorization, *, expected_sha256, observed, workspace, plan_manifest):
        require(type(authorization) is MaterializationPublicationAuthorization, "Authorization required")
        authorization.validate(expected_sha256=expected_sha256, observed=observed)
        require(type(workspace) is publication.SyntheticWorkspace, "Owned synthetic workspace required")
        workspace._guard()  # Pure ownership/path check; does not open marker.
        require(type(plan_manifest) is publication.FinalCohortManifest, "Source authentication evidence required")
        plan_manifest.validate()
        require(plan_manifest.evidence_kind == publication.SYNTHETIC and plan_manifest.content is None,
                "Only synthetic PLAN_ONLY accepted; no production relabeling")
        require(dict((f.path, f.sha256) for f in plan_manifest.implementation_files)
                .get("ml/final_v1/cohort_publication.py") == PUBLICATION_SOURCE_SHA256,
                "Publication implementation mismatch")
        self.authorization, self.expected_sha256, self.observed = authorization, expected_sha256, observed
        self.workspace, self.plan_manifest = workspace, plan_manifest
        self._root, self._plan_sha = workspace.root, plan_manifest.sha256
        self._issued = set()
        self._lock = threading.Lock()  # Per-session only, never a production/file lock.

    def authorize(self, request, *, manifest):
        with self._lock:
            return self._authorize(request, manifest=manifest)

    def _authorize(self, request, *, manifest):
        self.authorization.validate(expected_sha256=self.expected_sha256, observed=self.observed)
        self.workspace._guard()
        require(self.workspace.root == self._root and self.plan_manifest.sha256 == self._plan_sha,
                "Session root/plan binding changed")
        require(type(request) is SyntheticRequest and type(manifest) is publication.FinalCohortManifest,
                "Typed request and source authentication evidence required")
        require(request.operation in ("simulate_materialization", "simulate_publication"), "Unknown or denied operation")
        require(request.operation not in self._issued, "Duplicate request; no implicit retry")
        manifest.validate()
        base = self.plan_manifest
        require(manifest.evidence_kind == publication.SYNTHETIC
                and replace_content_none(manifest).sha256 == base.sha256, "Synthetic source/plan identity changed")
        p = base.evidence.authorized_plan.plan
        require(type(request.horizon) is int and request.horizon == p.contract.horizon
                and request.location == LOCATION and request.final_run_id == base.final_run_id,
                "Wrong run/horizon/location")
        _destination(request.destination, request.final_run_id, request.horizon, synthetic=True)
        require(request.artifact_kind == "SYNTHETIC_METADATA_COHORT_NOT_TRAINABLE"
                and request.plan_sha256 == p.plan_sha256
                and request.membership_sha256 == p.retained_membership_sha256
                and request.source_evidence_sha256 == _source_sha(base)
                and request.manifest_sha256 == manifest.sha256, "Request artifact/PLAN_ONLY/membership/source binding mismatch")
        parent = self._root/"final_only"/EXPERIMENT/base.final_run_id
        destination = parent/f"cohort_h{request.horizon}"
        if request.operation == "simulate_materialization":
            require(request.lifecycle == "PLAN_ONLY" and manifest.content is None
                    and request.staging_path is None and request.content_sha256 is None
                    and request.artifact_inventory_sha256 is None, "PLAN_ONLY is not MATERIALIZED_VERIFIED")
        else:
            require("simulate_materialization" in self._issued, "Materialization request must precede publication")
            require(request.lifecycle == "MATERIALIZED_VERIFIED" and manifest.content is not None,
                    "Publication requires verified materialized synthetic content")
            require(type(request.staging_path) is str, "Exact owned staging identity required")
            staging = Path(request.staging_path)
            require(staging.is_absolute() and staging.drive == self._root.drive
                    and staging.parent == parent and re.fullmatch(r"\.staging-[0-9a-f]{32}", staging.name),
                    "Wrong staging path/volume; no cross-volume or arbitrary destination")
            payload = manifest.payload()
            require(request.content_sha256 == payload["cohort"]["content_sha256"]
                    and request.artifact_inventory_sha256 == payload["artifact_inventory_sha256"],
                    "Missing/fake content SHA or artifact inventory")
        # Only now may we inspect the owned Temp filesystem. No directory is
        # created here. Link checks hold each existing ancestor without delete
        # sharing; lstat of a child does not follow its reparse target.
        self.workspace._owned()
        with ExitStack() as stack:
            stack.enter_context(publication._directory_chain(self._root))
            current = self._root
            complete = True
            for part in ("final_only", EXPERIMENT, base.final_run_id):
                current = current/part
                try:
                    os.lstat(current)
                except FileNotFoundError:
                    complete = False
                    break
                stack.enter_context(publication._directory_handle(current))
            if complete:
                try:
                    os.lstat(destination)
                except FileNotFoundError:
                    pass
                else:
                    raise ContractError("Existing destination; no overwrite or duplicate publication")
            if request.operation == "simulate_publication":
                require(complete, "Missing staging parent")
                actual = self.workspace._verify(staging, base, with_manifest=True)
                require(actual.sha256 == manifest.sha256, "Staging content/manifest authentication mismatch")
                require(publication.filesystem_contract(staging)["volume_serial"]
                        == publication.filesystem_contract(parent)["volume_serial"], "Cross-volume publication refused")
        self._issued.add(request.operation)  # No auto-reset/retry after failure.
        return SyntheticPermit(request.operation, request.sha256, self.expected_sha256,
                               manifest.sha256, request.destination, str(destination))


def replace_content_none(manifest):
    from dataclasses import replace
    return replace(manifest, content=None)
