"""Guarded disk I/O integration for Final cohorts; no provider/policy/checkpoint.

PREFLIGHT_ONLY opens only authorized projected metadata, never Train values or
output. EXECUTE_MATERIALIZATION checks the existing exact-operation execution
verifiers before ANY source or destination I/O. Those verifiers currently deny
production. The same disk/data/publication functions are exercised by the owned
synthetic harness; no test_mode or injected production approval is supported.
"""
from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

from . import approval_provisioning as approval
from . import cohort_materializer as materializer
from . import cohort_publication as publication
from . import final_run_contract as run
from . import metadata_adapter as metadata
from .authorization import FinalPlanOnlyAuthorization, PlanningBindings, POLICY_SHA256, PLANNER_SHA256
from .cohort import FileIdentity, membership_digest, validate_plan
from .materialization_authorization import (KNOWN_PLANS, MaterializationPublicationAuthorization,
    ObservedBindings, ReferenceRequest, destination_for)
from .policy import (ContractError, EXPERIMENT, HISTORICAL_ITEMS, LOCATION, FinalBoundaryPolicy,
                     canonical_json, digest)


PREFLIGHT_ONLY = "PREFLIGHT_ONLY"
EXECUTE_MATERIALIZATION = "EXECUTE_MATERIALIZATION"
CONTENT_NAME = "content.parquet"  # Exact filename in ApprovalRequest.artifact_for.
MANIFEST_NAME = materializer.MANIFEST_NAME
METADATA_BINDINGS = PlanningBindings(HISTORICAL_ITEMS, "final_only_train_purge_v1", 1, POLICY_SHA256, PLANNER_SHA256)


def require(condition, message):
    if not condition:
        raise ContractError(message)


@dataclass(frozen=True)
class PreflightResult:
    plans: tuple
    status: str = "METADATA_PREFLIGHT_PASS"
    production_status: str = "PRODUCTION_MATERIALIZATION_NOT_AUTHORIZED"
    blocker: str = "TRUSTED_PRODUCTION_APPROVAL_PROVIDER_NOT_IMPLEMENTED"
    execution_ready: bool = False
    output_created: bool = False
    feature_target_values_read: bool = False

    def summary(self):
        return dict(status=self.status, production_status=self.production_status, blocker=self.blocker,
            execution_ready=self.execution_ready, output_created=self.output_created,
            feature_target_values_read=self.feature_target_values_read,
            horizons=[dict(horizon=e.authorized_plan.plan.contract.horizon,
                original=e.authorized_plan.plan.original_train_count,
                retained=e.authorized_plan.plan.retained_count, excluded=e.authorized_plan.plan.excluded_count,
                validation=e.authorized_plan.plan.validation_count,
                cutoff=e.authorized_plan.plan.earliest_validation_cutoff.isoformat(),
                plan_sha256=e.authorized_plan.plan.plan_sha256,
                retained_membership_sha256=e.authorized_plan.plan.retained_membership_sha256) for e in self.plans])


def _metadata_allow(authorization, bindings, policy, h, path=None):
    require(type(authorization) is FinalPlanOnlyAuthorization, "Metadata authorization required before I/O")
    split = PurePosixPath(path).parts[4] if path and len(PurePosixPath(path).parts) == 7 else None
    authorization.authorize("metadata_read" if path is not None else "plan_only",
        expected_sha256=metadata.AUTHORIZATION_SHA256, bindings=bindings, policy=policy,
        horizon=h, location=LOCATION, split=split, path=path)


def _known_binding(evidence, final_run_id):
    p = materializer._plan(evidence)
    ref = next(x for x in KNOWN_PLANS if x.horizon == p.contract.horizon)
    actual = (p.plan_sha256, p.original_membership_sha256, p.retained_membership_sha256,
              p.excluded_membership_sha256, p.validation_membership_sha256,
              p.contract.train.source_binding_sha256, p.contract.validation.source_binding_sha256)
    expected = (ref.plan_sha256, ref.original_membership_sha256, ref.retained_membership_sha256,
                ref.excluded_membership_sha256, ref.validation_membership_sha256,
                ref.train_source_binding_sha256, ref.validation_source_binding_sha256)
    require(actual == expected, "Authenticated PLAN_ONLY/membership/source references mismatch")
    a = MaterializationPublicationAuthorization()
    a.check_reference(ReferenceRequest(final_run_id, ref, destination_for(final_run_id, p.contract.horizon)),
        expected_sha256=a.sha256, observed=ObservedBindings(a.historical, a.components))


def _preflight(root, *, manifest_raw, file_roster, authorization, bindings, policy, anchor, synthetic=False):
    # Validate ALL paths and permissions before stat/open of the FIRST file.
    for h in (1, 3, 6):
        _metadata_allow(authorization, bindings, policy, h)
    require(type(file_roster) is tuple and len(set(file_roster)) == len(file_roster), "Explicit unique source roster required")
    for path in file_roster:
        require(type(path) is str, "Invalid source path")
        parts = PurePosixPath(path).parts
        h = next((h for h in (1, 3, 6) if len(parts) == 7 and parts[5] == f"horizon_{h}h"), None)
        _metadata_allow(authorization, bindings, policy, h, path)
    manifest = metadata._manifest(manifest_raw, anchor)
    expected = tuple(sorted(path for h in (1, 3, 6) for path in metadata._roster(manifest, h)))
    require(tuple(sorted(file_roster)) == expected, "Exact six-split authenticated source roster required")
    root = Path(root)
    require(root.is_absolute() and ".." not in root.parts, "Explicit canonical project root required")
    plans = []
    for h in (1, 3, 6):
        args = dict(manifest_raw=manifest_raw, file_roster=metadata._roster(manifest, h), horizon=h,
            authorization=authorization, authorization_sha256=metadata.AUTHORIZATION_SHA256,
            bindings=bindings, policy=policy, approval_reference=metadata.STEP_APPROVAL)
        if synthetic:
            require(anchor != metadata.MANIFEST_SHA256, "Production references forbidden in fixture workflow")
            e = metadata._plan_with_anchor(root, anchor=anchor, _open=metadata._readonly_file, **args)
        else:
            require(anchor == metadata.MANIFEST_SHA256, "Published source trust anchor required")
            e = metadata.plan_metadata(root, **args)
            _known_binding(e, "final_v1_preflight_reference_only")
        validate_plan(e.authorized_plan.plan)
        materializer._boundary(e.authorized_plan.plan.retained_membership, e.original_validation.rows)
        plans.append(e)
    return PreflightResult(tuple(plans))


def preflight_only(project_root, *, manifest_raw, file_roster,
                   authorization=FinalPlanOnlyAuthorization(), bindings=METADATA_BINDINGS, policy=FinalBoundaryPolicy()):
    """Metadata-only production entry. Supplied manifest bytes must be pinned.

    Matching metadata/PLAN_ONLY does not provision execution approval. This
    entry has no writer, executor callback, mode switch or output destination.
    """
    return _preflight(project_root, manifest_raw=manifest_raw, file_roster=file_roster,
        authorization=authorization, bindings=bindings, policy=policy, anchor=metadata.MANIFEST_SHA256)


def _read_original_train(root, evidence, *, guard, authorization, bindings, policy):
    p = materializer._plan(evidence)
    sources = []
    for identity in p.contract.train.source_files:
        def allow(identity=identity):
            guard()
            _metadata_allow(authorization, bindings, policy, p.contract.horizon, identity.path)
        allow()  # Before constructing/opening any filesystem handle.
        with metadata._readonly_file(root/identity.path, allow) as stream:
            chunks = []
            while True:
                allow()
                block = stream.read(1024*1024)
                if not block:
                    break
                chunks.append(block)
        raw = b"".join(chunks)
        require(materializer.file_bytes_sha(raw) == identity.sha256, "Original Train checksum changed before values decode")
        sources.append(materializer.SourceParquetBytes(identity, raw))
    return tuple(sources)


def _prepare(root, evidence, *, guard, authorization, bindings, policy, expected_plan_sha256):
    guard()
    p = materializer._plan(evidence)
    require(p.plan_sha256 == expected_plan_sha256, "Exact PLAN_ONLY digest mismatch; do not use stale/modified plans")
    sources = _read_original_train(root, evidence, guard=guard, authorization=authorization, bindings=bindings, policy=policy)
    source = materializer.authenticate_train_bytes(sources, evidence)
    prepared = materializer.prepare_effective_train(source, evidence)
    return prepared


def _write(path, raw, guard):
    guard()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _read(path, guard):
    with metadata._readonly_file(path, guard) as stream:
        guard()
        return stream.read()


def _readback(path, prepared, final_run_id, *, guard, fixture_only, manifest=None):
    guard()
    p = materializer._plan(prepared.evidence)
    documents = materializer._documents(prepared)
    names = {CONTENT_NAME, *documents} | ({MANIFEST_NAME} if manifest is not None else set())
    inventory = []
    with publication._directory_chain(path):
        require({x.name for x in path.iterdir()} == names, "Partial/extra staging inventory")
        for name in sorted(names-{MANIFEST_NAME}):
            raw = _read(path/name, guard)
            if name == CONTENT_NAME:
                table = pq.ParquetFile(pa.BufferReader(raw)).read(use_threads=False).combine_chunks()
                require(materializer.same_values(prepared.table, table), "Read-back changed retained schema/feature/target values")
                rows = metadata._rows(table.select(list(metadata.METADATA_COLUMNS)), pa)
                require(len(rows) == p.retained_count and membership_digest(rows) == p.retained_membership_sha256,
                        "Read-back membership/count mismatch")
                materializer._boundary(rows, prepared.evidence.original_validation.rows)
            else:
                require(raw == documents[name], "Source/excluded/boundary inventory mismatch")
            inventory.append(dict(path=name, sha256=materializer.file_bytes_sha(raw), size_bytes=len(raw)))
        body = dict(schema_name="tlcn.final_cohort_io_materialization", schema_version=1,
            experiment_id=EXPERIMENT, final_run_id=final_run_id, horizon=p.contract.horizon, location=LOCATION,
            fixture_only=fixture_only, plan_sha256=p.plan_sha256, policy_sha256=p.policy.sha256,
            historical=dict(HISTORICAL_ITEMS), adapter_evidence_sha256=prepared.evidence.sha256,
            original_rows=p.original_train_count, retained_rows=p.retained_count, excluded_rows=p.excluded_count,
            validation_rows=p.validation_count, original_membership_sha256=p.original_membership_sha256,
            retained_membership_sha256=p.retained_membership_sha256, excluded_membership_sha256=p.excluded_membership_sha256,
            validation_membership_sha256=p.validation_membership_sha256,
            content_sha256=next(x["sha256"] for x in inventory if x["path"] == CONTENT_NAME),
            artifact_inventory=inventory, artifact_inventory_sha256=digest(inventory),
            materialization_status="MATERIALIZED_VERIFIED", publication_state="VERIFIED_FOR_PUBLICATION",
            boundary="PASS_ON_READBACK", checkpoint_committed=False, approved_for_final_training=False,
            shared_algorithms=list(materializer.ALGORITHMS), shared_feature_sets=list(materializer.FEATURE_SETS))
        body["manifest_sha256"] = digest(body)
        if manifest is not None:
            require(canonical_json(body) == canonical_json(manifest)
                    and _read(path/MANIFEST_NAME, guard) == canonical_json(body).encode(), "Manifest read-back mismatch")
    return body


def _publish(root, prepared, *, final_run_id, guard, fixture_only, inject=lambda point, path: None):
    """Shared disk backend, not an approval boundary; public callers gate first.

    Production caller accepts no injected guards/backend/failure hooks. No
    overwrite, copy fallback, checkpoint commit or automatic retry exists.
    """
    guard()
    if fixture_only:
        publication._run_id(final_run_id, synthetic=True)
    else:
        run.validate_run_id(final_run_id)
    h = prepared.evidence.authorized_plan.plan.contract.horizon
    stage, destination, renamed = None, None, False
    try:
        with ExitStack() as stack:
            stack.enter_context(publication._directory_chain(root))
            parent = root
            for part in ("ml", "models", "final_runs", final_run_id, "cohorts"):
                guard()
                parent = parent/part
                parent.mkdir(exist_ok=True)
                stack.enter_context(publication._directory_handle(parent))
            publication.filesystem_contract(parent)
            destination = parent/f"horizon_{h}h"
            require(not destination.exists(), "Existing destination; refuse overwrite")
            stage = parent/(".staging-"+uuid.uuid4().hex)
            guard()
            stage.mkdir()
            with publication._directory_handle(stage):
                inject("after_stage", stage)
                _write(stage/CONTENT_NAME, materializer._parquet_bytes(prepared.table), guard)
                inject("after_content", stage)
                for name, raw in materializer._documents(prepared).items():
                    _write(stage/name, raw, guard)
                body = _readback(stage, prepared, final_run_id, guard=guard, fixture_only=fixture_only)
                _write(stage/MANIFEST_NAME, canonical_json(body).encode(), guard)
                _readback(stage, prepared, final_run_id, guard=guard, fixture_only=fixture_only, manifest=body)
            inject("before_publish", stage)
            _readback(stage, prepared, final_run_id, guard=guard, fixture_only=fixture_only, manifest=body)
            require(publication.filesystem_contract(stage)["volume_serial"] == publication.filesystem_contract(parent)["volume_serial"],
                    "Same-volume atomic publication required")
            guard()
            if not publication._kernel().MoveFileExW(str(stage), str(destination), 8):
                raise ContractError(f"No-replace atomic rename refused; winerror={publication.ctypes.get_last_error()}")
            renamed = True
            inject("after_publish_before_checkpoint", destination)
            _readback(destination, prepared, final_run_id, guard=guard, fixture_only=fixture_only, manifest=body)
            return publication.PublicationReceipt("PUBLISHED_UNCOMMITTED", str(destination), str(stage),
                body["manifest_sha256"], body["artifact_inventory_sha256"], fixture_only=fixture_only)
    except Exception as exc:
        state = "ORPHAN_OUTPUT" if renamed else "FAILED_VALIDATION" if isinstance(exc, ContractError) else "INTERRUPTED"
        raise publication.PublicationFailure(state, str(stage) if stage else None,
            str(destination) if destination else None, str(exc)) from exc


def _execution_guard(request, manifest, *, operation, horizon, approvals):
    require(type(request) is run.ApprovalRequest and type(manifest) is run.FinalRunManifest, "Typed request/run manifest required")
    request.validate(manifest)
    require(request.operation == operation and request.horizon == horizon, "Exact operation/horizon approval required")
    options = approvals or {}
    require(type(options) is dict and set(options) <= {"evidence", "provider", "root", "ledger"}, "Unknown approval inputs")
    decision = approval.verify_production(request, manifest, **options)
    require(type(decision) is run.ExecutionDecision and decision.execution_permitted,
            "PRODUCTION_MATERIALIZATION_NOT_AUTHORIZED: "+decision.reason)
    # This older guard is also preserved, never bypassed by a new I/O entry.
    a = MaterializationPublicationAuthorization()
    a.authorize_production(operation, expected_sha256=a.sha256,
        observed=ObservedBindings(a.historical, a.components), request=request)


def execute_materialization(project_root, *, manifest_raw, file_roster, run_manifest,
                            materialize_request, publish_request, materialize_approval=None, publish_approval=None,
                            authorization=FinalPlanOnlyAuthorization(), bindings=METADATA_BINDINGS, policy=FinalBoundaryPolicy()):
    """Production entry. Both exact approvals are mandatory BEFORE source I/O.

    Currently always BLOCKED by unchanged verifiers. No bool/test_mode/provider
    callback can enable it. No output is created by calling this without trust.
    """
    require(type(materialize_request) is run.ApprovalRequest, "Materialization request required")
    h = materialize_request.horizon
    def guard():
        _execution_guard(materialize_request, run_manifest, operation="FINAL_COHORT_MATERIALIZE", horizon=h, approvals=materialize_approval)
        _execution_guard(publish_request, run_manifest, operation="FINAL_COHORT_PUBLISH", horizon=h, approvals=publish_approval)
    guard()
    report = preflight_only(project_root, manifest_raw=manifest_raw, file_roster=file_roster,
        authorization=authorization, bindings=bindings, policy=policy)
    evidence = next(e for e in report.plans if e.authorized_plan.plan.contract.horizon == h)
    root = Path(project_root)
    expected_destination = f"{run.run_root(run_manifest.final_run_id)}/cohorts/horizon_{h}h"
    require(publish_request.destination == expected_destination
            and materialize_request.destination == expected_destination+"/"+CONTENT_NAME, "Exact destination/artifact mismatch")
    prepared = _prepare(root, evidence, guard=guard, authorization=authorization, bindings=bindings,
        policy=policy, expected_plan_sha256=materialize_request.plan_sha256)
    return _publish(root, prepared, final_run_id=run_manifest.final_run_id, guard=guard, fixture_only=False)


def run_cohort_io(mode, **kwargs):
    """Explicit dispatch only; preflight can never automatically execute."""
    require(type(mode) is str and mode in (PREFLIGHT_ONLY, EXECUTE_MATERIALIZATION), "Unknown workflow mode")
    return preflight_only(**kwargs) if mode == PREFLIGHT_ONLY else execute_materialization(**kwargs)


def execute_local_materialization(project_root, *, evidence, operator_session):
    """Explicit single-operator path; remote/provider guards remain unchanged.

    Local session must have been minted by the interactive CLI, durably reserve
    this exact run/scope, and activate the two operations once before values I/O.
    Fixture sessions are restricted by the local guard to their owned Temp root.
    No bool, dictionary, provider, or approval-reference string is accepted.
    """
    from .local_cohort_execution import LocalCohortSession
    require(type(operator_session) is LocalCohortSession, "Interactive local operator session required")
    root = Path(project_root)
    h = materializer._plan(evidence).contract.horizon
    operator_session.begin(root, evidence)
    def guard():
        operator_session.authorize(root, evidence, "FINAL_COHORT_MATERIALIZE", h,
            f"ml/models/final_runs/{operator_session.final_run_id}/cohorts/horizon_{h}h/{CONTENT_NAME}")
        operator_session.authorize(root, evidence, "FINAL_COHORT_PUBLISH", h,
            f"ml/models/final_runs/{operator_session.final_run_id}/cohorts/horizon_{h}h")
    try:
        guard()
        prepared = _prepare(root, evidence, guard=guard, authorization=FinalPlanOnlyAuthorization(),
            bindings=METADATA_BINDINGS, policy=FinalBoundaryPolicy(), expected_plan_sha256=operator_session.plan_sha(h))
        receipt = _publish(root, prepared, final_run_id=operator_session.final_run_id, guard=guard,
            fixture_only=operator_session.fixture_only)
        operator_session.finish(root, evidence, prepared, receipt)
        return receipt
    except BaseException as exc:
        try:
            operator_session.interrupt()
        except Exception as audit_error:
            exc.add_note("Audit unavailable; preserve output and ledger for separate audit: "+str(audit_error))
        raise


class SyntheticCohortIO:
    """Owned disk fixtures for the SAME I/O engine; no production path option.

    Constructor accepts synthetic Parquet bytes only, writes input fixtures to
    Temp, then all workflow reads use actual read-only file handles. No provider
    is patched, mocked as production, or used to manufacture an execution permit.
    """
    def __init__(self, manifest_raw, source_files):
        anchor = materializer.file_bytes_sha(manifest_raw)
        require(anchor != metadata.MANIFEST_SHA256, "Real-data fixture refused")
        m = metadata._manifest(manifest_raw, anchor)
        roster = tuple(sorted(p for h in (1, 3, 6) for p in metadata._roster(m, h)))
        require(type(source_files) is tuple and len(source_files) == len(roster)
                and all(type(x) is materializer.SourceParquetBytes for x in source_files)
                and {x.identity.path for x in source_files} == set(roster), "Exact fixture roster required; no Test")
        for source in source_files:
            expected = m["output_sha256"][source.identity.path[len("ml/data/splits/"):]]
            require(type(source.raw) is bytes and source.identity.sha256 == expected
                    and materializer.file_bytes_sha(source.raw) == expected, "Fixture checksum mismatch")
        self._workspace = publication.SyntheticWorkspace()
        self.root = self._workspace.root
        self.source_root = self.root/"source_project"
        self.manifest_raw, self.anchor, self.roster = manifest_raw, anchor, roster
        self.authorization, self.bindings, self.policy = FinalPlanOnlyAuthorization(), METADATA_BINDINGS, FinalBoundaryPolicy()
        with publication._directory_chain(self.root):
            self.source_root.mkdir()
            for source in source_files:
                path = self.source_root/source.identity.path
                path.parent.mkdir(parents=True, exist_ok=True)
                with publication._directory_chain(path.parent):
                    self._workspace._write(path, source.raw)

    def _owned(self):
        self._workspace._owned()
        require(self.root == self._workspace.root and self.source_root == self.root/"source_project", "Fixture root changed")

    def preflight(self):
        self._owned()
        return _preflight(self.source_root, manifest_raw=self.manifest_raw, file_roster=self.roster,
            authorization=self.authorization, bindings=self.bindings, policy=self.policy, anchor=self.anchor, synthetic=True)

    def prepare(self, horizon, expected_plan_sha256):
        require(type(horizon) is int and horizon in (1, 3, 6), "Wrong horizon")
        report = self.preflight()
        evidence = next(e for e in report.plans if e.authorized_plan.plan.contract.horizon == horizon)
        return _prepare(self.source_root, evidence, guard=self._owned, authorization=self.authorization,
            bindings=self.bindings, policy=self.policy, expected_plan_sha256=expected_plan_sha256)

    def execute(self, horizon, expected_plan_sha256, *, final_run_id="synthetic_cohort_io", inject=lambda point, path: None):
        prepared = self.prepare(horizon, expected_plan_sha256)
        return _publish(self.root, prepared, final_run_id=final_run_id, guard=self._owned, fixture_only=True, inject=inject)

    def inspect(self, horizon, expected_plan_sha256, *, final_run_id="synthetic_cohort_io"):
        prepared = self.prepare(horizon, expected_plan_sha256)
        publication._run_id(final_run_id, synthetic=True)
        path = self.root/f"ml/models/final_runs/{final_run_id}/cohorts/horizon_{horizon}h"
        body = publication._decode(_read(path/MANIFEST_NAME, self._owned))
        _readback(path, prepared, final_run_id, guard=self._owned, fixture_only=True, manifest=body)
        return dict(status="ORPHAN_OUTPUT", manifest=body, checkpoint_committed=False, approved_for_final_training=False)

    def cleanup_fixture(self):
        self._workspace.cleanup_fixture()
