"""Functional Final Train filtering and Parquet materialization, no ML fitting.

The data core accepts immutable source bytes bound to MetadataPlanResult;
authorization to read production files is NOT inferred from a checksum.
Production entry first calls the existing fail-closed production verifier.
This step exercises real Arrow/Parquet processing only on synthetic fixtures.

The Parquet publication adapter reuses cohort_publication's owned workspace,
exclusive/fsync writes, directory/reparse guards, NTFS gate and same-volume
MoveFileExW(no replace, no copy) contract. Its separate content envelope does
not relabel the old JSON-only manifest or bypass its production entrypoint.
"""
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import uuid

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ml.src import temporal_cv, common
from .policy import ContractError, EXPERIMENT, LOCATION, canonical_json, digest
from .cohort import FileIdentity, membership_digest, timestamp, validate_metadata, validate_plan
from .authorization import PlanningBindings
from . import metadata_adapter as metadata
from . import cohort_publication as publication
from . import approval_provisioning


_SOURCE_TOKEN = object()
OUTPUT_NAMES = ("train.parquet", "source_references.json", "excluded_rows.json", "boundary_evidence.json")
MANIFEST_NAME = "final_cohort_manifest.json"
ALGORITHMS = ("random_forest", "xgboost", "svr", "mlp")
FEATURE_SETS = ("minimal", "core", "extended")


def require(condition, message):
    if not condition:
        raise ContractError(message)


def file_bytes_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def table_binding(table):
    """Input snapshot integrity, distinct from output Parquet content SHA."""
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table.combine_chunks())
    return file_bytes_sha(sink.getvalue().to_pybytes())


def _plan(evidence):
    require(type(evidence) is metadata.MetadataPlanResult, "Authenticated adapter evidence required")
    p = evidence.authorized_plan.plan
    bindings = PlanningBindings(p.contract.historical.items, p.policy.policy_id, p.policy.policy_version,
                                 p.policy.sha256, p.contract.final_implementation_sha256)
    kind = publication.REAL_REFERENCE if evidence.manifest_sha256 == metadata.MANIFEST_SHA256 else publication.SYNTHETIC
    publication._evidence(evidence, bindings, kind)
    validate_plan(p)
    return p


def _schema_sha(schema):
    return digest(dict(fields=[dict(name=f.name, type=str(f.type), nullable=f.nullable) for f in schema]))


@dataclass(frozen=True)
class SourceParquetBytes:
    identity: FileIdentity
    raw: bytes


@dataclass(frozen=True)
class AuthenticatedOriginalTrain:
    table: pa.Table
    input_table_binding_sha256: str
    source_binding_sha256: str
    plan_sha256: str
    _token: object
    source_files: tuple


def authenticate_train_bytes(source_files, evidence):
    """Pure byte authentication/decoding; never opens a filesystem path.

    The authorized caller supplies original Train bytes. All roster/checksums
    pass before full values are decoded. Validation remains metadata-only.
    """
    p = _plan(evidence)
    require(type(source_files) is tuple and all(type(x) is SourceParquetBytes for x in source_files),
            "Explicit original Train source bytes required")
    expected = {f.path: f.sha256 for f in p.contract.train.source_files}
    require(len(source_files) == len(expected) and all(type(x.identity) is FileIdentity for x in source_files)
            and {x.identity.path for x in source_files} == set(expected), "Train roster mismatch; no Validation/Test/extra input")
    for source in source_files:
        source.identity.validate()
        require(source.identity.sha256 == expected[source.identity.path] and type(source.raw) is bytes
                and file_bytes_sha(source.raw) == source.identity.sha256, "Original Train checksum/source identity mismatch")
    proof = {dict(x)["path"]: dict(x) for x in evidence.file_evidence}
    tables = []
    for source in sorted(source_files, key=lambda x: x.identity.path):
        footer = pq.ParquetFile(pa.BufferReader(source.raw))
        require(_schema_sha(footer.schema_arrow) == proof[source.identity.path]["schema_sha256"], "Original Train schema binding mismatch")
        require(set(metadata.METADATA_COLUMNS) | {"target_water_level"} <= set(footer.schema_arrow.names), "Missing Train columns")
        table = footer.read(use_threads=False)
        require(table.num_rows == proof[source.identity.path]["rows"], "Original Train file row count mismatch")
        require(not tables or table.schema.equals(tables[0].schema, check_metadata=True), "Source chunks have inconsistent schema")
        metadata._rows(table.select(list(metadata.METADATA_COLUMNS)), pa)
        tables.append(table)
    require(bool(tables), "Empty original Train source")
    table = pa.concat_tables(tables).combine_chunks()
    rows = metadata._rows(table.select(list(metadata.METADATA_COLUMNS)), pa)
    original = metadata.CohortMetadata(evidence.original_train.identity, rows, evidence.original_train.clock)
    validate_metadata(original, p.contract.train, p.contract)
    target = table["target_water_level"]
    require(pa.types.is_floating(target.type) or pa.types.is_integer(target.type), "Non-numeric target")
    require(target.null_count == 0 and pc.all(pc.is_finite(target.cast(pa.float64()))).as_py() is True,
            "Invalid target values; no target repair/filtering allowed")
    return AuthenticatedOriginalTrain(table, table_binding(table), p.contract.train.source_binding_sha256,
                                       p.plan_sha256, _SOURCE_TOKEN, source_files)


def _boundary(retained_rows, validation_rows):
    """The unchanged official guard, on already validated keyed metadata."""
    train = pd.DataFrame([x.payload() for x in retained_rows])
    validation = pd.DataFrame([x.payload() for x in validation_rows])
    temporal_cv.assert_final_training_boundary(train, validation, api=common)


@dataclass(frozen=True)
class PreparedCohort:
    table: pa.Table
    evidence: metadata.MetadataPlanResult
    excluded_rows: tuple
    retained_membership_sha256: str
    input_table_binding_sha256: str
    status: str = "EFFECTIVE_TRAIN_IN_MEMORY_NOT_PUBLISHED"
    content_sha256: None = None


def prepare_effective_train(source, evidence):
    """Data algorithm only: compute actual cutoff, retain <=, preserve ALL columns.

    No I/O, writes, model APIs or execution permission. A production workflow
    must pass its existing execution guard before reading/supplying real bytes.
    """
    p = _plan(evidence)
    require(type(source) is AuthenticatedOriginalTrain and source._token is _SOURCE_TOKEN,
            "Authenticated original Train snapshot required")
    require(source.plan_sha256 == p.plan_sha256 and source.source_binding_sha256 == p.contract.train.source_binding_sha256
            and source.input_table_binding_sha256 == table_binding(source.table), "Source/PLAN_ONLY/content binding mismatch")
    require(source.table.num_rows == p.original_train_count, "Original count mismatch; never re-purge")
    # A frozen dataclass alone is not authentication: dataclasses.replace can
    # forge a table and recompute its local hash. Rebind to original file bytes.
    authenticated = authenticate_train_bytes(source.source_files, evidence)
    require(source.input_table_binding_sha256 == authenticated.input_table_binding_sha256,
            "Train content differs from authenticated original source bytes")
    rows = metadata._rows(source.table.select(list(metadata.METADATA_COLUMNS)), pa)
    validate_metadata(metadata.CohortMetadata(evidence.original_train.identity, rows, evidence.original_train.clock),
                      p.contract.train, p.contract)
    validation = evidence.original_validation.rows
    cutoff = min(x.feature_cutoff_time for x in validation)
    keep = [i for i, row in enumerate(rows) if row.target_time <= cutoff]
    excluded = tuple(row for row in rows if row.target_time > cutoff)
    require(bool(keep), "Boundary cannot be satisfied; no extra purge or repair")
    retained = source.table.take(pa.array(keep, type=pa.int64())).sort_by([
        ("location_id", "ascending"), ("forecast_origin", "ascending"), ("horizon_hours", "ascending")]).combine_chunks()
    retained_rows = metadata._rows(retained.select(list(metadata.METADATA_COLUMNS)), pa)
    key = lambda row: (row.location_id, row.forecast_origin, row.horizon_hours)
    original_keys, retained_keys, excluded_keys = set(map(key, rows)), set(map(key, retained_rows)), set(map(key, excluded))
    require(len(retained_rows) + len(excluded) == len(rows) and not retained_keys & excluded_keys
            and retained_keys | excluded_keys == original_keys, "Partition completeness/disjointness mismatch")
    require(len(retained_rows) == p.retained_count and len(excluded) == p.excluded_count
            and membership_digest(retained_rows) == p.retained_membership_sha256
            and membership_digest(excluded) == p.excluded_membership_sha256
            and membership_digest(validation) == p.validation_membership_sha256, "Actual membership/count differs from PLAN_ONLY")
    _boundary(retained_rows, validation)
    require(table_binding(source.table) == source.input_table_binding_sha256, "Input was mutated")
    return PreparedCohort(retained, evidence, excluded, p.retained_membership_sha256, source.input_table_binding_sha256)


def _equal_value(a, b):
    if type(a) is float and type(b) is float and math.isnan(a) and math.isnan(b):
        return True
    if type(a) is dict and type(b) is dict:
        return a.keys() == b.keys() and all(_equal_value(a[k], b[k]) for k in a)
    if type(a) is list and type(b) is list:
        return len(a) == len(b) and all(_equal_value(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def same_values(a, b):
    """Exact schema/values including nulls, NaN, dates, nested lists/structs."""
    if not a.schema.equals(b.schema, check_metadata=True) or a.num_rows != b.num_rows:
        return False
    if a.equals(b, check_metadata=True):
        return True
    return _equal_value(a.to_pylist(), b.to_pylist())


def _parquet_bytes(table):
    sink = pa.BufferOutputStream()
    pq.write_table(table.combine_chunks(), sink, compression="snappy", version="2.6", data_page_version="1.0",
                   row_group_size=65536, use_deprecated_int96_timestamps=True, write_statistics=True)
    return sink.getvalue().to_pybytes()


def _json_bytes(value):
    return canonical_json(value).encode("utf-8")


def _documents(prepared):
    p = _plan(prepared.evidence)
    retained_rows = metadata._rows(prepared.table.select(list(metadata.METADATA_COLUMNS)), pa)
    _boundary(retained_rows, prepared.evidence.original_validation.rows)
    return {
        "source_references.json": _json_bytes(dict(schema_name="tlcn.final_train_source_references", schema_version=1,
            original_train=p.contract.train.payload(), validation_metadata=p.contract.validation.payload(),
            plan_sha256=p.plan_sha256, policy_sha256=p.policy.sha256, metadata_authorization_sha256=metadata.AUTHORIZATION_SHA256,
            adapter_evidence_sha256=prepared.evidence.sha256)),
        "excluded_rows.json": _json_bytes(dict(schema_name="tlcn.final_excluded_inventory", schema_version=1,
            membership_sha256=p.excluded_membership_sha256, rows=[x.payload() for x in prepared.excluded_rows])),
        "boundary_evidence.json": _json_bytes(dict(schema_name="tlcn.final_train_boundary_evidence", schema_version=1,
            horizon=p.contract.horizon, location=LOCATION, original_rows=p.original_train_count,
            retained_rows=prepared.table.num_rows, excluded_rows=len(prepared.excluded_rows), validation_rows=p.validation_count,
            cutoff=timestamp(min(x.feature_cutoff_time for x in prepared.evidence.original_validation.rows)),
            latest_original_train_target=timestamp(p.original_latest_train_target),
            latest_retained_target=timestamp(max(x.target_time for x in retained_rows)),
            retained_membership_sha256=p.retained_membership_sha256,
            validation_membership_sha256=p.validation_membership_sha256,
            predicate="max(FinalTrain.target_time) <= min(Validation.feature_cutoff_time)",
            guard="ml.src.temporal_cv.assert_final_training_boundary", result="PASS",
            shared_algorithms=list(ALGORITHMS), shared_feature_sets=list(FEATURE_SETS))) }


def materialize_production(request, run_manifest, *, approval_evidence=None, provider=None, root=None, ledger=None, **inputs):
    """No production data I/O until the EXISTING execution verifier permits it."""
    decision = approval_provisioning.verify_production(request, run_manifest,
        evidence=approval_evidence, provider=provider, root=root, ledger=ledger)
    require(decision.execution_permitted, "Production materialization denied: "+decision.reason)
    raise ContractError("Production source/output I/O adapter is not provisioned; no fallback")


class SyntheticCohortWorkspace:
    """Parquet functional adapter for existing atomic publication primitives.

    Owned Temp only; production metadata references are refused here. No new
    authorization/provider framework or production destination override exists.
    """
    def __init__(self):
        self._workspace = publication.SyntheticWorkspace()
        self.root = self._workspace.root
        self._source_sha = file_bytes_sha(Path(__file__).read_bytes())

    def _guard(self):
        self._workspace._owned()
        require(self.root == self._workspace.root, "Workspace root changed")

    def _fixture(self, evidence):
        p = _plan(evidence)
        require(evidence.manifest_sha256 != metadata.MANIFEST_SHA256
                and p.plan_sha256 not in dict(publication.REAL_PLAN_REFERENCES).values(), "Real-data output is not authorized in synthetic workspace")
        return p

    def _read(self, path):
        with metadata._readonly_file(path, self._guard) as f:
            return f.read()

    def _verify(self, directory, prepared, final_run_id, expected_manifest=None):
        self._guard()
        require(directory.is_relative_to(self.root), "Output outside owned fixture")
        p = self._fixture(prepared.evidence)
        documents = _documents(prepared)
        with publication._directory_chain(directory):
            names = {x.name for x in directory.iterdir()}
            require(names == set(OUTPUT_NAMES) | ({MANIFEST_NAME} if expected_manifest is not None else set()), "Partial/extra output inventory")
            inventory = []
            for name in OUTPUT_NAMES:
                raw = self._read(directory/name)
                if name == "train.parquet":
                    reopened = pq.ParquetFile(pa.BufferReader(raw)).read(use_threads=False).combine_chunks()
                    require(same_values(prepared.table, reopened), "Parquet read-back schema/feature/target values mismatch")
                    rows = metadata._rows(reopened.select(list(metadata.METADATA_COLUMNS)), pa)
                    require(len(rows) == p.retained_count and membership_digest(rows) == p.retained_membership_sha256,
                            "Read-back retained cohort mismatch")
                    _boundary(rows, prepared.evidence.original_validation.rows)
                else:
                    require(raw == documents[name], "Source/excluded/boundary evidence mismatch")
                inventory.append(dict(path=name, sha256=file_bytes_sha(raw), size_bytes=len(raw)))
            inventory.sort(key=lambda x: x["path"])
            body = dict(schema_name="tlcn.final_train_materialization_manifest", schema_version=1,
                final_run_id=final_run_id, experiment_id=EXPERIMENT, horizon=p.contract.horizon, location=LOCATION,
                evidence_scope="SYNTHETIC_FUNCTIONAL_TEST_NOT_PRODUCTION_APPROVED",
                plan_only_sha256=p.plan_sha256, policy_sha256=p.policy.sha256,
                materializer_source_sha256=self._source_sha,
                adapter_evidence_sha256=prepared.evidence.sha256,
                input_table_binding_sha256=prepared.input_table_binding_sha256,
                retained_membership_sha256=p.retained_membership_sha256, excluded_membership_sha256=p.excluded_membership_sha256,
                validation_membership_sha256=p.validation_membership_sha256,
                original_rows=p.original_train_count, retained_rows=p.retained_count, excluded_rows=p.excluded_count,
                validation_rows=p.validation_count, column_order=prepared.table.column_names,
                schema_sha256=_schema_sha(prepared.table.schema),
                content_sha256=next(x["sha256"] for x in inventory if x["path"] == "train.parquet"),
                artifact_inventory=inventory, artifact_inventory_sha256=digest(inventory),
                materialization_status="MATERIALIZED_VERIFIED", publication_state="VERIFIED_FOR_PUBLICATION",
                checkpoint_committed=False, approved_for_final_training=False, preprocessing_states="NOT_CREATED",
                shared_algorithms=list(ALGORITHMS), shared_feature_sets=list(FEATURE_SETS))
            body["manifest_sha256"] = digest(body)
            if expected_manifest is not None:
                require(body == expected_manifest and self._read(directory/MANIFEST_NAME) == _json_bytes(body), "Manifest/read-back integrity mismatch")
        return body

    def materialize(self, source_files, evidence, *, final_run_id="synthetic_materializer_v1", inject=lambda point, path: None):
        self._guard()
        p = self._fixture(evidence)
        publication._run_id(final_run_id, synthetic=True)
        source = authenticate_train_bytes(source_files, evidence)
        prepared = prepare_effective_train(source, evidence)
        stage, destination, renamed = None, None, False
        try:
            with ExitStack() as stack:
                stack.enter_context(publication._directory_chain(self.root))
                parent = self.root
                for part in ("ml", "models", "final_runs", final_run_id, "cohorts"):
                    parent = parent/part
                    parent.mkdir(exist_ok=True)
                    stack.enter_context(publication._directory_handle(parent))
                publication.filesystem_contract(parent)
                destination = parent/f"horizon_{p.contract.horizon}h"
                require(not destination.exists(), "Existing destination; refuse overwrite")
                stage = parent/(".staging-"+uuid.uuid4().hex)
                stage.mkdir()
                with publication._directory_handle(stage):
                    inject("after_stage", stage)
                    self._workspace._write(stage/"train.parquet", _parquet_bytes(prepared.table))
                    inject("after_data", stage)
                    for name, raw in _documents(prepared).items():
                        self._workspace._write(stage/name, raw)
                    manifest = self._verify(stage, prepared, final_run_id)
                    self._workspace._write(stage/MANIFEST_NAME, _json_bytes(manifest))
                    self._verify(stage, prepared, final_run_id, manifest)
                    inject("after_verify", stage)
                inject("before_publish", stage)
                self._verify(stage, prepared, final_run_id, manifest)
                require(publication.filesystem_contract(stage)["volume_serial"] == publication.filesystem_contract(parent)["volume_serial"],
                        "Atomic publication requires same volume")
                if not publication._kernel().MoveFileExW(str(stage), str(destination), 8):
                    raise ContractError(f"No-replace atomic rename refused; winerror={publication.ctypes.get_last_error()}")
                renamed = True
                inject("after_publish_before_checkpoint", destination)
                self._verify(destination, prepared, final_run_id, manifest)
                return publication.PublicationReceipt("PUBLISHED_UNCOMMITTED", str(destination), str(stage),
                    manifest["manifest_sha256"], manifest["artifact_inventory_sha256"])
        except Exception as exc:
            state = "ORPHAN_OUTPUT" if renamed else "FAILED_VALIDATION" if isinstance(exc, ContractError) else "INTERRUPTED"
            raise publication.PublicationFailure(state, str(stage) if stage else None,
                str(destination) if destination else None, str(exc)) from exc

    def inspect(self, source_files, evidence, *, final_run_id="synthetic_materializer_v1"):
        self._guard()
        p = self._fixture(evidence)
        publication._run_id(final_run_id, synthetic=True)
        prepared = prepare_effective_train(authenticate_train_bytes(source_files, evidence), evidence)
        path = self.root/"ml/models/final_runs"/final_run_id/"cohorts"/f"horizon_{p.contract.horizon}h"
        body = publication._decode(self._read(path/MANIFEST_NAME))
        self._verify(path, prepared, final_run_id, body)
        return dict(status="ORPHAN_OUTPUT", manifest=body, checkpoint_committed=False, approved_for_final_training=False)

    def cleanup_fixture(self):
        self._workspace.cleanup_fixture()
