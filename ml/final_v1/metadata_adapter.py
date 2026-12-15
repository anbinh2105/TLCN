"""Read-only metadata authentication, followed by unchanged V1 pure planning.

Public entry points pin the published manifest SHA; callers cannot select a new
trust anchor. Manifest bytes are supplied by the authorized preflight, not read
implicitly here. Only explicitly listed development Parquet files are opened.
Authorization precedes filesystem inspection/open, including each handle read.

The private anchor seam exists for synthetic tests of the same authentication
mechanism. A fixture anchor is never accepted by the public production API.
No source-file authentication is inferred from caller counts or membership SHAs.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat

from .policy import (ContractError, EXPERIMENT, HISTORICAL_ITEMS, LOCATION,
                     FinalBoundaryPolicy, digest)
from .cohort import (CLOCK_V1, UNASSIGNED, BoundaryRow, CohortMetadata, FileIdentity,
                     FinalCohortContract, HistoricalReferences, SourceCohortIdentity,
                     membership_digest, validate_metadata, validate_plan)
from .authorization import (FinalPlanOnlyAuthorization, PlanningBindings, PLANNER_FILES,
                            PLANNER_SHA256, plan_authorized_metadata)


MANIFEST_SHA256 = dict(HISTORICAL_ITEMS)["split_manifest_sha256"]
AUTHORIZATION_SHA256 = "ede906d79f23ae307a1eebb38a07f2bac6340e2cac89fedc8b1881d5e36d1a37"
STEP_APPROVAL = "TLCN ML V1 STEP 9F.7d-B user approval"
METADATA_COLUMNS = (
    "location_id", "forecast_origin", "horizon_hours", "target_time",
    "feature_cutoff_time", "target_is_valid", "target_usable", "split", "experiment_id",
)
TIMES = ("forecast_origin", "target_time", "feature_cutoff_time")
HOUR_NS = 3_600_000_000_000


def require(condition, message):
    if not condition:
        raise ContractError(message)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate manifest JSON key")
        result[key] = value
    return result


def _manifest(raw, anchor):
    """Authenticate bytes BEFORE trusting paths/schema/counts contained in them."""
    require(type(raw) is bytes and hashlib.sha256(raw).hexdigest() == anchor,
            "Published source manifest checksum mismatch")
    try:
        m = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as exc:
        raise ContractError("Malformed source manifest") from exc
    require(type(m) is dict and type(m.get("schema_version")) is int and m["schema_version"] == 1
            and m.get("experiment_id") == EXPERIMENT and m.get("test_included") is False
            and m.get("validation_status") == "PASS" and m.get("split_assignment") == "target_time"
            and m.get("business_timezone") == "Asia/Ho_Chi_Minh"
            and m.get("timestamp_representation") == "business wall-clock columns in UTC Spark session",
            "Source manifest identity/clock/target-valid contract mismatch")
    require(m.get("feature_manifest_sha256") == dict(HISTORICAL_ITEMS)["feature_manifest_sha256"],
            "Source feature manifest binding mismatch")
    expected = {f"{EXPERIMENT}/{s}/horizon_{h}h" for s in ("train", "validation") for h in (1, 3, 6)}
    require(type(m.get("datasets")) is dict and set(m["datasets"]) == expected,
            "Exactly six original Train/Validation dataset identities required; no Test")
    require(type(m.get("columns")) is list and len(set(m["columns"])) == len(m["columns"])
            and set(METADATA_COLUMNS) <= set(m["columns"]), "Missing/duplicate source columns")
    require(type(m.get("feature_sets")) is dict
            and all(type(m["feature_sets"].get(f)) is list and len(m["feature_sets"][f]) == n
                    for f, n in (("minimal", 9), ("core", 19), ("extended", 26))),
            "Source feature set schema mismatch")
    outputs = m.get("output_sha256")
    require(type(outputs) is dict and bool(outputs), "Missing authenticated source-file roster")
    for name, sha in outputs.items():
        p = PurePosixPath(name)
        require(p.as_posix() == name and not p.is_absolute() and ".." not in p.parts
                and "\\" not in name and ":" not in name and p.parent.as_posix() in expected,
                "Source roster path outside development splits")
        require(type(sha) is str and len(sha) == 64
                and all(x in "0123456789abcdef" for x in sha), "Invalid source-file checksum")
    for name, info in m["datasets"].items():
        _, split, hname = name.split("/")
        h = int(hname[len("horizon_"):-1])
        interval = (["2021-01-01 00:00:00", "2024-01-01 00:00:00"] if split == "train"
                    else ["2024-01-01 00:00:00", "2025-01-01 00:00:00"])
        require(info.get("split") == split and type(info.get("horizon_hours")) is int
                and info["horizon_hours"] == h and info.get("interval") == interval
                and type(info.get("rows")) is int and info["rows"] > 0,
                "Source split/horizon/interval/count mismatch")
        require(any(PurePosixPath(p).parent.as_posix() == name and p.endswith(".parquet")
                    for p in outputs), "Missing Parquet in authenticated roster")
    return m


def published_roster(manifest_raw, horizon):
    """Pure extraction from the PINNED manifest; never enumerates data files."""
    require(type(horizon) is int and horizon in (1, 3, 6), "Unsupported horizon")
    m = _manifest(manifest_raw, MANIFEST_SHA256)
    return _roster(m, horizon)


def _roster(m, horizon):
    return tuple(sorted("ml/data/splits/" + name for name in m["output_sha256"]
                        if PurePosixPath(name).parent.as_posix()
                        in {f"{EXPERIMENT}/{s}/horizon_{horizon}h" for s in ("train", "validation")}
                        and name.endswith(".parquet")))


@contextmanager
def _readonly_file(path, authorize):
    """Open without following links; protect ancestors while a file is in use.

    Windows directory handles deny deletion/rename, file handle also denies
    writes. All handles use OPEN_REPARSE_POINT and reject reparse attributes.
    POSIX uses descriptor-relative O_NOFOLLOW traversal, never follows a link.
    """
    authorize()
    require(path.is_absolute(), "Explicit absolute project path required")
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes as w
        import msvcrt
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
        create.restype = w.HANDLE
        close = kernel.CloseHandle
        close.argtypes = [w.HANDLE]
        class Info(ctypes.Structure):
            _fields_ = [("attributes", w.DWORD), ("creation", w.FILETIME),
                        ("access", w.FILETIME), ("write", w.FILETIME),
                        ("volume", w.DWORD), ("size_high", w.DWORD), ("size_low", w.DWORD),
                        ("links", w.DWORD), ("index_high", w.DWORD), ("index_low", w.DWORD)]
        info_for = kernel.GetFileInformationByHandle
        info_for.argtypes = [w.HANDLE, ctypes.POINTER(Info)]
        with ExitStack() as stack:
            for item in (*reversed(path.parents), path):
                authorize()
                is_file = item == path
                handle = create(str(item), 0x80000000 if is_file else 0x80,
                                1 if is_file else 3, None, 3, 0x00200000 | 0x02000000, None)
                if handle == ctypes.c_void_p(-1).value:
                    raise ContractError(f"Read-only handle refused: {item.name}; winerror={ctypes.get_last_error()}")
                info = Info()
                if not info_for(handle, ctypes.byref(info)):
                    close(handle)
                    raise ContractError("Cannot inspect authenticated file handle")
                if info.attributes & 0x400 or bool(info.attributes & 0x10) == is_file:
                    close(handle)
                    raise ContractError("Symlink/junction/reparse point or wrong path kind prohibited")
                if is_file:
                    try:
                        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
                    except Exception:
                        close(handle)
                        raise
                    stream = stack.enter_context(os.fdopen(fd, "rb"))
                else:
                    stack.callback(close, handle)
            yield stream
    else:
        require(hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd,
                "Safe descriptor-relative read is unsupported")
        with ExitStack() as stack:
            authorize()
            fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, fd)
            for component in path.parts[1:-1]:
                authorize()
                fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                stack.callback(os.close, fd)
            authorize()
            leaf = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
            stream = stack.enter_context(os.fdopen(leaf, "rb"))
            require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "Source must be a regular file")
            yield stream


def _schema(footer, m, pa):
    schema = footer.schema_arrow
    require(schema.names == m["columns"], "Parquet schema columns/order mismatch")
    for name in TIMES:
        typ = schema.field(name).type
        require(pa.types.is_timestamp(typ) and typ.unit == "ns" and typ.tz is None,
                "Require timezone-naive timestamp[ns], without conversion/truncation")
        require(footer.schema.column(footer.schema.names.index(name)).physical_type == "INT96",
                "Published physical timestamp representation must be INT96")
    for name in ("target_is_valid", "target_usable"):
        require(pa.types.is_boolean(schema.field(name).type), "Invalid target flag schema")
    for name in ("location_id", "split", "experiment_id"):
        require(pa.types.is_string(schema.field(name).type), "Invalid string key schema")
    require(pa.types.is_integer(schema.field("horizon_hours").type), "Invalid horizon schema")
    for name in m["feature_sets"]["extended"] + ["target_water_level"]:
        typ = schema.field(name).type
        require(pa.types.is_floating(typ) or pa.types.is_integer(typ), "Non-numeric feature/target footer type")
    for name in schema.names:
        typ = schema.field(name).type
        if name.endswith("_source_date"):
            require(pa.types.is_date(typ), "Invalid discharge source-date schema")
        if name.endswith("_provenance"):
            if "_roll_" in name:
                require(pa.types.is_list(typ), "Invalid rolling provenance schema")
                typ = typ.value_type
            required = {"source_time", "quality_flag", "is_recovered", "recovery_method", "present", "usable", "value_valid"}
            require(pa.types.is_struct(typ) and required <= set(typ.names), "Invalid provenance struct schema")
            require(pa.types.is_timestamp(typ.field("source_time").type), "Invalid provenance time schema")
            for flag in ("is_recovered", "present", "usable", "value_valid"):
                require(pa.types.is_boolean(typ.field(flag).type), "Invalid provenance flag schema")
    return digest(dict(fields=[dict(name=f.name, type=str(f.type), nullable=f.nullable) for f in schema]))


def _file_hash(stream, authorize):
    authorize()
    stream.seek(0)
    value = hashlib.sha256()
    while True:
        authorize()
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        value.update(chunk)
    return value.hexdigest()


def _rows(table, pa):
    require(tuple(table.column_names) == METADATA_COLUMNS, "Metadata projection changed")
    values = {name: table[name].to_pylist() for name in METADATA_COLUMNS if name not in TIMES}
    epoch = datetime(1970, 1, 1)
    for name in TIMES:
        ns = table[name].cast(pa.int64()).to_pylist()
        require(all(type(x) is int and x % HOUR_NS == 0 for x in ns),
                "Null/non-hourly timestamp; no rounding or timezone conversion permitted")
        values[name] = [epoch + timedelta(hours=x // HOUR_NS) for x in ns]
    rows = tuple(BoundaryRow(**{name: values[name][i] for name in METADATA_COLUMNS})
                 for i in range(table.num_rows))
    origins = [x.forecast_origin for x in rows]
    require(origins == sorted(origins), "Source file temporal ordering violation")
    return rows


@dataclass(frozen=True)
class MetadataPlanResult:
    authorized_plan: object
    original_train: CohortMetadata
    original_validation: CohortMetadata
    manifest_sha256: str
    file_evidence: tuple
    projected_columns: tuple = METADATA_COLUMNS

    def evidence_payload(self):
        return dict(schema_name="tlcn.authenticated_metadata_plan_only", schema_version=1,
                    manifest_sha256=self.manifest_sha256, files=[dict(x) for x in self.file_evidence],
                    projected_columns=list(self.projected_columns),
                    filtering="published_target_valid_cohort_all_flags_true_no_additional_filter",
                    train_source=self.original_train.identity.payload(),
                    validation_source=self.original_validation.identity.payload(),
                    authorized_plan_sha256=self.authorized_plan.sha256,
                    materialized=False, effective_content="NOT_MATERIALIZED")

    @property
    def sha256(self):
        return digest(self.evidence_payload())


def plan_metadata(project_root, *, manifest_raw, file_roster, horizon, authorization,
                  authorization_sha256, bindings, policy, approval_reference):
    """Production entry: exact pinned manifest; no caller-selected trust hash."""
    return _plan_with_anchor(project_root, manifest_raw=manifest_raw, anchor=MANIFEST_SHA256,
                             file_roster=file_roster, horizon=horizon, authorization=authorization,
                             authorization_sha256=authorization_sha256, bindings=bindings, policy=policy,
                             approval_reference=approval_reference)


def _plan_with_anchor(project_root, *, manifest_raw, anchor, file_roster, horizon, authorization,
                      authorization_sha256, bindings, policy, approval_reference,
                      _open=_readonly_file):
    """Shared mechanism; fixture anchors/test streams are private test inputs."""
    require(approval_reference == STEP_APPROVAL, "Separate STEP 9F.7d-B metadata approval required")
    require(type(authorization) is FinalPlanOnlyAuthorization, "Authorization required before I/O")
    require(authorization_sha256 == AUTHORIZATION_SHA256, "Pinned authorization digest mismatch")
    authorization.authorize("plan_only", expected_sha256=authorization_sha256, bindings=bindings,
                            policy=policy, horizon=horizon, location=LOCATION)
    require(type(file_roster) is tuple and bool(file_roster) and all(type(p) is str for p in file_roster),
            "Explicit immutable Train/Validation roster required")
    require(len(set(file_roster)) == len(file_roster), "Duplicate source-file roster entry")
    # Authorize ALL supplied paths before any stat, traversal, open or Parquet read.
    for relative in file_roster:
        parts = PurePosixPath(relative).parts
        split = parts[4] if len(parts) == 7 else None
        authorization.authorize("metadata_read", expected_sha256=authorization_sha256, bindings=bindings,
                                policy=policy, horizon=horizon, location=LOCATION, split=split, path=relative)
    m = _manifest(manifest_raw, anchor)
    require(tuple(sorted(file_roster)) == _roster(m, horizon), "Unauthenticated/missing/extra file roster")
    root = Path(project_root)
    require(root.is_absolute() and ".." not in root.parts, "Canonical absolute project root required")
    import pyarrow as pa
    import pyarrow.parquet as pq
    all_rows = {"train": [], "validation": []}
    files = {"train": [], "validation": []}
    evidence = []
    for relative in sorted(file_roster):
        split = PurePosixPath(relative).parts[4]
        def allow(relative=relative, split=split):
            authorization.authorize("metadata_read", expected_sha256=authorization_sha256, bindings=bindings,
                                    policy=policy, horizon=horizon, location=LOCATION, split=split, path=relative)
        expected_sha = m["output_sha256"][relative[len("ml/data/splits/"):]]
        with _open(root / relative, allow) as stream:
            allow()
            observed = _file_hash(stream, allow)
            require(observed == expected_sha, "Source-file checksum mismatch; no projection/planning allowed")
            allow()
            stream.seek(0)
            footer = pq.ParquetFile(stream)
            schema_sha = _schema(footer, m, pa)
            allow()
            table = footer.read(columns=list(METADATA_COLUMNS), use_threads=False)
            require(table.num_rows == footer.metadata.num_rows, "Projected/footer row count mismatch")
            file_rows = _rows(table, pa)
            require(_file_hash(stream, allow) == observed, "Source changed during metadata read")
            all_rows[split].extend(file_rows)
            files[split].append(FileIdentity(relative, observed))
            evidence.append(tuple(sorted(dict(path=relative, sha256=observed,
                                             rows=len(file_rows), schema_sha256=schema_sha).items())))
    metadata = {}
    for split in ("train", "validation"):
        original = tuple(all_rows[split])
        expected = m["datasets"][f"{EXPERIMENT}/{split}/horizon_{horizon}h"]["rows"]
        require(len(original) == expected, "Original cohort count mismatch; missing/already-purged input")
        identity = SourceCohortIdentity(split, horizon, expected, membership_digest(original),
                                        MANIFEST_SHA256, tuple(files[split]), "")
        identity = replace(identity, source_binding_sha256=digest(identity.binding_payload()))
        metadata[split] = CohortMetadata(identity, original, CLOCK_V1)
    c = FinalCohortContract(EXPERIMENT, UNASSIGNED, horizon, (LOCATION,),
                            HistoricalReferences(HISTORICAL_ITEMS), policy.policy_id, policy.policy_version,
                            policy.sha256, policy.approval_reference, CLOCK_V1,
                            metadata["train"].identity, metadata["validation"].identity,
                            tuple(FileIdentity(*x) for x in PLANNER_FILES), PLANNER_SHA256)
    # Validate authenticated row identities/flags/alignment BEFORE the planner.
    c.validate(policy)
    for split in ("train", "validation"):
        validate_metadata(metadata[split], getattr(c, split), c)
    result = plan_authorized_metadata(authorization, c, metadata["train"], metadata["validation"],
                                      expected_sha256=authorization_sha256, bindings=bindings, policy=policy)
    validate_plan(result.plan)
    return MetadataPlanResult(result, metadata["train"], metadata["validation"], anchor, tuple(evidence))
