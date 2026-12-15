"""Final cohort manifest and Windows no-clobber publication CONTRACT V1.

STEP 9F.7e permits implementation and SYNTHETIC tests, not real publication.
publish_final_cohort() therefore delegates to the unchanged authorization and
fails BEFORE I/O. The executable rehearsal is restricted to owned synthetic
Temp workspaces and non-trainable JSON metadata, never production paths/data.

One same-volume NTFS MoveFileExW(flags=MOVEFILE_WRITE_THROUGH) publishes the
verified directory. REPLACE_EXISTING and COPY_ALLOWED are never set. No SQLite
transaction is involved. File fsync and read-back are required, but power-loss
durability of directory metadata is NOT claimed. A published directory alone
is not terminal SUCCESS, execution approval, or a checkpoint commit.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, replace
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import uuid

from .policy import (EXPERIMENT, HISTORICAL_ITEMS, LOCATION, ContractError,
                     FinalBoundaryPolicy, canonical_json, digest)
from .cohort import (CLOCK_V1, FileIdentity, membership_digest, timestamp,
                     validate_metadata, validate_plan)
from .authorization import (AUTHORIZATION_ID, APPROVAL_REFERENCE as AUTH_APPROVAL,
                            PLANNER_FILES, PLANNER_SHA256, POLICY_SHA256,
                            FinalPlanOnlyAuthorization, validate_authorized_plan)
from .metadata_adapter import (MetadataPlanResult, METADATA_COLUMNS, MANIFEST_SHA256,
                               AUTHORIZATION_SHA256, _readonly_file)


SCHEMA = "tlcn.final_cohort_manifest"
STEP_APPROVAL = "TLCN ML V1 STEP 9F.7e implementation and synthetic tests only"
ADAPTER_SHA256 = "03fd5c7490df324f167f601c4cbd7ddfcfc412687fa05903553e918c8e663a7a"
AUTH_SOURCE_SHA256 = "ef0ddeeff55362b13ce03b57e7c42c7c375888ce0665d39600626208c7a5d84e"
REAL_PLAN_REFERENCES = (
    (1, "826ba4b68eff8a6eb29c43b4b123eea0883e37fe7398910e4facb73ccec9484f"),
    (3, "feb342523f491a9d3a66cda0f5aad23b3bcadda1ebfdf2c695686d506c193900"),
    (6, "39abb2a2d1db97c032e938f9fd19b73a70c45732b6ea60f95088fa6f6c07582d"),
)
SYNTHETIC = "SYNTHETIC_FIXTURE_NOT_PRODUCTION_APPROVED"
REAL_REFERENCE = "AUTHENTICATED_PLAN_ONLY_REFERENCE"
CONTENT_NAME = "cohort.synthetic.json"
INTENT_NAME = "intent.json"
MANIFEST_NAME = "cohort_manifest.json"
_CONTENT_TOKEN = object()
_WORKSPACE_TOKEN = object()


def require(condition, message):
    if not condition:
        raise ContractError(message)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None, "Invalid checksum")


def _run_id(value, synthetic):
    require(type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value)
            and value.startswith("synthetic_" if synthetic else "final_v1_")
            and value not in ("tabular_cv_v1", "UNASSIGNED"), "Separate valid Final run ID required")


def _implementation(files):
    require(type(files) is tuple and all(type(f) is FileIdentity for f in files), "Implementation roster required")
    pinned = dict(PLANNER_FILES) | {"ml/final_v1/authorization.py": AUTH_SOURCE_SHA256,
                                  "ml/final_v1/metadata_adapter.py": ADAPTER_SHA256}
    require(len(files) == 5 and len({f.path for f in files}) == 5
            and {f.path for f in files} == set(pinned) | {"ml/final_v1/cohort_publication.py"},
            "Final publication implementation roster mismatch")
    for f in files:
        f.validate()
        if f.path in pinned:
            require(f.sha256 == pinned[f.path], "Protected Final implementation identity mismatch")
    return digest(dict(schema_name="tlcn.final_implementation", schema_version=1,
                       files=[f.payload() for f in sorted(files, key=lambda x: x.path)]))


def _evidence(e, bindings, kind):
    require(type(e) is MetadataPlanResult, "Authenticated metadata evidence required")
    validate_authorized_plan(e.authorized_plan, expected_sha256=AUTHORIZATION_SHA256, bindings=bindings)
    p = e.authorized_plan.plan
    validate_plan(p)
    require(e.projected_columns == METADATA_COLUMNS, "Metadata projection binding mismatch")
    for split, metadata in (("train", e.original_train), ("validation", e.original_validation)):
        validate_metadata(metadata, getattr(p.contract, split), p.contract)
    require(membership_digest(e.original_train.rows) == p.original_membership_sha256
            and membership_digest(e.original_validation.rows) == p.validation_membership_sha256,
            "Original membership binding mismatch")
    expected = {f.path: f.sha256 for identity in (p.contract.train, p.contract.validation)
                for f in identity.source_files}
    require(type(e.file_evidence) is tuple and len(e.file_evidence) == len(expected), "Source inventory missing/duplicate")
    observed = {}
    counts = {"train": 0, "validation": 0}
    for item in e.file_evidence:
        require(type(item) is tuple, "Immutable source inventory required")
        info = dict(item)
        require(len(info) == len(item) and set(info) == {"path", "sha256", "rows", "schema_sha256"},
                "Invalid source inventory schema")
        name = info["path"]
        require(name in expected and name not in observed and info["sha256"] == expected[name],
                "Source-file roster/checksum binding mismatch")
        _sha(info["schema_sha256"])
        require(type(info["rows"]) is int and info["rows"] >= 0, "Invalid source-file row count")
        counts[PurePosixPath(name).parts[4]] += info["rows"]
        observed[name] = info
    require(counts == {"train": p.original_train_count, "validation": p.validation_count},
            "Source inventory count mismatch")
    _sha(e.manifest_sha256)
    if kind == REAL_REFERENCE:
        require(e.manifest_sha256 == MANIFEST_SHA256
                and p.plan_sha256 == dict(REAL_PLAN_REFERENCES)[p.contract.horizon],
                "Authenticated PLAN_ONLY reference mismatch")
    else:
        require(kind == SYNTHETIC and e.manifest_sha256 != MANIFEST_SHA256
                and p.plan_sha256 not in dict(REAL_PLAN_REFERENCES).values(),
                "Synthetic rehearsal cannot relabel production evidence")
    return p


@dataclass(frozen=True)
class Artifact:
    path: str
    sha256: str
    size_bytes: int

    def payload(self):
        require(self.path in (INTENT_NAME, CONTENT_NAME), "Artifact outside approved flat inventory")
        _sha(self.sha256)
        require(type(self.size_bytes) is int and self.size_bytes > 0, "Invalid artifact size")
        return dict(path=self.path, sha256=self.sha256, size_bytes=self.size_bytes)


def inventory_sha(artifacts):
    require(type(artifacts) is tuple and all(type(x) is Artifact for x in artifacts), "Immutable artifact inventory required")
    require(len({x.path for x in artifacts}) == len(artifacts), "Duplicate artifact path")
    return digest(dict(schema_name="tlcn.final_artifact_inventory", schema_version=1,
                       files=[x.payload() for x in sorted(artifacts, key=lambda x: x.path)],
                       excludes_self_describing_manifest=True))


@dataclass(frozen=True)
class VerifiedSyntheticContent:
    artifacts: tuple
    retained_membership_sha256: str
    retained_rows: int
    plan_sha256: str
    _token: object


@dataclass(frozen=True)
class FinalCohortManifest:
    evidence: MetadataPlanResult
    bindings: object
    final_run_id: str
    implementation_files: tuple
    evidence_kind: str
    plan_sha256: str
    approval_reference: str = STEP_APPROVAL
    content: VerifiedSyntheticContent | None = None
    schema_name: str = SCHEMA
    schema_version: int = 1

    def validate(self):
        require(type(self) is FinalCohortManifest and self.schema_name == SCHEMA
                and type(self.schema_version) is int and self.schema_version == 1, "Manifest schema/version mismatch")
        require(self.approval_reference == STEP_APPROVAL, "Implementation approval reference mismatch")
        p = _evidence(self.evidence, self.bindings, self.evidence_kind)
        _run_id(self.final_run_id, self.evidence_kind == SYNTHETIC)
        _implementation(self.implementation_files)
        require(self.plan_sha256 == p.plan_sha256, "PLAN_ONLY digest mismatch")
        if self.content is not None:
            c = self.content
            require(self.evidence_kind == SYNTHETIC and type(c) is VerifiedSyntheticContent
                    and c._token is _CONTENT_TOKEN, "Materialized content requires actual read-back evidence; no production authority")
            require(c.plan_sha256 == p.plan_sha256 and c.retained_rows == p.retained_count
                    and c.retained_membership_sha256 == p.retained_membership_sha256,
                    "Content membership/count/source binding mismatch")
            require({x.path for x in c.artifacts} == {INTENT_NAME, CONTENT_NAME}, "Partial materialized inventory")
            inventory_sha(c.artifacts)
            expected = {name: Artifact(name, sha_bytes(raw), len(raw)) for name, raw in (
                (INTENT_NAME, _intent_bytes(self)), (CONTENT_NAME, _content_bytes(self)))}
            require({x.path: x for x in c.artifacts} == expected,
                    "Fabricated/tampered content checksum or artifact inventory")

    def payload(self, *, include_checksum=True):
        self.validate()
        p = self.evidence.authorized_plan.plan
        c = self.content
        adapter_evidence = self.evidence.evidence_payload()
        adapter_evidence["files"] = sorted(adapter_evidence["files"], key=lambda x: x["path"])
        body = dict(
            schema_name=self.schema_name, schema_version=self.schema_version,
            experiment_id=EXPERIMENT, final_run_id=self.final_run_id,
            horizon=p.contract.horizon, location_scope=[LOCATION], evidence_kind=self.evidence_kind,
            historical=dict(HISTORICAL_ITEMS),
            source_files=sorted((dict(x) for x in self.evidence.file_evidence), key=lambda x: x["path"]),
            original_train_source=p.contract.train.payload(), original_validation_source=p.contract.validation.payload(),
            final_only=dict(policy_id=p.policy.policy_id, policy_version=p.policy.policy_version,
                            policy_sha256=POLICY_SHA256, planner_sha256=PLANNER_SHA256,
                            authorization_id=AUTHORIZATION_ID, authorization_reference=AUTH_APPROVAL,
                            authorization_sha256=AUTHORIZATION_SHA256, metadata_adapter_sha256=ADAPTER_SHA256,
                            final_implementation_files=[x.payload() for x in sorted(self.implementation_files, key=lambda x: x.path)],
                            final_implementation_sha256=_implementation(self.implementation_files),
                            plan_only_sha256=self.plan_sha256,
                            adapter_evidence_sha256=digest(adapter_evidence),
                            approval_reference=self.approval_reference),
            cohort=dict(original_train=p.original_train_count, effective_train=p.retained_count,
                        excluded=p.excluded_count, validation=p.validation_count,
                        original_membership_sha256=p.original_membership_sha256,
                        retained_membership_sha256=p.retained_membership_sha256,
                        excluded_membership_sha256=p.excluded_membership_sha256,
                        validation_membership_sha256=p.validation_membership_sha256,
                        excluded_inventory=[x.payload() for x in p.excluded_membership],
                        content_sha256=(next(x.sha256 for x in c.artifacts if x.path == CONTENT_NAME) if c else None)),
            boundary=dict(earliest_validation_cutoff=timestamp(p.earliest_validation_cutoff),
                          original_latest_train_target=timestamp(p.original_latest_train_target),
                          latest_retained_train_target=timestamp(p.effective_latest_train_target),
                          predicate="max(retained.target_time) <= min(validation.feature_cutoff_time)",
                          verification="PASS_ON_METADATA" if c is None else "PASS_ON_SYNTHETIC_READBACK"),
            clock=CLOCK_V1.payload(),
            lifecycle=dict(materialization="NOT_MATERIALIZED" if c is None else "MATERIALIZED_VERIFIED",
                           publication="NOT_PUBLISHED" if c is None else "VERIFIED_FOR_PUBLICATION",
                           content_verification="UNAVAILABLE" if c is None else "SYNTHETIC_READBACK_VERIFIED",
                           approval_scope="IMPLEMENTATION_AND_SYNTHETIC_TESTS_ONLY",
                           approved_for_final_training=False, checkpoint_committed=False),
            artifact_inventory=[] if c is None else [x.payload() for x in sorted(c.artifacts, key=lambda x: x.path)],
            artifact_inventory_sha256=None if c is None else inventory_sha(c.artifacts),
            content_format=None if c is None else "SYNTHETIC_JSON_METADATA_NOT_TRAINABLE",
            canonicalization="utf8_sorted_compact_ascii_no_nan_v1", checksum_algorithm="sha256",
        )
        if include_checksum:
            body["manifest_sha256"] = digest(body)
        return body

    @property
    def sha256(self):
        return digest(self.payload(include_checksum=False))

    def canonical_bytes(self):
        return canonical_json(self.payload()).encode("utf-8")


def build_plan_manifest(evidence, *, bindings, final_run_id, implementation_files, evidence_kind):
    """Pure; real reference checks do not grant materialization/publication."""
    require(type(evidence) is MetadataPlanResult, "Metadata evidence required")
    manifest = FinalCohortManifest(evidence, bindings, final_run_id, implementation_files,
                                   evidence_kind, evidence.authorized_plan.plan.plan_sha256)
    manifest.validate()
    return manifest


def _intent_bytes(manifest):
    return canonical_json(dict(schema_name="tlcn.synthetic_cohort_intent", schema_version=1,
                               scope=SYNTHETIC, final_run_id=manifest.final_run_id,
                               plan_sha256=manifest.plan_sha256,
                               plan_manifest_sha256=replace(manifest, content=None).sha256)).encode("utf-8")


def _content_bytes(manifest):
    p = manifest.evidence.authorized_plan.plan
    return canonical_json(dict(schema_name="tlcn.synthetic_metadata_content", schema_version=1,
                               scope=SYNTHETIC, plan_sha256=p.plan_sha256,
                               retained_rows=[x.payload() for x in p.retained_membership])).encode("utf-8")


def _decode(raw):
    def unique(pairs):
        d = {}
        for k, v in pairs:
            require(k not in d, "Duplicate serialized key")
            d[k] = v
        return d
    require(type(raw) is bytes, "Canonical UTF-8 bytes required")
    try:
        value = json.loads(raw, object_pairs_hook=unique,
                           parse_constant=lambda x: (_ for _ in ()).throw(ContractError("Nonfinite JSON")))
    except (ValueError, UnicodeError) as exc:
        raise ContractError("Malformed JSON") from exc
    require(type(value) is dict and canonical_json(value).encode("utf-8") == raw,
            "Non-canonical serialized object")
    return value


def validate_manifest_bytes(raw, *, expected):
    expected.validate()
    value = _decode(raw)
    checksum = value.pop("manifest_sha256", None)
    require(checksum == digest(value), "Manifest checksum mismatch")
    require(canonical_json(value) == canonical_json(expected.payload(include_checksum=False)),
            "Manifest semantic/provenance/content mismatch")


def advance_lifecycle(state, event):
    """Schema state machine only; transitions are NOT execution permissions."""
    require(type(state) is str and type(event) is str, "Explicit lifecycle state/event required")
    moves = {
        ("PLAN_ONLY", "stage"): "STAGED",
        ("STAGED", "verify"): "VERIFIED",
        ("STAGED", "validation_failure"): "FAILED_VALIDATION",
        ("VERIFIED", "atomic_publish"): "PUBLISHED_UNCOMMITTED",
        ("PUBLISHED_UNCOMMITTED", "checkpoint_commit"): "PUBLISHED",
        ("STAGED", "crash"): "INTERRUPTED",
        ("VERIFIED", "crash"): "INTERRUPTED",
        ("PUBLISHED_UNCOMMITTED", "crash"): "ORPHAN_OUTPUT",
    }
    require((state, event) in moves, "Unsupported lifecycle transition; separate recovery/execution approval required")
    return moves[state, event]


def publish_final_cohort(*, authorization, expected_sha256, bindings, policy, horizon, location, **kwargs):
    """Refuses production publication BEFORE touching paths/content.

    No current authorization permits this action. A future separately approved
    production authorization/materializer/checkpoint integration is required.
    Never dispatches to the synthetic rehearsal, even if its paths are supplied.
    """
    require(type(authorization) is FinalPlanOnlyAuthorization, "Publication authorization required")
    authorization.authorize("artifact_publication", expected_sha256=expected_sha256, bindings=bindings,
                            policy=policy, horizon=horizon, location=location)
    raise ContractError("Production publication is not implemented or authorized")


def _kernel():
    require(os.name == "nt", "Atomic publication is UNVERIFIED on this platform; fail-closed")
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    k.CreateFileW.restype = w.HANDLE
    k.CloseHandle.argtypes = [w.HANDLE]
    k.GetFileInformationByHandle.argtypes = [w.HANDLE, w.LPVOID]
    k.MoveFileExW.argtypes = [w.LPCWSTR, w.LPCWSTR, w.DWORD]
    k.GetDriveTypeW.argtypes = [w.LPCWSTR]
    k.GetVolumeInformationW.argtypes = [w.LPCWSTR, w.LPWSTR, w.DWORD, ctypes.POINTER(w.DWORD),
                                      ctypes.POINTER(w.DWORD), ctypes.POINTER(w.DWORD), w.LPWSTR, w.DWORD]
    return k


@contextmanager
def _directory_handle(path):
    k = _kernel()
    h = k.CreateFileW(str(path), 0x80, 3, None, 3, 0x00200000 | 0x02000000, None)
    require(h != ctypes.c_void_p(-1).value, f"Cannot lock directory without reparse traversal: {path.name}")
    try:
        info = ctypes.create_string_buffer(52)
        require(k.GetFileInformationByHandle(h, info), "Directory handle inspection failed")
        attributes = int.from_bytes(info.raw[:4], "little")
        require(attributes & 0x10 and not attributes & 0x400, "Directory symlink/junction/reparse point prohibited")
        yield
    finally:
        k.CloseHandle(h)


@contextmanager
def _directory_chain(path):
    require(path.is_absolute() and ".." not in path.parts, "Canonical absolute directory required")
    with ExitStack() as stack:
        for p in (*reversed(path.parents), path):
            stack.enter_context(_directory_handle(p))
        yield


def filesystem_contract(path):
    """Read-only runtime gate: fixed local NTFS; no copy fallback or UNC."""
    from ctypes import wintypes as w
    k = _kernel()
    require(path.is_absolute() and path.drive and not str(path).startswith("\\\\"), "Local volume required")
    anchor = path.anchor
    fs = ctypes.create_unicode_buffer(32)
    serial, maximum, flags = w.DWORD(), w.DWORD(), w.DWORD()
    require(k.GetDriveTypeW(anchor) == 3, "Only fixed local volumes supported")
    require(k.GetVolumeInformationW(anchor, None, 0, ctypes.byref(serial), ctypes.byref(maximum),
                                    ctypes.byref(flags), fs, len(fs)), "Cannot verify filesystem")
    require(fs.value == "NTFS", "No-clobber atomic directory rename UNVERIFIED for this filesystem")
    return dict(filesystem=fs.value, volume_serial=serial.value, move_flags=8,
                replace_existing=False, copy_allowed=False,
                directory_power_loss_durability="UNVERIFIED")


class PublicationFailure(ContractError):
    def __init__(self, state, staging, destination, cause):
        super().__init__(f"{state}: {cause}; evidence preserved")
        self.state, self.staging, self.destination = state, staging, destination


@dataclass(frozen=True)
class PublicationReceipt:
    status: str
    destination: str
    staging: str
    manifest_sha256: str
    artifact_inventory_sha256: str
    fixture_only: bool = True
    checkpoint_committed: bool = False
    approved_for_final_training: bool = False


class SyntheticWorkspace:
    """Owned, uniquely allocated Temp sandbox; cannot publish real evidence.

    Evidence is retained on every rehearsal failure until explicit fixture
    cleanup by the owner. No destructor, automatic retry or recovery exists.
    """
    def __init__(self):
        _kernel()  # Unsupported platforms fail before allocating a fixture.
        require(not Path(tempfile.gettempdir()).absolute().is_relative_to(Path("D:/TLCN")),
                "Synthetic Temp root must be outside project before allocation")
        self.root = Path(tempfile.mkdtemp(prefix="tlcn_cohort_publication_synthetic_")).absolute()
        self._root = self.root
        self._token = _WORKSPACE_TOKEN
        self._nonce = uuid.uuid4().hex
        self._marker = canonical_json(dict(scope=SYNTHETIC, nonce=self._nonce)).encode("utf-8")
        self._cleaned = False
        self._guard()
        with _directory_chain(self.root):
            self._write(self.root/"synthetic-owner.json", self._marker)

    def _guard(self):
        require(self._token is _WORKSPACE_TOKEN and not self._cleaned and self.root == self._root,
                "Owned active synthetic workspace required")
        temp = Path(tempfile.gettempdir()).absolute()
        require(self.root.parent == temp and self.root.name.startswith("tlcn_cohort_publication_synthetic_")
                and not self.root.is_relative_to(Path("D:/TLCN")), "Synthetic writes must stay outside project in owned Temp")

    def _owned(self):
        self._guard()
        with _readonly_file(self.root/"synthetic-owner.json", self._guard) as f:
            require(f.read() == self._marker, "Synthetic workspace ownership mismatch")

    def _write(self, path, raw):
        self._guard()
        require(path.is_relative_to(self.root) and type(raw) is bytes, "Write outside owned synthetic fixture")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())

    @contextmanager
    def _parent(self, manifest):
        self._owned()
        manifest.validate()
        require(manifest.evidence_kind == SYNTHETIC, "Production evidence forbidden in synthetic publisher")
        with ExitStack() as stack:
            stack.enter_context(_directory_chain(self.root))
            p = self.root
            for part in ("final_only", EXPERIMENT, manifest.final_run_id):
                p = p/part
                p.mkdir(exist_ok=True)
                stack.enter_context(_directory_handle(p))
            filesystem_contract(p)
            yield p

    def _intent(self, manifest):
        return _intent_bytes(manifest)

    def _content_bytes(self, manifest):
        return _content_bytes(manifest)

    def _verify(self, directory, plan_manifest, *, with_manifest):
        self._owned()
        require(directory.is_relative_to(self.root), "Read outside owned fixture")
        p = plan_manifest.evidence.authorized_plan.plan
        artifacts = []
        with _directory_chain(directory):
            expected_names = {INTENT_NAME, CONTENT_NAME} | ({MANIFEST_NAME} if with_manifest else set())
            require({x.name for x in directory.iterdir()} == expected_names, "Partial/extra staging inventory")
            for name, expected in ((INTENT_NAME, self._intent(plan_manifest)),
                                   (CONTENT_NAME, self._content_bytes(plan_manifest))):
                with _readonly_file(directory/name, self._guard) as f:
                    raw = f.read()
                require(raw == expected, "Content/schema/count/membership/source checksum mismatch")
                _decode(raw)
                artifacts.append(Artifact(name, sha_bytes(raw), len(raw)))
            verified = VerifiedSyntheticContent(tuple(artifacts), p.retained_membership_sha256,
                                                 p.retained_count, p.plan_sha256, _CONTENT_TOKEN)
            materialized = replace(plan_manifest, content=verified)
            materialized.validate()
            if with_manifest:
                with _readonly_file(directory/MANIFEST_NAME, self._guard) as f:
                    validate_manifest_bytes(f.read(), expected=materialized)
        return materialized

    def publish(self, manifest, *, inject=lambda stage, path: None):
        """SYNTHETIC ONLY. No destination parameter, production fallback or SQL."""
        self._owned()
        manifest.validate()
        require(manifest.evidence_kind == SYNTHETIC and manifest.content is None,
                "Only synthetic PLAN_ONLY input accepted; no re-materialization")
        stage, dest, state = None, None, "PLAN_ONLY"
        renamed = False
        try:
            with self._parent(manifest) as parent:
                dest = parent/f"cohort_h{manifest.evidence.authorized_plan.plan.contract.horizon}"
                require(not dest.exists(), "Destination already exists; no overwrite/retry")
                stage = parent/(".staging-"+uuid.uuid4().hex)
                stage.mkdir()
                state = advance_lifecycle(state, "stage")
                with _directory_handle(stage):
                    self._write(stage/INTENT_NAME, self._intent(manifest))
                    inject("after_stage", stage)
                    self._write(stage/CONTENT_NAME, self._content_bytes(manifest))
                    inject("after_content", stage)
                    verified = self._verify(stage, manifest, with_manifest=False)
                    self._write(stage/MANIFEST_NAME, verified.canonical_bytes())
                    self._verify(stage, manifest, with_manifest=True)
                    state = advance_lifecycle(state, "verify")
                    inject("after_verify", stage)
                inject("before_publish", stage)
                # Recheck after the fault-injection boundary as well. Staging is
                # owned by one producer; arbitrary same-user hostile mutation
                # is outside this rehearsal's immutability/security guarantee.
                require(self._verify(stage, manifest, with_manifest=True).sha256 == verified.sha256,
                        "Staging changed after verification")
                # No-clobber is enforced by the OS call, not the earlier exists().
                require(filesystem_contract(stage)["volume_serial"] == filesystem_contract(parent)["volume_serial"],
                        "Same-volume rename required")
                if not _kernel().MoveFileExW(str(stage), str(dest), 8):
                    raise ContractError(f"Atomic no-replace rename refused; winerror={ctypes.get_last_error()}")
                renamed = True
                state = advance_lifecycle(state, "atomic_publish")
                inject("after_publish_before_checkpoint", dest)
                self._verify(dest, manifest, with_manifest=True)
                return PublicationReceipt(state, str(dest), str(stage), verified.sha256,
                                           inventory_sha(verified.content.artifacts))
        except Exception as exc:
            if renamed:
                outcome = "ORPHAN_OUTPUT"
            elif isinstance(exc, ContractError):
                outcome = "FAILED_VALIDATION"
            else:
                outcome = "INTERRUPTED"
            raise PublicationFailure(outcome, str(stage) if stage else None,
                                     str(dest) if dest else None, str(exc)) from exc

    def inspect(self, manifest):
        """Read-back only. Folder existence alone never reports success."""
        self._owned()
        manifest.validate()
        require(manifest.evidence_kind == SYNTHETIC, "Only owned synthetic fixture inspection supported")
        path = self.root/"final_only"/EXPERIMENT/manifest.final_run_id/f"cohort_h{manifest.evidence.authorized_plan.plan.contract.horizon}"
        require(path.exists(), "No published output")
        self._verify(path, manifest, with_manifest=True)
        return "ORPHAN_OUTPUT"  # No Final checkpoint exists in this contract.

    def cleanup_fixture(self):
        """Explicit test-owner cleanup only, never production or automatic recovery."""
        self._owned()
        root = self.root
        require(root.resolve(strict=True) == root and root.parent == Path(tempfile.gettempdir()).absolute(),
                "Unsafe cleanup target")
        # rmtree on supported Windows Python does not traverse directory junctions.
        # Remove owned reparse entries first; never recurse into their targets.
        for directory, names, _ in os.walk(root, topdown=True, followlinks=False):
            for name in list(names):
                child = Path(directory)/name
                attributes = os.lstat(child).st_file_attributes
                if attributes & 0x400:
                    os.rmdir(child)
                    names.remove(name)
        shutil.rmtree(root)
        self._cleaned = True
