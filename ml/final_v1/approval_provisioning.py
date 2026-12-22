"""Approval provisioning CONTRACT and owned synthetic SQLite ledger V1.

No production trust root, key, ledger, provider registry or execution permit is
created. Provider implementations/signers live in synthetic tests only. The
production entry remains fail-closed and never calls caller-supplied providers.

Synthetic durability means SQLite FULL/DELETE transactions and process-crash
tests, not proven power-loss durability or protection against malicious rollback
of an entire filesystem snapshot. External effects and SQLite are NOT one
transaction. Reservations are never automatically reset, expired or retried.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from typing import Protocol
import uuid

from .policy import ContractError, HISTORICAL_ITEMS, canonical_json, digest
from .authorization import same_typed
from . import final_run_contract as run
from . import cohort_publication as publication
from .metadata_adapter import _readonly_file


SYNTHETIC = "SYNTHETIC_FIXTURE_NOT_PRODUCTION_APPROVED"
PROVIDER_REFERENCE = "TLCN ML V1 STEP 9F.7h contract implementation and synthetic tests only"
PRIOR_IMPLEMENTATION_SHA256 = "0bbc3dcdbfbb337a7755899fb457dc1585450eea1585e72814a7fe13ba505e66"
TIMEOUT_MS = 250
STATES = ("AVAILABLE", "RESERVED", "CONSUMED", "REJECTED", "RECOVERY_REQUIRED")


def require(condition, message):
    if not condition:
        raise ContractError(message)


@dataclass(frozen=True)
class TrustedApprovalProviderContract:
    schema_name: str = "tlcn.trusted_approval_provider_contract"
    schema_version: int = 1
    provider_id: str = "tlcn-final-production-approval-provider-v1"
    trust_domain: str = "tlcn.final.v1.production"
    provider_implementation_identity: None = None
    trusted_verification_material_reference: None = None
    trust_root_status: str = "NOT_PROVISIONED"
    provider_availability: str = "NOT_IMPLEMENTED"
    production_ledger_status: str = "NOT_PROVISIONED"
    production_integration: str = "NOT_IMPLEMENTED"
    approval_reference: str = PROVIDER_REFERENCE
    approval_scope: str = "CONTRACT_IMPLEMENTATION_SYNTHETIC_TESTS_ONLY"
    historical: tuple = HISTORICAL_ITEMS
    prior_final_implementation_sha256: str = PRIOR_IMPLEMENTATION_SHA256
    operations: tuple = tuple(x[0] for x in run.OPERATIONS)
    execution_authorized: bool = False

    def validate(self):
        default = TrustedApprovalProviderContract()
        require(type(self) is TrustedApprovalProviderContract and all(
            same_typed(getattr(self, k), getattr(default, k)) for k in self.__dataclass_fields__
            if k != "operations"), "Provider contract/provisioning/approval identity mismatch")
        require(type(self.operations) is tuple and all(type(x) is str for x in self.operations)
                and len(self.operations) == len(default.operations) and set(self.operations) == set(default.operations),
                "Exact separated operation scopes required")

    def payload(self):
        self.validate()
        return dict(schema_name=self.schema_name, schema_version=self.schema_version,
            provider_id=self.provider_id, trust_domain=self.trust_domain,
            provider_implementation_identity=self.provider_implementation_identity,
            trusted_verification_material_reference=self.trusted_verification_material_reference,
            trust_root_status=self.trust_root_status, provider_availability=self.provider_availability,
            production_ledger_status=self.production_ledger_status, production_integration=self.production_integration,
            approval_reference=self.approval_reference, approval_scope=self.approval_scope,
            historical=dict(self.historical), prior_final_implementation_sha256=self.prior_final_implementation_sha256,
            authorized_operation_categories=sorted(self.operations), execution_authorized=self.execution_authorized,
            evidence_format="tlcn.bound_approval_evidence/v1",
            authentication_policy="INDEPENDENT_TRUST_ROOT_AND_EXTERNAL_AUTHENTICATOR_REQUIRED_SHA_IS_NOT_SIGNATURE",
            rotation_policy="PIN_KEY_ID_AND_IMPLEMENTATION_REVOKE_OLD_KEYS_NO_SILENT_FALLBACK",
            revocation_policy="FRESH_PROVIDER_REVOCATION_CHECK_FAIL_CLOSED_ON_UNAVAILABLE",
            expiration_policy="EXPLICIT_UTC_VALID_FROM_INCLUSIVE_EXPIRES_EXCLUSIVE",
            required_request_bindings=sorted(run.ApprovalRequest.__dataclass_fields__),
            one_time_policy="AUTHENTICATE_THEN_ATOMIC_REGISTER_RESERVE_CONSUME_NO_REISSUE",
            recovery_policy="UNOWNED_RESERVED_REQUIRES_SEPARATE_AUDIT_NEVER_AUTO_RESET",
            production_provider_verdict="TRUSTED_PRODUCTION_APPROVAL_PROVIDER_NOT_IMPLEMENTED",
            canonicalization="utf8_sorted_compact_ascii_no_nan_v1", checksum_algorithm="sha256")

    @property
    def sha256(self):
        return digest(self.payload())


@dataclass(frozen=True)
class FixtureTrustRoot:
    provider_id: str
    trust_domain: str
    key_id: str
    verification_material_reference: str
    verification_material_sha256: str
    provider_implementation_sha256: str
    scope: str = SYNTHETIC

    def validate(self):
        require(type(self) is FixtureTrustRoot and self.scope == SYNTHETIC
                and self.provider_id == "fixture-approval-provider-v1"
                and self.trust_domain == "tlcn.fixture.approvals" and self.key_id == "fixture-key-v1"
                and self.verification_material_reference == "fixture://approval-tests/key-v1",
                "No provisioned production root; explicit fixture root required")
        run.sha(self.verification_material_sha256)
        run.sha(self.provider_implementation_sha256)

    @property
    def identity(self):
        self.validate()
        return digest({k: getattr(self, k) for k in self.__dataclass_fields__})


class FixtureAuthenticator(Protocol):
    """Test-only verifier interface; no signer/key implementation in this module."""
    provider_id: str
    trust_domain: str
    key_id: str
    verification_material_sha256: str
    implementation_sha256: str
    def authenticate(self, evidence: "BoundApprovalEvidence") -> bool: ...
    def is_revoked(self, evidence_id: str, key_id: str) -> bool: ...


@dataclass(frozen=True)
class BoundApprovalEvidence:
    evidence_id: str
    provider_id: str
    trust_domain: str
    key_id: str
    request_sha256: str
    request_claims: bytes
    historical_claims: tuple
    valid_from: str
    expires_at: str
    auth_tag: str
    one_time: bool = True
    state: str = "GRANTED"
    scope: str = SYNTHETIC
    schema_name: str = "tlcn.bound_approval_evidence"
    schema_version: int = 1

    def payload(self, *, include_auth_tag=True):
        return {k: (run.decode(self.request_claims) if k == "request_claims" else
                    dict(self.historical_claims) if k == "historical_claims" else getattr(self, k))
                for k in self.__dataclass_fields__ if include_auth_tag or k != "auth_tag"}

    @property
    def identity(self):
        return digest(self.payload())


@dataclass(frozen=True)
class SyntheticAuthentication:
    evidence_id: str
    evidence_identity: str
    request_sha256: str
    binding_json: str
    scope: str = SYNTHETIC
    execution_permitted: bool = False


def authenticate_synthetic(request, manifest, *, evidence, root, provider, now):
    """Authenticate before ledger I/O; result is NOT a production permit."""
    require(type(request) is run.ApprovalRequest and type(manifest) is run.FinalRunManifest, "Typed request/manifest required")
    request.validate(manifest)
    require(type(manifest.selection_evidence) is run.SyntheticSelectionEvidence, "Synthetic manifest required")
    require(type(root) is FixtureTrustRoot, "Missing independently supplied fixture verification material")
    root.validate()
    require(type(evidence) is BoundApprovalEvidence and evidence.schema_name == "tlcn.bound_approval_evidence"
            and type(evidence.schema_version) is int and evidence.schema_version == 1
            and evidence.scope == SYNTHETIC and evidence.state == "GRANTED" and evidence.one_time is True,
            "Unknown evidence/scope/state/one-time contract")
    require(type(evidence.evidence_id) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", evidence.evidence_id), "Unique evidence ID required")
    require((evidence.provider_id, evidence.trust_domain, evidence.key_id) == (root.provider_id, root.trust_domain, root.key_id),
            "Provider/trust-domain/key binding mismatch")
    require(provider is not None and provider.provider_id == root.provider_id and provider.trust_domain == root.trust_domain
            and provider.key_id == root.key_id and provider.verification_material_sha256 == root.verification_material_sha256
            and provider.implementation_sha256 == root.provider_implementation_sha256, "Provider is outside the fixture trust root")
    try:
        require(provider.authenticate(evidence) is True, "Approval authenticity verification failed")
        require(provider.is_revoked(evidence.evidence_id, evidence.key_id) is False, "Approval/key revoked or revocation unavailable")
    except ContractError:
        raise
    except Exception as exc:
        raise ContractError("Provider verification unavailable; no fallback") from exc
    require(evidence.request_sha256 == request.sha256
            and evidence.request_claims == canonical_json(request.payload()).encode("utf-8")
            and same_typed(evidence.historical_claims, manifest.historical), "Exact request/run/horizon/destination/source scope mismatch")
    require(type(now) is datetime and now.tzinfo == timezone.utc, "Explicit UTC verification clock required")
    start, end = run._approval_time(evidence.valid_from), run._approval_time(evidence.expires_at)
    require(start < end and start <= now < end, "Expired/not-yet-valid evidence")
    binding = canonical_json(dict(scope=SYNTHETIC, request=request.payload(), evidence_identity=evidence.identity,
                                   provider_id=root.provider_id, trust_domain=root.trust_domain, root_identity=root.identity))
    return SyntheticAuthentication(evidence.evidence_id, evidence.identity, request.sha256, binding)


def verify_production(request, manifest, *, evidence=None, provider=None, root=None, ledger=None):
    """Never consult a mock/caller provider, key or ledger as production trust."""
    result = run.verify_contract(request, manifest)
    if result.status != "CONTRACT_VALIDATED":
        return result
    return run.ExecutionDecision("PRODUCTION_PROVIDER_NOT_IMPLEMENTED",
        "TRUSTED_PRODUCTION_APPROVAL_PROVIDER_NOT_IMPLEMENTED", request.sha256)


SCHEMA = (
    "CREATE TABLE metadata (body TEXT NOT NULL)",
    "CREATE TABLE approvals (evidence_id TEXT PRIMARY KEY, evidence_identity TEXT NOT NULL UNIQUE, request_sha256 TEXT NOT NULL UNIQUE, binding_json TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN ('AVAILABLE','RESERVED','CONSUMED','REJECTED','RECOVERY_REQUIRED')), reservation_id TEXT UNIQUE, owner_pid INTEGER, owner_nonce TEXT, effect_sha256 TEXT)",
    "CREATE TABLE events (seq INTEGER PRIMARY KEY, evidence_id TEXT NOT NULL REFERENCES approvals(evidence_id), body TEXT NOT NULL, previous_sha256 TEXT NOT NULL, event_sha256 TEXT NOT NULL UNIQUE)",
)


@dataclass(frozen=True)
class LedgerLocator:
    root_path: str
    ledger_id: str
    owner_nonce: str
    scope: str = SYNTHETIC

    def validate(self):
        require(type(self) is LedgerLocator and self.scope == SYNTHETIC, "Synthetic ledger locator required")
        for value in (self.ledger_id, self.owner_nonce):
            require(type(value) is str and re.fullmatch("[0-9a-f]{32}", value), "Invalid ledger ownership identity")
        path = Path(self.root_path)
        require(path.is_absolute() and path.parent == Path(tempfile.gettempdir()).absolute()
                and path.name.startswith("tlcn_approval_ledger_synthetic_") and ".." not in path.parts
                and not path.is_relative_to(Path("D:/TLCN")), "Ledger must be an owned isolated Temp fixture; no production paths")


@dataclass(frozen=True)
class LedgerDecision:
    status: str
    reason: str
    reservation_id: str | None = None
    transaction_identity: str | None = None
    scope: str = SYNTHETIC
    execution_permitted: bool = False

    def __post_init__(self):
        require(self.status in STATES and self.scope == SYNTHETIC and self.execution_permitted is False,
                "Synthetic ledger outcome cannot grant execution")


@contextmanager
def _db_handle(path):
    """Pin regular DB leaf against deletion/rename while allowing SQLite writes."""
    k = publication._kernel()
    handle = k.CreateFileW(str(path), 0x80, 3, None, 3, 0x00200000, None)
    require(handle != ctypes.c_void_p(-1).value, "Missing/unreadable ledger file; never create on reopen")
    try:
        info = ctypes.create_string_buffer(52)
        require(k.GetFileInformationByHandle(handle, info), "Cannot inspect ledger handle")
        attributes = int.from_bytes(info.raw[:4], "little")
        require(not attributes & (0x10 | 0x400), "Ledger symlink/junction/directory prohibited")
        yield
    finally:
        k.CloseHandle(handle)


class SyntheticApprovalLedger:
    """Only an owned Temp ledger; reopen never creates a missing database.

    Registration, reservation and consumption are separate FULL transactions.
    Every mutation validates schema, integrity and event replay under BEGIN
    IMMEDIATE. A failed/crashed reservation is never reset or leased anew.
    A RESERVED row not owned by this session is classified RECOVERY_REQUIRED,
    conservatively, without guessing process liveness or rewriting its state.
    """
    def __init__(self, locator):
        require(type(locator) is LedgerLocator, "Typed locator required")
        locator.validate()
        self.locator = locator
        self.root = Path(locator.root_path)
        self.path = self.root/"approval.sqlite3"
        self._session = uuid.uuid4().hex
        self._pid = os.getpid()

    @classmethod
    def create(cls):
        publication._kernel()  # Fail before allocation on unsupported platforms.
        temp = Path(tempfile.gettempdir()).absolute()
        require(not temp.is_relative_to(Path("D:/TLCN")), "Fixture Temp must be outside project")
        root = Path(tempfile.mkdtemp(prefix="tlcn_approval_ledger_synthetic_")).absolute()
        locator = LedgerLocator(str(root), uuid.uuid4().hex, uuid.uuid4().hex)
        ledger = cls(locator)
        with publication._directory_chain(root):
            publication.filesystem_contract(root)
            ledger._write_new(root/"owner.json", ledger._owner_bytes())
            fd = os.open(ledger.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_BINARY, 0o600)
            os.close(fd)
            with ledger._connect(initialize=True) as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    for sql in SCHEMA:
                        db.execute(sql)
                    db.execute("INSERT INTO metadata VALUES (?)", (ledger._metadata(),))
                    db.execute("PRAGMA user_version=1")
                    db.execute("COMMIT")
                except BaseException:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    raise
        return ledger

    def _guard(self):
        self.locator.validate()
        require(self.root == Path(self.locator.root_path) and self.path == self.root/"approval.sqlite3", "Ledger path changed")

    def _owner_bytes(self):
        return canonical_json(dict(scope=SYNTHETIC, ledger_id=self.locator.ledger_id,
                                   owner_nonce=self.locator.owner_nonce)).encode("utf-8")

    def _metadata(self):
        return canonical_json(dict(schema_name="tlcn.synthetic_approval_consumption", schema_version=1,
            scope=SYNTHETIC, ledger_id=self.locator.ledger_id, owner_nonce=self.locator.owner_nonce,
            schema_sha256=digest(SCHEMA), provider_contract_sha256=TrustedApprovalProviderContract().sha256))

    def _write_new(self, path, raw):
        self._guard()
        require(path.parent in (self.root, self.root/"effects"), "Write outside owned fixture")
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_BINARY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())

    @contextmanager
    def _connect(self, *, initialize=False):
        self._guard()
        with publication._directory_chain(self.root), _readonly_file(self.root/"owner.json", self._guard) as marker:
            require(marker.read() == self._owner_bytes(), "Ledger fixture ownership mismatch")
            with _db_handle(self.path):
                db = sqlite3.connect(self.path.as_uri()+"?mode=rw", uri=True, isolation_level=None,
                                      timeout=TIMEOUT_MS/1000)
                try:
                    db.row_factory = sqlite3.Row
                    db.execute("PRAGMA trusted_schema=OFF")
                    db.execute("PRAGMA foreign_keys=ON")
                    db.execute(f"PRAGMA busy_timeout={TIMEOUT_MS}")
                    if initialize:
                        require(db.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete", "DELETE journal required")
                    else:
                        require(db.execute("PRAGMA journal_mode").fetchone()[0] == "delete", "Unexpected journal mode")
                    db.execute("PRAGMA synchronous=FULL")
                    require(db.execute("PRAGMA synchronous").fetchone()[0] == 2, "FULL synchronous required")
                    yield db
                finally:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    db.close()

    def _validate(self, db):
        require(db.execute("PRAGMA integrity_check").fetchall()[0][0] == "ok", "SQLite corruption")
        require(db.execute("PRAGMA user_version").fetchone()[0] == 1, "Ledger version mismatch")
        observed = {r["name"]: r["sql"] for r in db.execute("SELECT name,sql FROM sqlite_master WHERE type='table'")}
        require(observed == {sql.split()[2]: sql for sql in SCHEMA}, "Ledger schema mismatch")
        meta = db.execute("SELECT body FROM metadata").fetchall()
        require(len(meta) == 1 and meta[0][0] == self._metadata(), "Ledger metadata/ownership mismatch")
        require(not db.execute("PRAGMA foreign_key_check").fetchall(), "Ledger foreign key violation")
        approvals = {r["evidence_id"]: dict(r) for r in db.execute("SELECT * FROM approvals")}
        replay = {}
        previous = "0"*64
        events = db.execute("SELECT * FROM events ORDER BY seq").fetchall()
        for i, e in enumerate(events, 1):
            body = run.decode(e["body"].encode("utf-8"))
            require(e["seq"] == i and e["previous_sha256"] == previous
                    and e["event_sha256"] == digest(dict(previous_sha256=previous, body=body)), "Ledger event chain mismatch")
            require(set(body) == {"ledger_id", "transaction_id", "action", "record"}
                    and body["ledger_id"] == self.locator.ledger_id
                    and re.fullmatch("[0-9a-f]{32}", body["transaction_id"]), "Invalid transaction identity")
            record = body["record"]
            eid = e["evidence_id"]
            require(set(record) == {"evidence_id", "evidence_identity", "request_sha256", "binding_json", "state",
                                   "reservation_id", "owner_pid", "owner_nonce", "effect_sha256"}
                    and type(eid) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", eid)
                    and record.get("evidence_id") == eid and record.get("state") == body["action"]
                    and record.get("state") in STATES, "Event/approval binding mismatch")
            if record["state"] == "AVAILABLE":
                require(all(record[k] is None for k in ("reservation_id", "owner_pid", "owner_nonce", "effect_sha256")),
                        "AVAILABLE cannot hold reservation/effect evidence")
            else:
                require(type(record["owner_pid"]) is int and record["owner_pid"] > 0
                        and all(type(record[k]) is str and re.fullmatch("[0-9a-f]{32}", record[k])
                                for k in ("reservation_id", "owner_nonce")), "Invalid reservation owner/path identity")
                if record["state"] == "CONSUMED":
                    run.sha(record["effect_sha256"])
                elif record["effect_sha256"] is not None:
                    run.sha(record["effect_sha256"])
            old = replay.get(eid)
            if old is None:
                require(record["state"] == "AVAILABLE", "First event must register AVAILABLE")
            else:
                require((old["state"], record["state"]) in (("AVAILABLE", "RESERVED"), ("RESERVED", "CONSUMED"),
                                                          ("RESERVED", "RECOVERY_REQUIRED")), "Illegal state reset/replay")
                require(all(record[k] == old[k] for k in ("evidence_id", "evidence_identity", "request_sha256", "binding_json")),
                        "Approval binding changed")
                if old["state"] == "RESERVED":
                    require(all(record[k] == old[k] for k in ("reservation_id", "owner_pid", "owner_nonce")), "Reservation ownership changed")
            for key in ("evidence_identity", "request_sha256"):
                run.sha(record.get(key))
            binding = run.decode(record["binding_json"].encode("utf-8"))
            require(binding.get("scope") == SYNTHETIC and binding.get("evidence_identity") == record["evidence_identity"]
                    and digest(binding.get("request")) == record["request_sha256"], "Stored request/evidence mismatch")
            replay[eid] = record
            previous = e["event_sha256"]
        require(replay == approvals, "Ledger record differs from append-only event history")
        return approvals

    def _event(self, db, eid, action):
        row = dict(db.execute("SELECT * FROM approvals WHERE evidence_id=?", (eid,)).fetchone())
        last = db.execute("SELECT seq,event_sha256 FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        seq, previous = (last["seq"]+1, last["event_sha256"]) if last else (1, "0"*64)
        transaction_id = uuid.uuid4().hex
        body = dict(ledger_id=self.locator.ledger_id, transaction_id=transaction_id, action=action, record=row)
        event_sha = digest(dict(previous_sha256=previous, body=body))
        db.execute("INSERT INTO events VALUES (?,?,?,?,?)", (seq, eid, canonical_json(body), previous, event_sha))
        return event_sha

    def _mutate(self, authenticated, action, *, reservation=None, effect_sha=None, inject=lambda point: None):
        require(type(authenticated) is SyntheticAuthentication and authenticated.scope == SYNTHETIC
                and authenticated.execution_permitted is False, "Synthetic authentication required")
        try:
            with self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                rows = self._validate(db)
                row = rows.get(authenticated.evidence_id)
                if action == "AVAILABLE":
                    require(row is None, "Evidence ID already registered/used; never overwrite")
                    db.execute("INSERT INTO approvals VALUES (?,?,?,?,?,NULL,NULL,NULL,NULL)",
                        (authenticated.evidence_id, authenticated.evidence_identity, authenticated.request_sha256,
                         authenticated.binding_json, "AVAILABLE"))
                else:
                    require(row is not None and row["evidence_identity"] == authenticated.evidence_identity
                            and row["request_sha256"] == authenticated.request_sha256
                            and row["binding_json"] == authenticated.binding_json, "Evidence ID/request/identity reuse or missing registration")
                    if action == "RESERVED":
                        require(row["state"] == "AVAILABLE", "Replay/reserved/consumed evidence rejected; recovery requires separate audit")
                        reservation = uuid.uuid4().hex
                        db.execute("UPDATE approvals SET state='RESERVED',reservation_id=?,owner_pid=?,owner_nonce=? WHERE evidence_id=? AND state='AVAILABLE'",
                            (reservation, self._pid, self._session, authenticated.evidence_id))
                    else:
                        require(action in ("CONSUMED", "RECOVERY_REQUIRED") and row["state"] == "RESERVED"
                                and row["reservation_id"] == reservation and row["owner_pid"] == self._pid
                                and row["owner_nonce"] == self._session, "Reservation is not owned by this live session; RECOVERY_REQUIRED")
                        db.execute("UPDATE approvals SET state=?,effect_sha256=? WHERE evidence_id=?",
                                   (action, effect_sha, authenticated.evidence_id))
                transaction = self._event(db, authenticated.evidence_id, action)
                self._validate(db)
                inject("before_commit")
                db.execute("COMMIT")
                inject("after_commit")
                return LedgerDecision(action, "Synthetic durable transaction only; no execution permit", reservation, transaction)
        except (sqlite3.Error, ContractError) as exc:
            return LedgerDecision("REJECTED", str(exc))

    def _auth(self, request, manifest, evidence, root, provider, now):
        return authenticate_synthetic(request, manifest, evidence=evidence, root=root, provider=provider, now=now)

    def register(self, request, manifest, *, evidence, root, provider, now):
        a = self._auth(request, manifest, evidence, root, provider, now)
        return self._mutate(a, "AVAILABLE")

    def reserve(self, request, manifest, *, evidence, root, provider, now, inject=lambda point: None):
        a = self._auth(request, manifest, evidence, root, provider, now)
        return self._mutate(a, "RESERVED", inject=inject)

    def _row(self, db, evidence_id, reservation):
        rows = self._validate(db)
        row = rows.get(evidence_id)
        require(row is not None and row["state"] == "RESERVED" and row["reservation_id"] == reservation
                and row["owner_pid"] == self._pid and row["owner_nonce"] == self._session,
                "Cannot reuse an unowned reservation; RECOVERY_REQUIRED")
        return row

    def _effect_bytes(self, row):
        return canonical_json(dict(scope=SYNTHETIC, ledger_id=self.locator.ledger_id,
            reservation_id=row["reservation_id"], evidence_identity=row["evidence_identity"], request_sha256=row["request_sha256"],
            role="SIMULATED_EXTERNAL_SIDE_EFFECT_NOT_COHORT_OR_MODEL_PUBLICATION")).encode("utf-8")

    def simulate_side_effect(self, evidence_id, reservation, *, inject=lambda point: None):
        with self._connect() as db:
            db.execute("BEGIN")
            row = self._row(db, evidence_id, reservation)
            inject("before_effect")
            with publication._directory_chain(self.root):
                directory = self.root/"effects"
                directory.mkdir(exist_ok=True)
                with publication._directory_handle(directory):
                    raw = self._effect_bytes(row)
                    self._write_new(directory/(reservation+".json"), raw)
            inject("after_effect")
            return hashlib.sha256(raw).hexdigest()

    def consume(self, request, manifest, *, evidence, root, provider, now, reservation, effect_sha256, inject=lambda point: None):
        a = self._auth(request, manifest, evidence, root, provider, now)
        try:
            with self._connect() as db:
                db.execute("BEGIN")
                row = self._row(db, a.evidence_id, reservation)
                path = self.root/"effects"/(reservation+".json")
                with _readonly_file(path, self._guard) as stream:
                    raw = stream.read()
                require(raw == self._effect_bytes(row) and hashlib.sha256(raw).hexdigest() == effect_sha256,
                        "Simulated side-effect proof missing/tampered; no consume")
            return self._mutate(a, "CONSUMED", reservation=reservation, effect_sha=effect_sha256, inject=inject)
        except (ContractError, sqlite3.Error) as exc:
            return LedgerDecision("REJECTED", str(exc))

    def note_recovery(self, request, manifest, *, evidence, root, provider, now, reservation):
        a = self._auth(request, manifest, evidence, root, provider, now)
        return self._mutate(a, "RECOVERY_REQUIRED", reservation=reservation)

    def inspect(self, evidence_id):
        with self._connect() as db:
            db.execute("BEGIN")
            row = self._validate(db).get(evidence_id)
            require(row is not None, "Approval not registered")
            result = dict(row)
            status = row["state"]
            if status == "RESERVED" and (row["owner_pid"] != self._pid or row["owner_nonce"] != self._session):
                status = "RECOVERY_REQUIRED"
            result["status"] = status
            result["external_output"] = None
            if row["reservation_id"] is not None and row["state"] in ("RESERVED", "RECOVERY_REQUIRED"):
                with publication._directory_chain(self.root):
                    effects = self.root/"effects"
                    try:
                        os.lstat(effects)
                    except FileNotFoundError:
                        pass
                    else:
                        with publication._directory_handle(effects):
                            path = effects/(row["reservation_id"]+".json")
                            try:
                                os.lstat(path)
                            except FileNotFoundError:
                                pass
                            else:
                                with _readonly_file(path, self._guard) as stream:
                                    require(stream.read() == self._effect_bytes(row), "Orphan side-effect evidence corrupted")
                                result["external_output"] = "ORPHAN_OUTPUT"
            result["execution_permitted"] = False
            return result

    def cleanup_fixture(self):
        self._guard()
        with _readonly_file(self.root/"owner.json", self._guard) as marker:
            require(marker.read() == self._owner_bytes(), "Cannot cleanup unowned fixture")
        require(self.root.resolve(strict=True) == self.root and self.root.parent == Path(tempfile.gettempdir()).absolute(), "Unsafe cleanup target")
        for directory, names, _ in os.walk(self.root, topdown=True, followlinks=False):
            for name in list(names):
                child = Path(directory)/name
                if os.lstat(child).st_file_attributes & 0x400:
                    os.rmdir(child)
                    names.remove(name)
        shutil.rmtree(self.root)
