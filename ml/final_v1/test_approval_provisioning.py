"""Fixture-only HMAC roots and durable SQLite tests in owned Temp folders.

No production keys/providers/ledgers or data are provisioned. The constant key
below is PUBLIC SYNTHETIC TEST DATA, never a production secret or trust root.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace, FrozenInstanceError
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from ml.final_v1 import approval_provisioning as approval
from ml.final_v1 import final_run_contract as run
from ml.final_v1.policy import ContractError, HISTORICAL_ITEMS, canonical_json, digest
from ml.final_v1.test_final_run_contract import manifest_fixture, request_fixture


NOW = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)


class FixtureProvider:
    provider_id = "fixture-approval-provider-v1"
    trust_domain = "tlcn.fixture.approvals"
    key_id = "fixture-key-v1"
    implementation_sha256 = digest("fixture HMAC verifier, not production code identity")

    def __init__(self):
        self._fixture_key = b"PUBLIC_SYNTHETIC_TEST_KEY_STEP_9F_7h_NOT_A_SECRET"
        self.verification_material_sha256 = hashlib.sha256(self._fixture_key).hexdigest()
        self.revoked = set()
        self.calls = 0

    def root(self):
        return approval.FixtureTrustRoot(self.provider_id, self.trust_domain, self.key_id,
            "fixture://approval-tests/key-v1", self.verification_material_sha256, self.implementation_sha256)

    def tag(self, evidence):
        raw = canonical_json(evidence.payload(include_auth_tag=False)).encode("utf-8")
        return hmac.new(self._fixture_key, raw, hashlib.sha256).hexdigest()

    def issue(self, request=None, **changes):
        request = request or request_fixture()
        e = approval.BoundApprovalEvidence("fixture-evidence-1", self.provider_id, self.trust_domain, self.key_id,
            request.sha256, canonical_json(request.payload()).encode("utf-8"), HISTORICAL_ITEMS,
            "2026-11-20T00:00:00Z", "2026-11-21T00:00:00Z", "")
        e = replace(e, **changes)
        return replace(e, auth_tag=self.tag(e))

    def authenticate(self, evidence):
        self.calls += 1
        return hmac.compare_digest(evidence.auth_tag, self.tag(evidence))

    def is_revoked(self, evidence_id, key_id):
        return evidence_id in self.revoked or key_id in self.revoked


def fixture_inputs():
    request, manifest = request_fixture(), manifest_fixture()
    provider = FixtureProvider()
    evidence = provider.issue(request)
    args = dict(evidence=evidence, root=provider.root(), provider=provider, now=NOW)
    return request, manifest, args


@contextmanager
def ledger_fixture(*, registered=True):
    ledger = approval.SyntheticApprovalLedger.create()
    request, manifest, args = fixture_inputs()
    try:
        if registered:
            result = ledger.register(request, manifest, **args)
            if result.status != "AVAILABLE":
                raise AssertionError(result)
        yield ledger, request, manifest, args
    finally:
        ledger.cleanup_fixture()
        if ledger.root.exists():
            raise AssertionError("Synthetic ledger fixture cleanup incomplete")


def child_worker(locator_json, mode):
    """Invoked only by tests via python -B; locator is this test's Temp root."""
    locator = approval.LedgerLocator(**json.loads(locator_json))
    ledger = approval.SyntheticApprovalLedger(locator)
    request, manifest, args = fixture_inputs()
    if mode == "barrier_reserve":
        print("READY", flush=True)
        sys.stdin.readline()
    def crash(point):
        if mode == "crash_before_commit" and point == "before_commit":
            os._exit(91)
        if mode == "crash_after_commit" and point == "after_commit":
            os._exit(91)
    result = ledger.reserve(request, manifest, **args, inject=crash)
    if result.status == "RESERVED" and mode in ("consume", "crash_before_effect", "crash_after_effect", "crash_after_consume"):
        def effect_crash(point):
            if (mode == "crash_before_effect" and point == "before_effect"
                    or mode == "crash_after_effect" and point == "after_effect"):
                os._exit(91)
        effect = ledger.simulate_side_effect(args["evidence"].evidence_id, result.reservation_id, inject=effect_crash)
        def consume_crash(point):
            if mode == "crash_after_consume" and point == "after_commit":
                os._exit(91)
        result = ledger.consume(request, manifest, **args, reservation=result.reservation_id,
                                effect_sha256=effect, inject=consume_crash)
    print(json.dumps(asdict(result)), flush=True)


def child_command(ledger, mode):
    value = json.dumps(asdict(ledger.locator))
    code = "from ml.final_v1.test_approval_provisioning import child_worker; child_worker("+repr(value)+","+repr(mode)+")"
    return [sys.executable, "-B", "-c", code]


def child_run(ledger, mode):
    return subprocess.run(child_command(ledger, mode), cwd=Path.cwd(), capture_output=True, text=True,
        timeout=40, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), creationflags=subprocess.CREATE_NO_WINDOW)


class ProviderContractTests(unittest.TestCase):
    def setUp(self):
        self.request, self.manifest, self.args = fixture_inputs()

    def test_default_contract_not_provisioned(self):
        c = approval.TrustedApprovalProviderContract()
        c.validate()
        body = c.payload()
        self.assertEqual((body["schema_name"], body["schema_version"]), ("tlcn.trusted_approval_provider_contract", 1))
        self.assertEqual(body["trust_root_status"], "NOT_PROVISIONED")
        self.assertIsNone(body["trusted_verification_material_reference"])
        self.assertIsNone(body["provider_implementation_identity"])
        self.assertFalse(body["execution_authorized"])

    def test_immutable_contract_determinism_and_order(self):
        c = approval.TrustedApprovalProviderContract()
        with self.assertRaises(FrozenInstanceError):
            c.execution_authorized = True
        raw = json.dumps(c.payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), c.sha256)
        self.assertEqual(c.sha256, replace(c, operations=tuple(reversed(c.operations))).sha256)
        self.assertFalse(raw.endswith(b"\n"))

    def test_no_caller_string_or_boolean_provisions_trust(self):
        c = approval.TrustedApprovalProviderContract()
        for changes in (dict(trust_root_status="PROVISIONED"), dict(execution_authorized=True),
                        dict(trusted_verification_material_reference="caller://key"), dict(provider_availability="READY")):
            with self.assertRaises(ContractError):
                replace(c, **changes).validate()

    def test_valid_fixture_authentication_binds_all_identities(self):
        result = approval.authenticate_synthetic(self.request, self.manifest, **self.args)
        self.assertEqual(result.evidence_identity, self.args["evidence"].identity)
        self.assertEqual(result.request_sha256, self.request.sha256)
        self.assertFalse(result.execution_permitted)
        self.assertNotEqual(result.evidence_identity, result.request_sha256)
        self.assertNotEqual(result.evidence_identity, approval.TrustedApprovalProviderContract().sha256)

    def test_production_never_uses_mock_root_provider_or_ledger(self):
        provider = self.args["provider"]
        with patch("sqlite3.connect", side_effect=AssertionError("Production ledger access")), \
                patch("builtins.open", side_effect=AssertionError("File access")):
            result = approval.verify_production(self.request, self.manifest, evidence=self.args["evidence"],
                provider=provider, root=self.args["root"], ledger={"durable": True})
        self.assertEqual(result.reason, "TRUSTED_PRODUCTION_APPROVAL_PROVIDER_NOT_IMPLEMENTED")
        self.assertFalse(result.execution_permitted)
        self.assertEqual(provider.calls, 0)

    def test_bool_dict_string_and_request_are_not_evidence(self):
        for e in (True, "APPROVED", {"approved": True}, self.request, self.request.sha256):
            with self.assertRaises(ContractError):
                approval.authenticate_synthetic(self.request, self.manifest, **dict(self.args, evidence=e))

    def test_missing_material_wrong_provider_domain_and_key(self):
        for changes in (dict(root=None), dict(provider=None), dict(root=replace(self.args["root"], scope="PRODUCTION")),
                        dict(evidence=replace(self.args["evidence"], provider_id="caller")),
                        dict(evidence=replace(self.args["evidence"], trust_domain="wrong")),
                        dict(evidence=replace(self.args["evidence"], key_id="old-key"))):
            with self.assertRaises(ContractError):
                approval.authenticate_synthetic(self.request, self.manifest, **dict(self.args, **changes))

    def test_self_issued_wrong_key_or_request_sha_not_signature(self):
        for e in (replace(self.args["evidence"], auth_tag=self.request.sha256),
                  replace(self.args["evidence"], auth_tag="0"*64)):
            with self.assertRaises(ContractError):
                approval.authenticate_synthetic(self.request, self.manifest, **dict(self.args, evidence=e))
        wrong = FixtureProvider()
        wrong._fixture_key = b"another-public-fixture-key"
        forged = wrong.issue(self.request)
        with self.assertRaises(ContractError):
            approval.authenticate_synthetic(self.request, self.manifest, **dict(self.args, evidence=forged))

    def test_expired_revoked_unknown_state(self):
        for changes in (dict(expires_at="2026-11-20T12:00:00Z"), dict(state="UNKNOWN"), dict(one_time=False)):
            e = self.args["provider"].issue(self.request, **changes)
            with self.assertRaises(ContractError):
                approval.authenticate_synthetic(self.request, self.manifest, **dict(self.args, evidence=e))
        self.args["provider"].revoked.add(self.args["evidence"].evidence_id)
        with self.assertRaises(ContractError):
            approval.authenticate_synthetic(self.request, self.manifest, **self.args)

    def test_wrong_scope_operation_run_horizon_destination(self):
        cases = (replace(self.request, operation="FINAL_MODEL_FIT"), replace(self.request, operation="TEST_2025_READ"),
                 replace(self.request, final_run_id="final_v1_other"), replace(self.request, horizon=6),
                 replace(self.request, destination="ml/models/cv_runs/tabular_cv_v1"))
        for req in cases:
            with self.assertRaises(ContractError):
                approval.authenticate_synthetic(req, self.manifest, **self.args)

    def test_known_other_operation_approval_cannot_escalate(self):
        req = request_fixture("FINAL_MODEL_FIT")
        with self.assertRaises(ContractError):
            approval.authenticate_synthetic(req, self.manifest, **self.args)

    def test_unknown_production_operation_remains_rejected(self):
        result = approval.verify_production(replace(self.request, operation="TEST_EVALUATION"), self.manifest)
        self.assertEqual(result.status, "APPROVAL_REJECTED")


class LedgerTests(unittest.TestCase):
    def test_full_durable_lifecycle_and_restart(self):
        with ledger_fixture() as (l, r, m, args):
            self.assertEqual(l.inspect(args["evidence"].evidence_id)["status"], "AVAILABLE")
            reserve = l.reserve(r, m, **args)
            self.assertEqual(reserve.status, "RESERVED")
            self.assertFalse(reserve.execution_permitted)
            effect = l.simulate_side_effect(args["evidence"].evidence_id, reserve.reservation_id)
            consumed = l.consume(r, m, **args, reservation=reserve.reservation_id, effect_sha256=effect)
            self.assertEqual(consumed.status, "CONSUMED")
            self.assertNotEqual(consumed.transaction_identity, r.sha256)
            again = approval.SyntheticApprovalLedger(l.locator)
            self.assertEqual(again.inspect(args["evidence"].evidence_id)["status"], "CONSUMED")
            self.assertEqual(again.reserve(r, m, **args).status, "REJECTED")

    def test_settings_schema_and_close_connections(self):
        with ledger_fixture() as (l, r, m, args):
            with l._connect() as db:
                self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "delete")
                self.assertEqual(db.execute("PRAGMA synchronous").fetchone()[0], 2)
                self.assertEqual(db.execute("PRAGMA busy_timeout").fetchone()[0], 250)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(l.reserve(r, m, **args).status, "RESERVED")

    def test_duplicate_registration_or_reservation_never_resets(self):
        with ledger_fixture() as (l, r, m, args):
            self.assertEqual(l.register(r, m, **args).status, "REJECTED")
            self.assertEqual(l.reserve(r, m, **args).status, "RESERVED")
            self.assertEqual(l.reserve(r, m, **args).status, "REJECTED")
            self.assertEqual(l.inspect(args["evidence"].evidence_id)["state"], "RESERVED")

    def test_missing_registration(self):
        with ledger_fixture(registered=False) as (l, r, m, args):
            self.assertEqual(l.reserve(r, m, **args).status, "REJECTED")

    def test_new_session_cannot_resume_unowned_reservation(self):
        with ledger_fixture() as (l, r, m, args):
            reserve = l.reserve(r, m, **args)
            before = hashlib.sha256(l.path.read_bytes()).hexdigest()
            reopened = approval.SyntheticApprovalLedger(l.locator)
            result = reopened.inspect(args["evidence"].evidence_id)
            self.assertEqual((result["state"], result["status"]), ("RESERVED", "RECOVERY_REQUIRED"))
            self.assertEqual(before, hashlib.sha256(l.path.read_bytes()).hexdigest())
            self.assertEqual(reopened.reserve(r, m, **args).status, "REJECTED")
            with self.assertRaises(ContractError):
                reopened.simulate_side_effect(args["evidence"].evidence_id, reserve.reservation_id)

    def test_explicit_recovery_note_never_reissues(self):
        with ledger_fixture() as (l, r, m, args):
            reserve = l.reserve(r, m, **args)
            self.assertEqual(l.note_recovery(r, m, **args, reservation=reserve.reservation_id).status, "RECOVERY_REQUIRED")
            self.assertEqual(l.reserve(r, m, **args).status, "REJECTED")

    def test_no_automatic_cleanup_of_orphan_output(self):
        with ledger_fixture() as (l, r, m, args):
            reserve = l.reserve(r, m, **args)
            l.simulate_side_effect(args["evidence"].evidence_id, reserve.reservation_id)
            reopened = approval.SyntheticApprovalLedger(l.locator)
            snapshot = reopened.inspect(args["evidence"].evidence_id)
            self.assertEqual(snapshot["status"], "RECOVERY_REQUIRED")
            self.assertEqual(snapshot["external_output"], "ORPHAN_OUTPUT")
            self.assertTrue((l.root/"effects"/(reserve.reservation_id+".json")).exists())

    def test_consume_missing_or_fake_external_proof_rejected(self):
        with ledger_fixture() as (l, r, m, args):
            reserve = l.reserve(r, m, **args)
            result = l.consume(r, m, **args, reservation=reserve.reservation_id, effect_sha256="0"*64)
            self.assertEqual(result.status, "REJECTED")
            self.assertEqual(l.inspect(args["evidence"].evidence_id)["state"], "RESERVED")

    def test_two_thread_consumers_one_reservation(self):
        with ledger_fixture() as (l, r, m, args):
            barrier = threading.Barrier(2)
            def consumer():
                barrier.wait(timeout=10)
                return l.reserve(r, m, **args).status
            with ThreadPoolExecutor(max_workers=2) as pool:
                result = list(pool.map(lambda _: consumer(), range(2)))
            self.assertEqual(sorted(result), ["REJECTED", "RESERVED"])

    def test_unexpected_rollback_leaves_available_without_reissue(self):
        with ledger_fixture() as (l, r, m, args):
            def fail(point):
                if point == "before_commit":
                    raise RuntimeError("injected rollback")
            with self.assertRaises(RuntimeError):
                l.reserve(r, m, **args, inject=fail)
            reopened = approval.SyntheticApprovalLedger(l.locator)
            self.assertEqual(reopened.inspect(args["evidence"].evidence_id)["state"], "AVAILABLE")
            with l._connect() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM events").fetchone()[0], 1)

    def test_reuse_evidence_id_for_different_valid_request(self):
        with ledger_fixture() as (l, r, m, args):
            other = request_fixture(horizon=3)
            e = args["provider"].issue(other)
            self.assertEqual(l.reserve(other, m, **dict(args, evidence=e)).status, "REJECTED")
            self.assertEqual(l.inspect(args["evidence"].evidence_id)["state"], "AVAILABLE")

    def test_new_evidence_id_cannot_reuse_request_sha(self):
        with ledger_fixture() as (l, r, m, args):
            e = args["provider"].issue(r, evidence_id="fixture-evidence-2")
            self.assertEqual(l.register(r, m, **dict(args, evidence=e)).status, "REJECTED")

    def test_replay_different_valid_run_or_destination(self):
        with ledger_fixture() as (l, r, m, args):
            other_manifest = run.build_manifest(final_run_id="final_v1_other_fixture",
                selection_evidence=m.selection_evidence, implementation_files=m.implementation_files)
            other_run = run.build_request(other_manifest, request_id="other-request",
                operation="FINAL_COHORT_MATERIALIZE", horizon=1)
            other_destination = request_fixture("FINAL_COHORT_PUBLISH")
            for request, manifest in ((other_run, other_manifest), (other_destination, m)):
                e = args["provider"].issue(request)
                self.assertEqual(l.reserve(request, manifest, **dict(args, evidence=e)).status, "REJECTED")
            self.assertEqual(l.inspect(args["evidence"].evidence_id)["state"], "AVAILABLE")

    def test_forged_authentication_rejected_before_ledger_io(self):
        with ledger_fixture() as (l, r, m, args):
            bad = replace(args["evidence"], auth_tag=r.sha256)
            with patch.object(l, "_connect", side_effect=AssertionError("Ledger accessed before authentication")):
                with self.assertRaises(ContractError):
                    l.reserve(r, m, **dict(args, evidence=bad))

    def test_missing_database_is_not_recreated(self):
        with ledger_fixture() as (l, r, m, args):
            l.path.unlink()
            self.assertEqual(l.reserve(r, m, **args).status, "REJECTED")
            self.assertFalse(l.path.exists())

    def test_corrupted_database_fail_closed(self):
        with ledger_fixture() as (l, r, m, args):
            l.path.write_bytes(b"corrupt SQLite fixture")
            self.assertEqual(l.reserve(r, m, **args).status, "REJECTED")

    def test_record_tamper_without_event_history_rejected(self):
        with ledger_fixture() as (l, r, m, args):
            l.reserve(r, m, **args)
            with l._connect() as db:
                db.execute("UPDATE approvals SET state='AVAILABLE'")
            self.assertEqual(l.reserve(r, m, **args).status, "REJECTED")

    def test_unsafe_locator_and_in_memory_ledger_rejected(self):
        for path in (":memory:", "D:/TLCN/ml/models/cv_runs", "../test"):
            with self.assertRaises(ContractError):
                approval.SyntheticApprovalLedger(approval.LedgerLocator(path, "a"*32, "b"*32))


class ProcessDurabilityTests(unittest.TestCase):
    def test_two_processes_one_reservation(self):
        with ledger_fixture() as (l, r, m, args):
            children = []
            try:
                for _ in range(2):
                    children.append(subprocess.Popen(child_command(l, "barrier_reserve"), stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=Path.cwd(),
                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), creationflags=subprocess.CREATE_NO_WINDOW))
                for child in children:
                    child.stdin.write("GO\n")
                    child.stdin.flush()
                results = []
                for child in children:
                    out, err = child.communicate(timeout=40)
                    self.assertEqual(child.returncode, 0, err)
                    results.append(json.loads(out.strip().splitlines()[-1])["status"])
                self.assertEqual(sorted(results), ["REJECTED", "RESERVED"])
                self.assertEqual(l.inspect(args["evidence"].evidence_id)["status"], "RECOVERY_REQUIRED")
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()  # Only this test-owned synthetic subprocess.
                        child.wait(timeout=10)

    def test_consumption_survives_process_restart(self):
        with ledger_fixture() as (l, r, m, args):
            result = child_run(l, "consume")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], "CONSUMED")
            again = approval.SyntheticApprovalLedger(l.locator)
            self.assertEqual(again.inspect(args["evidence"].evidence_id)["status"], "CONSUMED")
            self.assertEqual(again.reserve(r, m, **args).status, "REJECTED")

    def test_lock_contention_times_out_without_retry_or_mutation(self):
        with ledger_fixture() as (l, r, m, args):
            with l._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                result = child_run(l, "reserve")
                self.assertEqual(result.returncode, 0, result.stderr)
                record = json.loads(result.stdout)
                self.assertEqual(record["status"], "REJECTED")
                self.assertIn("locked", record["reason"])
            self.assertEqual(l.inspect(args["evidence"].evidence_id)["state"], "AVAILABLE")


def crash_case(mode, expected, orphan=False):
    def test(self):
        with ledger_fixture() as (l, r, m, args):
            result = child_run(l, mode)
            self.assertEqual(result.returncode, 91, result.stderr)
            reopened = approval.SyntheticApprovalLedger(l.locator)
            record = reopened.inspect(args["evidence"].evidence_id)
            self.assertEqual(record["status"], expected)
            self.assertEqual(record["external_output"], "ORPHAN_OUTPUT" if orphan else None)
            if expected != "AVAILABLE":
                self.assertEqual(reopened.reserve(r, m, **args).status, "REJECTED")
    return test


for mode, expected, orphan in (
    ("crash_before_commit", "AVAILABLE", False), ("crash_after_commit", "RECOVERY_REQUIRED", False),
    ("crash_before_effect", "RECOVERY_REQUIRED", False), ("crash_after_effect", "RECOVERY_REQUIRED", True),
    ("crash_after_consume", "CONSUMED", False),
):
    setattr(ProcessDurabilityTests, "test_"+mode, crash_case(mode, expected, orphan))


if __name__ == "__main__":
    unittest.main()
