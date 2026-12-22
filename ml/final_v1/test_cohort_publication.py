"""Synthetic-only manifest/publication tests. Never reads development rows.

Filesystem fixtures are uniquely owned Temp directories outside D:/TLCN.
Failures preserve evidence until assertions complete; explicit test cleanup then
removes only the fixture allocated by that test. Hard-exit children likewise
create synthetic Temp workspaces, report their exact root, and never touch SQL.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from ml.final_v1 import cohort_publication as pub
from ml.final_v1.authorization import FinalPlanOnlyAuthorization, PlanningBindings
from ml.final_v1.cohort import FileIdentity
from ml.final_v1.policy import ContractError, HISTORICAL_ITEMS, LOCATION, FinalBoundaryPolicy, canonical_json, digest
from ml.final_v1 import metadata_adapter as adapter
from ml.final_v1.test_metadata_adapter import SyntheticFiles


CREATED_ROOTS = []


@lru_cache(maxsize=3)
def synthetic_manifest(horizon=1):
    files = SyntheticFiles()
    policy = FinalBoundaryPolicy()
    bindings = PlanningBindings(HISTORICAL_ITEMS, policy.policy_id, 1, pub.POLICY_SHA256, pub.PLANNER_SHA256)
    evidence = adapter._plan_with_anchor(
        files.root, manifest_raw=files.raw, anchor=hashlib.sha256(files.raw).hexdigest(),
        file_roster=adapter._roster(files.m, horizon), horizon=horizon,
        authorization=FinalPlanOnlyAuthorization(), authorization_sha256=pub.AUTHORIZATION_SHA256,
        bindings=bindings, policy=policy, approval_reference=adapter.STEP_APPROVAL, _open=files.open)
    implementation = tuple(FileIdentity(p, sha) for p, sha in pub.PLANNER_FILES) + (
        FileIdentity("ml/final_v1/authorization.py", pub.AUTH_SOURCE_SHA256),
        FileIdentity("ml/final_v1/metadata_adapter.py", pub.ADAPTER_SHA256),
        FileIdentity("ml/final_v1/cohort_publication.py", hashlib.sha256(Path(pub.__file__).read_bytes()).hexdigest()),
    )
    return pub.build_plan_manifest(evidence, bindings=bindings, final_run_id="synthetic_publication_v1",
                                   implementation_files=implementation, evidence_kind=pub.SYNTHETIC)


@contextmanager
def workspace():
    w = pub.SyntheticWorkspace()
    CREATED_ROOTS.append(str(w.root))
    try:
        yield w
    finally:
        w.cleanup_fixture()
        if w.root.exists():
            raise AssertionError("Synthetic cleanup incomplete")


def resign(value):
    value.pop("manifest_sha256", None)
    value["manifest_sha256"] = digest(value)
    return canonical_json(value).encode("utf-8")


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.m = synthetic_manifest()

    def test_valid_plan_only_schema(self):
        self.m.validate()
        pub.validate_manifest_bytes(self.m.canonical_bytes(), expected=self.m)
        body = self.m.payload()
        self.assertEqual((body["schema_name"], body["schema_version"]), ("tlcn.final_cohort_manifest", 1))
        self.assertEqual(body["lifecycle"]["materialization"], "NOT_MATERIALIZED")
        self.assertIsNone(body["cohort"]["content_sha256"])
        self.assertIsNone(body["artifact_inventory_sha256"])
        self.assertFalse(body["lifecycle"]["approved_for_final_training"])

    def test_positive_all_horizons_and_boundary_equality(self):
        for h in (1, 3, 6):
            body = synthetic_manifest(h).payload()
            self.assertEqual((body["cohort"]["original_train"], body["cohort"]["excluded"],
                              body["cohort"]["effective_train"], body["cohort"]["validation"]), (12, h, 12-h, 3))
            self.assertEqual(body["boundary"]["latest_retained_train_target"], body["boundary"]["earliest_validation_cutoff"])

    def test_canonical_hash_independent_reproduction(self):
        raw = json.dumps(self.m.payload(include_checksum=False), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.m.sha256)
        self.assertEqual(self.m.sha256, synthetic_manifest().sha256)
        self.assertFalse(self.m.canonical_bytes().endswith(b"\n"))
        self.assertNotIn("manifest_sha256", self.m.payload(include_checksum=False))

    def test_input_order_independence(self):
        e = replace(self.m.evidence, file_evidence=tuple(reversed(self.m.evidence.file_evidence)))
        changed = replace(self.m, evidence=e, implementation_files=tuple(reversed(self.m.implementation_files)))
        self.assertEqual(self.m.sha256, changed.sha256)

    def test_manifest_and_provenance_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            self.m.final_run_id = "synthetic_other"
        value = self.m.payload()
        value["historical"].clear()
        self.m.validate()

    def test_wrong_plan_digest(self):
        with self.assertRaises(ContractError):
            replace(self.m, plan_sha256="0"*64).validate()

    def test_wrong_policy_digest(self):
        p = self.m.evidence.authorized_plan.plan
        c = replace(p.contract, policy_sha256="0"*64)
        evidence = replace(self.m.evidence, authorized_plan=replace(self.m.evidence.authorized_plan,
                                                                   plan=replace(p, contract=c)))
        with self.assertRaises(ContractError):
            replace(self.m, evidence=evidence).validate()

    def test_wrong_frozen_selection(self):
        bad = replace(self.m.bindings, historical=tuple((k, "0"*64 if k == "frozen_selection_sha256" else v)
                                                       for k, v in HISTORICAL_ITEMS))
        with self.assertRaises(ContractError):
            replace(self.m, bindings=bad).validate()

    def test_missing_source_inventory(self):
        with self.assertRaises(ContractError):
            replace(self.m, evidence=replace(self.m.evidence, file_evidence=())).validate()

    def test_bad_file_inventory(self):
        file = dict(self.m.evidence.file_evidence[0])
        file["sha256"] = "0"*64
        e = replace(self.m.evidence, file_evidence=(tuple(sorted(file.items())),)+self.m.evidence.file_evidence[1:])
        with self.assertRaises(ContractError):
            replace(self.m, evidence=e).validate()

    def test_tampered_original_membership(self):
        e = self.m.evidence
        bad = replace(e, original_train=replace(e.original_train, rows=e.original_train.rows[:-1]))
        with self.assertRaises(ContractError):
            replace(self.m, evidence=bad).validate()

    def test_production_digest_cannot_be_relabelled_synthetic(self):
        with self.assertRaises(ContractError):
            replace(self.m, evidence_kind=pub.REAL_REFERENCE).validate()

    def test_known_real_plan_references_are_preserved_not_generated(self):
        self.assertEqual(dict(pub.REAL_PLAN_REFERENCES)[1], "826ba4b68eff8a6eb29c43b4b123eea0883e37fe7398910e4facb73ccec9484f")
        self.assertEqual(len(pub.REAL_PLAN_REFERENCES), 3)
        self.assertNotIn(self.m.plan_sha256, dict(pub.REAL_PLAN_REFERENCES).values())

    def test_missing_implementation(self):
        with self.assertRaises(ContractError):
            replace(self.m, implementation_files=()).validate()

    def test_missing_approval(self):
        with self.assertRaises(ContractError):
            replace(self.m, approval_reference="").validate()

    def test_missing_materialized_content(self):
        value = self.m.payload()
        value["lifecycle"]["materialization"] = "MATERIALIZED_VERIFIED"
        with self.assertRaises(ContractError):
            pub.validate_manifest_bytes(resign(value), expected=self.m)

    def test_fake_content_sha(self):
        value = self.m.payload()
        value["cohort"]["content_sha256"] = "0"*64
        with self.assertRaises(ContractError):
            pub.validate_manifest_bytes(resign(value), expected=self.m)

    def test_bool_integer_schema_alias_rejected(self):
        value = self.m.payload()
        value["schema_version"] = True
        with self.assertRaises(ContractError):
            pub.validate_manifest_bytes(resign(value), expected=self.m)

    def test_noncanonical_or_corrupt_bytes(self):
        with self.assertRaises(ContractError):
            pub.validate_manifest_bytes(self.m.canonical_bytes()+b"\n", expected=self.m)
        value = self.m.payload()
        value["manifest_sha256"] = "0"*64
        with self.assertRaises(ContractError):
            pub.validate_manifest_bytes(canonical_json(value).encode("utf-8"), expected=self.m)

    def test_wrong_horizon_location_or_test_source(self):
        for key, value in (("horizon", 2), ("location_scope", ["OTHER"])):
            body = self.m.payload()
            body[key] = value
            with self.assertRaises(ContractError):
                pub.validate_manifest_bytes(resign(body), expected=self.m)
        body = self.m.payload()
        body["source_files"][0]["path"] = f"ml/data/splits/{pub.EXPERIMENT}/test/horizon_1h/part.parquet"
        with self.assertRaises(ContractError):
            pub.validate_manifest_bytes(resign(body), expected=self.m)

    def test_production_publication_denied_before_any_io(self):
        with patch.object(pub, "_kernel", side_effect=AssertionError("Filesystem accessed")), \
                patch("builtins.open", side_effect=AssertionError("File accessed")):
            with self.assertRaisesRegex(ContractError, "denied action"):
                pub.publish_final_cohort(authorization=FinalPlanOnlyAuthorization(),
                    expected_sha256=pub.AUTHORIZATION_SHA256, bindings=self.m.bindings, policy=FinalBoundaryPolicy(),
                    horizon=1, location=LOCATION, destination="D:/TLCN/ml/models/final_runs/forbidden")

    def test_missing_publication_approval(self):
        with self.assertRaises(ContractError):
            pub.publish_final_cohort(authorization=None, expected_sha256=pub.AUTHORIZATION_SHA256,
                                     bindings=self.m.bindings, policy=FinalBoundaryPolicy(), horizon=1, location=LOCATION)

    def test_valid_lifecycle(self):
        state = "PLAN_ONLY"
        for event, expected in (("stage", "STAGED"), ("verify", "VERIFIED"),
                                ("atomic_publish", "PUBLISHED_UNCOMMITTED"), ("checkpoint_commit", "PUBLISHED")):
            state = pub.advance_lifecycle(state, event)
            self.assertEqual(state, expected)
        # This pure schema test performs no checkpoint commit or permission grant.

    def test_unsupported_transition_or_training_approval(self):
        for state, event in (("PLAN_ONLY", "atomic_publish"), ("ORPHAN_OUTPUT", "checkpoint_commit"),
                             ("PUBLISHED", "approve_final_training"), ("FAILED_VALIDATION", "stage")):
            with self.assertRaises(ContractError):
                pub.advance_lifecycle(state, event)

    def test_interrupted_and_orphan_semantics(self):
        self.assertEqual(pub.advance_lifecycle("STAGED", "crash"), "INTERRUPTED")
        self.assertEqual(pub.advance_lifecycle("PUBLISHED_UNCOMMITTED", "crash"), "ORPHAN_OUTPUT")


def wrong_run_case(run):
    def test(self):
        with self.assertRaises(ContractError):
            replace(self.m, final_run_id=run).validate()
    return test


for i, run in enumerate(("tabular_cv_v1", "UNASSIGNED", "../../ml/models", "D:/TLCN/ml/models/cv_runs",
                         "final_v1_production", "synthetic_a/b", "synthetic_a:stream")):
    setattr(ManifestTests, f"test_wrong_final_run_id_{i}", wrong_run_case(run))


def rehashed_semantic_case(section, key, value):
    def test(self):
        body = self.m.payload()
        body[section][key] = value
        with self.assertRaises(ContractError):
            pub.validate_manifest_bytes(resign(body), expected=self.m)
    return test


for i, args in enumerate((
    ("historical", "source_identity_sha256", "0"*64),
    ("historical", "frozen_selection_sha256", "0"*64),
    ("final_only", "policy_sha256", "0"*64),
    ("cohort", "original_train", 11), ("cohort", "effective_train", 12), ("cohort", "excluded", 0),
    ("cohort", "retained_membership_sha256", "0"*64),
    ("boundary", "predicate", "<"), ("boundary", "latest_retained_train_target", "2024-01-01T00:00:00"),
    ("lifecycle", "approved_for_final_training", True), ("lifecycle", "checkpoint_committed", True),
    ("lifecycle", "publication", "PUBLISHED"),
)):
    setattr(ManifestTests, f"test_rehashed_semantic_tamper_{i}", rehashed_semantic_case(*args))


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.m = synthetic_manifest()

    def test_synthetic_stage_readback_publish_no_checkpoint(self):
        with workspace() as w:
            receipt = w.publish(self.m)
            self.assertEqual(receipt.status, "PUBLISHED_UNCOMMITTED")
            self.assertFalse(receipt.checkpoint_committed)
            self.assertFalse(receipt.approved_for_final_training)
            self.assertTrue(receipt.fixture_only)
            self.assertEqual(w.inspect(self.m), "ORPHAN_OUTPUT")
            self.assertFalse(Path(receipt.staging).exists())
            self.assertEqual(set(p.name for p in Path(receipt.destination).iterdir()),
                             {pub.INTENT_NAME, pub.CONTENT_NAME, pub.MANIFEST_NAME})
            m = w._verify(Path(receipt.destination), self.m, with_manifest=True)
            self.assertNotEqual(m.payload()["artifact_inventory_sha256"], m.payload()["cohort"]["content_sha256"])
            self.assertEqual(m.payload()["lifecycle"]["materialization"], "MATERIALIZED_VERIFIED")

    def test_actual_ntfs_no_replace_contract(self):
        with workspace() as w:
            contract = pub.filesystem_contract(w.root)
            self.assertEqual(contract["filesystem"], "NTFS")
            self.assertEqual(contract["move_flags"], 8)
            self.assertFalse(contract["replace_existing"])
            self.assertFalse(contract["copy_allowed"])
            self.assertEqual(contract["directory_power_loss_durability"], "UNVERIFIED")

    def test_existing_destination_not_success(self):
        with workspace() as w:
            with w._parent(self.m) as parent:
                dest = parent/"cohort_h1"
                dest.mkdir()
                (dest/"keep.bin").write_bytes(b"must not overwrite")
            with self.assertRaises(pub.PublicationFailure):
                w.publish(self.m)
            self.assertEqual((dest/"keep.bin").read_bytes(), b"must not overwrite")
            with self.assertRaises(ContractError):
                w.inspect(self.m)

    def test_duplicate_publication_preserves_original(self):
        with workspace() as w:
            receipt = w.publish(self.m)
            dest = Path(receipt.destination)
            before = {p.name: p.read_bytes() for p in dest.iterdir()}
            with self.assertRaises(pub.PublicationFailure):
                w.publish(self.m)
            self.assertEqual(before, {p.name: p.read_bytes() for p in dest.iterdir()})

    def test_two_publishers_race_one_winner_no_overwrite(self):
        with workspace() as w:
            barrier = threading.Barrier(2)
            def hook(event, path):
                if event == "before_publish":
                    barrier.wait(timeout=20)
            def publish():
                try:
                    return w.publish(self.m, inject=hook)
                except pub.PublicationFailure as exc:
                    return exc
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: publish(), range(2)))
            wins = [r for r in results if type(r) is pub.PublicationReceipt]
            fails = [r for r in results if type(r) is pub.PublicationFailure]
            self.assertEqual((len(wins), len(fails)), (1, 1))
            self.assertTrue(Path(fails[0].staging).is_dir())  # Losing evidence remains.
            self.assertEqual(w.inspect(self.m), "ORPHAN_OUTPUT")
            self.assertEqual(w._verify(Path(wins[0].destination), self.m, with_manifest=True).sha256,
                             wins[0].manifest_sha256)

    def test_atomic_visibility_no_partial_destination(self):
        with workspace() as w:
            before, release, after = threading.Event(), threading.Event(), threading.Event()
            def hook(event, path):
                if event == "before_publish":
                    before.set()
                    if not release.wait(20):
                        raise RuntimeError("reader did not release publisher")
                if event == "after_publish_before_checkpoint":
                    after.set()
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(w.publish, self.m, inject=hook)
                self.assertTrue(before.wait(20))
                dest = w.root/"final_only"/pub.EXPERIMENT/self.m.final_run_id/"cohort_h1"
                try:
                    self.assertFalse(dest.exists())
                finally:
                    release.set()
                receipt = future.result(timeout=20)
                self.assertTrue(after.is_set())
                self.assertEqual(w.inspect(self.m), "ORPHAN_OUTPUT")
                self.assertEqual(receipt.status, "PUBLISHED_UNCOMMITTED")

    def test_partial_staging_refused_and_evidence_preserved(self):
        with workspace() as w:
            def hook(event, path):
                if event == "after_content":
                    (path/pub.INTENT_NAME).unlink()
            with self.assertRaises(pub.PublicationFailure) as ctx:
                w.publish(self.m, inject=hook)
            self.assertEqual(ctx.exception.state, "FAILED_VALIDATION")
            self.assertTrue(Path(ctx.exception.staging).exists())
            self.assertFalse(Path(ctx.exception.destination).exists())

    def test_checksum_mismatch_refused_and_no_output(self):
        with workspace() as w:
            def hook(event, path):
                if event == "after_content":
                    (path/pub.CONTENT_NAME).write_bytes(b"tampered")
            with self.assertRaises(pub.PublicationFailure) as ctx:
                w.publish(self.m, inject=hook)
            self.assertEqual(ctx.exception.state, "FAILED_VALIDATION")
            self.assertFalse(Path(ctx.exception.destination).exists())

    def test_tamper_after_verify_before_publish_refused(self):
        with workspace() as w:
            def hook(event, path):
                if event == "before_publish":
                    (path/pub.CONTENT_NAME).write_bytes(b"changed after verification")
            with self.assertRaises(pub.PublicationFailure) as ctx:
                w.publish(self.m, inject=hook)
            self.assertEqual(ctx.exception.state, "FAILED_VALIDATION")
            self.assertFalse(Path(ctx.exception.destination).exists())

    def test_corrupt_published_output_not_accepted_as_success(self):
        with workspace() as w:
            receipt = w.publish(self.m)
            (Path(receipt.destination)/pub.CONTENT_NAME).write_bytes(b"tampered")
            with self.assertRaises(ContractError):
                w.inspect(self.m)

    def test_fake_readback_token(self):
        bad = pub.VerifiedSyntheticContent((), "0"*64, 11, self.m.plan_sha256, object())
        with self.assertRaises(ContractError):
            replace(self.m, content=bad).validate()

    def test_tampered_verified_content_sha_cannot_be_rehashed(self):
        with workspace() as w:
            receipt = w.publish(self.m)
            materialized = w._verify(Path(receipt.destination), self.m, with_manifest=True)
            c = materialized.content
            artifacts = tuple(replace(a, sha256="0"*64) if a.path == pub.CONTENT_NAME else a for a in c.artifacts)
            with self.assertRaises(ContractError):
                replace(materialized, content=replace(c, artifacts=artifacts)).validate()

    def test_no_republication_of_materialized_input(self):
        with workspace() as w:
            receipt = w.publish(self.m)
            materialized = w._verify(Path(receipt.destination), self.m, with_manifest=True)
            with self.assertRaises(ContractError):
                w.publish(materialized)

    def test_no_destination_override_or_historical_path(self):
        with workspace() as w:
            with self.assertRaises(TypeError):
                w.publish(self.m, destination="D:/TLCN/ml/models/cv_runs/tabular_cv_v1")

    def test_workspace_root_cannot_be_redirected(self):
        with workspace() as w:
            original = w.root
            try:
                w.root = Path("D:/TLCN")
                with self.assertRaises(ContractError):
                    w.publish(self.m)
            finally:
                w.root = original

    def test_symlink_junction_escape_refused(self):
        with tempfile.TemporaryDirectory(prefix="tlcn_publication_escape_target_") as temp:
            target = Path(temp)
            sentinel = target/"unchanged.bin"
            sentinel.write_bytes(b"synthetic fixture")
            with workspace() as w:
                import _winapi
                _winapi.CreateJunction(str(target), str(w.root/"final_only"))
                with self.assertRaises(pub.PublicationFailure):
                    w.publish(self.m)
                self.assertEqual(set(p.name for p in target.iterdir()), {"unchanged.bin"})
                self.assertEqual(sentinel.read_bytes(), b"synthetic fixture")

    def test_synthetic_content_is_metadata_only_not_trainable(self):
        with workspace() as w:
            receipt = w.publish(self.m)
            value = json.loads((Path(receipt.destination)/pub.CONTENT_NAME).read_bytes())
            self.assertEqual(value["scope"], pub.SYNTHETIC)
            self.assertTrue(all(set(row) == set(adapter.METADATA_COLUMNS) for row in value["retained_rows"]))
            self.assertTrue(all("target_water_level" not in row for row in value["retained_rows"]))

    def test_final_checkpoint_never_opened(self):
        with workspace() as w, patch("sqlite3.connect", side_effect=AssertionError("SQL forbidden")):
            self.assertEqual(w.publish(self.m).status, "PUBLISHED_UNCOMMITTED")


def crash_case(event, expected):
    def test(self):
        with workspace() as w:
            def hook(current, path):
                if current == event:
                    raise RuntimeError("synthetic crash injection")
            with self.assertRaises(pub.PublicationFailure) as ctx:
                w.publish(self.m, inject=hook)
            exc = ctx.exception
            self.assertEqual(exc.state, expected)
            if expected == "ORPHAN_OUTPUT":
                self.assertTrue(Path(exc.destination).exists())
                self.assertEqual(w.inspect(self.m), "ORPHAN_OUTPUT")
            else:
                self.assertTrue(Path(exc.staging).exists())
                self.assertFalse(Path(exc.destination).exists())
    return test


for i, event in enumerate(("after_stage", "after_content", "after_verify", "before_publish",
                           "after_publish_before_checkpoint")):
    setattr(PublicationTests, f"test_crash_injection_{i}",
            crash_case(event, "ORPHAN_OUTPUT" if event == "after_publish_before_checkpoint" else "INTERRUPTED"))


class HardCrashTests(unittest.TestCase):
    def check_hard_exit(self, crash_event):
        code = (
            "import os; from ml.final_v1.test_cohort_publication import synthetic_manifest; "
            "from ml.final_v1.cohort_publication import SyntheticWorkspace; "
            "w=SyntheticWorkspace(); print(str(w.root),flush=True); "
            f"w.publish(synthetic_manifest(),inject=lambda event,path: os._exit(71) if event=={crash_event!r} else None)"
        )
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path.cwd(),
                                capture_output=True, text=True, timeout=40,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(result.returncode, 71, result.stderr)
        root = Path(result.stdout.strip())
        CREATED_ROOTS.append(str(root))
        self.assertEqual(root.parent, Path(tempfile.gettempdir()).absolute())
        self.assertTrue(root.name.startswith("tlcn_cohort_publication_synthetic_"))
        self.assertEqual(root.resolve(strict=True), root)
        try:
            self.assertEqual(json.loads((root/"synthetic-owner.json").read_bytes())["scope"], pub.SYNTHETIC)
            dest = root/"final_only"/pub.EXPERIMENT/"synthetic_publication_v1"/"cohort_h1"
            if crash_event == "before_publish":
                self.assertFalse(dest.exists())
                staged = list(dest.parent.glob(".staging-*"))
                self.assertEqual(len(staged), 1)
                self.assertEqual(set(p.name for p in staged[0].iterdir()),
                                 {pub.INTENT_NAME, pub.CONTENT_NAME, pub.MANIFEST_NAME})
            else:
                body = json.loads((dest/pub.MANIFEST_NAME).read_bytes())
                self.assertFalse(body["lifecycle"]["checkpoint_committed"])
                self.assertFalse(body["lifecycle"]["approved_for_final_training"])
                checksum = body.pop("manifest_sha256")
                self.assertEqual(checksum, digest(body))
                for item in body["artifact_inventory"]:
                    self.assertIn(item["path"], (pub.INTENT_NAME, pub.CONTENT_NAME))
                    raw = (dest/item["path"]).read_bytes()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), item["sha256"])
                # Verified output with no terminal checkpoint remains ORPHAN_OUTPUT.
        finally:
            # Exactly this child's newly allocated fixture, checked above.
            shutil.rmtree(root)
            self.assertFalse(root.exists())

    def test_hard_exit_before_rename_preserves_staging(self):
        self.check_hard_exit("before_publish")

    def test_hard_exit_after_rename_preserves_orphan(self):
        self.check_hard_exit("after_publish_before_checkpoint")


if __name__ == "__main__":
    unittest.main()
