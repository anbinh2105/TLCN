"""Actual disk Parquet I/O, exclusively synthetic files in owned Temp roots."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import pyarrow as pa

from ml.final_v1 import production_cohort_io as io
from ml.final_v1 import cohort_materializer as materializer
from ml.final_v1.cohort import FileIdentity, membership_digest
from ml.final_v1.policy import ContractError
from ml.final_v1.test_cohort_materializer import fixture
from ml.final_v1.test_final_run_contract import manifest_fixture, request_fixture


@contextmanager
def disk_fixture():
    f, _, _ = fixture()
    sources = tuple(materializer.SourceParquetBytes(FileIdentity(path, materializer.file_bytes_sha(raw)), raw)
                    for path, raw in sorted(f.data.items()))
    workspace = io.SyntheticCohortIO(f.raw, sources)
    try:
        yield workspace, f
    finally:
        workspace.cleanup_fixture()
        if workspace.root.exists():
            raise AssertionError("Synthetic I/O fixture cleanup incomplete")


def plan_sha(report, h):
    return next(e.authorized_plan.plan.plan_sha256 for e in report.plans if e.authorized_plan.plan.contract.horizon == h)


def production_args():
    return dict(project_root=Path("D:/TLCN"), manifest_raw=b"not read", file_roster=(),
        run_manifest=manifest_fixture(), materialize_request=request_fixture(),
        publish_request=request_fixture(operation="FINAL_COHORT_PUBLISH"))


class PreflightTests(unittest.TestCase):
    def test_disk_preflight_all_horizons_metadata_only(self):
        with disk_fixture() as (w, _):
            seen = []
            factory = io.pq.ParquetFile
            class Spy:
                def __init__(self, *a, **kw): self.inner = factory(*a, **kw)
                def __getattr__(self, key): return getattr(self.inner, key)
                def read(self, *, columns, use_threads):
                    seen.append(tuple(columns))
                    return self.inner.read(columns=columns, use_threads=use_threads)
            with patch.object(io.pq, "ParquetFile", Spy):
                report = w.preflight()
            self.assertEqual(seen, [io.metadata.METADATA_COLUMNS]*6)
            self.assertEqual(report.status, "METADATA_PREFLIGHT_PASS")
            self.assertFalse(report.execution_ready)
            self.assertFalse(report.output_created)
            self.assertFalse(report.feature_target_values_read)
            self.assertEqual(report.production_status, "PRODUCTION_MATERIALIZATION_NOT_AUTHORIZED")
            self.assertEqual(len(report.plans), 3)
            self.assertFalse((w.root/"ml").exists())
            self.assertEqual([(x["retained"], x["excluded"]) for x in report.summary()["horizons"]], [(11,1),(9,3),(6,6)])

    def test_missing_authorization_before_open(self):
        with disk_fixture() as (w, _):
            w.authorization = None
            with patch.object(io.metadata, "_readonly_file", side_effect=AssertionError("Premature open")):
                with self.assertRaisesRegex(ContractError, "authorization"):
                    w.preflight()

    def test_wrong_source_identity_before_open(self):
        with disk_fixture() as (w, _):
            w.bindings = replace(w.bindings, historical=())
            with patch.object(io.metadata, "_readonly_file", side_effect=AssertionError("Premature open")):
                with self.assertRaisesRegex(ContractError, "binding"):
                    w.preflight()

    def test_authorization_before_every_open(self):
        with disk_fixture() as (w, _):
            events = []
            original_allow = io.FinalPlanOnlyAuthorization.authorize
            original_file = io.metadata._readonly_file
            def allow(*a, **k):
                original_allow(*a, **k)
                events.append("authorized")
            @contextmanager
            def reader(path, guard):
                guard()
                self.assertEqual(events[-1], "authorized")
                events.append("open")
                with original_file(path, guard) as stream: yield stream
            with patch.object(io.FinalPlanOnlyAuthorization, "authorize", allow), patch.object(io.metadata, "_readonly_file", reader):
                w.preflight()
            self.assertEqual(events.count("open"), 6)

    def test_wrong_file_checksum(self):
        with disk_fixture() as (w, _):
            path = w.source_root/w.roster[0]
            path.write_bytes(path.read_bytes()+b"changed")
            with self.assertRaisesRegex(ContractError, "checksum"):
                w.preflight()
            self.assertFalse((w.root/"ml").exists())

    def test_missing_validation_file(self):
        with disk_fixture() as (w, _):
            path = next(p for p in w.roster if "/validation/" in p)
            (w.source_root/path).unlink()
            with self.assertRaises(ContractError): w.preflight()

    def test_test_path_refused_before_any_open(self):
        with disk_fixture() as (w, _):
            w.roster = (w.roster[0].replace("/train/", "/test/"),)+w.roster[1:]
            with patch.object(io.metadata, "_readonly_file", side_effect=AssertionError("Test accessed")):
                with self.assertRaises(ContractError): w.preflight()

    def test_path_traversal_refused_before_open(self):
        with disk_fixture() as (w, _):
            w.roster = ("../"+w.roster[0],)+w.roster[1:]
            with patch.object(io.metadata, "_readonly_file", side_effect=AssertionError("Escaped path")):
                with self.assertRaises(ContractError): w.preflight()

    def test_public_preflight_rejects_fixture_trust_anchor(self):
        with disk_fixture() as (w, _):
            with patch.object(io.metadata, "_readonly_file", side_effect=AssertionError("Fixture used as production")):
                with self.assertRaisesRegex(ContractError, "manifest checksum"):
                    io.preflight_only(w.source_root, manifest_raw=w.manifest_raw, file_roster=w.roster)

    def test_known_plan_reference_mismatch(self):
        with disk_fixture() as (w, _):
            e = w.preflight().plans[0]
            with self.assertRaises(ContractError): io._known_binding(e, "final_v1_fixture_reference")

    def test_preflight_order_independent_and_repeatable(self):
        with disk_fixture() as (w, _):
            a = w.preflight()
            w.roster = tuple(reversed(w.roster))
            b = w.preflight()
            self.assertEqual([e.sha256 for e in a.plans], [e.sha256 for e in b.plans])
            self.assertEqual(a.summary(), b.summary())


class FunctionalIOTests(unittest.TestCase):
    def check_horizon(self, h):
        with disk_fixture() as (w, f):
            report = w.preflight()
            e = next(e for e in report.plans if e.authorized_plan.plan.contract.horizon == h)
            sha = plan_sha(report, h)
            before = {p: (w.source_root/p).read_bytes() for p in w.roster}
            prepared = w.prepare(h, sha)
            self.assertEqual((prepared.table.num_rows, len(prepared.excluded_rows)), (12-h,h))
            rows = io.metadata._rows(prepared.table.select(list(io.metadata.METADATA_COLUMNS)), pa)
            self.assertEqual(max(r.target_time for r in rows), min(r.feature_cutoff_time for r in e.original_validation.rows))
            self.assertEqual(membership_digest(rows), e.authorized_plan.plan.retained_membership_sha256)
            # Entire synthetic columns, including values, nulls and feature NaN.
            original = io.pq.ParquetFile(pa.BufferReader(before[f.path("train", h)])).read(use_threads=False)
            self.assertTrue(materializer.same_values(prepared.table, original.slice(0,12-h)))
            receipt = w.execute(h, sha)
            self.assertEqual(receipt.status, "PUBLISHED_UNCOMMITTED")
            self.assertTrue(receipt.fixture_only)
            self.assertTrue((Path(receipt.destination)/"content.parquet").is_file())
            result = w.inspect(h, sha)
            self.assertEqual(result["status"], "ORPHAN_OUTPUT")
            self.assertFalse(result["checkpoint_committed"])
            self.assertFalse(result["approved_for_final_training"])
            self.assertEqual(before, {p:(w.source_root/p).read_bytes() for p in w.roster})
            self.assertEqual(result["manifest"]["validation_rows"], 3)
            self.assertEqual(len(result["manifest"]["artifact_inventory"]), 4)

    def test_horizon1(self): self.check_horizon(1)
    def test_horizon3(self): self.check_horizon(3)
    def test_horizon6(self): self.check_horizon(6)

    def test_no_validation_values_read_in_prepare(self):
        with disk_fixture() as (w, _):
            report = w.preflight()
            e = report.plans[0]
            seen = []
            original = io.metadata._readonly_file
            @contextmanager
            def reader(path, guard):
                seen.append(str(path))
                if "validation" in path.parts: raise AssertionError("Validation values read")
                with original(path, guard) as stream: yield stream
            with patch.object(io.metadata, "_readonly_file", reader):
                io._prepare(w.source_root, e, guard=w._owned, authorization=w.authorization,
                    bindings=w.bindings, policy=w.policy, expected_plan_sha256=plan_sha(report,1))
            self.assertEqual(len(seen), 1)

    def test_plan_mismatch_before_full_values_read(self):
        with disk_fixture() as (w, _):
            with patch.object(io, "_read_original_train", side_effect=AssertionError("Values decoded")):
                with self.assertRaisesRegex(ContractError, "PLAN_ONLY digest"):
                    w.execute(1, "0"*64)
            self.assertFalse((w.root/"ml").exists())

    def test_train_changed_after_metadata_authentication(self):
        with disk_fixture() as (w, _):
            report = w.preflight()
            e = report.plans[0]
            path = w.source_root/e.original_train.identity.source_files[0].path
            path.write_bytes(path.read_bytes()+b"tamper")
            with self.assertRaisesRegex(ContractError, "checksum"):
                io._prepare(w.source_root,e,guard=w._owned,authorization=w.authorization,
                    bindings=w.bindings,policy=w.policy,expected_plan_sha256=plan_sha(report,1))

    def test_existing_destination_refused_without_overwrite(self):
        with disk_fixture() as (w, _):
            sha = plan_sha(w.preflight(),1)
            w.execute(1, sha)
            before = w.inspect(1,sha)
            with self.assertRaises(io.publication.PublicationFailure): w.execute(1,sha)
            self.assertEqual(before,w.inspect(1,sha))

    def test_partial_staging_never_success(self):
        with disk_fixture() as (w, _):
            sha = plan_sha(w.preflight(),1)
            def inject(point,path):
                if point=="before_publish": (path/"excluded_rows.json").unlink()
            with self.assertRaises(io.publication.PublicationFailure) as caught:
                w.execute(1,sha,inject=inject)
            self.assertEqual(caught.exception.state,"FAILED_VALIDATION")
            self.assertFalse(Path(caught.exception.destination).exists())

    def test_crash_before_rename_preserves_staging(self):
        with disk_fixture() as (w, _):
            sha=plan_sha(w.preflight(),1)
            def inject(point,path):
                if point=="after_content": raise RuntimeError("Synthetic crash")
            with self.assertRaises(io.publication.PublicationFailure) as caught:
                w.execute(1,sha,inject=inject)
            self.assertEqual(caught.exception.state,"INTERRUPTED")
            self.assertTrue(Path(caught.exception.staging).is_dir())
            self.assertFalse(Path(caught.exception.destination).exists())

    def test_crash_after_rename_is_orphan_not_success(self):
        with disk_fixture() as (w, _):
            sha=plan_sha(w.preflight(),1)
            def inject(point,path):
                if point=="after_publish_before_checkpoint": raise RuntimeError("Synthetic crash")
            with self.assertRaises(io.publication.PublicationFailure) as caught:
                w.execute(1,sha,inject=inject)
            self.assertEqual(caught.exception.state,"ORPHAN_OUTPUT")
            self.assertEqual(w.inspect(1,sha)["status"],"ORPHAN_OUTPUT")

    def test_destination_outside_fixture_not_configurable(self):
        with disk_fixture() as (w, _):
            sha=plan_sha(w.preflight(),1)
            with self.assertRaises(TypeError): w.execute(1,sha,destination="D:/TLCN/ml/models/final_runs/escape")
            with self.assertRaises(ContractError): w.execute(1,sha,final_run_id="../escape")

    def test_source_symlink_or_junction_rejected(self):
        # Windows junction creation is available without symlink privileges.
        import subprocess
        with disk_fixture() as (w, _):
            parent = w.source_root/Path(w.roster[0]).parent
            moved = parent.with_name("owned_original_h1")
            parent.rename(moved)
            r=subprocess.run(["cmd","/c","mklink","/J",str(parent),str(moved)],capture_output=True)
            self.assertEqual(r.returncode,0,r.stderr)
            with self.assertRaisesRegex(ContractError,"reparse|junction|link"):
                w.preflight()


class ProductionGuardsTests(unittest.TestCase):
    def test_missing_production_approval_before_any_data_or_output_io(self):
        with patch.object(io.metadata,"_readonly_file",side_effect=AssertionError("Data I/O")), \
             patch.object(io,"_publish",side_effect=AssertionError("Production output")):
            with self.assertRaisesRegex(ContractError,"PRODUCTION_MATERIALIZATION_NOT_AUTHORIZED"):
                io.execute_materialization(**production_args())

    def test_fake_provider_cannot_authorize(self):
        args=production_args()
        args["materialize_approval"]={"provider":object(),"evidence":{"approved":True}}
        with patch.object(io.metadata,"_readonly_file",side_effect=AssertionError("Data I/O")):
            with self.assertRaisesRegex(ContractError,"NOT_AUTHORIZED"):
                io.execute_materialization(**args)

    def test_wrong_operation_refused(self):
        args=production_args()
        args["materialize_request"]=request_fixture(operation="FINAL_MODEL_FIT")
        with self.assertRaisesRegex(ContractError,"Exact operation"):
            io.execute_materialization(**args)

    def test_preflight_mode_has_no_execution_switch(self):
        with patch.object(io,"execute_materialization",side_effect=AssertionError("Execution reached")):
            with self.assertRaises(TypeError):
                io.run_cohort_io(io.PREFLIGHT_ONLY, **production_args())

    def test_unknown_mode_refused(self):
        with self.assertRaises(ContractError): io.run_cohort_io("AUTO_EXECUTE")

    def test_test_and_checkpoint_operations_not_supported(self):
        with self.assertRaises(TypeError): io.execute_materialization(test_path="D:/test")
        with self.assertRaises(TypeError): io.preflight_only(checkpoint="D:/checkpoint.sqlite3")


if __name__ == "__main__":
    unittest.main()
