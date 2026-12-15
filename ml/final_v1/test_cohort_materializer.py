"""Functional Arrow/Parquet tests; source bytes synthetic, output owned Temp only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import json
import threading
import unittest
from unittest.mock import patch

import pyarrow as pa

from ml.final_v1 import cohort_materializer as materializer
from ml.final_v1 import metadata_adapter as adapter
from ml.final_v1.authorization import FinalPlanOnlyAuthorization, PlanningBindings, POLICY_SHA256, PLANNER_SHA256
from ml.final_v1.cohort import FileIdentity, membership_digest
from ml.final_v1.policy import ContractError, FinalBoundaryPolicy, HISTORICAL_ITEMS
from ml.final_v1.test_metadata_adapter import SyntheticFiles
from ml.final_v1.test_final_run_contract import manifest_fixture, request_fixture


def fixture(h=1, change=None):
    f = SyntheticFiles()
    # Vary actual feature/target values, including missing numerical values.
    for split in ("train", "validation"):
        path = f.path(split, h)
        table = f.tables[path]
        n = table.num_rows
        for name, values in ((f.features[0], [None if i == 0 else float(i) for i in range(n)]),
                             (f.features[1], [float("nan") if i == 1 else float(i)/3 for i in range(n)]),
                             ("target_water_level", [float(i)+0.123456789 for i in range(n)])):
            table = table.set_column(table.column_names.index(name), name, pa.array(values, pa.float64()))
        f.tables[path] = table
        f.replace_file(path, table)
    if change:
        change(f, h)
    policy = FinalBoundaryPolicy()
    bindings = PlanningBindings(HISTORICAL_ITEMS, policy.policy_id, 1, POLICY_SHA256, PLANNER_SHA256)
    evidence = adapter._plan_with_anchor(f.root, manifest_raw=f.raw,
        anchor=materializer.file_bytes_sha(f.raw), file_roster=adapter._roster(f.m, h), horizon=h,
        authorization=FinalPlanOnlyAuthorization(), authorization_sha256=adapter.AUTHORIZATION_SHA256,
        bindings=bindings, policy=policy, approval_reference=adapter.STEP_APPROVAL, _open=f.open)
    sources = tuple(materializer.SourceParquetBytes(x, f.data[x.path]) for x in evidence.original_train.identity.source_files)
    return f, evidence, sources


@contextmanager
def workspace():
    w = materializer.SyntheticCohortWorkspace()
    try:
        yield w
    finally:
        w.cleanup_fixture()
        if w.root.exists():
            raise AssertionError("Owned synthetic output not cleaned")


class DataCoreTests(unittest.TestCase):
    def prepare(self, h=1):
        f, e, sources = fixture(h)
        source = materializer.authenticate_train_bytes(sources, e)
        return f, e, source, materializer.prepare_effective_train(source, e)

    def check_horizon(self, h):
        f, e, original, effective = self.prepare(h)
        p = e.authorized_plan.plan
        self.assertEqual(effective.table.num_rows, 12-h)
        self.assertEqual(len(effective.excluded_rows), h)
        rows = adapter._rows(effective.table.select(list(adapter.METADATA_COLUMNS)), pa)
        self.assertEqual(max(x.target_time for x in rows), min(x.feature_cutoff_time for x in e.original_validation.rows))
        self.assertEqual(membership_digest(rows), p.retained_membership_sha256)
        self.assertEqual(effective.table.column_names, original.table.column_names)
        self.assertEqual(effective.table.schema, original.table.schema)
        self.assertTrue(materializer.same_values(effective.table, original.table.slice(0, 12-h)))
        self.assertEqual(effective.status, "EFFECTIVE_TRAIN_IN_MEMORY_NOT_PUBLISHED")
        self.assertIsNone(effective.content_sha256)

    def test_horizon_1_all_columns_and_equality(self): self.check_horizon(1)
    def test_horizon_3_all_columns_and_equality(self): self.check_horizon(3)
    def test_horizon_6_all_columns_and_equality(self): self.check_horizon(6)

    def test_no_source_or_validation_mutation(self):
        f, e, sources = fixture()
        before = dict(f.data), e.original_validation, e.sha256
        original = materializer.authenticate_train_bytes(sources, e)
        binding = materializer.table_binding(original.table)
        materializer.prepare_effective_train(original, e)
        self.assertEqual(before, (f.data, e.original_validation, e.sha256))
        self.assertEqual(binding, materializer.table_binding(original.table))

    def test_partition_complete_disjoint(self):
        _, e, _, effective = self.prepare(3)
        rows = adapter._rows(effective.table.select(list(adapter.METADATA_COLUMNS)), pa)
        key = lambda r: (r.location_id, r.forecast_origin, r.horizon_hours)
        retained, excluded = set(map(key, rows)), set(map(key, effective.excluded_rows))
        self.assertFalse(retained & excluded)
        self.assertEqual(retained | excluded, set(map(key, e.original_train.rows)))

    def test_repeatable_content(self):
        _, e, sources = fixture(6)
        a = materializer.prepare_effective_train(materializer.authenticate_train_bytes(sources, e), e)
        b = materializer.prepare_effective_train(materializer.authenticate_train_bytes(tuple(reversed(sources)), e), e)
        self.assertEqual(materializer._parquet_bytes(a.table), materializer._parquet_bytes(b.table))
        self.assertEqual(materializer._documents(a), materializer._documents(b))

    def test_actual_cutoff_not_hardcoded(self):
        def change(f, h):
            # Remove first Validation row in fixture; authenticated count changes.
            path = f.path("validation", h)
            f.replace_file(path, f.tables[path].slice(1))
            f.m["datasets"][next(k for k in f.m["datasets"] if k.endswith("validation/horizon_3h"))]["rows"] = 2
        _, e, sources = fixture(3, change)
        effective = materializer.prepare_effective_train(materializer.authenticate_train_bytes(sources, e), e)
        self.assertEqual((effective.table.num_rows, len(effective.excluded_rows)), (10, 2))

    def test_invalid_checksum_before_decode(self):
        _, e, sources = fixture()
        bad = (replace(sources[0], raw=sources[0].raw+b"tamper"),)
        with patch.object(materializer.pq, "ParquetFile", side_effect=AssertionError("Unexpected decode")):
            with self.assertRaisesRegex(ContractError, "checksum"):
                materializer.authenticate_train_bytes(bad, e)

    def test_wrong_source_identity(self):
        _, e, sources = fixture()
        bad = (replace(sources[0], identity=replace(sources[0].identity, sha256="0"*64)),)
        with self.assertRaises(ContractError): materializer.authenticate_train_bytes(bad, e)

    def test_test_path_refused_before_decode(self):
        _, e, sources = fixture()
        bad = (replace(sources[0], identity=FileIdentity(sources[0].identity.path.replace("/train/", "/test/"), sources[0].identity.sha256)),)
        with patch.object(materializer.pq, "ParquetFile", side_effect=AssertionError("Test decode")):
            with self.assertRaisesRegex(ContractError, "roster"):
                materializer.authenticate_train_bytes(bad, e)

    def test_validation_source_not_accepted_for_values(self):
        f, e, sources = fixture()
        identity = e.original_validation.identity.source_files[0]
        with self.assertRaises(ContractError):
            materializer.authenticate_train_bytes(sources+(materializer.SourceParquetBytes(identity, f.data[identity.path]),), e)

    def test_wrong_plan_binding(self):
        _, e, source, _ = self.prepare()
        with self.assertRaisesRegex(ContractError, "binding"):
            materializer.prepare_effective_train(replace(source, plan_sha256="0"*64), e)

    def test_wrong_membership(self):
        _, e, source, _ = self.prepare()
        table = source.table.slice(1)
        bad = replace(source, table=table, input_table_binding_sha256=materializer.table_binding(table))
        with self.assertRaises(ContractError): materializer.prepare_effective_train(bad, e)

    def test_rehashed_modified_values_not_authenticated(self):
        _, e, source, _ = self.prepare()
        table = source.table.set_column(0, source.table.column_names[0], pa.array([999.0]*12))
        bad = replace(source, table=table, input_table_binding_sha256=materializer.table_binding(table))
        with self.assertRaisesRegex(ContractError, "authenticated original"):
            materializer.prepare_effective_train(bad, e)

    def test_no_repurge(self):
        _, e, source, effective = self.prepare(6)
        bad = replace(source, table=effective.table, input_table_binding_sha256=materializer.table_binding(effective.table))
        with self.assertRaisesRegex(ContractError, "never re-purge"):
            materializer.prepare_effective_train(bad, e)

    def test_unverified_table_rejected(self):
        _, e, source, _ = self.prepare()
        with self.assertRaises(ContractError): materializer.prepare_effective_train(source.table, e)

    def test_duplicate_keys_rejected(self):
        def change(f, h):
            path = f.path("train", h)
            f.replace_file(path, pa.concat_tables([f.tables[path].slice(0, 1), f.tables[path].slice(0, 1), f.tables[path].slice(2)]))
        with self.assertRaises(ContractError): fixture(change=change)

    def test_null_keys_rejected(self):
        def change(f, h): f.mutate_column("location_id", [None]+["CAN_THO_URBAN_CENTER"]*11)
        with self.assertRaises(ContractError): fixture(change=change)

    def test_null_timestamp_rejected(self):
        def change(f, h):
            path = f.path("train", h)
            values = f.tables[path]["target_time"].to_pylist()
            f.mutate_column("target_time", [None]+values[1:])
        with self.assertRaises(ContractError): fixture(change=change)

    def test_invalid_target_flag_rejected(self):
        def change(f, h): f.mutate_column("target_is_valid", [False]+[True]*11)
        with self.assertRaises(ContractError): fixture(change=change)

    def test_null_target_value_rejected_without_repair(self):
        def change(f, h): f.mutate_column("target_water_level", [None]+[1.0]*11)
        _, e, sources = fixture(change=change)
        with self.assertRaisesRegex(ContractError, "target values"):
            materializer.authenticate_train_bytes(sources, e)

    def test_nonfinite_target_value_rejected(self):
        def change(f, h): f.mutate_column("target_water_level", [float("inf")]+[1.0]*11)
        _, e, sources = fixture(change=change)
        with self.assertRaises(ContractError): materializer.authenticate_train_bytes(sources, e)

    def test_official_guard_rejects_unpurged_train(self):
        _, e, _ = fixture(6)
        with self.assertRaisesRegex(ValueError, "exceed"):
            materializer._boundary(e.original_train.rows, e.original_validation.rows)

    def test_missing_production_approval_before_values_or_output(self):
        with patch.object(materializer, "authenticate_train_bytes", side_effect=AssertionError("Read production values")), \
             patch.object(materializer, "SyntheticCohortWorkspace", side_effect=AssertionError("Output write")):
            with self.assertRaisesRegex(ContractError, "Production materialization denied"):
                materializer.materialize_production(request_fixture(), manifest_fixture())


class PublicationTests(unittest.TestCase):
    def publish_check(self, h):
        _, e, sources = fixture(h)
        with workspace() as w:
            receipt = w.materialize(sources, e)
            self.assertEqual(receipt.status, "PUBLISHED_UNCOMMITTED")
            result = w.inspect(sources, e)
            manifest = result["manifest"]
            self.assertEqual(result["status"], "ORPHAN_OUTPUT")
            self.assertFalse(result["checkpoint_committed"])
            self.assertFalse(result["approved_for_final_training"])
            self.assertEqual(manifest["retained_rows"], 12-h)
            self.assertEqual(manifest["excluded_rows"], h)
            self.assertEqual(len(manifest["artifact_inventory"]), 4)
            self.assertEqual(manifest["shared_algorithms"], list(materializer.ALGORITHMS))
            self.assertEqual(manifest["shared_feature_sets"], list(materializer.FEATURE_SETS))
            self.assertEqual(manifest["materialization_status"], "MATERIALIZED_VERIFIED")
            self.assertEqual(manifest["preprocessing_states"], "NOT_CREATED")
            self.assertEqual(len(manifest["content_sha256"]), 64)
            self.assertFalse(w.root.is_relative_to(__import__("pathlib").Path("D:/TLCN")))

    def test_parquet_publication_horizon1(self): self.publish_check(1)
    def test_parquet_publication_horizon3(self): self.publish_check(3)
    def test_parquet_publication_horizon6(self): self.publish_check(6)

    def test_deterministic_output_across_workspaces(self):
        _, e, sources = fixture()
        with workspace() as a, workspace() as b:
            ra = a.materialize(sources, e)
            rb = b.materialize(sources, e)
            self.assertEqual(ra.manifest_sha256, rb.manifest_sha256)
            self.assertEqual(a.inspect(sources, e)["manifest"], b.inspect(sources, e)["manifest"])

    def test_existing_destination_never_overwritten(self):
        _, e, sources = fixture()
        with workspace() as w:
            w.materialize(sources, e)
            before = w.inspect(sources, e)
            with self.assertRaises(materializer.publication.PublicationFailure): w.materialize(sources, e)
            self.assertEqual(before, w.inspect(sources, e))

    def test_failure_after_data_not_success(self):
        _, e, sources = fixture()
        with workspace() as w:
            def inject(point, path):
                if point == "after_data": raise RuntimeError("Synthetic crash")
            with self.assertRaises(materializer.publication.PublicationFailure) as caught:
                w.materialize(sources, e, inject=inject)
            self.assertEqual(caught.exception.state, "INTERRUPTED")
            self.assertFalse(__import__("pathlib").Path(caught.exception.destination).exists())

    def test_tampered_parquet_before_publication(self):
        _, e, sources = fixture()
        with workspace() as w:
            def inject(point, path):
                if point == "before_publish": (path/"train.parquet").write_bytes(b"partial parquet")
            with self.assertRaises(materializer.publication.PublicationFailure) as caught:
                w.materialize(sources, e, inject=inject)
            self.assertNotEqual(caught.exception.state, "ORPHAN_OUTPUT")
            self.assertFalse(__import__("pathlib").Path(caught.exception.destination).exists())

    def test_missing_inventory_before_publication(self):
        _, e, sources = fixture()
        with workspace() as w:
            def inject(point, path):
                if point == "before_publish": (path/"excluded_rows.json").unlink()
            with self.assertRaises(materializer.publication.PublicationFailure) as caught:
                w.materialize(sources, e, inject=inject)
            self.assertEqual(caught.exception.state, "FAILED_VALIDATION")

    def test_post_publish_crash_is_orphan(self):
        _, e, sources = fixture()
        with workspace() as w:
            def inject(point, path):
                if point == "after_publish_before_checkpoint": raise RuntimeError("Synthetic crash")
            with self.assertRaises(materializer.publication.PublicationFailure) as caught:
                w.materialize(sources, e, inject=inject)
            self.assertEqual(caught.exception.state, "ORPHAN_OUTPUT")
            self.assertEqual(w.inspect(sources, e)["status"], "ORPHAN_OUTPUT")
            with self.assertRaises(materializer.publication.PublicationFailure): w.materialize(sources, e)

    def test_guard_failure_blocks_staging(self):
        _, e, sources = fixture()
        with workspace() as w:
            # Inject only at the new adapter boundary, never alter official guard.
            with patch.object(materializer, "_boundary", side_effect=ValueError("Boundary FAIL")):
                with self.assertRaises(ValueError): w.materialize(sources, e)
            self.assertFalse((w.root/"ml").exists())

    def test_two_publishers_no_overwrite(self):
        _, e, sources = fixture()
        with workspace() as w:
            barrier = threading.Barrier(2)
            def inject(point, path):
                if point == "before_publish": barrier.wait(timeout=30)
            def publish():
                try: return w.materialize(sources, e, inject=inject)
                except materializer.publication.PublicationFailure as exc: return exc
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: publish(), range(2)))
            self.assertEqual(sum(type(r) is materializer.publication.PublicationReceipt for r in results), 1)
            self.assertEqual(sum(isinstance(r, materializer.publication.PublicationFailure) for r in results), 1)
            w.inspect(sources, e)

    def test_bad_run_path_blocked(self):
        _, e, sources = fixture()
        with workspace() as w:
            for bad in ("../escape", "tabular_cv_v1", "C:/test", "CON"):
                with self.subTest(bad=bad), self.assertRaises(ContractError):
                    w.materialize(sources, e, final_run_id=bad)


if __name__ == "__main__":
    unittest.main()
