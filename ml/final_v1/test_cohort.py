"""Synthetic in-memory tests only; không mở CV DB, Parquet, state hoặc Docker.

File identities/counts trong fixtures là expected snapshots giả lập do test tạo.
Chúng không được coi là evidence đã xác thực của dữ liệu production.
"""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import FrozenInstanceError, fields, replace
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import unittest
from unittest.mock import patch

from ml.final_v1.policy import (APPROVAL_REFERENCE, ContractError, EXPERIMENT,
                                HISTORICAL_ITEMS, LOCATION, SUPERSESSIONS,
                                FinalBoundaryPolicy, canonical_json, digest)
from ml.final_v1.cohort import (CLOCK_V1, ORIGINAL, PLAN_ONLY, UNASSIGNED, BoundaryRow,
                                ClockContract, CohortMetadata, FileIdentity,
                                FinalCohortContract, HistoricalReferences,
                                SourceCohortIdentity, membership_digest,
                                plan_cohort, validate_plan)


def row(target, horizon, split):
    return BoundaryRow(LOCATION, target - timedelta(hours=horizon), horizon, target,
                       target - timedelta(hours=horizon + 1), True, True, split, EXPERIMENT)


def source_identity(split, horizon, rows):
    files = (FileIdentity(f"ml/data/splits/{EXPERIMENT}/{split}/horizon_{horizon}h/part-synthetic.parquet",
                          digest(dict(synthetic=split, horizon=horizon))),)
    x = SourceCohortIdentity(split, horizon, len(rows), membership_digest(rows),
                            dict(HISTORICAL_ITEMS)["split_manifest_sha256"], files, "")
    return replace(x, source_binding_sha256=digest(x.binding_payload()))


def fixture(horizon=1, *, train_targets=None, validation_targets=None):
    policy = FinalBoundaryPolicy()
    if train_targets is None:
        train_targets = [datetime(2023, 12, 31, hour) for hour in range(12, 24)]
    if validation_targets is None:
        validation_targets = [datetime(2024, 1, 1, hour) for hour in range(3)]
    tr = tuple(row(x, horizon, "train") for x in train_targets)
    va = tuple(row(x, horizon, "validation") for x in validation_targets)
    ti, vi = source_identity("train", horizon, tr), source_identity("validation", horizon, va)
    implementation = (FileIdentity("ml/final_v1/policy.py", digest("synthetic policy code")),
                      FileIdentity("ml/final_v1/cohort.py", digest("synthetic planner code")))
    contract = FinalCohortContract(EXPERIMENT, UNASSIGNED, horizon, (LOCATION,),
                                   HistoricalReferences(HISTORICAL_ITEMS), policy.policy_id,
                                   policy.policy_version, policy.sha256, APPROVAL_REFERENCE,
                                   CLOCK_V1, ti, vi, implementation, "")
    contract = replace(contract, final_implementation_sha256=digest(contract.implementation_payload()))
    return contract, CohortMetadata(ti, tr, CLOCK_V1), CohortMetadata(vi, va, CLOCK_V1), policy


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.c, self.train, self.val, self.policy = fixture()

    def plan(self, contract=None, train=None, val=None, policy=None):
        return plan_cohort(contract if contract is not None else self.c,
                           train if train is not None else self.train,
                           val if val is not None else self.val,
                           policy=policy if policy is not None else self.policy)

    def bad(self, pattern, **kwargs):
        with self.assertRaisesRegex(ContractError, pattern):
            self.plan(**kwargs)

    def changed_row(self, metadata, index=0, **changes):
        rows = list(metadata.rows)
        rows[index] = replace(rows[index], **changes)
        return replace(metadata, rows=tuple(rows))

    def check_horizon(self, horizon):
        c, tr, va, policy = fixture(horizon)
        p = plan_cohort(c, tr, va, policy=policy)
        self.assertEqual((p.original_train_count, p.retained_count, p.excluded_count,
                          p.validation_count), (12, 12-horizon, horizon, 3))
        self.assertEqual(p.effective_latest_train_target, p.earliest_validation_cutoff)
        validate_plan(p)

    def test_positive_horizon_1(self):
        self.check_horizon(1)

    def test_positive_horizon_3(self):
        self.check_horizon(3)

    def test_positive_horizon_6(self):
        self.check_horizon(6)

    def test_equality_is_retained_and_only_strictly_later_rows_excluded(self):
        p = self.plan()
        self.assertTrue(any(x.target_time == p.earliest_validation_cutoff for x in p.retained_membership))
        self.assertTrue(all(x.target_time > p.earliest_validation_cutoff for x in p.excluded_membership))

    def test_actual_validation_cutoff_not_calendar_formula(self):
        c, tr, va, policy = fixture(3, validation_targets=[datetime(2024, 1, 1, 3)])
        p = plan_cohort(c, tr, va, policy=policy)
        self.assertEqual(p.earliest_validation_cutoff, datetime(2023, 12, 31, 23))
        self.assertEqual((p.retained_count, p.excluded_count), (12, 0))

    def test_boundary_can_be_strictly_less_than_cutoff(self):
        c, tr, va, policy = fixture(train_targets=[datetime(2023, 12, 30, 12)])
        p = plan_cohort(c, tr, va, policy=policy)
        self.assertLess(p.effective_latest_train_target, p.earliest_validation_cutoff)

    def test_validation_unchanged(self):
        p = self.plan()
        self.assertEqual(p.validation_membership, self.val.rows)
        self.assertEqual(p.validation_membership_sha256, self.c.validation.membership_sha256)

    def test_inputs_not_mutated_even_when_lists_are_supplied(self):
        tr, va = replace(self.train, rows=list(self.train.rows)), replace(self.val, rows=list(self.val.rows))
        before = deepcopy((self.c, tr, va, self.policy))
        p = self.plan(train=tr, val=va)
        self.assertEqual(before, (self.c, tr, va, self.policy))
        tr.rows.clear()
        self.assertEqual(p.original_train_count, 12)
        validate_plan(p)

    def test_repeatable_digest(self):
        self.assertEqual(self.plan(), self.plan())

    def test_input_row_order_does_not_change_plan_or_digest(self):
        reordered = self.plan(train=replace(self.train, rows=list(reversed(self.train.rows))),
                              val=replace(self.val, rows=list(reversed(self.val.rows))))
        self.assertEqual(self.plan(), reordered)

    def test_final_roster_order_does_not_change_digest(self):
        reordered = replace(self.c, final_implementation_files=tuple(reversed(self.c.final_implementation_files)))
        self.assertEqual(self.plan().plan_sha256, self.plan(contract=reordered).plan_sha256)

    def test_source_file_order_does_not_change_digest(self):
        second = FileIdentity(f"ml/data/splits/{EXPERIMENT}/train/horizon_1h/part-second.parquet", digest("second"))
        identity = replace(self.c.train, source_files=self.c.train.source_files + (second,))
        identity = replace(identity, source_binding_sha256=digest(identity.binding_payload()))
        contract = replace(self.c, train=identity)
        expected = self.plan(contract=contract, train=replace(self.train, identity=identity))
        reverse = replace(identity, source_files=tuple(reversed(identity.source_files)))
        actual = self.plan(contract=contract, train=replace(self.train, identity=reverse))
        self.assertEqual(expected, actual)

    def test_partition_is_disjoint_complete_and_metadata_only(self):
        p = self.plan()
        self.assertTrue(set(p.retained_membership).isdisjoint(p.excluded_membership))
        self.assertEqual(set(p.retained_membership) | set(p.excluded_membership), set(self.train.rows))
        self.assertEqual(p.status, PLAN_ONLY)
        self.assertEqual(p.effective_content_status, "NOT_MATERIALIZED")
        self.assertIsNone(p.effective_content_sha256)
        self.assertFalse(p.payload()["approved_for_execution"])

    def test_plan_and_nested_values_immutable(self):
        p = self.plan()
        with self.assertRaises(FrozenInstanceError):
            p.retained_count = 99
        with self.assertRaises(FrozenInstanceError):
            p.retained_membership[0].split = "validation"
        with self.assertRaises(FrozenInstanceError):
            p.contract.final_run_id = "changed"
        copied = p.payload()
        copied["counts"]["retained"] = 99
        validate_plan(p)

    def test_wrong_horizon(self):
        self.bad("Unsupported horizon", contract=replace(self.c, horizon=2))

    def test_bool_horizon_rejected(self):
        self.bad("Unsupported horizon", contract=replace(self.c, horizon=True))

    def test_wrong_location_scope(self):
        self.bad("exactly one approved location", contract=replace(self.c, location_scope=("OTHER",)))

    def test_multiple_location_scope(self):
        self.bad("exactly one approved location", contract=replace(self.c, location_scope=(LOCATION, "OTHER")))

    def test_wrong_row_location(self):
        self.bad("Wrong/multiple location", train=self.changed_row(self.train, location_id="OTHER"))

    def test_multiple_row_locations(self):
        self.bad("Wrong/multiple location", val=self.changed_row(self.val, location_id="OTHER"))

    def test_null_location_key(self):
        self.bad("location key", train=self.changed_row(self.train, location_id=None))

    def test_null_timestamps(self):
        for field in ("target_time", "forecast_origin", "feature_cutoff_time"):
            with self.subTest(field=field):
                self.bad("Null/unsupported timestamp", train=self.changed_row(self.train, **{field: None}))

    def test_duplicate_sample_and_target_keys(self):
        rows = self.train.rows[:-1] + (self.train.rows[0],)
        self.bad("Duplicate sample/target keys", train=replace(self.train, rows=rows))

    def test_invalid_target_flags(self):
        for field in ("target_is_valid", "target_usable"):
            for value in (False, None, 1):
                with self.subTest(field=field, value=value):
                    self.bad("flags", train=self.changed_row(self.train, **{field: value}))

    def test_wrong_split_label(self):
        self.bad("split or experiment", train=self.changed_row(self.train, split="validation"))

    def test_test_split_rejected_without_access(self):
        self.bad("Test is prohibited", val=self.changed_row(self.val, split="test"))

    def test_train_target_outside_interval(self):
        rows = (row(datetime(2024, 1, 1), 1, "train"),) + self.train.rows[1:]
        self.bad("outside approved split", train=replace(self.train, rows=rows))

    def test_validation_target_outside_interval(self):
        rows = (row(datetime(2023, 12, 31, 23), 1, "validation"),) + self.val.rows[1:]
        self.bad("outside approved split", val=replace(self.val, rows=rows))

    def test_wrong_experiment(self):
        self.bad("split or experiment", train=self.changed_row(self.train, experiment_id="other"))

    def test_row_horizon_mismatch(self):
        self.bad("Row horizon mismatch", train=self.changed_row(self.train, horizon_hours=3))

    def test_target_alignment_mismatch(self):
        self.bad("Temporal alignment", train=self.changed_row(self.train, target_time=datetime(2023, 12, 31, 13)))

    def test_cutoff_alignment_mismatch(self):
        self.bad("Temporal alignment", train=self.changed_row(self.train, feature_cutoff_time=datetime(2023, 12, 30, 1)))

    def test_timezone_aware_rejected_even_if_utc(self):
        self.bad("Timezone-aware", train=self.changed_row(self.train, target_time=datetime(2023, 12, 31, 12, tzinfo=timezone.utc)))

    def test_naive_timestamp_requires_explicit_clock_contract(self):
        self.bad("Explicit published naive clock", contract=replace(self.c, clock=None))

    def test_metadata_clock_required(self):
        self.bad("published clock", train=replace(self.train, clock=None))

    def test_unsupported_clock_representation(self):
        self.bad("Explicit published naive clock", contract=replace(self.c, clock=ClockContract("UTC", "instant", 1)))

    def test_malformed_timestamp(self):
        self.bad("Malformed timestamp", train=self.changed_row(self.train, target_time="not-a-time"))

    def test_invalid_calendar_date(self):
        self.bad("Malformed timestamp", train=self.changed_row(self.train, target_time="2023-02-30T12:00:00"))

    def test_fractional_timestamp_not_rounded(self):
        self.bad("no rounding", train=self.changed_row(self.train, target_time=datetime(2023, 12, 31, 12, microsecond=1)))

    def test_z_suffix_not_accepted(self):
        self.bad("Malformed timestamp", train=self.changed_row(self.train, target_time="2023-12-31T12:00:00Z"))

    def test_canonical_string_timestamps_equal_datetime_inputs(self):
        def string_rows(meta):
            return replace(meta, rows=tuple(replace(x, target_time=x.target_time.isoformat(),
                forecast_origin=x.forecast_origin.isoformat(), feature_cutoff_time=x.feature_cutoff_time.isoformat()) for x in meta.rows))
        self.assertEqual(self.plan(), self.plan(train=string_rows(self.train), val=string_rows(self.val)))

    def test_already_purged_stage_rejected(self):
        self.bad("never re-purge", train=replace(self.train, stage="FINAL_EFFECTIVE"))

    def test_incomplete_original_rows_cannot_be_repurged(self):
        p = self.plan()
        self.bad("Original row count mismatch", train=replace(self.train, rows=p.retained_membership))

    def test_source_kind_already_purged_rejected(self):
        wrong = replace(self.c.train, kind="FINAL_EFFECTIVE")
        self.bad("already-purged", contract=replace(self.c, train=wrong))

    def test_missing_original_membership_evidence(self):
        self.bad("original membership evidence", contract=replace(self.c, train=replace(self.c.train, membership_sha256=None)))

    def test_missing_source_files(self):
        self.bad("Missing original source-file evidence", contract=replace(self.c, train=replace(self.c.train, source_files=())))

    def test_missing_original_content_binding(self):
        self.bad("original content/source binding", contract=replace(self.c, train=replace(self.c.train, source_binding_sha256=None)))

    def test_source_manifest_mismatch(self):
        wrong = replace(self.c.train, source_manifest_sha256="0"*64)
        self.bad("Source manifest mismatch", contract=replace(self.c, train=wrong))

    def test_source_file_tampering_rejected(self):
        wrong = replace(self.c.train, source_files=(replace(self.c.train.source_files[0], sha256="0"*64),))
        self.bad("source binding mismatch", contract=replace(self.c, train=wrong))

    def test_metadata_source_identity_mismatch(self):
        wrong = replace(self.train.identity, membership_sha256="0"*64)
        wrong = replace(wrong, source_binding_sha256=digest(wrong.binding_payload()))
        self.bad("evidence differs from contract", train=replace(self.train, identity=wrong))

    def test_test_or_arbitrary_source_path_rejected(self):
        wrong = replace(self.c.train, source_files=(FileIdentity("ml/data/splits/test/part.parquet", "0"*64),))
        self.bad("outside approved Train/Validation", contract=replace(self.c, train=wrong))

    def test_source_path_traversal_rejected(self):
        wrong = replace(self.c.train, source_files=(FileIdentity("../test.parquet", "0"*64),))
        self.bad("canonical relative POSIX", contract=replace(self.c, train=wrong))

    def test_policy_version_mismatch(self):
        self.bad("Policy/version", policy=replace(self.policy, policy_version=2))

    def test_contract_policy_digest_mismatch(self):
        self.bad("Policy/version/digest", contract=replace(self.c, policy_sha256="0"*64))

    def test_policy_approval_does_not_authorize_materialization(self):
        self.bad("execution is not authorized", policy=replace(self.policy, materialization_authorized=True))

    def test_policy_supersedes_exactly_two_final_clauses(self):
        self.assertEqual(len(self.policy.payload()["supersessions"]), 2)
        self.assertEqual(tuple(x["path"] for x in self.policy.payload()["supersessions"]), tuple(x[0] for x in SUPERSESSIONS))
        self.bad("Policy/version", policy=replace(self.policy, supersessions=()))

    def test_validation_empty(self):
        self.bad("cannot be empty", val=replace(self.val, rows=()))

    def test_train_empty(self):
        self.bad("cannot be empty", train=replace(self.train, rows=()))

    def test_boundary_impossible_when_all_train_rows_are_late(self):
        c, tr, va, policy = fixture(6, train_targets=[datetime(2023, 12, 31, h) for h in range(18, 24)])
        with self.assertRaisesRegex(ContractError, "no retained Train rows"):
            plan_cohort(c, tr, va, policy=policy)

    def test_frozen_selection_mismatch(self):
        refs = tuple((k, "0"*64 if k == "frozen_selection_sha256" else v) for k, v in HISTORICAL_ITEMS)
        self.bad("frozen selection identity mismatch", contract=replace(self.c, historical=HistoricalReferences(refs)))

    def test_historical_source_identity_mismatch(self):
        refs = tuple((k, "0"*64 if k == "source_identity_sha256" else v) for k, v in HISTORICAL_ITEMS)
        self.bad("Historical/source manifest", contract=replace(self.c, historical=HistoricalReferences(refs)))

    def test_membership_tampering_with_same_count(self):
        rows = (row(datetime(2023, 12, 30, 12), 1, "train"),) + self.train.rows[1:]
        self.bad("Tampered original membership", train=replace(self.train, rows=rows))

    def test_wrong_original_expected_count(self):
        wrong = replace(self.c.train, expected_rows=13)
        wrong = replace(wrong, source_binding_sha256=digest(wrong.binding_payload()))
        self.bad("Original row count mismatch", contract=replace(self.c, train=wrong), train=replace(self.train, identity=wrong))

    def test_final_run_id_cannot_be_cv_run(self):
        self.bad("new Final run ID", contract=replace(self.c, final_run_id="tabular_cv_v1"))

    def test_final_identity_mismatch(self):
        self.bad("Final implementation identity mismatch", contract=replace(self.c, final_implementation_sha256="0"*64))

    def test_final_roster_cannot_be_historical_namespace(self):
        wrong = (FileIdentity("ml/src/train_models.py", "0"*64),)
        self.bad("separate namespace", contract=replace(self.c, final_implementation_files=wrong))

    def test_wrong_retained_count_even_after_rehash(self):
        p = replace(self.plan(), retained_count=99)
        p = replace(p, plan_sha256=digest(p.payload(include_checksum=False)))
        with self.assertRaisesRegex(ContractError, "counts/membership/boundary"):
            validate_plan(p)

    def test_wrong_excluded_count_even_after_rehash(self):
        p = replace(self.plan(), excluded_count=99)
        p = replace(p, plan_sha256=digest(p.payload(include_checksum=False)))
        with self.assertRaisesRegex(ContractError, "counts/membership/boundary"):
            validate_plan(p)

    def test_wrong_boundary_even_after_rehash(self):
        p = replace(self.plan(), earliest_validation_cutoff=datetime(2023, 12, 31, 21))
        p = replace(p, plan_sha256=digest(p.payload(include_checksum=False)))
        with self.assertRaisesRegex(ContractError, "counts/membership/boundary"):
            validate_plan(p)

    def test_invalid_contract_in_tampered_plan_fails_clearly(self):
        p = replace(self.plan(), contract=replace(self.c, clock=None))
        with self.assertRaisesRegex(ContractError, "Explicit published naive clock"):
            validate_plan(p)

    def test_tampered_retained_membership_after_rehash(self):
        p = self.plan()
        p = replace(p, retained_membership=p.retained_membership[:-1])
        p = replace(p, plan_sha256=digest(p.payload(include_checksum=False)))
        with self.assertRaises(ContractError):
            validate_plan(p)

    def test_no_fabricated_effective_content_digest(self):
        with self.assertRaisesRegex(ContractError, "not been materialized"):
            validate_plan(replace(self.plan(), effective_content_sha256="0"*64))

    def test_no_materialized_or_execution_status(self):
        for status in ("MATERIALIZED", "APPROVED_FOR_EXECUTION", "VERIFIED_FROM_AUTHENTICATED_DATA"):
            with self.subTest(status=status), self.assertRaisesRegex(ContractError, "Only PLAN_ONLY"):
                validate_plan(replace(self.plan(), status=status))

    def test_no_old_preprocessing_fallback(self):
        p = replace(self.plan(), preprocessing="existing_official_v2")
        p = replace(p, plan_sha256=digest(p.payload(include_checksum=False)))
        with self.assertRaises(ContractError):
            validate_plan(p)

    def test_plan_checksum_required(self):
        with self.assertRaisesRegex(ContractError, "Plan checksum"):
            validate_plan(replace(self.plan(), plan_sha256="0"*64))

    def test_self_checksum_excluded_only_from_hash_input(self):
        p = self.plan()
        self.assertNotIn("plan_sha256", p.payload(include_checksum=False))
        self.assertEqual(p.plan_sha256, digest(p.payload(include_checksum=False)))
        self.assertEqual(p.payload()["plan_sha256"], p.plan_sha256)

    def test_digest_domains_are_distinct(self):
        p = self.plan()
        self.assertEqual(len({p.plan_sha256, self.policy.sha256, p.original_membership_sha256,
                              p.retained_membership_sha256, p.excluded_membership_sha256,
                              self.c.train.source_binding_sha256}), 6)

    def test_canonical_serialization_settings(self):
        self.assertEqual(canonical_json({"b": 1.0, "a": "\u1ec7"}), '{"a":"\\u1ec7","b":1.0}')
        self.assertFalse(self.plan().canonical().endswith("\n"))
        self.assertNotIn('"created_at"', self.plan().canonical())
        for number in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                canonical_json({"x": number})

    def test_sha256_uses_exact_utf8_bytes(self):
        p = self.plan()
        raw = canonical_json(p.payload(include_checksum=False)).encode("utf-8")
        self.assertEqual(p.plan_sha256, hashlib.sha256(raw).hexdigest())

    def test_no_target_values_or_feature_matrix_input(self):
        self.assertNotIn("target_water_level", {f.name for f in fields(BoundaryRow)})
        self.assertFalse(any("feature_matrix" in f.name for f in fields(BoundaryRow)))
        class ForbiddenDuck:
            @property
            def target_water_level(self):
                raise AssertionError("Target value must never be read")
        self.bad("Only BoundaryRow", train=replace(self.train, rows=(ForbiddenDuck(),)))

    def test_pure_planner_has_no_file_process_network_or_database_io(self):
        forbidden = ["builtins.open", "pathlib.Path.open", "pathlib.Path.read_text",
                     "pathlib.Path.write_text", "os.open", "os.mkdir", "os.rename",
                     "os.remove", "subprocess.run", "sqlite3.connect", "socket.socket"]
        with ExitStack() as stack:
            for name in forbidden:
                stack.enter_context(patch(name, side_effect=AssertionError("Forbidden I/O: " + name)))
            p = self.plan()
            validate_plan(p)

    def test_no_ml_workers_or_backends_imported(self):
        for name in ("cv_runner", "train_models", "pyspark", "sklearn", "xgboost"):
            self.assertNotIn(name, sys.modules)

    def test_hash_randomization_independent_across_processes(self):
        code = ("from ml.final_v1.test_cohort import fixture; "
                "from ml.final_v1.cohort import plan_cohort; "
                "c,t,v,p=fixture(6); print(plan_cohort(c,t,v,policy=p).plan_sha256)")
        hashes = []
        for seed in ("1", "27391"):
            env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run([sys.executable, "-B", "-c", code], env=env,
                                    capture_output=True, text=True, check=True, timeout=20,
                                    cwd=str(Path(__file__).resolve().parents[2]))
            hashes.append(result.stdout.strip())
        c, tr, va, p = fixture(6)
        self.assertEqual(hashes, [plan_cohort(c, tr, va, policy=p).plan_sha256]*2)


if __name__ == "__main__":
    unittest.main()
