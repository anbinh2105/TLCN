"""Synthetic Arrow buffers and isolated temporary filesystem fixtures only.

The private mechanism receives an explicit synthetic trust anchor. The public
production entry is separately tested to refuse it; no production anchor,
authorization/policy validator, or V1 implementation is patched or relaxed.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq

from ml.final_v1 import metadata_adapter as adapter
from ml.final_v1.authorization import (
    FinalPlanOnlyAuthorization, PlanningBindings, POLICY_SHA256, PLANNER_SHA256,
)
from ml.final_v1.cohort import membership_digest, validate_metadata, validate_plan
from ml.final_v1.policy import ContractError, EXPERIMENT, HISTORICAL_ITEMS, LOCATION, FinalBoundaryPolicy
from ml.final_v1.test_cohort import row


class ReadOnlyBuffer(io.BytesIO):
    def write(self, *args):
        raise AssertionError("Adapter attempted a file write")

    def truncate(self, *args):
        raise AssertionError("Adapter attempted file truncation")


class SyntheticFiles:
    """No disk access; pinned fixture bytes, counts and paths are test-only."""
    def __init__(self):
        self.root = Path(tempfile.gettempdir()).anchor
        self.data = {}
        self.opened = []
        self.features = [f"synthetic_feature_{i}" for i in range(26)]
        self.columns = self.features + list(adapter.METADATA_COLUMNS) + ["target_water_level"]
        self.tables = {}
        self.m = dict(schema_version=1, experiment_id=EXPERIMENT, test_included=False,
                      validation_status="PASS", split_assignment="target_time",
                      business_timezone="Asia/Ho_Chi_Minh",
                      timestamp_representation="business wall-clock columns in UTC Spark session",
                      feature_manifest_sha256=dict(HISTORICAL_ITEMS)["feature_manifest_sha256"],
                      feature_sets=dict(minimal=self.features[:9], core=self.features[:19], extended=self.features),
                      columns=self.columns, datasets={}, output_sha256={})
        for h in (1, 3, 6):
            for split in ("train", "validation"):
                targets = ([datetime(2023, 12, 31, hour) for hour in range(12, 24)] if split == "train"
                           else [datetime(2024, 1, 1, hour) for hour in range(3)])
                rows = [row(x, h, split) for x in targets]
                fields = {n: pa.array([1.25]*len(rows), type=pa.float64()) for n in self.features}
                for n in adapter.METADATA_COLUMNS:
                    typ = (pa.timestamp("ns") if n in adapter.TIMES else pa.bool_() if n in
                           ("target_is_valid", "target_usable") else pa.int64() if n == "horizon_hours"
                           else pa.string())
                    fields[n] = pa.array([getattr(x, n) for x in rows], type=typ)
                fields["target_water_level"] = pa.array([98765.4321]*len(rows))
                path = self.path(split, h)
                self.tables[path] = pa.table(fields)
                self.m["datasets"][f"{EXPERIMENT}/{split}/horizon_{h}h"] = dict(
                    split=split, horizon_hours=h, rows=len(rows),
                    interval=(["2021-01-01 00:00:00", "2024-01-01 00:00:00"] if split == "train"
                              else ["2024-01-01 00:00:00", "2025-01-01 00:00:00"]))
                self.replace_file(path, self.tables[path])

    def path(self, split="train", h=1):
        return f"ml/data/splits/{EXPERIMENT}/{split}/horizon_{h}h/part-synthetic.parquet"

    def replace_file(self, path, table, *, int96=True):
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, use_deprecated_int96_timestamps=int96)
        raw = sink.getvalue().to_pybytes()
        self.data[path] = raw
        self.m["output_sha256"][path[len("ml/data/splits/"):]] = hashlib.sha256(raw).hexdigest()

    def mutate_column(self, name, values, *, split="train", h=1, typ=None, int96=True):
        path = self.path(split, h)
        t = self.tables[path]
        arr = pa.array(values, type=typ or t[name].type)
        changed = t.set_column(t.column_names.index(name), name, arr)
        self.replace_file(path, changed, int96=int96)

    @property
    def raw(self):
        return json.dumps(self.m, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

    @contextmanager
    def open(self, path, authorize):
        authorize()
        relative = path.relative_to(Path(self.root)).as_posix()
        if relative not in self.data:
            raise AssertionError("Unapproved file opened")
        self.opened.append(relative)
        with ReadOnlyBuffer(self.data[relative]) as stream:
            yield stream


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.f = SyntheticFiles()
        self.auth = FinalPlanOnlyAuthorization()
        self.policy = FinalBoundaryPolicy()
        self.bindings = PlanningBindings(HISTORICAL_ITEMS, self.policy.policy_id, 1, POLICY_SHA256, PLANNER_SHA256)

    def arguments(self, h=1):
        return dict(manifest_raw=self.f.raw, anchor=hashlib.sha256(self.f.raw).hexdigest(),
                    file_roster=adapter._roster(self.f.m, h), horizon=h,
                    authorization=self.auth, authorization_sha256=adapter.AUTHORIZATION_SHA256,
                    bindings=self.bindings, policy=self.policy, approval_reference=adapter.STEP_APPROVAL,
                    _open=self.f.open)

    def plan(self, h=1, **changes):
        kwargs = self.arguments(h)
        kwargs.update(changes)
        return adapter._plan_with_anchor(self.f.root, **kwargs)

    def reject_before_io(self, **changes):
        with self.assertRaises((ContractError, TypeError)):
            self.plan(**changes)
        self.assertEqual(self.f.opened, [])

    def test_positive_horizon_1(self):
        self.check_horizon(1)

    def test_positive_horizon_3(self):
        self.check_horizon(3)

    def test_positive_horizon_6(self):
        self.check_horizon(6)

    def check_horizon(self, h):
        result = self.plan(h)
        p = result.authorized_plan.plan
        validate_plan(p)
        self.assertEqual((p.original_train_count, p.validation_count), (12, 3))
        self.assertEqual((p.excluded_count, p.retained_count), (h, 12-h))
        self.assertEqual(p.effective_latest_train_target, p.earliest_validation_cutoff)
        self.assertEqual(p.validation_membership_sha256, result.original_validation.identity.membership_sha256)
        self.assertEqual(result.projected_columns, adapter.METADATA_COLUMNS)
        self.assertEqual(set(self.f.opened), set(self.arguments(h)["file_roster"]))
        self.assertEqual(result.manifest_sha256, self.arguments(h)["anchor"])
        self.assertNotEqual(result.manifest_sha256, adapter.MANIFEST_SHA256)

    def test_authorization_before_each_file_read(self):
        # An invalid authorization cannot even reach the test reader.
        self.reject_before_io(authorization_sha256="0"*64)

    def test_projection_never_includes_target_or_features(self):
        original = pq.ParquetFile
        seen = []
        class Spy:
            def __init__(self, *args, **kwargs):
                self.actual = original(*args, **kwargs)
            def __getattr__(self, key):
                return getattr(self.actual, key)
            def read(self, *, columns, use_threads):
                seen.append(tuple(columns))
                if tuple(columns) != adapter.METADATA_COLUMNS:
                    raise AssertionError("Unapproved values projection")
                return self.actual.read(columns=columns, use_threads=use_threads)
        with patch.object(pq, "ParquetFile", Spy):
            self.plan()
        self.assertEqual(seen, [adapter.METADATA_COLUMNS]*2)

    def test_source_authentication_before_projection_and_planner(self):
        self.f.data[self.f.path()] += b"tampered"
        with patch.object(pq, "ParquetFile", side_effect=AssertionError("Reached footer")), \
                patch.object(adapter, "plan_authorized_metadata", side_effect=AssertionError("Reached planner")):
            with self.assertRaisesRegex(ContractError, "checksum"):
                self.plan()

    def test_public_entry_refuses_synthetic_anchor(self):
        args = self.arguments()
        del args["anchor"], args["_open"]
        with self.assertRaisesRegex(ContractError, "manifest checksum"):
            adapter.plan_metadata(self.f.root, **args)
        self.assertEqual(self.f.opened, [])

    def test_public_roster_refuses_synthetic_manifest(self):
        with self.assertRaises(ContractError):
            adapter.published_roster(self.f.raw, 1)

    def test_roster_order_independent_and_repeatable(self):
        first = self.plan()
        second = self.plan(file_roster=tuple(reversed(self.arguments()["file_roster"])))
        self.assertEqual(first.sha256, second.sha256)
        self.assertEqual(first.authorized_plan.plan.plan_sha256, second.authorized_plan.plan.plan_sha256)

    def test_inputs_and_source_bytes_unchanged(self):
        before = deepcopy((self.f.m, self.f.data, self.auth, self.policy, self.bindings))
        self.plan()
        self.assertEqual(before, (self.f.m, self.f.data, self.auth, self.policy, self.bindings))

    def test_no_file_writes_or_process_network_checkpoint_operations(self):
        with patch("builtins.open", side_effect=AssertionError("Unexpected filesystem access")), \
                patch("socket.socket", side_effect=AssertionError("Network")), \
                patch("subprocess.Popen", side_effect=AssertionError("Process")), \
                patch("sqlite3.connect", side_effect=AssertionError("Checkpoint")):
            self.plan()

    def test_missing_authorization(self):
        self.reject_before_io(authorization=None)

    def test_wrong_step_approval(self):
        self.reject_before_io(approval_reference="STEP 9F.7d-A")

    def test_wrong_policy(self):
        self.reject_before_io(policy=replace(self.policy, policy_version=2))

    def test_wrong_planner_binding(self):
        self.reject_before_io(bindings=replace(self.bindings, planner_implementation_sha256="0"*64))

    def test_wrong_source_binding(self):
        self.reject_before_io(bindings=replace(self.bindings, historical=()))

    def test_wrong_horizon(self):
        self.reject_before_io(horizon=2)

    def test_test_split_and_path(self):
        self.reject_before_io(file_roster=(self.f.path("test"),))

    def test_path_traversal(self):
        self.reject_before_io(file_roster=(self.f.path().replace("part-synthetic", "../part-synthetic"),))

    def test_unauthenticated_file(self):
        self.reject_before_io(file_roster=(self.f.path().replace("part-synthetic", "unknown"),
                                          self.f.path("validation")))

    def test_missing_validation(self):
        self.reject_before_io(file_roster=(self.f.path(),))

    def test_duplicate_file_roster(self):
        self.reject_before_io(file_roster=self.arguments()["file_roster"]*2)

    def test_wrong_split_path(self):
        self.reject_before_io(file_roster=(self.f.path("validation", 3), self.f.path()))

    def test_missing_or_tampered_manifest(self):
        self.reject_before_io(manifest_raw=b"{}")

    def test_wrong_source_manifest_semantics(self):
        self.f.m["test_included"] = True
        self.reject_before_io()

    def test_test_path_hidden_in_manifest(self):
        self.f.m["output_sha256"][f"{EXPERIMENT}/test/horizon_1h/part.parquet"] = "0"*64
        self.reject_before_io()

    def test_wrong_schema_columns(self):
        p = self.f.path()
        self.f.replace_file(p, self.f.tables[p].drop(["split"]))
        with self.assertRaisesRegex(ContractError, "schema columns"):
            self.plan()

    def test_wrong_horizon_values(self):
        self.f.mutate_column("horizon_hours", [3]*12)
        with self.assertRaisesRegex(ContractError, "Row horizon"):
            self.plan()

    def test_wrong_split_values(self):
        self.f.mutate_column("split", ["validation"]*12)
        with self.assertRaisesRegex(ContractError, "split or experiment"):
            self.plan()

    def test_duplicate_keys(self):
        p = self.f.path()
        self.f.replace_file(p, pa.concat_tables([self.f.tables[p].slice(0, 1), self.f.tables[p].slice(0, 11)]))
        with self.assertRaisesRegex(ContractError, "Duplicate"):
            self.plan()

    def test_null_keys(self):
        self.f.mutate_column("location_id", [None]+[LOCATION]*11)
        with self.assertRaisesRegex(ContractError, "location key"):
            self.plan()

    def test_null_timestamps(self):
        p = self.f.path()
        self.f.mutate_column("target_time", [None]+self.f.tables[p]["target_time"].to_pylist()[1:])
        with self.assertRaisesRegex(ContractError, "Null/non-hourly"):
            self.plan()

    def test_fractional_timestamp_not_truncated(self):
        p = self.f.path()
        ns = self.f.tables[p]["target_time"].cast(pa.int64()).to_pylist()
        ns[0] += 1
        self.f.mutate_column("target_time", ns, typ=pa.timestamp("ns"))
        with self.assertRaisesRegex(ContractError, "Null/non-hourly"):
            self.plan()

    def test_timezone_tag_not_converted(self):
        p = self.f.path()
        table = self.f.tables[p]
        for name in adapter.TIMES:
            table = table.set_column(table.column_names.index(name), name,
                                     pa.array(table[name].to_pylist(), type=pa.timestamp("ns", tz="UTC")))
        self.f.replace_file(p, table, int96=False)
        with self.assertRaisesRegex(ContractError, "timezone-naive"):
            self.plan()

    def test_invalid_target_flags(self):
        self.f.mutate_column("target_is_valid", [False]+[True]*11)
        with self.assertRaisesRegex(ContractError, "flags"):
            self.plan()

    def test_invalid_usable_flags(self):
        self.f.mutate_column("target_usable", [None]+[True]*11)
        with self.assertRaisesRegex(ContractError, "flags"):
            self.plan()

    def test_already_purged_train(self):
        p = self.f.path()
        self.f.replace_file(p, self.f.tables[p].slice(0, 11))
        with self.assertRaisesRegex(ContractError, "already-purged"):
            self.plan()

    def test_tampered_membership_rejected_by_v1_validator(self):
        result = self.plan()
        tr = result.original_train
        altered = replace(tr, rows=tuple(reversed(tr.rows[1:])))
        with self.assertRaises(ContractError):
            validate_metadata(altered, tr.identity, result.authorized_plan.plan.contract)

    def test_multiple_locations(self):
        self.f.mutate_column("location_id", ["OTHER"]+[LOCATION]*11)
        with self.assertRaisesRegex(ContractError, "location"):
            self.plan()

    def test_temporal_alignment(self):
        p = self.f.path()
        values = self.f.tables[p]["feature_cutoff_time"].to_pylist()
        values[0] -= timedelta(hours=1)
        self.f.mutate_column("feature_cutoff_time", values)
        with self.assertRaisesRegex(ContractError, "alignment"):
            self.plan()

    def test_temporal_ordering(self):
        p = self.f.path()
        self.f.replace_file(p, self.f.tables[p].take(pa.array(list(reversed(range(12))))))
        with self.assertRaisesRegex(ContractError, "ordering"):
            self.plan()

    def test_no_columns_override_for_target_feature_values(self):
        args = self.arguments()
        del args["anchor"], args["_open"]
        with self.assertRaises(TypeError):
            adapter.plan_metadata(self.f.root, **args, columns=["target_water_level"])
        self.assertEqual(self.f.opened, [])

    def test_no_output_write_parameter(self):
        args = self.arguments()
        del args["anchor"], args["_open"]
        with self.assertRaises(TypeError):
            adapter.plan_metadata(self.f.root, **args, output_path="purged.parquet")
        self.assertEqual(self.f.opened, [])

    def test_readonly_filesystem_backend(self):
        with tempfile.TemporaryDirectory(prefix="tlcn_metadata_synthetic_") as temp:
            path = Path(temp)/"synthetic.bin"
            path.write_bytes(b"synthetic metadata fixture")
            guard = Mock()
            with adapter._readonly_file(path, guard) as stream:
                self.assertEqual(stream.read(), b"synthetic metadata fixture")
                with self.assertRaises(io.UnsupportedOperation):
                    stream.write(b"forbidden")
            self.assertGreater(guard.call_count, 0)
            self.assertEqual(path.read_bytes(), b"synthetic metadata fixture")

    def test_filesystem_authorization_failure_precedes_open(self):
        guard = Mock(side_effect=ContractError("denied"))
        with self.assertRaisesRegex(ContractError, "denied"):
            with adapter._readonly_file(Path(self.f.root)/"never_open", guard):
                self.fail("Unauthorized file opened")

    def test_directory_symlink_or_junction_escape_refused(self):
        with tempfile.TemporaryDirectory(prefix="tlcn_metadata_link_fixture_") as temp:
            base = Path(temp)
            target = base/"outside"
            target.mkdir()
            (target/"fixture.bin").write_bytes(b"synthetic only")
            link = base/"link"
            if os.name == "nt":
                import _winapi
                _winapi.CreateJunction(str(target), str(link))
            else:
                link.symlink_to(target, target_is_directory=True)
            with self.assertRaises((ContractError, OSError)):
                with adapter._readonly_file(link/"fixture.bin", lambda: None):
                    self.fail("Followed a symlink/junction")


if __name__ == "__main__":
    unittest.main()
