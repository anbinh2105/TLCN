"""Offline tests: production state machine, in-memory StateStore publication."""
import copy
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import unittest
from unittest.mock import patch
from uuid import uuid4

from ingestion.nifi import processing_contract as C
from ingestion.nifi import orchestration as O


class WindowPath:
    def __init__(self, store, name=""):
        self.store, self.name = store, name

    def __truediv__(self, name):
        return WindowPath(self.store, name)

    def exists(self):
        return self.name in self.store.files


class MemoryStore(C.StateStore):
    def __init__(self, group="forecast", state="READY", count=5):
        self.held = False
        self.files = {}
        self.root = WindowPath(self)
        self.saves = 0
        self.discoveries = 0
        self.config = copy.deepcopy(C.DEFAULT_CONFIG)
        self.baseline = {"disposition": "LEGACY_BASELINE_NOT_DYNAMIC_COMPLETION", "review_id": str(uuid4()),
                         "objects": {k: {"sha256": "0" * 64, "size": 1, "version_id": None} for k in C.LEGACY_KEYS},
                         "tables": {k: {"uuid": C.BASE[k][1], "snapshot_id": C.BASE[k][2],
                             "metadata_location": C.TABLES[k]["location"] + "/metadata/" + C.BASE[k][3],
                             "rows": C.BASE[k][4], "rows_sha256": "0" * 64,
                             "immutable_properties_sha256": "0" * 64} for k in C.TABLES}}
        stamp = datetime(2027, 1, 1)
        name = str(uuid4())
        key = C.PREFIX + group + "/ingest_date=2027-01-01/" + group + "_" + name + ".json"
        hourly = group == "forecast"
        times = [(stamp + (timedelta(hours=i) if hourly else timedelta(days=i))).strftime(
            "%Y-%m-%dT%H:%M" if hourly else "%Y-%m-%d") for i in range(count)]
        entry = {"bucket": "flood-lakehouse", "key": key, "sha256": "1" * 64, "size": 2,
                 "version_id": None, **C.path_identity(key), "count": count,
                 "valid_times": times, "rainfall_total_mm": float(count) if hourly else None}
        self.man = C.make_manifest([entry], self.config, self.baseline)
        self.current = C.new_receipt(self.man, str(uuid4()))
        stages = [("SILVER_IN_PROGRESS", None), ("SILVER_VERIFIED", "silver"),
                  ("GOLD_IN_PROGRESS", None), ("GOLD_VERIFIED", "gold"), ("COMPLETED", None)]
        if state != "READY":
            for target, stage in stages:
                report = self.report(stage) if stage else None
                self.current = C.transition(self.current, self.man, target, report)
                if target == state:
                    break

    def report(self, stage):
        kinds = C.SHARED_SOURCES if stage == "silver" else ("hourly", "daily")
        kinds = [k for k in kinds if self.man["expected_rows"][k]]
        tables = {}
        for k in kinds:
            n = self.man["expected_rows"][k]
            tables[k] = {"table": C.TABLES[k]["table"], "after": {"uuid": C.TABLES[k]["uuid"],
                "snapshot_id": "123", "metadata_location": C.TABLES[k]["location"] + "/metadata/current.metadata.json"},
                "commit_outcome": "VERIFIED", "affected_rows": n, "verified_insert_rows": n,
                "classification": {"INSERT": n, "NO_OP": 0, "CONFLICT": 0},
                "processing_timestamps_preserved": True, "stable_payload_sha256": "2" * 64}
        return {"stage": stage, "status": "VERIFIED", "batch_id": self.man["batch_id"],
                "manifest_sha256": C.digest(self.man), "tables": tables,
                "totals": {"INSERT": sum(self.man["expected_rows"][k] for k in kinds), "NO_OP": 0, "CONFLICT": 0},
                "application_id": "app-20270101000000-0001"}

    @contextmanager
    def ownership(self):
        C.require(not self.held, "STATE")
        self.held = True
        try:
            yield self
        finally:
            self.held = False

    def legacy(self):
        return C.validate_legacy(self.baseline)

    def manifest(self, batch, *args):
        C.require(batch == self.man["batch_id"], "IDENTITY")
        return C.validate_manifest(self.man, self.config, self.baseline)

    def receipt(self, manifest):
        return C.validate_receipt(copy.deepcopy(self.current), manifest)

    def receipts(self, *args):
        return [self.receipt(self.man)]

    def path(self, folder, batch):
        return folder

    def read(self, path):
        if path == "manifests":
            return self.man
        if path == "receipts":
            return self.receipt(self.man)
        return self.files[path.name]

    def publish(self, path, payload, immutable=False):
        C.require(self.held, "STATE")
        if path == "receipts":
            self.current = copy.deepcopy(payload)
            self.saves += 1
        elif path == "manifests":
            self.man = copy.deepcopy(payload)
        else:
            self.files[path.name] = copy.deepcopy(payload)

    def discover_batch(self, *args):
        self.discoveries += 1
        return super().discover_batch(*args)


class OrchestrationTests(unittest.TestCase):
    def test_stable_pending_routes_preserve_identity_without_discovery(self):
        for state in O.STABLE:
            store = MemoryStore(state=state)
            result = O.select_or_discover(store, store.config, object())
            self.assertEqual(result["outcome"], state)
            self.assertEqual(result["selection"]["attempt_id"], store.current["attempt_id"])
            self.assertEqual(store.discoveries, 0)
            self.assertFalse(store.held)

    def test_forecast_and_flood_only_dynamic_counts_and_ids(self):
        for group, count in [("forecast", 5), ("flood", 2)]:
            store = MemoryStore(group, count=count)
            self.assertNotEqual(store.man["batch_id"], MemoryStore(group, count=count).man["batch_id"])
            for stage in ("silver", "gold"):
                report = store.report(stage)
                self.assertEqual(len(report["tables"]), 2 if group == "forecast" and stage == "silver" else 1)
                self.assertTrue(all(t["affected_rows"] == count for t in report["tables"].values()))

    def test_multiple_and_unresolved_pending_block(self):
        for state in ("PARTIAL", "UNKNOWN", "BLOCKED", "SILVER_IN_PROGRESS", "GOLD_IN_PROGRESS"):
            store = MemoryStore()
            store.current["state"] = state
            with self.assertRaises(C.ContractError):
                O.select_or_discover(store, store.config, object())
        store = MemoryStore()
        with patch.object(store, "receipts", return_value=[store.current, store.current]):
            with self.assertRaises(C.ContractError):
                O.select_or_discover(store, store.config, object())

    def test_completed_excluded_empty_uses_actual_discover_batch_without_spark(self):
        store = MemoryStore(state="COMPLETED")
        before = copy.deepcopy(store.current)
        with patch.object(C, "discover", return_value={"status": "EMPTY", "deferred": []}):
            result = O.select_or_discover(store, store.config, object(), datetime(2027, 1, 3, tzinfo=timezone.utc))
        self.assertEqual(result, {"outcome": "EMPTY", "selection": None})
        self.assertEqual(store.current, before)
        self.assertEqual(store.files["discovery-window.json"]["state"], "DRAINED")
        self.assertEqual(store.files["last-empty.json"]["outcome"], "NO_OP")

    def test_dynamic_ready_discovery_freezes_with_actual_api(self):
        store = MemoryStore(state="COMPLETED")
        candidate = C.make_manifest(MemoryStore(group="flood", count=2).man["objects"], store.config, store.baseline)
        old_id = store.man["batch_id"]
        with patch.object(C, "discover", return_value={"status": "READY", "manifest": candidate, "deferred": []}):
            result = O.select_or_discover(store, store.config, object())
        self.assertEqual(result["outcome"], "READY")
        self.assertEqual(result["selection"]["batch_id"], store.man["batch_id"])
        self.assertNotEqual(result["selection"]["batch_id"], old_id)
        self.assertEqual(store.current["state"], "READY")

    def test_open_window_drains_and_drained_waits_or_advances(self):
        store = MemoryStore(state="COMPLETED")
        start = datetime(2027, 1, 1, tzinfo=timezone.utc)
        previous = C.discovery_window(None, start, start + timedelta(hours=1), store.config, store.baseline)
        store.files["discovery-window.json"] = previous
        with patch.object(C, "discover", return_value={"status": "EMPTY", "deferred": []}) as discover:
            O.select_or_discover(store, store.config, object(), start + timedelta(days=3))
            self.assertEqual(discover.call_args.args[-2:], (start, start + timedelta(hours=1)))
        result = O.select_or_discover(store, store.config, object(), start + timedelta(hours=1))
        self.assertEqual(result["outcome"], "WAIT")
        with patch.object(C, "discover", return_value={"status": "EMPTY", "deferred": []}) as discover:
            O.select_or_discover(store, store.config, object(), start + timedelta(days=4))
            self.assertEqual(discover.call_args.args[-2], start + timedelta(hours=1))
            self.assertEqual(discover.call_args.args[-1] - discover.call_args.args[-2], timedelta(hours=48))

    def test_stage_resume_and_completed_skip(self):
        for state in ("READY", "SILVER_VERIFIED", "GOLD_VERIFIED", "COMPLETED"):
            store = MemoryStore(state=state)
            selected = O.selection(store.man, store.current)
            self.assertEqual(O.stage_eligibility(store, store.config, selected, "silver"),
                             "EXECUTE" if state == "READY" else "SKIPPED_COMPLETED" if state == "COMPLETED" else "SKIPPED_VERIFIED")
            if state == "READY":
                with self.assertRaises(C.ContractError):
                    O.stage_eligibility(store, store.config, selected, "gold")
            else:
                self.assertEqual(O.stage_eligibility(store, store.config, selected, "gold"),
                                 "EXECUTE" if state == "SILVER_VERIFIED" else "SKIPPED_COMPLETED" if state == "COMPLETED" else "SKIPPED_VERIFIED")

    def test_deferred_is_not_no_input_success(self):
        store = MemoryStore(state="COMPLETED")
        with patch.object(C, "discover", return_value={"status": "DEFERRED", "deferred": []}):
            with self.assertRaises(C.ContractError) as error:
                O.select_or_discover(store, store.config, object())
        self.assertEqual(error.exception.code, "DEFERRED")

    def test_actual_completion_cas_preserves_evidence_and_does_not_repeat(self):
        store = MemoryStore(state="GOLD_VERIFIED")
        before = copy.deepcopy(store.current)
        selected = O.selection(store.man, before)
        result = O.complete(store, store.config, selected)
        self.assertEqual(result["revision"], 5)
        self.assertEqual(store.current, dict(before, state="COMPLETED", revision=5))
        self.assertEqual(O.complete(store, store.config, selected)["outcome"], "SKIPPED_COMPLETED")
        self.assertEqual(store.saves, 1)

    def test_final_fails_upstream_failure_even_with_completed_receipt(self):
        store = MemoryStore(state="COMPLETED")
        picked = {"outcome": "READY", "selection": O.selection(store.man, store.current)}
        for state in ("failed", "upstream_failed", "running", "unknown"):
            with self.assertRaises(C.ContractError):
                O.final_status(store, store.config, picked, {"silver_apply": state})
        self.assertEqual(O.final_status(store, store.config, picked, {"silver_apply": "success"})["outcome"], "COMPLETED")

    def test_identity_drift_and_lock_failure(self):
        store = MemoryStore()
        selected = O.selection(store.man, store.current)
        selected["attempt_id"] = str(uuid4())
        with self.assertRaises(C.ContractError):
            O.stage_eligibility(store, store.config, selected, "silver")
        store.held = True
        with self.assertRaises(C.ContractError):
            O.select_or_discover(store, store.config, object())
