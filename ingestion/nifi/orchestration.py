"""Small durable-state adapter. No I/O at import and no transformation logic."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from ingestion.nifi import processing_contract as C

STABLE = {"READY", "SILVER_VERIFIED", "GOLD_VERIFIED"}


def selection(manifest, receipt):
    C.validate_receipt(receipt, manifest)
    return {"batch_id": manifest["batch_id"], "manifest_sha256": C.digest(manifest),
            "attempt_id": receipt["attempt_id"], "state": receipt["state"]}


def load_selected(store, config, selected):
    C.require(type(selected) is dict, "STATE")
    legacy = store.legacy()
    manifest = store.manifest(selected["batch_id"], config, legacy)
    receipt = store.receipt(manifest)
    C.require(C.digest(manifest) == selected["manifest_sha256"]
              and receipt["attempt_id"] == selected["attempt_id"], "IDENTITY")
    pending = C.pending(store.receipts(config, legacy))
    C.require(len(pending) <= 1 and all(r["batch_id"] == manifest["batch_id"] for r in pending), "STATE")
    C.require(receipt["state"] in STABLE | {"COMPLETED"}, "STATE")
    return manifest, receipt


def select_or_discover(store, config, objects, now=None):
    now = now or datetime.now(timezone.utc)
    C.require(now.tzinfo == timezone.utc, "TIME")
    # Leave a small arrival margin. Existing OPEN windows are never replaced.
    end = now - timedelta(minutes=2)
    with store.ownership():
        legacy = store.legacy()
        pending = C.pending(store.receipts(config, legacy))
        C.require(len(pending) <= 1, "STATE")
        if pending:
            receipt = pending[0]
            C.require(receipt["state"] in STABLE, "STATE")
            manifest = store.manifest(receipt["batch_id"], config, legacy)
            return {"outcome": receipt["state"], "selection": selection(manifest, receipt)}
        path = store.root / "discovery-window.json"
        previous = store.read(path) if path.exists() else None
        start = end - timedelta(hours=config["limits"]["discovery_hours"])
        if previous is not None:
            C.require(previous["config_sha256"] == C.digest(config)
                      and previous["legacy_sha256"] == C.digest(legacy)
                      and previous["state"] in {"OPEN", "DRAINED"}, "STATE")
            if previous["state"] == "DRAINED":
                start = datetime.fromisoformat(previous["end"])
                if start >= end:
                    return {"outcome": "WAIT", "selection": None}
        result = store.discover_batch(objects, config, start, end, str(uuid4()))
        if result["status"] == "READY":
            manifest = result["manifest"]
            return {"outcome": "READY", "selection": selection(manifest, store.receipt(manifest))}
        C.require(result["status"] == "EMPTY", "DEFERRED")
        return {"outcome": "EMPTY", "selection": None}


def stage_eligibility(store, config, selected, stage):
    C.require(stage in {"silver", "gold"}, "STATE")
    with store.ownership():
        manifest, receipt = load_selected(store, config, selected)
        state = receipt["state"]
        if state == "COMPLETED":
            return "SKIPPED_COMPLETED"
        done = {"SILVER_VERIFIED", "GOLD_VERIFIED"} if stage == "silver" else {"GOLD_VERIFIED"}
        if state in done:
            return "SKIPPED_VERIFIED"
        C.require(state == ("READY" if stage == "silver" else "SILVER_VERIFIED"), "STATE")
        return "EXECUTE"


def verify_stage(store, config, selected, stage):
    with store.ownership():
        manifest, receipt = load_selected(store, config, selected)
        expected = "SILVER_VERIFIED" if stage == "silver" else "GOLD_VERIFIED"
        C.require(receipt["state"] == expected and receipt[stage]["status"] == "VERIFIED", "VERIFY")
        report = receipt[stage]
        counts = {k: manifest["expected_rows"][k] for k in report["tables"]}
        C.require(all(t["commit_outcome"] == "VERIFIED" and t["affected_rows"] == counts[k]
                      for k, t in report["tables"].items()), "VERIFY")
        return {"outcome": expected, "selection": selection(manifest, receipt),
                "classification": report["totals"], "application_id": report["application_id"]}


def complete(store, config, selected):
    with store.ownership():
        manifest, receipt = load_selected(store, config, selected)
        if receipt["state"] == "COMPLETED":
            return {"outcome": "SKIPPED_COMPLETED", "selection": selection(manifest, receipt)}
        C.require(receipt["state"] == "GOLD_VERIFIED", "STATE")
        preserved = {k: C.digest(receipt[k]) for k in ("silver", "gold", "reconciliations")}
        completed = C.transition(receipt, manifest, "COMPLETED")
        store.save(completed, manifest, receipt["revision"])
        durable = store.receipt(manifest)
        C.require(C.canonical(durable) == C.canonical(completed)
                  and {k: C.digest(durable[k]) for k in preserved} == preserved, "VERIFY")
        C.require(not C.pending(store.receipts(config, store.legacy())), "STATE")
        return {"outcome": "COMPLETED", "selection": selection(manifest, durable),
                "revision": durable["revision"]}


def final_status(store, config, picked, upstream):
    # all_done is safe only because failures are explicitly rejected here.
    C.require(all(v in {"success", "skipped"} for v in upstream.values()), "STATE")
    C.require(type(picked) is dict, "STATE")
    with store.ownership():
        if picked["outcome"] in {"EMPTY", "WAIT"}:
            C.require(not C.pending(store.receipts(config, store.legacy())), "STATE")
            return {"outcome": picked["outcome"], "spark_applications": 0}
        _, receipt = load_selected(store, config, picked["selection"])
        C.require(receipt["state"] == "COMPLETED", "STATE")
        C.require(not C.pending(store.receipts(config, store.legacy())), "STATE")
        return {"outcome": "COMPLETED", "batch_id": receipt["batch_id"], "revision": receipt["revision"]}
