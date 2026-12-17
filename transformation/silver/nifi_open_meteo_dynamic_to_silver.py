"""Manifest-bound JSON -> existing Forecast Silver; runtime separately approved.

Default dry-run never publishes state or data. Explicit apply uses a reviewed
single-writer volume. No discovery, DDL, contract migration, retry or rollback.
Only processing_contract normalizes already HEAD/GET/hash-verified bytes; Spark
does NOT independently reread Bronze paths after the manifest verification.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ingestion.nifi import processing_contract as C


def read_manifest_objects(objects, manifest, config, legacy):
    C.verify_legacy_objects(objects, legacy, config)
    raw = {e["key"]: C.read_object(objects, e["key"], config, e)[0] for e in manifest["objects"]}
    C.verify_frozen(raw, manifest, config, legacy)
    return raw


def build_silver(raw, manifest, config, legacy, processed_at):
    C.verify_frozen(raw, manifest, config, legacy)
    rows = C.normalize(raw, config, processed_at)
    for kind, values in rows.items():
        C.require(len(values) == manifest["expected_rows"][kind], "VERIFY")
        C.validate_rows(kind, values)
    C.require(set(rows) == {k for k in C.SHARED_SOURCES if manifest["expected_rows"][k] > 0}, "VERIFY")
    return rows


def execute(spark, catalog, rows, config, manifest, legacy, report, mode, guard=None, replay=False, before_mutation=None, *, execute_approved_apply=False):
    report.update(source_quality={k: C.validate_rows(k, r) for k, r in rows.items()},
                  expected_rows={k: manifest["expected_rows"][k] for k in rows}, input_objects=len(manifest["objects"]))
    return C.apply_rows(spark, catalog, rows, config, manifest, legacy, report, mode, guard, replay, before_mutation,
                        execute_approved_apply=execute_approved_apply)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("dry-run", "apply"), default="dry-run")
    p.add_argument("--config", required=True)
    p.add_argument("--batch-id", required=True)
    p.add_argument("--attempt-id", required=True)
    p.add_argument("--execute-approved-apply", action="store_true")
    p.add_argument("--execute-approved-recovery", action="store_true")
    return p


def run_cli(stage, argv=None, build=None):
    """Shared small CLI lifecycle; imported by dynamic Gold, never bounded mains."""
    args = parser().parse_args(argv); spark = None; store = None; current = None; manifest = None
    report = {"stage": stage, "mode": args.mode, "status": "NOT_EXECUTED", "phase": "AUTHORIZATION", "tables": {},
              "batch_id": None, "manifest_sha256": None, "application_id": None, "cross_table_atomic": False}
    try:
        C.hex_id(args.batch_id)
        C.require(C.re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", args.attempt_id) is not None, "IDENTITY")
        credentials = C.authorize(stage, args.mode, args.execute_approved_apply, C.os.environ, args.execute_approved_recovery)
        config = C.load_config(args.config)
        store = C.StateStore(); legacy = store.legacy()
        # Read-only mode neither creates owner.lock nor publishes receipts.
        context = store.ownership() if args.mode == "apply" else nullcontext()
        with context:
            manifest = store.manifest(args.batch_id, config, legacy); current = store.receipt(manifest)
            C.require(all(r["batch_id"] == manifest["batch_id"] for r in C.pending(store.receipts(config, legacy))), "STATE")
            replay = current["state"] == "COMPLETED"
            normal = "READY" if stage == "silver" else "SILVER_VERIFIED"
            if not replay and current["state"] != normal:
                C.require(args.execute_approved_recovery and current["state"] in {"PARTIAL", "UNKNOWN", "BLOCKED", stage.upper() + "_IN_PROGRESS"}, "STATE")
                C.require(current["gold"] is None if stage == "silver" else current["silver"] is not None
                          and current["silver"]["status"] == "VERIFIED", "STATE")
            if not replay:
                C.require(current["attempt_id"] == args.attempt_id or args.execute_approved_recovery, "STATE")
            report.update(batch_id=manifest["batch_id"], manifest_sha256=C.digest(manifest), attempt_id=args.attempt_id, phase="INPUT")
            # Gold builds from pinned Silver only; it never creates an S3/Bronze client.
            raw = read_manifest_objects(C.s3_client(credentials), manifest, config, legacy) if stage == "silver" else None
            spark = C.start_spark(stage, credentials); report["application_id"] = spark.sparkContext.applicationId
            catalog = C.spark_catalog(spark, credentials)
            if stage == "silver":
                rows = build_silver(raw, manifest, config, legacy, datetime.now(timezone.utc).replace(tzinfo=None))
                source_guard = None
            else:
                rows, source_guard, summary = build(spark, catalog, manifest, current, config, legacy,
                                                    datetime.now(timezone.utc).replace(tzinfo=None))
                report["source_validation"] = summary

            def guard():
                C.require(C.digest(store.manifest(args.batch_id, config, legacy)) == C.digest(manifest), "MANIFEST")
                C.require(C.digest(store.legacy()) == C.digest(legacy), "DRIFT")
                C.require(store.receipt(manifest)["revision"] == current["revision"], "STATE")
                if source_guard:
                    source_guard()

            def started(evidence):
                nonlocal current
                if replay:
                    return
                old = current["revision"]
                unresolved = current["state"] in {"PARTIAL", "UNKNOWN", "BLOCKED", "SILVER_IN_PROGRESS", "GOLD_IN_PROGRESS"}
                current = C.transition(current, manifest, stage.upper() + "_IN_PROGRESS", evidence if unresolved else None,
                    recovery=args.execute_approved_recovery, attempt_id=args.attempt_id)
                store.save(current, manifest, old)

            try:
                report = execute(spark, catalog, rows, config, manifest, legacy, report, args.mode, guard, replay, started,
                                 execute_approved_apply=args.execute_approved_apply)
                if args.mode == "apply" and not replay:
                    old = current["revision"]
                    current = C.transition(current, manifest, stage.upper() + "_VERIFIED", report)
                    store.save(current, manifest, old)
                report["receipt_state"] = current["state"]
            except Exception as exc:
                report = C.failure(report, exc)
                if args.mode == "apply" and not replay and current["state"] == stage.upper() + "_IN_PROGRESS":
                    try:
                        old = current["revision"]
                        current = C.transition(current, manifest, report["status"], report)
                        store.save(current, manifest, old)
                        report["receipt_failure_persisted"] = True
                    except Exception:
                        # Original durable IN_PROGRESS is itself an unresolved outcome.
                        report["receipt_failure_persisted"] = False
                raise _Reported(report) from None
    except _Reported as exc:
        report = exc.report
    except Exception as exc:
        report = C.failure(report, exc)
    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception as exc:
                report["phase"] = "SPARK_STOP"; report = C.failure(report, exc)
    print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
    return 0 if report["status"] in {"VERIFIED", "DRY_RUN_PASS"} else 1


class _Reported(Exception):
    def __init__(self, report):
        self.report = report


def main(argv=None):
    return run_cli("silver", argv)


if __name__ == "__main__":
    raise SystemExit(main())
