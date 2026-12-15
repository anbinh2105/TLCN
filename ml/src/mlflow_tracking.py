"""Import authenticated, completed Final V1 results into a local MLflow experiment.

This module only reads existing evidence. It never trains, predicts, edits source
artifacts, or uploads model/prediction files to MLflow.
.\.venv\Scripts\mlflow.exe server --backend-store-uri "sqlite:///D:/TLCN/ml/models/mlflow_tracking/mlflow.db" --host 127.0.0.1 --port 5000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
TRAINING_RUN = "final_v1_train_001"
VALIDATION_RUN = "final_v1_validation_2024_001"
TEST_RUN = "final_v1_test_2025_002"
SELECTION_ID = "final_v1_model_selection_2024_001"
EXPECTED_PLAN_SHA = "166dfd8806ca2838dc37a91751ebb4c41ad6aa849dc572456888259cf47f10d6"
EXPECTED_TRAINING_CHECKPOINT_SHA = "9e3d2044bfdcb16592b4418016eea302bef6c8993c7da2864df094b57ab5e6c4"
EXPECTED_SELECTION_SHA = "29603b636a57720cb4465731d08ea7947e03e960d535675204d792805c570aee"
EXPECTED_TEST_SELECTIONS = {
    "xgboost__core__1", "svr__core__3", "svr__core__6",
}
EXPERIMENT_NAME = "TLCN_ML_Final_V1"


class TrackingImportError(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise TrackingImportError(message)


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read(path: Path) -> bytes:
    _require(path.is_file() and not path.is_symlink(), f"Required evidence missing/linked: {path}")
    return path.read_bytes()


def _json(path: Path):
    try:
        return json.loads(_read(path).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrackingImportError(f"Invalid JSON evidence: {path}") from exc


def _payload_envelope(path: Path, digest):
    envelope = _json(path)
    _require(type(envelope) is dict and set(envelope) == {"payload", "sha256"},
             f"Unexpected evidence envelope: {path}")
    _require(envelope["sha256"] == digest(envelope["payload"]),
             f"Evidence payload checksum mismatch: {path}")
    return envelope["payload"], _sha_bytes(path.read_bytes()), envelope["sha256"]


def _finite_metrics(values, *, label):
    result = {}
    for key, value in values.items():
        _require(type(value) in (int, float) and math.isfinite(value),
                 f"Non-finite/non-numeric {label}.{key}")
        result[key] = float(value)
    return result


def _metric_numbers(values, *, label):
    keys = ("mae", "rmse", "r2", "coverage", "n_evaluated", "n_eligible", "n_samples")
    return _finite_metrics({key: values[key] for key in keys if key in values}, label=label)


def collect_authenticated_results(root: Path = ROOT):
    """Authenticate frozen plans, all 36 models/validation cells, and 3 Test cells."""
    root = Path(root).resolve(strict=True)
    sys.path.insert(0, str(root / "ml/src"))
    from ml.final_v1 import final_training_runner as training
    from ml.final_v1.policy import digest
    from ml.validation_v1 import final_validation_runner as validation

    train_dir = root / "ml/models/final_runs" / TRAINING_RUN
    checkpoint = train_dir / "checkpoint.sqlite3"
    training_checkpoint_sha = _sha_bytes(_read(checkpoint))
    _require(training_checkpoint_sha == EXPECTED_TRAINING_CHECKPOINT_SHA,
             "Final training checkpoint SHA differs from the authenticated baseline")
    status = validation._checkpoint_status(checkpoint)
    _require(status["counts"] == {"SUCCESS": 36} and len(status["verified_artifacts"]) == 36,
             "Final checkpoint/artifact verification is not 36/36 SUCCESS")
    db = sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True)
    try:
        db.execute("PRAGMA query_only=ON")
        meta = dict(db.execute("SELECT key,value FROM meta"))
        _require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
                 "Final checkpoint SQLite integrity failed")
        plan = training.TrainingPlan(meta["plan"].encode("utf-8"))
        plan.validate()
        _require(plan.sha256 == EXPECTED_PLAN_SHA == status["plan_sha256"],
                 "Training Plan identity mismatch")
        rows = db.execute("SELECT id,task,status,payload,payload_sha FROM records ORDER BY ordinal").fetchall()
    finally:
        db.close()

    for state_key in plan.body["states"]:
        feature_set, horizon = state_key.rsplit("/", 1)
        state = validation._load_state(root, plan, feature_set, int(horizon))
        state.validate()

    train_records = {}
    for task_id, task_raw, row_status, payload_raw, payload_sha in rows:
        task = json.loads(task_raw)
        payload = json.loads(payload_raw)
        _require(task_id == task["id"] and row_status == "SUCCESS"
                 and payload["status"] == "SUCCESS" and payload["task"] == task
                 and payload_sha == digest(payload), f"Invalid checkpoint record: {task_id}")
        proof = status["verified_artifacts"][task_id]
        _require(proof["metadata_sha256"] == payload["details"]["metadata_sha256"],
                 f"Model metadata binding mismatch: {task_id}")
        train_records[task_id] = {"task": task, "payload": payload, "proof": proof}

    validation_path = root / "ml/models/validation_runs" / VALIDATION_RUN
    val_checkpoint, val_checkpoint_sha, _ = _payload_envelope(
        validation_path / "validation_checkpoint.json", digest)
    _require(val_checkpoint["validation_run_id"] == VALIDATION_RUN
             and val_checkpoint["training_run_id"] == TRAINING_RUN
             and val_checkpoint["training_checkpoint_sha256"] == training_checkpoint_sha
             and val_checkpoint["training_plan_sha256"] == plan.sha256
             and val_checkpoint["test_accessed"] is False,
             "Validation checkpoint provenance mismatch")
    _require(len(val_checkpoint["cells"]) == 36
             and all(c["status"] == "SUCCESS" for c in val_checkpoint["cells"].values()),
             "Validation checkpoint is not 36/36 SUCCESS")

    selection_path = root / "ml/models/model_selections" / SELECTION_ID / "model_selection_manifest.json"
    selection, selection_file_sha, selection_payload_sha = _payload_envelope(selection_path, digest)
    _require(selection_payload_sha == EXPECTED_SELECTION_SHA
             and selection["status"] == "FROZEN"
             and selection["training_run_id"] == TRAINING_RUN
             and selection["validation_run_id"] == VALIDATION_RUN
             and selection["test_2025_accessed"] is False,
             "Frozen Model Selection manifest identity mismatch")
    selected = {x["task_id"]: x for x in selection["approved_selection"]}
    _require(set(selected) == EXPECTED_TEST_SELECTIONS,
             "Frozen selection does not equal the three approved Final V1 models")
    ranked = selection["evidence"]["all_36_ranked_metrics"]
    _require(len(ranked) == 36 and len({x["task_id"] for x in ranked}) == 36,
             "Selection evidence does not contain 36 unique Validation metric bindings")
    ranked_by_id = {x["task_id"]: x for x in ranked}

    records = []
    for task_id, cell in val_checkpoint["cells"].items():
        _require(task_id in train_records, f"Validation task missing from training: {task_id}")
        task = train_records[task_id]["task"]
        binding = cell["binding"]
        _require(binding["task_id"] == task_id
                 and all(binding[k] == task[k] for k in ("algorithm", "feature_set", "horizon", "candidate_id"))
                 and binding["preprocessing_state_sha256"] == task["preprocessing_sha256"],
                 f"Validation binding differs from trained cell: {task_id}")
        metrics_path = validation_path / Path(cell["metrics_path"])
        metrics, metrics_file_sha, _ = _payload_envelope(metrics_path, digest)
        ranked_cell = ranked_by_id[task_id]
        _require(metrics_file_sha == ranked_cell["metrics_sha256"]
                 and metrics["predictions_sha256"] == ranked_cell["predictions_sha256"],
                 f"Validation metric/prediction checksum differs from frozen selection evidence: {task_id}")
        predictions_path = validation_path / Path(cell["predictions_path"])
        predictions, predictions_file_sha, _ = _payload_envelope(predictions_path, digest)
        _require(predictions_file_sha == metrics["predictions_sha256"],
                 f"Validation predictions checksum mismatch: {task_id}")
        _require(metrics["task_id"] == task_id
                 and metrics["training_plan_sha256"] == plan.sha256
                 and metrics["training_checkpoint_sha256"] == training_checkpoint_sha
                 and metrics["validation_run_id"] == VALIDATION_RUN
                 and metrics["model_metadata_sha256"] == train_records[task_id]["proof"]["metadata_sha256"]
                 and metrics["preprocessing_state_sha256"] == task["preprocessing_sha256"]
                 and metrics["ordered_row_keys_sha256"] == cell["ordered_row_keys_sha256"],
                 f"Validation metric provenance mismatch: {task_id}")
        metric_values = _metric_numbers(metrics["metrics"], label=f"validation[{task_id}]")
        _require(metric_values.get("n_evaluated") == 8512 and metric_values.get("coverage") == 1.0,
                 f"Unexpected Validation sample scope: {task_id}")

        record = {"task": task, "proof": train_records[task_id]["proof"],
                  "validation": metric_values, "validation_metrics_sha256": metrics_file_sha,
                  "validation_predictions_sha256": metrics["predictions_sha256"],
                  "validation_membership_sha256": metrics["validation_membership_sha256"],
                  "validation_row_keys_sha256": metrics["ordered_row_keys_sha256"],
                  "validation_checkpoint_sha256": val_checkpoint_sha}
        if task_id in EXPECTED_TEST_SELECTIONS:
            frozen = selected[task_id]
            _require(frozen["validation_metrics_sha256"] == metrics_file_sha
                     and frozen["model_artifact_proof"] == train_records[task_id]["proof"]
                     and frozen["preprocessing_state_sha256"] == task["preprocessing_sha256"],
                     f"Selected-cell frozen evidence mismatch: {task_id}")
            record["selection"] = frozen
        records.append(record)

    test_root = root / "ml/models/final_test_runs" / TEST_RUN / "recovery_001"
    recovery_path = test_root / "recovery_result.json"
    recovery, recovery_file_sha, _ = _payload_envelope(recovery_path, digest)
    _require(recovery["test_run_id"] == TEST_RUN
             and recovery["selection_manifest_sha256"] == EXPECTED_SELECTION_SHA
             and recovery["training_checkpoint_sha256"] == training_checkpoint_sha
             and recovery["training_plan_sha256"] == plan.sha256
             and recovery["test_year"] == 2025
             and recovery["test_participates_in_model_selection"] is False
             and recovery["tuning_allowed"] is False,
             "Test recovery provenance mismatch")
    test_cells = {c["task_id"]: c for c in recovery["cells"] if c.get("status") == "SUCCESS"}
    for task_id in sorted(EXPECTED_TEST_SELECTIONS):
        if task_id not in test_cells:
            h = int(task_id.rsplit("__", 1)[1])
            cell_path = test_root / "cells" / task_id / "attempt_0001" / "cell_result.json"
            cell, cell_file_sha, _ = _payload_envelope(cell_path, digest)
            _require(cell["test_run_id"] == TEST_RUN and cell["recovery_id"] == "recovery_001"
                     and cell["selection_manifest_sha256"] == EXPECTED_SELECTION_SHA
                     and cell["training_checkpoint_sha256"] == training_checkpoint_sha
                     and cell["training_plan_sha256"] == plan.sha256
                     and cell["source_dataset_manifest_file_sha256"] == recovery["source_dataset_manifest_file_sha256"],
                     f"Test result provenance mismatch: {task_id}")
            result = cell["cell"]
            _require(result["task_id"] == task_id and result["status"] == "SUCCESS"
                     and result["horizon"] == h and result["algorithm"] == "svr"
                     and result["feature_set"] == "core",
                     f"Test cell is not a successful frozen task: {task_id}")
            test_metrics = result["metrics"]
            test_binding = {"metrics": test_metrics, "model_metadata_sha256": result["model_metadata_sha256"],
                            "preprocessing_state_sha256": result["preprocessing_state_sha256"],
                            "result_file_sha256": cell_file_sha,
                            "source_dataset_manifest_sha256": cell["source_dataset_manifest_file_sha256"]}
        else:
            result = test_cells[task_id]
            _require(result["algorithm"] == "xgboost" and result["feature_set"] == "core"
                     and result["horizon"] == 1, f"Unexpected aggregate Test cell: {task_id}")
            test_binding = {"metrics": result["metrics"],
                            "model_metadata_sha256": result["model_metadata_sha256"],
                            "preprocessing_state_sha256": result["preprocessing_state_sha256"],
                            "result_file_sha256": recovery_file_sha,
                            "source_dataset_manifest_sha256": recovery["source_dataset_manifest_file_sha256"]}
        expected = train_records[task_id]
        _require(test_binding["model_metadata_sha256"] == expected["proof"]["metadata_sha256"]
                 and test_binding["preprocessing_state_sha256"] == expected["task"]["preprocessing_sha256"],
                 f"Test model/preprocessing binding mismatch: {task_id}")
        test_binding["metrics"] = _metric_numbers(test_binding["metrics"], label=f"test[{task_id}]")
        _require(test_binding["metrics"].get("n_evaluated") == 8506
                 and test_binding["metrics"].get("n_eligible") == 8760,
                 f"Unexpected Test sample scope: {task_id}")
        next(x for x in records if x["task"]["id"] == task_id)["test"] = test_binding

    _require({r["task"]["id"] for r in records if "test" in r} == EXPECTED_TEST_SELECTIONS,
             "Expected exactly three authenticated Test metrics")
    return {"records": records, "training_plan_sha256": plan.sha256,
            "training_checkpoint_sha256": training_checkpoint_sha,
            "validation_checkpoint_sha256": val_checkpoint_sha,
            "selection_manifest_sha256": EXPECTED_SELECTION_SHA,
            "selection_manifest_file_sha256": selection_file_sha,
            "validation_run_id": VALIDATION_RUN, "training_run_id": TRAINING_RUN,
            "test_run_id": TEST_RUN, "test_recovery_id": "recovery_001"}


def import_results(*, root: Path = ROOT, tracking_uri: str | None = None):
    """Idempotently log existing evidence; never log models or prediction files."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise TrackingImportError("MLflow is not installed; install requirements-ml.txt") from exc

    evidence = collect_authenticated_results(root)
    store = Path(root) / "ml/models/mlflow_tracking"
    store.mkdir(parents=True, exist_ok=True)
    database = store / "mlflow.db"
    uri = tracking_uri or f"sqlite:///{database.resolve().as_posix()}"
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        artifact_location = (store / "artifacts" / "final_v1").resolve().as_uri()
        experiment_id = client.create_experiment(EXPERIMENT_NAME, artifact_location=artifact_location)
    else:
        experiment_id = experiment.experiment_id

    created = 0
    reused = 0
    for record in evidence["records"]:
        task = record["task"]
        task_id = task["id"]
        proof = record["proof"]
        source_key = f"{evidence['training_checkpoint_sha256']}:{task_id}:{record['validation_metrics_sha256']}"
        found = client.search_runs([experiment_id], filter_string=f"tags.tlcn_source_key = '{source_key}'", max_results=2)
        _require(len(found) <= 1, f"Duplicate MLflow runs for source cell: {task_id}")
        if found:
            run = found[0]
            reused += 1
            _require(run.data.tags.get("tlcn_source_key") == source_key
                     and run.data.params.get("training_plan_sha256") == evidence["training_plan_sha256"]
                     and run.data.params.get("model_metadata_sha256") == proof["metadata_sha256"],
                     f"Existing MLflow run conflicts with source evidence: {task_id}")
            run_id = run.info.run_id
        else:
            run = client.create_run(experiment_id, run_name=task_id, tags={
                "tlcn_source_key": source_key,
                "tlcn_task_id": task_id,
                "tlcn_training_run_id": evidence["training_run_id"],
                "tlcn_validation_run_id": evidence["validation_run_id"],
                "tlcn_model_selection": "frozen" if "selection" in record else "not_selected",
                "mlflow.note.content": "Imported from completed, authenticated TLCN Final V1 evidence; no model/prediction files copied.",
            })
            run_id = run.info.run_id
            created += 1
            params = {
                "algorithm": task["algorithm"], "feature_set": task["feature_set"],
                "horizon_hours": str(task["horizon"]), "candidate_id": task["candidate_id"],
                "seed": str(task["spec"]["seed"]),
                "hyperparameters_json": json.dumps(task["spec"]["hyperparameters"], sort_keys=True, separators=(",", ":")),
                "training_plan_sha256": evidence["training_plan_sha256"],
                "training_checkpoint_sha256": evidence["training_checkpoint_sha256"],
                "model_metadata_sha256": proof["metadata_sha256"],
                "model_inventory_sha256": proof["model_inventory_sha256"],
                "preprocessing_state_sha256": task["preprocessing_sha256"],
                "model_artifact_path": proof["directory"],
                "validation_run_id": evidence["validation_run_id"],
                "validation_membership_sha256": record["validation_membership_sha256"],
                "validation_row_keys_sha256": record["validation_row_keys_sha256"],
                "validation_predictions_sha256": record["validation_predictions_sha256"],
                "validation_metrics_file_sha256": record["validation_metrics_sha256"],
            }
            if "selection" in record:
                params.update({"selection_id": SELECTION_ID,
                               "selection_manifest_sha256": evidence["selection_manifest_sha256"],
                               "test_run_id": evidence["test_run_id"],
                               "test_recovery_id": evidence["test_recovery_id"],
                               "test_result_file_sha256": record["test"]["result_file_sha256"],
                               "test_source_manifest_sha256": record["test"]["source_dataset_manifest_sha256"]})
            for key, value in params.items():
                client.log_param(run_id, key, str(value))

        metric_values = {f"validation_{key}": value for key, value in record["validation"].items()
                         if key in {"mae", "rmse", "r2", "coverage", "n_evaluated", "n_eligible"}}
        if "test" in record:
            metric_values.update({f"test_{key}": value for key, value in record["test"]["metrics"].items()
                                  if key in {"mae", "rmse", "r2", "coverage", "n_evaluated", "n_eligible", "n_samples"}})
        existing = client.get_run(run_id).data.metrics
        for key, value in metric_values.items():
            if key in existing:
                _require(math.isclose(existing[key], value, rel_tol=0.0, abs_tol=0.0),
                         f"Existing MLflow metric conflicts with source evidence: {task_id}/{key}")
            else:
                client.log_metric(run_id, key, float(value))
        if "selection" in record:
            client.set_tag(run_id, "tlcn_final_selection", "true")
            client.set_tag(run_id, "tlcn_selection_manifest_sha256", evidence["selection_manifest_sha256"])
            client.set_tag(run_id, "tlcn_test_run_id", evidence["test_run_id"])
    return {"experiment_name": EXPERIMENT_NAME, "experiment_id": experiment_id,
            "runs_created": created, "runs_reused": reused,
            "runs_total": created + reused, "tracking_uri": uri,
            "database_path": str(database.resolve()), "evidence": evidence}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Import authenticated completed TLCN Final V1 results into local MLflow")
    parser.add_argument("--tracking-uri", help="Optional MLflow tracking URI; default is local SQLite under ml/models")
    args = parser.parse_args(argv)
    result = import_results(tracking_uri=args.tracking_uri)
    print(f"MLFLOW_EXPERIMENT: {result['experiment_name']} ({result['experiment_id']})")
    print(f"MLFLOW_RUNS: {result['runs_total']} total; {result['runs_created']} created; {result['runs_reused']} reused")
    print(f"MLFLOW_FINAL_MODELS: {len(EXPECTED_TEST_SELECTIONS)}")
    print(f"MLFLOW_TRACKING_URI: {result['tracking_uri']}")
    print(f"MLFLOW_DATABASE: {result['database_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
