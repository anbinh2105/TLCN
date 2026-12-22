"""Sequential, checksum-verified Validation 2024 batch with cell resume.

The runner writes only to its dedicated Validation output namespace. Model,
training checkpoint, plan, and frozen preprocessing inputs remain read-only.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import uuid

from ml.final_v1 import final_training_runner as final
from ml.final_v1.policy import ContractError, canonical_json
from ml.validation_v1 import docker_validation_runner as docker
from ml.validation_v1 import final_validation_runner as validation
from ml.validation_v1 import two_stage_validation as two

RUN_ID = "final_v1_validation_2024_001"
CHECKPOINT_NAME = "validation_checkpoint.json"
OUTPUT_ROOT = two.ROOT / "ml/models/validation_runs"
SCHEMA = "tlcn.final_validation_checkpoint"
SCHEMA_VERSION = 1
MAX_CAPTURE_BYTES = 64 * 1024 * 1024
TASK_ID_RE = re.compile(r"^(random_forest|xgboost|svr|mlp)__(minimal|core|extended)__([136])$")


def require(condition, message):
    if not condition:
        raise ContractError(message)


def _sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _envelope(payload):
    return {"payload": payload, "sha256": final.digest(payload)}


def _decode_envelope(raw, expected_schema):
    try:
        envelope = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ContractError("Malformed Validation evidence JSON") from exc
    require(type(envelope) is dict and set(envelope) == {"payload", "sha256"}
            and type(envelope["payload"]) is dict
            and envelope["sha256"] == final.digest(envelope["payload"]),
            "Validation evidence checksum mismatch")
    require(envelope["payload"].get("schema_name") == expected_schema
            and envelope["payload"].get("schema_version") == SCHEMA_VERSION,
            "Unsupported Validation evidence schema")
    return envelope["payload"]


def _write_new_atomic(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists() and not path.is_symlink(), f"Refuse to overwrite Validation evidence: {path}")
    raw = canonical_json(_envelope(body)).encode("utf-8")
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # Same-directory rename is atomic on the target volume and fails if the
        # final path already exists on Windows.
        os.rename(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    return _sha_bytes(raw)


def _replace_atomic(path, body):
    path = Path(path)
    raw = canonical_json(_envelope(body)).encode("utf-8")
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _task_binding(task, plan, verified):
    task_id = task["id"]
    require(TASK_ID_RE.fullmatch(task_id) is not None, "Unsafe/unexpected frozen task ID")
    state = plan.body["states"][task["feature_set"] + "/" + str(task["horizon"])]
    proof = verified.get(task_id)
    require(type(proof) is dict, "Missing canonical model artifact proof")
    return dict(task_id=task_id, algorithm=task["algorithm"], feature_set=task["feature_set"],
                horizon=task["horizon"], candidate_id=task["candidate_id"],
                frozen_task_sha256=final.digest(task), model_artifact_proof=proof,
                preprocessing_state_sha256=state["sha256"],
                cohort_content_sha256=state["context"]["cohort_content_sha256"],
                cohort_membership_sha256=state["context"]["cohort_membership_sha256"])


def _initial_payload(plan, checkpoint_sha, verified):
    tasks = plan.body["tasks"]
    require(len(tasks) == 36 and len({t["id"] for t in tasks}) == 36,
            "Authenticated Training Plan must contain exactly 36 unique tasks")
    cells = {}
    for task in tasks:
        cells[task["id"]] = dict(binding=_task_binding(task, plan, verified), status="PENDING",
                                  started_at=None, finished_at=None, result_sha256=None,
                                  predictions_path=None, metrics_path=None, log_path=None, error=None)
    return dict(schema_name=SCHEMA, schema_version=SCHEMA_VERSION, validation_run_id=RUN_ID,
                split="validation_2024", created_at=_now(), updated_at=_now(),
                training_run_id=validation.TRAINING_RUN_ID, training_checkpoint_sha256=checkpoint_sha,
                training_plan_sha256=plan.sha256,
                frozen_selection_sha256=two.FROZEN_SELECTION_SHA256,
                split_manifest_sha256=two.SPLIT_SHA256, test_accessed=False,
                cells=cells)


def _load_checkpoint(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "Missing/unsafe Validation checkpoint")
    body = _decode_envelope(path.read_bytes(), SCHEMA)
    require(body.get("validation_run_id") == RUN_ID and body.get("split") == "validation_2024"
            and body.get("test_accessed") is False and type(body.get("cells")) is dict
            and len(body["cells"]) == 36,
            "Validation checkpoint identity/count mismatch")
    return body


def _validate_state_against_plan(state, plan, checkpoint_sha, verified):
    expected = _initial_payload(plan, checkpoint_sha, verified)
    require(state["training_run_id"] == expected["training_run_id"]
            and state["training_checkpoint_sha256"] == expected["training_checkpoint_sha256"]
            and state["training_plan_sha256"] == expected["training_plan_sha256"]
            and state["frozen_selection_sha256"] == expected["frozen_selection_sha256"]
            and state["split_manifest_sha256"] == expected["split_manifest_sha256"]
            and set(state["cells"]) == set(expected["cells"]),
            "Validation checkpoint is not bound to current frozen Training inputs")
    for task_id, cell in state["cells"].items():
        require(cell.get("binding") == expected["cells"][task_id]["binding"]
                and cell.get("status") in {"PENDING", "RUNNING", "SUCCESS", "FAILED"},
                "Validation checkpoint cell binding/state mismatch")


def _metrics_and_rows(output, task, *, plan_sha, checkpoint_sha):
    require(output.get("training_run_id") == validation.TRAINING_RUN_ID
            and output.get("plan_sha256") == plan_sha
            and output.get("checkpoint_sha256") == checkpoint_sha
            and output.get("frozen_selection_sha256") == two.FROZEN_SELECTION_SHA256
            and output.get("task_id") == task["id"]
            and output.get("algorithm") == task["algorithm"]
            and output.get("feature_set") == task["feature_set"]
            and output.get("horizon") == task["horizon"]
            and output.get("split") == "validation_2024"
            and output.get("predictions_written") is False
            and output.get("test_accessed") is False
            and output.get("train_or_validation_refit") is False,
            "Cell result does not match authenticated Validation task")
    evidence = output.get("docker_evidence")
    require(type(evidence) is dict and type(evidence.get("memory.peak")) is str
            and evidence["memory.peak"].isdigit()
            and int(evidence["memory.peak"]) <= docker.MEMORY_BYTES,
            "Missing/over-limit Docker memory peak evidence")
    events = evidence.get("memory.events")
    require(type(events) is str and events != "NOT_AVAILABLE", "Docker OOM evidence unavailable")
    event_values = {}
    for line in events.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdigit():
            event_values[fields[0]] = int(fields[1])
    require(event_values.get("oom") == 0 and event_values.get("oom_kill") == 0,
            "Docker reported OOM/OOM-kill during Validation inference")
    rows = output.get("prediction_rows")
    require(type(rows) is list and len(rows) == output.get("row_count")
            and rows and type(output.get("row_count")) is int,
            "Cell result has missing/invalid predictions")
    import pandas as pd
    frame = pd.DataFrame(rows)
    from ml.final_v1 import final_preprocessing_runner as prep
    expected_columns = prep.prep.SAMPLE_COLUMNS + ["prediction"]
    require(set(frame.columns) == set(expected_columns) and len(frame.columns) == len(expected_columns),
            "Cell prediction schema/order mismatch")
    frame = frame[expected_columns]
    for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
        frame[name] = pd.to_datetime(frame[name], errors="raise")
    require(two._ordered_key_digest(frame) == output.get("ordered_row_keys_sha256"),
            "Cell row-key ordering digest mismatch")
    metrics = validation.evaluation.regression_metrics(
        frame, horizon=task["horizon"], n_eligible=output["row_count"])
    require(metrics["n_evaluated"] == metrics["n_eligible"] == output["row_count"]
            and metrics["coverage"] == 1.0,
            "Cell Validation coverage/count contract failed")
    return frame, metrics


def _read_cell_artifacts(cell_dir, task, state, plan_sha, checkpoint_sha):
    predictions_path = Path(cell_dir) / "predictions.json"
    metrics_path = Path(cell_dir) / "metrics.json"
    if not predictions_path.exists() or not metrics_path.exists():
        return None
    predictions = _decode_envelope(predictions_path.read_bytes(), "tlcn.validation_predictions")
    metrics_body = _decode_envelope(metrics_path.read_bytes(), "tlcn.validation_metrics")
    require(predictions.get("task_id") == task["id"]
            and predictions.get("validation_run_id") == RUN_ID
            and predictions.get("training_plan_sha256") == plan_sha
            and predictions.get("training_checkpoint_sha256") == checkpoint_sha
            and metrics_body.get("task_id") == task["id"]
            and metrics_body.get("validation_run_id") == RUN_ID
            and metrics_body.get("training_plan_sha256") == plan_sha
            and metrics_body.get("training_checkpoint_sha256") == checkpoint_sha
            and metrics_body.get("predictions_sha256") == _sha_file(predictions_path)
            and metrics_body.get("binding") == state["binding"],
            "Saved Validation cell artifacts have mismatched provenance")
    for field, actual in (("predictions_path", predictions_path), ("metrics_path", metrics_path)):
        if state.get(field) is not None:
            require(state[field] == str(actual.relative_to(Path(cell_dir).parents[1])).replace("\\", "/"),
                    "Checkpoint cell artifact path mismatch")
    rows = predictions.get("rows")
    import pandas as pd
    frame = pd.DataFrame(rows)
    from ml.final_v1 import final_preprocessing_runner as prep
    for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
        if name in frame:
            frame[name] = pd.to_datetime(frame[name], errors="raise")
    expected_columns = prep.prep.SAMPLE_COLUMNS + ["prediction"]
    require(type(rows) is list and rows and len(rows) == metrics_body.get("n_evaluated")
            == metrics_body.get("n_eligible")
            and set(frame.columns) == set(expected_columns) and len(frame.columns) == len(expected_columns)
            and two._ordered_key_digest(frame) == predictions.get("ordered_row_keys_sha256"),
            "Saved Validation predictions failed schema/key verification")
    recomputed = validation.evaluation.regression_metrics(
        frame, horizon=task["horizon"], n_eligible=metrics_body.get("n_eligible"))
    require(recomputed == metrics_body.get("metrics"), "Saved Validation metrics do not recompute exactly")
    return predictions_path, metrics_path, predictions, metrics_body


def _atomic_log(path, text):
    raw = text.encode("utf-8", "replace")
    require(len(raw) <= 8 * 1024 * 1024, "Per-cell log exceeds bounded 8 MiB limit")
    _write_new_atomic(path, dict(schema_name="tlcn.validation_cell_log", schema_version=1,
                                 text=text, byte_count=len(raw)))


def _check_ram_and_docker():
    available = docker._windows_available_memory()
    required = docker.MEMORY_BYTES + docker.HOST_RESERVE_BYTES
    require(available >= required,
            f"BLOCKED_RAM: {available // (1024**2)} MiB available; {required // (1024**2)} MiB required")
    daemon = int(docker._docker_value(["docker", "info", "--format", "{{.MemTotal}}"],))
    require(daemon >= docker.MEMORY_BYTES, "Docker daemon memory below 2 GiB")
    image = docker._docker_value(["docker", "image", "inspect", docker.IMAGE_ID, "--format", "{{.Id}}"])
    require(image == docker.IMAGE_ID, "Pinned Docker image mismatch; pull/build is disabled")


def _init_or_resume(output_dir, plan, checkpoint_sha, verified):
    output_dir = Path(output_dir)
    checkpoint_path = output_dir / CHECKPOINT_NAME
    if output_dir.exists():
        require(output_dir.is_dir() and not output_dir.is_symlink(),
                "Validation output namespace is unsafe")
        if checkpoint_path.is_file():
            state = _load_checkpoint(checkpoint_path)
            _validate_state_against_plan(state, plan, checkpoint_sha, verified)
        else:
            require(not any(output_dir.iterdir()),
                    "Existing Validation namespace lacks checkpoint and is non-empty; refuse overwrite")
            state = _initial_payload(plan, checkpoint_sha, verified)
            _write_new_atomic(checkpoint_path, state)
    else:
        state = _initial_payload(plan, checkpoint_sha, verified)
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_new_atomic(checkpoint_path, state)
    return checkpoint_path, state


def run_batch(*, root=two.ROOT, output_dir=None, max_new_cells=36, run_validation=False,
              cell_runner=None, only_task=None, retry_failed_task=None, retry_reason=None):
    require(run_validation is True, "Explicit --run-validation opt-in required")
    require(type(max_new_cells) is int and 1 <= max_new_cells <= 36,
            "max-new-cells must be between 1 and 36")
    root = Path(root).resolve(strict=True)
    output_dir = Path(output_dir or (OUTPUT_ROOT / RUN_ID)).resolve()
    require(output_dir.is_relative_to((root / "ml/models/validation_runs").resolve())
            and output_dir.name == RUN_ID,
            "Validation output must use the dedicated run-specific namespace")
    checkpoint, status, plan = validation._checkpoint_plan(root, validation.TRAINING_RUN_ID)
    checkpoint_sha = _sha_file(checkpoint)
    verified = status["verified_artifacts"]
    tasks = plan.body["tasks"]
    require(len(tasks) == 36, "Expected exactly 36 authenticated frozen model tasks")
    if only_task is not None:
        tasks = [task for task in tasks if task["id"] == only_task]
        require(len(tasks) == 1, "Requested task is not in the authenticated 36-cell plan")
    if retry_failed_task is not None:
        require(retry_failed_task == only_task and type(retry_reason) is str and len(retry_reason.strip()) >= 12,
                "Retry requires the exact failed task and a specific reason")
    else:
        require(retry_reason is None, "Retry reason without an explicit failed-task retry is forbidden")
    _check_ram_and_docker()
    checkpoint_path, state = _init_or_resume(output_dir, plan, checkpoint_sha, verified)

    runner = cell_runner or two.run_one
    successes = sum(cell["status"] == "SUCCESS" for cell in state["cells"].values())
    executed = 0
    for task in tasks:
        task_id = task["id"]
        cell = state["cells"][task_id]
        cell_dir = output_dir / "cells" / task_id
        recovered = _read_cell_artifacts(cell_dir, task, cell, plan.sha256, checkpoint_sha)
        if cell["status"] == "SUCCESS":
            require(recovered is not None and cell["result_sha256"] == _sha_file(cell_dir / "metrics.json"),
                    "Checkpoint SUCCESS lacks valid durable results")
            continue
        if cell["status"] == "RUNNING" and recovered is not None:
            predictions_path, metrics_path, prediction_body, metrics_body = recovered
            cell.update(status="SUCCESS", finished_at=_now(),
                        result_sha256=_sha_file(metrics_path),
                        predictions_path=str(predictions_path.relative_to(output_dir)).replace("\\", "/"),
                        metrics_path=str(metrics_path.relative_to(output_dir)).replace("\\", "/"), error=None)
            state["updated_at"] = _now()
            _replace_atomic(checkpoint_path, state)
            successes += 1
            print(f"VALIDATION_PROGRESS: {successes}/36 SUCCESS (reconciled durable cell {task_id})", flush=True)
            continue
        if cell["status"] == "FAILED":
            require(retry_failed_task == task_id,
                    f"Cell {task_id} is FAILED; explicit task-scoped retry is required")
        else:
            require(cell["status"] == "PENDING",
                    f"Cell {task_id} is {cell['status']}; automatic retry/recovery is refused")
        if recovered is not None:
            predictions_path, metrics_path, prediction_body, metrics_body = recovered
            cell.update(status="SUCCESS", finished_at=_now(),
                        result_sha256=_sha_file(metrics_path),
                        predictions_path=str(predictions_path.relative_to(output_dir)).replace("\\", "/"),
                        metrics_path=str(metrics_path.relative_to(output_dir)).replace("\\", "/"),
                        log_path=cell.get("log_path"), error=None)
            state["updated_at"] = _now()
            _replace_atomic(checkpoint_path, state)
            successes += 1
            print(f"VALIDATION_PROGRESS: {successes}/36 SUCCESS (reconciled durable cell {task_id})", flush=True)
            continue
        if cell_dir.exists():
            entries = {item.name for item in cell_dir.iterdir()}
            allowed_failure_logs = {"failure.log.json"} | {
                name for name in entries if name.startswith("failure-attempt-") and name.endswith(".log.json")}
            require(not ({"predictions.json", "metrics.json"} & entries)
                    and entries <= allowed_failure_logs,
                    f"Unrecognized partial artifacts for {task_id}; stop for manual review")
        else:
            cell_dir.mkdir(parents=True, exist_ok=False)
        attempts = cell.setdefault("attempts", [])
        if cell["status"] == "FAILED" and not attempts:
            attempts.append(dict(attempt=1, status="FAILED", started_at=cell.get("started_at"),
                                 finished_at=cell.get("finished_at"), error=cell.get("error"),
                                 log_path=cell.get("log_path")))
        attempt_number = len(attempts) + 1
        if retry_failed_task is not None:
            cell["retry_reason"] = retry_reason.strip()
        # If resource preflight fails, leave the cell PENDING and do not create
        # an execution attempt or mark it FAILED.
        _check_ram_and_docker()
        state["updated_at"] = _now()
        cell.update(status="RUNNING", started_at=_now(), finished_at=None, error=None)
        _replace_atomic(checkpoint_path, state)
        stdout_buffer, stderr_buffer = io.StringIO(), io.StringIO()
        try:
            # run_one repeats the RAM/image gate immediately before it opens
            # any Validation rows.
            with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
                output = runner(algorithm=task["algorithm"], feature_set=task["feature_set"],
                                horizon=task["horizon"], include_predictions=True,
                                return_output=True)
            log = stdout_buffer.getvalue() + stderr_buffer.getvalue()
            require(len(log.encode("utf-8", "replace")) <= 8 * 1024 * 1024,
                    "Cell logs exceed bounded 8 MiB limit")
            frame, metrics = _metrics_and_rows(output, task, plan_sha=plan.sha256,
                                                checkpoint_sha=checkpoint_sha)
            require(output.get("validation_membership_sha256") ==
                    plan.body["states"][task["feature_set"] + "/" + str(task["horizon"])]
                    ["context"]["validation_membership_sha256"],
                    "Validation membership differs from frozen preprocessing state")
            existing_keys = {c["binding"]["horizon"]: c.get("ordered_row_keys_sha256")
                             for c in state["cells"].values() if c["status"] == "SUCCESS"}
            prior_key = existing_keys.get(task["horizon"])
            key_digest = output["ordered_row_keys_sha256"]
            require(prior_key in (None, key_digest),
                    "Paired Validation sample keys/order differ across cells at this horizon")
            _atomic_log(cell_dir / f"worker-attempt-{attempt_number:02d}.log.json", log)
            predictions_body = dict(schema_name="tlcn.validation_predictions", schema_version=1,
                validation_run_id=RUN_ID, task_id=task_id, training_plan_sha256=plan.sha256,
                training_checkpoint_sha256=checkpoint_sha, validation_membership_sha256=
                output["validation_membership_sha256"], ordered_row_keys_sha256=key_digest,
                row_count=len(frame), validation_source_files=output["validation_source_files"],
                rows=output["prediction_rows"])
            predictions_path = cell_dir / "predictions.json"
            predictions_sha = _write_new_atomic(predictions_path, predictions_body)
            metrics_body = dict(schema_name="tlcn.validation_metrics", schema_version=1,
                validation_run_id=RUN_ID, task_id=task_id, binding=cell["binding"],
                training_plan_sha256=plan.sha256, training_checkpoint_sha256=checkpoint_sha,
                validation_membership_sha256=output["validation_membership_sha256"],
                ordered_row_keys_sha256=key_digest, predictions_sha256=predictions_sha,
                validation_source_files=output["validation_source_files"], n_eligible=metrics["n_eligible"],
                n_evaluated=metrics["n_evaluated"], metrics=metrics,
                model_metadata_sha256=output["model_metadata_sha256"],
                preprocessing_state_sha256=output["preprocessing_sha256"],
                docker_evidence=output["docker_evidence"], completed_at=_now())
            metrics_path = cell_dir / "metrics.json"
            _write_new_atomic(metrics_path, metrics_body)
            reread = _read_cell_artifacts(cell_dir, task, cell, plan.sha256, checkpoint_sha)
            require(reread is not None, "Cell result read-back validation failed")
            cell.update(status="SUCCESS", finished_at=_now(), result_sha256=_sha_file(metrics_path),
                        predictions_path=str(predictions_path.relative_to(output_dir)).replace("\\", "/"),
                        metrics_path=str(metrics_path.relative_to(output_dir)).replace("\\", "/"),
                        log_path=str((cell_dir / f"worker-attempt-{attempt_number:02d}.log.json").relative_to(output_dir)).replace("\\", "/"),
                        ordered_row_keys_sha256=key_digest, error=None)
            attempts.append(dict(attempt=attempt_number, status="SUCCESS", started_at=cell["started_at"],
                                 finished_at=cell["finished_at"], retry_reason=cell.get("retry_reason"),
                                 log_path=cell["log_path"]))
            state["updated_at"] = _now()
            _replace_atomic(checkpoint_path, state)
            successes += 1
            executed += 1
            print(f"VALIDATION_PROGRESS: {successes}/36 SUCCESS | {task_id} | "
                  f"MAE={metrics['mae']:.8g} RMSE={metrics['rmse']:.8g} "
                  f"R2={metrics['r2']} coverage={metrics['coverage']:.8g} "
                  f"n={metrics['n_evaluated']}", flush=True)
            if executed >= max_new_cells:
                break
        except Exception as exc:
            if isinstance(exc, ContractError) and "BLOCKED_RAM:" in str(exc):
                cell.update(status="PENDING", started_at=None, finished_at=None, error=None)
                state["updated_at"] = _now()
                _replace_atomic(checkpoint_path, state)
                raise
            log = stdout_buffer.getvalue() + stderr_buffer.getvalue()
            log += f"\n{type(exc).__name__}: {exc}\n"
            cell.update(status="FAILED", finished_at=_now(), error=f"{type(exc).__name__}: {exc}")
            log_path = cell_dir / f"failure-attempt-{attempt_number:02d}.log.json"
            if not cell_dir.exists():
                cell_dir.mkdir(parents=True, exist_ok=False)
            if not log_path.exists():
                cell["log_path"] = str(log_path.relative_to(output_dir)).replace("\\", "/")
                _atomic_log(log_path, log)
            attempts.append(dict(attempt=attempt_number, status="FAILED", started_at=cell["started_at"],
                                 finished_at=cell["finished_at"], retry_reason=cell.get("retry_reason"),
                                 error=cell["error"], log_path=cell["log_path"]))
            state["updated_at"] = _now()
            _replace_atomic(checkpoint_path, state)
            raise
    print(f"VALIDATION_BATCH_STATUS: SUCCESS={successes} FAILED="
          f"{sum(c['status']=='FAILED' for c in state['cells'].values())} PENDING="
          f"{sum(c['status']=='PENDING' for c in state['cells'].values())}", flush=True)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sequential, resumable Final V1 Validation 2024 batch")
    parser.add_argument("--run-id", default=RUN_ID, choices=(RUN_ID,))
    parser.add_argument("--max-new-cells", type=int, default=36)
    parser.add_argument("--only-task")
    parser.add_argument("--retry-failed-task")
    parser.add_argument("--retry-reason")
    parser.add_argument("--run-validation", action="store_true")
    args = parser.parse_args(argv)
    try:
        run_batch(max_new_cells=args.max_new_cells, run_validation=args.run_validation,
                  only_task=args.only_task, retry_failed_task=args.retry_failed_task,
                  retry_reason=args.retry_reason)
        return 0
    except Exception as exc:
        print(f"BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
