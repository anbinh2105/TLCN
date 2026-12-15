"""Single-run Final V1 Test evaluation with local approval before Gold I/O."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import uuid
from typing import Any

import numpy as np
import pandas as pd

from ml.final_v1.policy import ContractError, digest
from ml.validation_v1 import test_contract as contract
from ml.final_v1.cohort import BoundaryRow, EXPERIMENT, LOCATION, membership_digest
from ml.final_v1 import final_training_runner as final
from ml.validation_v1 import final_validation_runner as validation
from ml.validation_v1 import docker_validation_runner as docker
from ml.validation_v1 import two_stage_validation as two
from ml.validation_v1 import test_source_adapter as adapter

ROOT = Path(__file__).resolve().parents[2]
TRAINING_RUN_ID = contract.TRAINING_RUN_ID
MAX_HANDOFF = 32 * 1024 * 1024
MAX_HEADER = 128 * 1024
WORKER_SECONDS = 1800
MEMORY_BYTES = 2 * 1024**3
HOST_RESERVE_BYTES = 2 * 1024**3
RESULT_NAME = "test_result.json"
RESULT_SCHEMA = "tlcn.final_test_result"
SOURCE_START_MARKER = "test_source_access_started.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _require_ram_gate() -> int:
    available = docker._windows_available_memory()
    require(available >= MEMORY_BYTES + HOST_RESERVE_BYTES,
            f"BLOCKED_RAM: {available // (1024**2)} MiB available; 4096 MiB required")
    return available


def _read_json_document(root: Path, relative: Path, label: str) -> dict:
    """Read a fixed control document; never accepts a source-data path."""
    path = root / relative
    require(not path.is_symlink() and path.is_file(), f"{label} is missing or unsafe")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"Cannot read {label}") from exc
    require(type(value) is dict, f"{label} must be a JSON object")
    return value


def validate_control_documents(*, selection_envelope: Any,
                               contract_envelope: Any,
                               approval_manifest: Any,
                               test_run_id: str) -> dict:
    """Validate Test scope and all approval claims without granting access.

    Approval binding validation is not signature/provider authentication. The
    separate production guard below remains authoritative and currently denies.
    """
    contract.require_supported_test_run_id(test_run_id)
    selection, selection_sha = contract.validate_selection_envelope(selection_envelope)
    require(selection_sha == contract.SELECTION_PAYLOAD_SHA256,
            "Frozen Selection checksum mismatch")
    require(type(contract_envelope) is dict
            and set(contract_envelope) == {"payload", "sha256"}
            and type(contract_envelope.get("payload")) is dict,
            "Test execution contract is missing or malformed")
    contract.canonical_contract_sha256(contract_envelope)
    payload = contract_envelope["payload"]
    require(payload["selection_manifest_sha256"] == selection_sha,
            "Test contract is bound to a different Model Selection manifest")
    require(payload["test_run_id"] == test_run_id,
            "Test contract run ID mismatch")
    require(payload["test_source"].get("status") == "SOURCE_EVIDENCE_CLAIMS_UNVERIFIED",
            "Authenticated Test source provenance is not provisioned")
    contract.validate_approval_bindings(approval_manifest, payload)
    return {"selection_payload": selection, "selection_sha256": selection_sha,
            "contract_payload": payload,
            "contract_sha256": contract_envelope["sha256"]}


def preflight(*, project_root: Path, test_run_id: str) -> dict:
    """Verify available controls and then fail closed before any Test source I/O."""
    root = Path(project_root).resolve(strict=True)
    require(root.is_dir(), "Project root is not a directory")
    contract.require_supported_test_run_id(test_run_id)

    # This verifier reads only selection, Training checkpoint/models, and frozen
    # preprocessing states. It does not resolve or open split source paths.
    frozen = contract.verify_frozen_bindings(root)
    selection_envelope = _read_json_document(root, contract.SELECTION_PATH,
                                             "Frozen Model Selection manifest")
    contract_envelope = _read_json_document(root, contract.CONTRACT_PATH,
                                            "Test execution contract")
    approval_manifest = _read_json_document(root, contract.APPROVAL_PATH,
                                            "Test approval manifest")
    documents = validate_control_documents(
        selection_envelope=selection_envelope,
        contract_envelope=contract_envelope,
        approval_manifest=approval_manifest,
        test_run_id=test_run_id)
    require(frozen["selection_sha256"] == documents["selection_sha256"],
            "Frozen artifact verification and selection document disagree")

    # TEST-01A intentionally has no trusted provider. Never interpret the
    # approval JSON, its status, or its digest as authority to open Test data.
    grant = contract.authorize_test_access(project_root=root)
    contract.require_test_access_grant(
        grant, run_id=test_run_id,
        selection_sha256=documents["selection_sha256"],
        source_roster_sha256=documents["contract_payload"]["test_source"]["roster_sha256"])
    raise ContractError("TEST_EXECUTION_ADAPTER_NOT_IMPLEMENTED")


def _transform_test_frame(frame: pd.DataFrame, *, state_payload: dict,
                          config: Any, algorithm: str, feature_set: str, horizon: int,
                          contract_payload: dict) -> pd.DataFrame:
    """Apply only Train-fitted statistics to an already-authorized in-memory frame.

    This low-level function performs no I/O and is not an access grant. The
    production source adapter must call the Test contract guard before reading
    any file, then validate the resulting frame through this function.
    """
    contract.validate_contract_payload(contract_payload)
    from ml.final_v1 import final_preprocessing_runner as frozen_preprocessing

    prep = frozen_preprocessing.prep
    sample_columns = prep.SAMPLE_COLUMNS
    selected = next((cell for cell in contract_payload["selected_cells"]
                     if (cell["algorithm"], cell["feature_set"], cell["horizon"])
                     == (algorithm, feature_set, horizon)), None)
    require(selected is not None, "Task is outside the exact frozen Test selection")
    context = state_payload.get("context", {})
    require(state_payload.get("fit_split") == "train"
            and context.get("fit_split") == "train"
            and context.get("feature_set") == feature_set
            and context.get("horizon") == horizon
            and context.get("config_sha256") == config.sha256,
            "Frozen preprocessing state identity/scope mismatch")
    feature_names = list(config.names(feature_set, horizon))
    require(feature_names == context.get("feature_names")
            and feature_names == state_payload.get("raw_feature_order"),
            "Frozen raw feature order mismatch")
    require(type(frame) is pd.DataFrame and len(frame) > 0,
            "Test frame must be a nonempty pandas DataFrame")
    required = set(sample_columns + feature_names)
    require(required <= set(frame.columns), "Test frame is missing frozen sample/features")
    require(frame["location_id"].eq(LOCATION).all()
            and frame["experiment_id"].eq(EXPERIMENT).all()
            and frame["split"].eq("test").all()
            and frame["horizon_hours"].eq(horizon).all(),
            "Test frame run/location/split/horizon mismatch")
    require(frame["target_usable"].eq(True).fillna(False).all()
            and frame["target_is_valid"].eq(True).fillna(False).all(),
            "Test target quality flags are invalid")
    key_columns = ["location_id", "forecast_origin", "horizon_hours"]
    require(not frame[key_columns].isna().any().any()
            and not frame.duplicated(key_columns).any(),
            "Test frame has null or duplicate sample keys")
    origin = pd.to_datetime(frame["forecast_origin"], errors="raise")
    target_time = pd.to_datetime(frame["target_time"], errors="raise")
    cutoff = pd.to_datetime(frame["feature_cutoff_time"], errors="raise")
    require(getattr(target_time.dt, "tz", None) is None
            and ((target_time >= pd.Timestamp("2025-01-01"))
                 & (target_time < pd.Timestamp("2026-01-01"))).all()
            and (target_time == origin + pd.Timedelta(hours=horizon)).all()
            and (cutoff == origin - pd.Timedelta(hours=1)).all(),
            "Test frame target interval or temporal alignment mismatch")
    expected_membership = contract_payload["test_source"].get(
        "evaluated_membership_sha256_by_horizon",
        contract_payload["test_source"]["membership_sha256_by_horizon"])[str(horizon)]
    membership_rows = [BoundaryRow(
        location_id=row.location_id, forecast_origin=row.forecast_origin.to_pydatetime(),
        horizon_hours=int(row.horizon_hours), target_time=row.target_time.to_pydatetime(),
        feature_cutoff_time=row.feature_cutoff_time.to_pydatetime(),
        target_is_valid=bool(row.target_is_valid), target_usable=bool(row.target_usable),
        split="test", experiment_id=row.experiment_id)
        for row in frame[sample_columns].itertuples(index=False)]
    require(membership_digest(membership_rows) == expected_membership,
            "Test frame membership differs from approved horizon membership")

    matrix = prep._pandas_matrix(frame, feature_names)
    missing = np.isnan(matrix)
    medians = np.asarray(state_payload["medians"], dtype=np.float64)
    require(medians.shape == (len(feature_names),) and np.isfinite(medians).all(),
            "Frozen Train medians have invalid shape/value")
    values = np.where(missing, medians, matrix)
    policy = state_payload["policy"]
    require(algorithm in policy.get("model_scaling", {}),
            "Frozen preprocessing policy has no selected algorithm view")
    if policy["model_scaling"][algorithm]:
        scaler = state_payload["scaler"]
        mean = np.asarray(scaler["mean"], dtype=np.float64)
        scale = np.asarray(scaler["scale"], dtype=np.float64)
        require(mean.shape == scale.shape == (len(feature_names),)
                and np.isfinite(mean).all() and np.isfinite(scale).all()
                and (scale > 0).all(), "Frozen Train scaler statistics are invalid")
        values = (values - mean) / scale
    indicator_names = list(state_payload["indicator_feature_names"])
    require(all(name in feature_names for name in indicator_names),
            "Frozen missing-indicator feature is outside raw feature order")
    indicator_positions = [feature_names.index(name) for name in indicator_names]
    indicators = missing[:, indicator_positions].astype(np.float64)
    values = np.concatenate((values, indicators), axis=1)
    output_order = feature_names + [name + "__missing" for name in indicator_names]
    require(output_order == state_payload["transformed_feature_order"]
            and values.shape == (len(frame), len(output_order))
            and np.isfinite(values).all(),
            "Frozen transformed feature order/dimension/value mismatch")
    output = pd.concat((frame[sample_columns].copy(),
                        pd.DataFrame(values, index=frame.index, columns=output_order)), axis=1)
    require(output[sample_columns].equals(frame[sample_columns]),
            "Test transform changed sample keys/targets")
    return output


def transform_authorized_test_frame(frame: pd.DataFrame, *, grant: Any,
                                    contract_payload: dict, algorithm: str,
                                    feature_set: str, horizon: int,
                                    state: Any, config: Any) -> pd.DataFrame:
    """Production-facing transform gate; authorization precedes frame use."""
    source_sha = contract_payload.get("test_source", {}).get("approval_source_scope_sha256")
    contract.require_test_access_grant(
        grant, run_id=contract_payload.get("test_run_id"),
        selection_sha256=contract_payload.get("selection_manifest_sha256"),
        source_roster_sha256=source_sha)
    from ml.final_v1 import final_preprocessing_runner as frozen_preprocessing
    require(type(state) is frozen_preprocessing.FinalPreprocessingState,
            "Only a canonical frozen preprocessing state is accepted")
    state_payload = state.validate()
    return _transform_test_frame(
        frame, state_payload=state_payload, config=config, algorithm=algorithm,
        feature_set=feature_set, horizon=horizon, contract_payload=contract_payload)


def _predict_and_score_test_batch(frame: pd.DataFrame, *, model: Any,
                                  feature_order: list[str], horizon: int) -> dict:
    """Inference/metrics adapter for an in-memory batch; does not persist output."""
    require(type(horizon) is int and horizon in contract.HORIZONS,
            "Unsupported frozen Test horizon")
    require(type(frame) is pd.DataFrame and feature_order
            and set(feature_order) <= set(frame.columns),
            "Transformed Test batch schema mismatch")
    predictions = np.asarray(model.predict(frame[feature_order].to_numpy(dtype=np.float64)),
                             dtype=np.float64)
    require(predictions.shape == (len(frame),) and np.isfinite(predictions).all(),
            "Test model output shape/nonfinite mismatch")
    metrics = calculate_metrics(frame["target_water_level"].to_numpy(dtype=np.float64), predictions)
    return {"horizon": horizon, "predictions": predictions,
            "metrics": metrics, "persisted": False}


def predict_authorized_test_batch(frame: pd.DataFrame, *, grant: Any,
                                  contract_payload: dict, model: Any,
                                  feature_order: list[str], horizon: int) -> dict:
    """Production-facing inference gate; no synthetic/caller flag grants access."""
    source_sha = contract_payload.get("test_source", {}).get("approval_source_scope_sha256")
    contract.require_test_access_grant(
        grant, run_id=contract_payload.get("test_run_id"),
        selection_sha256=contract_payload.get("selection_manifest_sha256"),
        source_roster_sha256=source_sha)
    return _predict_and_score_test_batch(
        frame, model=model, feature_order=feature_order, horizon=horizon)


def calculate_metrics(targets: Any, predictions: Any) -> dict:
    """Pure synthetic-safe metrics helper; it performs no data or model I/O."""
    y_true = [float(value) for value in targets]
    y_pred = [float(value) for value in predictions]
    require(len(y_true) > 0 and len(y_true) == len(y_pred),
            "Target/prediction shape mismatch or empty evaluation")
    require(all(math.isfinite(value) for value in y_true + y_pred),
            "Metrics input contains non-finite values")
    errors = [pred - actual for actual, pred in zip(y_true, y_pred)]
    mae = sum(abs(error) for error in errors) / len(errors)
    mse = sum(error * error for error in errors) / len(errors)
    mean = sum(y_true) / len(y_true)
    total = sum((value - mean) ** 2 for value in y_true)
    r2 = None if total == 0 else 1.0 - sum(error * error for error in errors) / total
    return {"mae": mae, "rmse": math.sqrt(mse), "r2": r2,
            "n_samples": len(y_true)}


def _verified_preprocessing_sha(plan: Any, task_id: str, feature_set: str,
                               horizon: int, expected_sha256: str) -> str:
    """Return the state identity from the authenticated Training Plan binding."""
    key = feature_set + "/" + str(horizon)
    binding = plan.body.get("states", {}).get(key)
    require(type(binding) is dict and binding.get("sha256") == expected_sha256,
            "Preprocessing state differs from the frozen Training Plan binding")
    require(type(task_id) is str and task_id in {item[3] for item in contract.EXPECTED_TASKS},
            "Unknown frozen Test task for preprocessing binding")
    return binding["sha256"]


def format_comparison(rows: list[dict]) -> str:
    """Format already-computed Validation/Test metrics for terminal display."""
    required = {"horizon", "model", "validation_mae", "validation_rmse",
                "validation_r2", "test_mae", "test_rmse", "test_r2", "test_samples"}
    require(type(rows) is list and rows, "No comparison rows to display")
    require(all(type(row) is dict and required <= set(row) for row in rows),
            "Comparison row schema mismatch")
    lines = ["HORIZON | MODEL | VALID MAE | VALID RMSE | VALID R2 | TEST MAE | TEST RMSE | TEST R2 | TEST SAMPLES"]
    for row in sorted(rows, key=lambda item: item["horizon"]):
        valid_r2 = "NA" if row["validation_r2"] is None else f"{row['validation_r2']:.12g}"
        test_r2 = "NA" if row["test_r2"] is None else f"{row['test_r2']:.12g}"
        lines.append(f"{row['horizon']} | {row['model']} | {row['validation_mae']:.12g} | "
                     f"{row['validation_rmse']:.12g} | {valid_r2} | {row['test_mae']:.12g} | "
                     f"{row['test_rmse']:.12g} | {test_r2} | {row['test_samples']}")
    return "\n".join(lines)


def _run_namespace(root: Path, test_run_id: str) -> Path:
    contract.require_supported_test_run_id(test_run_id)
    return root / "ml/models/final_test_runs" / test_run_id


def _approval_path(root: Path, test_run_id: str) -> Path:
    return root / contract.approval_evidence_path(test_run_id)


def _selected_scope(root: Path, test_run_id: str) -> tuple[dict, dict, Any, Any, Any]:
    contract.require_supported_test_run_id(test_run_id)
    frozen = contract.verify_frozen_bindings(root)
    checkpoint, status, plan = validation._checkpoint_plan(root, TRAINING_RUN_ID)
    selection = _read_json_document(root, contract.SELECTION_PATH,
                                    "Frozen Model Selection manifest")
    payload, selection_sha = contract.validate_selection_envelope(selection)
    require(frozen["selection_sha256"] == selection_sha,
            "Frozen binding verification and selection manifest disagree")
    items = {item["task_id"]: item for item in payload["approved_selection"]}
    bindings = []
    for verified in frozen["verified_selected"]:
        item = items[verified["task_id"]]
        bindings.append({"task_id": verified["task_id"],
                         "frozen_task_sha256": item["frozen_task_sha256"],
                         "model_artifact_proof": verified["model_artifact_proof"],
                         "preprocessing_state_sha256": verified["preprocessing_state_sha256"],
                         "preprocessing_state_manifest_sha256": verified[
                             "preprocessing_state_manifest_sha256"]})
    scope = {
        "experiment_id": contract.EXPERIMENT_ID,
        "test_run_id": test_run_id,
        "split": "test",
        "target_year": contract.TEST_YEAR,
        "selection_manifest_sha256": selection_sha,
        "training_run_id": TRAINING_RUN_ID,
        "training_checkpoint_sha256": frozen["training_checkpoint_sha256"],
        "training_plan_sha256": frozen["training_plan_sha256"],
        "source_root": contract.TEST_SOURCE_ROOT.as_posix(),
        "source_config_sha256": hashlib.sha256(
            (root / "ml/config/experiment.yaml").read_bytes()).hexdigest(),
        "gold_contract_sha256": hashlib.sha256(
            (root / "config/gold_hourly_hydrology_contract.yaml").read_bytes()).hexdigest(),
        "feature_manifest_sha256": hashlib.sha256(
            (root / adapter.CORE_FEATURES_PATH).read_bytes()).hexdigest(),
        "final_implementation": plan.body["implementation"],
        "selected_task_ids": [task[3] for task in contract.EXPECTED_TASKS],
        "artifact_bindings": bindings,
        "result_destination": (Path("ml/models/final_test_runs") / test_run_id / RESULT_NAME).as_posix(),
        "test_dataset_destination": (Path("ml/models/final_test_runs") / test_run_id / "test_dataset").as_posix(),
        "test_participates_in_model_selection": False,
        "tuning_allowed": False,
    }
    if test_run_id == contract.NEW_TEST_RUN_ID:
        scope["previous_test_run_id"] = contract.PREVIOUS_TEST_RUN_ID
        scope["previous_test_run_status"] = contract.PREVIOUS_TEST_RUN_STATUS
    require([entry["task_id"] for entry in bindings]
            == [task[3] for task in contract.EXPECTED_TASKS],
            "Frozen three-cell artifact scope/order mismatch")
    return scope, payload, checkpoint, status, plan


def _docker_metadata_preflight(runner=subprocess.run) -> dict:
    available = _require_ram_gate()
    daemon_memory = int(docker._docker_value(
        ["docker", "info", "--format", "{{.MemTotal}}"], runner))
    require(daemon_memory >= MEMORY_BYTES, "Docker daemon memory is below 2 GiB")
    image = docker._docker_value(["docker", "image", "inspect", docker.IMAGE_ID,
                                  "--format", "{{.Id}}"], runner)
    require(image == docker.IMAGE_ID,
            "Pinned Training Docker image is absent/mismatched; pull/build is forbidden")
    return {"available_ram_bytes": available, "daemon_memory_bytes": daemon_memory,
            "image_id": image}


def _verify_stage_a_runtime() -> dict:
    """Verify the frozen preprocessing runtime before asking for Test access."""
    from ml.final_v1 import final_preprocessing_runner as prep
    expected = {"python": two.STAGE_A_PYTHON, "numpy": two.STAGE_A_NUMPY,
                "sklearn": two.STAGE_A_SKLEARN}
    actual = prep._runtime()
    require(actual == expected and pd.__version__ == two.STAGE_A_PANDAS
            and two.pa.__version__ == two.STAGE_A_PYARROW,
            "Frozen Stage A preprocessing runtime mismatch")
    return {**actual, "pandas": pd.__version__, "pyarrow": two.pa.__version__}


def _runtime_probe_docker_command(root: Path, projection: Path) -> list[str]:
    """Mirror Validation's project-root, code mounts, runtime and isolation."""
    code = (
        "import importlib.metadata as md,os,platform,sys; "
        "sys.path.insert(0,'/opt/project/ml/src'); import pyspark,train_models; "
        "runtime=train_models.library_versions('xgboost'); runtime['scipy']=md.version('scipy'); "
        "from ml.validation_v1.docker_validation_runner import verify_pinned_runtime; "
        "verify_pinned_runtime(runtime,python_executable=sys.executable,python_version=platform.python_version(),"
        "image_id=os.environ.get('TLCN_VALIDATION_IMAGE_ID'),pyspark_version=pyspark.__version__); "
        "print('PYTHON_EXECUTABLE='+sys.executable); "
        "import ml; print('IMPORT_ML=PASS'); "
        "from ml.validation_v1 import final_test_runner; "
        "assert callable(final_test_runner.worker_main); print('IMPORT_TEST_WORKER=PASS'); "
        "print('DEPENDENCIES=PASS'); print('TLCN_TEST_RUNTIME_PASS')"
    )
    args = ["docker", "run", "-i", "--pull=never", "--rm", "--network=none", "--read-only",
            f"--cpus={docker.CPU_LIMIT}", "--memory=2g", "--memory-swap=2g",
            "--hostname=localhost", "--workdir=/opt/project", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--tmpfs",
            "/tmp:rw,exec,nosuid,nodev,size=256m", "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--env", "CUDA_VISIBLE_DEVICES=", "--env", "OMP_NUM_THREADS=2",
            "--env", "OPENBLAS_NUM_THREADS=2", "--env", "MKL_NUM_THREADS=2",
            "--env", "TLCN_VALIDATION_IMAGE_ID=" + docker.IMAGE_ID,
            "--env", "TLCN_VALIDATION_HOST_PROJECT_ROOT=" + str(Path(root).resolve())]
    mounts = [(Path(projection).resolve(strict=True) / "ml", "/opt/project/ml")]
    for relative, target in (("ml/src", "/opt/project/ml/src"),
                             ("ml/final_v1", "/opt/project/ml/final_v1"),
                             ("ml/validation_v1", "/opt/project/ml/validation_v1"),
                             (f"ml/models/final_runs/{TRAINING_RUN_ID}",
                              f"/opt/project/ml/models/final_runs/{TRAINING_RUN_ID}")):
        mounts.append((docker._source(root, relative, directory=True), target))
    for source, target in mounts:
        args.extend(("--mount", f"type=bind,source={source},target={target},readonly"))
    args.extend(("--entrypoint", "/usr/bin/timeout", docker.IMAGE_ID,
                 "--signal=TERM", "--kill-after=30s", str(WORKER_SECONDS),
                 "/opt/ml-venv/bin/python", "-B", "-u", "-c", code))
    return args


def _docker_runtime_probe(root: Path, runner=subprocess.run) -> dict:
    """Start one data-free pinned-image probe after approval, before Gold I/O."""
    available = _require_ram_gate()
    with tempfile.TemporaryDirectory(prefix="tlcn-test-runtime-projection-") as temporary:
        projection = Path(temporary)
        _copy_test_projection(root, projection)
        args = _runtime_probe_docker_command(root, projection)
        result = runner(args, capture_output=True, text=True, check=False,
                        timeout=WORKER_SECONDS + 60)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    require(result.returncode == 0 and "TLCN_TEST_RUNTIME_PASS" in result.stdout
            and "PYTHON_EXECUTABLE=/opt/ml-venv/bin/python" in result.stdout
            and "IMPORT_ML=PASS" in result.stdout
            and "IMPORT_TEST_WORKER=PASS" in result.stdout
            and "DEPENDENCIES=PASS" in result.stdout,
            "Pinned Docker runtime probe failed; Test source has not been read")
    return {"image_id": docker.IMAGE_ID, "python_executable": "/opt/ml-venv/bin/python",
            "import_ml": "PASS", "import_test_worker": "PASS",
            "dependencies": "PASS", "probe": "PASS"}


def preflight(*, project_root: Path, test_run_id: str) -> dict:
    """Read-only checks of frozen artifacts, Docker metadata, and output vacancy."""
    root = Path(project_root).resolve(strict=True)
    require(root == ROOT.resolve(strict=True), "Canonical project root required")
    stage_a_runtime = _verify_stage_a_runtime()
    scope, _selection, _checkpoint, _status, _plan = _selected_scope(root, test_run_id)
    run_dir = _run_namespace(root, test_run_id)
    require(not os.path.lexists(run_dir),
            "Test run namespace already exists; no replay, overwrite, or recovery")
    resources = _docker_metadata_preflight()
    return {"test_run_id": test_run_id, "selection_manifest_sha256":
            scope["selection_manifest_sha256"], "selected_task_ids": scope["selected_task_ids"],
            "source_root": scope["source_root"], "approval_scope_sha256": digest(scope),
            "stage_a_runtime": stage_a_runtime, "docker": resources,
            "test_source_opened": False}


def _runtime_contract(evidence: adapter.TestFeatureEvidence, *, selection_payload: dict,
                      selection_sha256: str, frozen: dict, approval_scope_sha256: str,
                      test_run_id: str = contract.TEST_RUN_ID) -> dict:
    bindings = [{"task_id": item["task_id"],
                 "state_sha256": item["preprocessing_state_sha256"],
                 "state_manifest_sha256": item["preprocessing_state_manifest_sha256"]}
                for item in frozen["verified_selected"]]
    envelope = contract.build_contract(
        selection_payload=selection_payload, selection_sha256=selection_sha256,
        training_checkpoint_sha256=frozen["training_checkpoint_sha256"],
        training_plan_sha256=frozen["training_plan_sha256"],
        preprocessing_bindings=bindings,
        test_source_roster=list(evidence.source_roster),
        test_membership_sha256_by_horizon=evidence.membership_sha256_by_horizon,
        test_rows_by_horizon=evidence.rows_by_horizon,
        test_source_manifest_sha256=evidence.source_roster_sha256,
        test_run_id=test_run_id)
    envelope["payload"]["test_source"]["approval_source_scope_sha256"] = approval_scope_sha256
    envelope["payload"]["test_source"]["evaluated_membership_sha256_by_horizon"] = (
        evidence.evaluated_membership_sha256_by_horizon)
    envelope["payload"]["test_source"]["evaluated_rows_by_horizon"] = (
        evidence.evaluated_rows_by_horizon)
    return envelope["payload"]


def _ordered_test_keys_sha(frame: pd.DataFrame) -> str:
    rows = []
    for location, origin, horizon, target in frame[
            ["location_id", "forecast_origin", "horizon_hours", "target_time"]].itertuples(
                index=False, name=None):
        rows.append([location, pd.Timestamp(origin).isoformat(), int(horizon),
                     pd.Timestamp(target).isoformat()])
    return digest({"schema_name": "tlcn.test_ordered_keys", "schema_version": 1,
                   "rows": rows})


def _encode_test_handoff(frame: pd.DataFrame, *, header: dict) -> bytes:
    table = two.pa.Table.from_pandas(frame, preserve_index=False)
    return two._encode(header, table)


def _copy_test_projection(root: Path, projection: Path) -> None:
    """Create a minimal Linux project view; never copies or mounts Test source."""
    pairs = ((Path("ml/config/tabular_protocol.yaml"), Path("config/tabular_protocol.yaml")),
             (adapter.CORE_FEATURES_PATH,
              Path("reports/feature_selection/selected_features.yaml")))
    for source_relative, destination_relative in pairs:
        source = root / source_relative
        require(source.is_file() and not source.is_symlink(),
                f"Missing/unsafe inference metadata: {source_relative}")
        destination = projection / "ml" / destination_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    # Docker cannot create nested bind-mount targets beneath a read-only root.
    # Validation's authenticated projection creates these empty mountpoints
    # before the projection is mounted at /opt/project/ml.
    ml = projection / "ml"
    for relative in ("src", "final_v1", "validation_v1",
                     f"models/final_runs/{TRAINING_RUN_ID}"):
        (ml / relative).mkdir(parents=True, exist_ok=True)


def _test_docker_command(root: Path, projection: Path, *, algorithm: str,
                         feature_set: str, horizon: int,
                         test_run_id: str = contract.TEST_RUN_ID) -> list[str]:
    contract.require_supported_test_run_id(test_run_id)
    require((algorithm, feature_set, horizon) in {
        (a, f, h) for a, f, h, _ in contract.EXPECTED_TASKS},
        "Docker Test worker only accepts the frozen selected task")
    mounts = [(projection.resolve(strict=True) / "ml", "/opt/project/ml")]
    for relative, target in (("ml/src", "/opt/project/ml/src"),
                             ("ml/final_v1", "/opt/project/ml/final_v1"),
                             ("ml/validation_v1", "/opt/project/ml/validation_v1"),
                             (f"ml/models/final_runs/{TRAINING_RUN_ID}",
                              f"/opt/project/ml/models/final_runs/{TRAINING_RUN_ID}")):
        mounts.append((docker._source(root, relative, directory=True), target))
    targets = {target for _source, target in mounts}
    require("/opt/project/ml" in targets
            and f"/opt/project/ml/models/final_runs/{TRAINING_RUN_ID}" in targets
            and not any("test" in Path(target).parts[-1].lower() for target in targets),
            "Unsafe Docker inference mount set")
    code = (
        "import importlib.metadata as md,os,platform,sys; "
        "sys.path.insert(0,'/opt/project/ml/src'); import pyspark,train_models; "
        "runtime=train_models.library_versions('xgboost'); runtime['scipy']=md.version('scipy'); "
        "from ml.validation_v1.docker_validation_runner import verify_pinned_runtime; "
        "verify_pinned_runtime(runtime,python_executable=sys.executable,python_version=platform.python_version(),"
        "image_id=os.environ.get('TLCN_VALIDATION_IMAGE_ID'),pyspark_version=pyspark.__version__); "
        "import xgboost; assert not xgboost.build_info()['USE_CUDA']; "
        "from ml.validation_v1.final_test_runner import worker_main; "
        f"raise SystemExit(worker_main({algorithm!r},{feature_set!r},{horizon!r},{test_run_id!r}))"
    )
    args = ["docker", "run", "-i", "--pull=never", "--rm", "--network=none", "--read-only",
            f"--cpus={docker.CPU_LIMIT}", "--memory=2g", "--memory-swap=2g",
            "--hostname=localhost", "--workdir=/opt/project", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=256m",
            "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "CUDA_VISIBLE_DEVICES=",
            "--env", "OMP_NUM_THREADS=2", "--env", "OPENBLAS_NUM_THREADS=2",
            "--env", "MKL_NUM_THREADS=2", "--env",
            "TLCN_VALIDATION_IMAGE_ID=" + docker.IMAGE_ID,
            "--env", "TLCN_VALIDATION_HOST_PROJECT_ROOT=" + str(Path(root).resolve())]
    for source, target in mounts:
        args.extend(("--mount", f"type=bind,source={source},target={target},readonly"))
    args.extend(("--entrypoint", "/usr/bin/timeout", docker.IMAGE_ID, "--signal=TERM",
                 "--kill-after=30s", str(WORKER_SECONDS), "/opt/ml-venv/bin/python", "-B", "-u",
                 "-c", code))
    return args


def _worker_evaluate(raw: bytes, *, algorithm: str, feature_set: str, horizon: int,
                     test_run_id: str = contract.TEST_RUN_ID) -> dict:
    contract.require_supported_test_run_id(test_run_id)
    header, table = two._decode(raw)
    expected_task = next(task for task in contract.EXPECTED_TASKS
                         if task[:3] == (algorithm, feature_set, horizon))
    require(header.get("schema_name") == "tlcn.final_test_handoff"
            and header.get("task_id") == expected_task[3]
            and header.get("test_run_id") == test_run_id
            and header.get("target_year") == 2025 and header.get("split") == "test"
            and header.get("selection_manifest_sha256") == contract.SELECTION_PAYLOAD_SHA256,
            "Docker Test handoff scope mismatch")
    frame = table.to_pandas()
    feature_order = header.get("feature_order")
    require(type(feature_order) is list and feature_order
            and list(frame.columns[-len(feature_order):]) == feature_order
            and len(frame) == header.get("row_count") and len(frame) > 0,
            "Docker Test handoff row/schema mismatch")
    require(frame["horizon_hours"].eq(horizon).all()
            and frame["split"].eq("test").all()
            and ((pd.to_datetime(frame["target_time"]) >= pd.Timestamp("2025-01-01"))
                 & (pd.to_datetime(frame["target_time"]) < pd.Timestamp("2026-01-01"))).all(),
            "Docker Test handoff contains wrong split or target year")
    require(_ordered_test_keys_sha(frame) == header.get("ordered_row_keys_sha256"),
            "Docker Test ordered row-key binding mismatch")
    checkpoint, status, plan = validation._checkpoint_plan(Path("/opt/project"), TRAINING_RUN_ID)
    task = next(item for item in plan.body["tasks"] if item["id"] == expected_task[3])
    state_ref = plan.body["states"][feature_set + "/" + str(horizon)]
    require(state_ref["sha256"] == header.get("preprocessing_state_sha256")
            and plan.sha256 == header.get("training_plan_sha256"),
            "Docker Test frozen preprocessing/plan binding mismatch")
    require(hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            == header.get("training_checkpoint_sha256"),
            "Docker Test checkpoint checksum mismatch")
    model, metadata = validation._load_model(
        Path("/opt/project"), checkpoint, status, plan, task, spark=None)
    require(hashlib.sha256((final._model_path(checkpoint.parent, task)
            / "metadata.json").read_bytes()).hexdigest()
            == header.get("model_metadata_sha256"),
            "Docker Test selected model metadata checksum mismatch")
    matrix = frame[feature_order].to_numpy(dtype=np.float64)
    predictions = np.asarray(model.predict(matrix), dtype=np.float64)
    require(predictions.shape == (len(frame),) and np.isfinite(predictions).all(),
            "Docker Test model output shape/nonfinite mismatch")
    metrics = calculate_metrics(frame["target_water_level"].to_numpy(dtype=np.float64), predictions)
    pred_sha = hashlib.sha256(predictions.astype("<f8", copy=False).tobytes()).hexdigest()
    return {"task_id": task["id"], "algorithm": algorithm, "feature_set": feature_set,
            "horizon": horizon, "test_run_id": test_run_id,
            "selection_manifest_sha256": contract.SELECTION_PAYLOAD_SHA256,
            "training_plan_sha256": plan.sha256,
            "training_checkpoint_sha256": header["training_checkpoint_sha256"],
            "model_metadata_sha256": header["model_metadata_sha256"],
            "preprocessing_state_sha256": state_ref["sha256"],
            "source_roster_sha256": header["source_roster_sha256"],
            "membership_sha256": header["membership_sha256"],
            "ordered_row_keys_sha256": header["ordered_row_keys_sha256"],
            "transformed_payload_sha256": header["ipc_sha256"],
            "prediction_sha256": pred_sha, "metrics": metrics,
            "row_count": len(frame),
            "test_accessed": True, "fit_or_tuning": False,
            "model_serialization": metadata["serialization"]}


def worker_main(algorithm: str, feature_set: str, horizon: int,
                test_run_id: str = contract.TEST_RUN_ID) -> int:
    try:
        raw = sys.stdin.buffer.read(MAX_HANDOFF + MAX_HEADER + 17)
        require(len(raw) <= MAX_HANDOFF + MAX_HEADER + 16,
                "Test handoff exceeds bounded memory envelope")
        result = _worker_evaluate(raw, algorithm=algorithm, feature_set=feature_set,
                                  horizon=horizon, test_run_id=test_run_id)
        print("TLCN_FINAL_TEST_RESULT:" + json.dumps(result, sort_keys=True,
              separators=(",", ":"), allow_nan=False))
        return 0
    except Exception as exc:
        print("BLOCKED: " + type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        return 1


def _docker_predict_one(root: Path, *, algorithm: str, feature_set: str,
                        horizon: int, task: tuple, frame: pd.DataFrame,
                        feature_order: list[str], header: dict,
                        test_run_id: str = contract.TEST_RUN_ID,
                        runner=subprocess.run, on_inference_start=None) -> dict:
    require(type(task) is tuple and len(task) == 4
            and task in contract.EXPECTED_TASKS
            and (algorithm, feature_set, horizon) == task[:3],
            "Docker worker task arguments do not match the frozen Test task")
    _require_ram_gate()
    daemon = int(docker._docker_value(["docker", "info", "--format", "{{.MemTotal}}"], runner))
    require(daemon >= MEMORY_BYTES, "Docker daemon memory is below 2 GiB")
    image = docker._docker_value(["docker", "image", "inspect", docker.IMAGE_ID,
                                  "--format", "{{.Id}}"], runner)
    require(image == docker.IMAGE_ID, "Pinned Docker image absent/mismatched; no pull/build")
    frame = frame.reset_index(drop=True)
    header = dict(header, schema_name="tlcn.final_test_handoff", task_id=task[3],
                  feature_order=feature_order, row_count=len(frame),
                  ordered_row_keys_sha256=_ordered_test_keys_sha(frame))
    handoff = _encode_test_handoff(frame, header=header)
    handoff_header, _ipc = two._decode_envelope(handoff)
    require(len(handoff) <= MAX_HANDOFF + MAX_HEADER + 16, "Test handoff exceeds size limit")
    with tempfile.TemporaryDirectory(prefix="tlcn-final-test-projection-") as temporary:
        projection = Path(temporary)
        _copy_test_projection(root, projection)
        args = _test_docker_command(root, projection, algorithm=task[0],
                                    feature_set=task[1], horizon=task[2],
                                    test_run_id=test_run_id)
        if on_inference_start is not None:
            on_inference_start()
        result = runner(args, input=handoff, capture_output=True, text=False,
                        check=False, timeout=WORKER_SECONDS + 60)
    if result.stdout and result.returncode:
        print(result.stdout.decode("utf-8", "replace"), end="", file=sys.stderr)
    if result.stderr:
        print(result.stderr.decode("utf-8", "replace"), end="", file=sys.stderr)
    require(result.returncode == 0, "Pinned Docker Test inference worker failed")
    lines = [line[len(b"TLCN_FINAL_TEST_RESULT:"):]
             for line in result.stdout.splitlines()
             if line.startswith(b"TLCN_FINAL_TEST_RESULT:")]
    require(len(lines) == 1, "Docker Test worker did not return one result record")
    output = json.loads(lines[0])
    metrics = output.get("metrics", {})
    require(output.get("task_id") == task[3]
            and output.get("test_run_id") == test_run_id
            and output.get("row_count", len(frame)) == len(frame)
            and metrics.get("n_samples") == len(frame)
            and output.get("test_accessed") is True
            and output.get("fit_or_tuning") is False
            and output.get("ordered_row_keys_sha256") == header["ordered_row_keys_sha256"]
            and output.get("transformed_payload_sha256") == handoff_header.get("ipc_sha256"),
            "Docker Test result binding/coverage mismatch")
    require(type(metrics.get("mae")) in (int, float)
            and type(metrics.get("rmse")) in (int, float)
            and math.isfinite(metrics["mae"]) and math.isfinite(metrics["rmse"])
            and (metrics.get("r2") is None or
                 (type(metrics["r2"]) in (int, float) and math.isfinite(metrics["r2"]))),
            "Docker Test worker returned invalid metrics")
    output["docker_image_id"] = docker.IMAGE_ID
    return output


def _dispatch_test_worker(use_worker, *, algorithm: str, feature_set: str,
                          horizon: int, task: tuple, frame: pd.DataFrame,
                          feature_order: list[str], header: dict,
                          test_run_id: str) -> dict:
    """Use one exact keyword interface for injected and Docker workers."""
    return use_worker(algorithm=algorithm, feature_set=feature_set,
                      horizon=horizon, task=task, frame=frame,
                      feature_order=feature_order, header=header,
                      test_run_id=test_run_id)


def _atomic_result(path: Path, payload: dict, *, initial: bool) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    envelope = {"payload": payload, "sha256": digest(payload)}
    raw = json.dumps(envelope, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True, allow_nan=False).encode("utf-8")
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        if initial:
            require(not os.path.lexists(path), "Refuse to overwrite Test result evidence")
            os.rename(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return hashlib.sha256(raw).hexdigest()


def _write_recovery_evidence(path: Path, payload: dict, *, envelope: bool = True) -> str:
    """Publish immutable recovery evidence without replacing an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"payload": payload, "sha256": digest(payload)} if envelope else payload
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True, allow_nan=False).encode("utf-8")
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        require(not os.path.lexists(path), "Recovery evidence already exists; no overwrite")
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return hashlib.sha256(raw).hexdigest()


def _checked_recovery_payload(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink(),
            f"Recovery evidence is missing/unsafe: {path.name}")
    envelope = json.loads(path.read_text(encoding="utf-8"))
    payload = envelope.get("payload")
    require(type(payload) is dict and envelope.get("sha256") == digest(payload),
            f"Recovery evidence checksum mismatch: {path.name}")
    return payload


def _validate_recovery_success(task: tuple, cell: dict, *, sample_count: int) -> None:
    algorithm, feature_set, horizon, task_id = task
    require(type(cell) is dict and cell.get("status") == "SUCCESS"
            and cell.get("task_id") == task_id
            and cell.get("algorithm") == algorithm
            and cell.get("feature_set") == feature_set
            and cell.get("horizon") == horizon,
            f"Persisted recovery cell identity/status invalid: {task_id}")
    for key in ("prediction_sha256", "ordered_row_keys_sha256",
                "transformed_payload_sha256", "model_metadata_sha256",
                "preprocessing_state_sha256"):
        require(contract._is_sha256(cell.get(key)),
                f"Persisted recovery cell lacks valid {key}: {task_id}")
    require(cell.get("docker_image_id") == docker.IMAGE_ID,
            f"Persisted recovery cell Docker identity mismatch: {task_id}")
    metrics = cell.get("metrics")
    require(type(metrics) is dict and metrics.get("n_samples") == sample_count
            and all(type(metrics.get(key)) in (int, float)
                    and math.isfinite(metrics[key]) for key in ("mae", "rmse"))
            and (metrics.get("r2") is None or
                 (type(metrics.get("r2")) in (int, float)
                  and math.isfinite(metrics["r2"]))),
            f"Persisted recovery metrics invalid: {task_id}")


def _recovery_cell_progress(recovery_dir: Path, recovery_result: dict,
                            *, sample_counts: dict[str, int]) -> tuple[list[tuple], tuple | None]:
    """Verify durable cell receipts and return completed tasks plus next task/attempt."""
    base_cells = recovery_result.get("cells")
    require(type(base_cells) is list, "Recovery result has no cell inventory")
    base_by_id = {}
    expected_by_id = {task[3]: task for task in contract.EXPECTED_TASKS}
    for cell in base_cells:
        task_id = cell.get("task_id") if type(cell) is dict else None
        require(task_id in expected_by_id and task_id not in base_by_id,
                "Recovery result contains duplicate/unknown task records")
        base_by_id[task_id] = cell

    cells_root = recovery_dir / "cells"
    if os.path.lexists(cells_root):
        require(cells_root.is_dir() and not cells_root.is_symlink(),
                "Recovery cell namespace is unsafe")
        require({p.name for p in cells_root.iterdir()} <= set(expected_by_id),
                "Unexpected recovery cell namespace; manual review required")
    completed = []
    next_task = None
    for task in contract.EXPECTED_TASKS:
        task_id = task[3]
        legacy = base_by_id.get(task_id)
        task_root = cells_root / task_id
        attempts = []
        if os.path.lexists(task_root):
            require(task_root.is_dir() and not task_root.is_symlink(),
                    f"Recovery task namespace unsafe: {task_id}")
            for path in task_root.iterdir():
                require(path.is_dir() and not path.is_symlink()
                        and len(path.name) == 12 and path.name.startswith("attempt_")
                        and path.name[8:].isdigit(),
                        f"Unexpected recovery attempt entry: {task_id}")
                attempts.append(path)
            attempts.sort(key=lambda p: p.name)
        successful_attempts = []
        next_attempt = 1
        for attempt in attempts:
            allowed = {"cell_approval.json", "attempt_started.json",
                       "inference_started.json", "prelaunch_blocked.json",
                       "prelaunch_failed.json", "cell_result.json", "cell_failed.json"}
            require({p.name for p in attempt.iterdir()} <= allowed,
                    f"Unexpected files in recovery attempt: {task_id}/{attempt.name}")
            approval_path = attempt / "cell_approval.json"
            started_path = attempt / "attempt_started.json"
            require(approval_path.is_file() and started_path.is_file(),
                    f"Recovery attempt lacks approval/start evidence: {task_id}")
            approval = json.loads(approval_path.read_text(encoding="utf-8"))
            cell_scope = approval.get("cell_scope")
            require(approval.get("schema_name")
                        == "tlcn.local_materialized_test_recovery_cell_approval"
                    and approval.get("status") == "APPROVED_FOR_SINGLE_CELL_ATTEMPT"
                    and type(cell_scope) is dict and cell_scope.get("task_id") == task_id
                    and cell_scope.get("attempt_id") == attempt.name,
                    f"Recovery cell approval binding invalid: {task_id}")
            started = _checked_recovery_payload(started_path)
            require(started.get("task_id") == task_id
                    and started.get("attempt_id") == attempt.name
                    and started.get("cell_approval_sha256")
                        == hashlib.sha256(approval_path.read_bytes()).hexdigest(),
                    f"Recovery attempt start binding invalid: {task_id}")
            inference_path = attempt / "inference_started.json"
            result_path = attempt / "cell_result.json"
            if result_path.exists():
                require(inference_path.is_file() and not inference_path.is_symlink(),
                        f"Recovery success lacks inference-start evidence: {task_id}")
                receipt = _checked_recovery_payload(result_path)
                require(receipt.get("schema_name") == "tlcn.materialized_test_recovery_cell_result"
                        and receipt.get("recovery_id") == "recovery_001"
                        and receipt.get("attempt_id") == attempt.name
                        and receipt.get("cell_approval_sha256")
                            == started.get("cell_approval_sha256")
                        and receipt.get("inference_started_sha256")
                            == hashlib.sha256(inference_path.read_bytes()).hexdigest()
                        and receipt.get("source_dataset_manifest_file_sha256")
                            == recovery_result.get("source_dataset_manifest_file_sha256")
                        and receipt.get("canonical_test_split_manifest_file_sha256")
                            == recovery_result.get("canonical_test_split_manifest_file_sha256")
                        and receipt.get("selection_manifest_sha256")
                            == recovery_result.get("selection_manifest_sha256")
                        and receipt.get("training_checkpoint_sha256")
                            == recovery_result.get("training_checkpoint_sha256")
                        and receipt.get("training_plan_sha256")
                            == recovery_result.get("training_plan_sha256"),
                        f"Recovery result receipt binding invalid: {task_id}")
                result_cell = receipt.get("cell")
                _validate_recovery_success(task, result_cell,
                                           sample_count=sample_counts[str(task[2])])
                successful_attempts.append(result_cell)
            elif inference_path.exists():
                marker = _checked_recovery_payload(inference_path)
                require(marker.get("task_id") == task_id
                        and marker.get("attempt_id") == attempt.name
                        and marker.get("cell_approval_sha256")
                            == started.get("cell_approval_sha256")
                        and marker.get("source_dataset_manifest_file_sha256")
                            == recovery_result.get("source_dataset_manifest_file_sha256")
                        and marker.get("canonical_test_split_manifest_file_sha256")
                            == recovery_result.get("canonical_test_split_manifest_file_sha256"),
                        f"Inference-start evidence scope mismatch: {task_id}")
                raise ContractError(
                    f"Inference started without a durable SUCCESS result for {task_id}; manual reconciliation required")
            else:
                blocked_path = attempt / "prelaunch_blocked.json"
                failed_path = attempt / "prelaunch_failed.json"
                if blocked_path.exists():
                    blocked = _checked_recovery_payload(blocked_path)
                    require(blocked.get("schema_name")
                            == "tlcn.materialized_test_recovery_prelaunch_blocked"
                            and blocked.get("task_id") == task_id
                            and blocked.get("attempt_id") == attempt.name
                            and blocked.get("inference_started") is False
                            and blocked.get("reason", "").startswith("BLOCKED_RAM:"),
                            f"Recovery prelaunch block is not safely retryable: {task_id}")
                elif failed_path.exists() or attempt.exists():
                    raise ContractError(
                        f"Recovery attempt is incomplete/ambiguous for {task_id}; manual reconciliation required")
            next_attempt = max(next_attempt, int(attempt.name[8:]) + 1)
        require(len(successful_attempts) <= 1,
                f"Duplicate successful recovery attempts for {task_id}")
        if legacy is not None and legacy.get("status") == "SUCCESS":
            _validate_recovery_success(task, legacy,
                                       sample_count=sample_counts[str(task[2])])
            require(not successful_attempts,
                    f"Duplicate success exists in legacy and cell evidence for {task_id}")
            completed.append(task)
            continue
        require(not successful_attempts or legacy is None
                or legacy.get("status") != "SUCCESS",
                f"Duplicate success evidence for {task_id}")
        if successful_attempts:
            completed.append(task)
            continue
        if legacy is not None:
            retryable = (legacy.get("status") == "FAILED"
                and legacy.get("error_type") == "ContractError"
                and type(legacy.get("error")) is str
                and legacy["error"].startswith("BLOCKED_RAM:")
                and not any(key in legacy for key in (
                    "prediction_sha256", "docker_image_id", "inference_started_at")))
            require(retryable,
                    f"Prior recovery attempt for {task_id} may have started inference; manual review required")
        if next_task is None:
            next_task = (task, next_attempt)
    return completed, next_task


def _execute_authorized(*, root: Path, test_run_id: str, scope: dict,
                        selection_payload: dict, selection_sha: str, frozen: dict,
                        checkpoint: Path, status: dict, plan: Any, grant: Any,
                        gold_loader=None, worker=None) -> dict:
    scope_sha = digest(scope)
    source_payload = {"test_run_id": test_run_id,
                      "selection_manifest_sha256": selection_sha}
    experiment, gold_contract = adapter.feature_engine.load_configuration(root)
    core_order = adapter.load_core_feature_order(root)
    loader = gold_loader or (lambda: adapter.gold_source_loader(root, grant=grant,
        test_run_id=test_run_id, selection_sha256=selection_sha,
        source_scope_sha256=scope_sha))
    # Probe/container teardown can lower host availability. Recheck before
    # creating the irreversible marker or opening the Test source.
    _require_ram_gate()
    namespace = _run_namespace(root, test_run_id)
    approval_path = _approval_path(root, test_run_id)
    output_path = namespace / RESULT_NAME
    require(not os.path.lexists(output_path), "Test result output already exists")
    marker_path = namespace / SOURCE_START_MARKER
    marker = {
        "schema_name": "tlcn.final_test_source_access_started",
        "schema_version": 1,
        "status": "TEST_SOURCE_ACCESS_STARTED_RECOVERY_REQUIRED_ON_RESTART",
        "test_run_id": test_run_id,
        "selection_manifest_sha256": selection_sha,
        "approval_evidence_sha256": hashlib.sha256(
            approval_path.read_bytes()).hexdigest(),
        "scope_sha256": scope_sha,
        "selected_task_ids": scope["selected_task_ids"],
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    if test_run_id == contract.NEW_TEST_RUN_ID:
        marker["previous_test_run_id"] = contract.PREVIOUS_TEST_RUN_ID
        marker["previous_test_run_status"] = contract.PREVIOUS_TEST_RUN_STATUS
    marker_raw = json.dumps(marker, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=True, allow_nan=False).encode("utf-8")
    try:
        with marker_path.open("xb") as stream:
            stream.write(marker_raw)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise ContractError("Test source start marker already exists; no retry/recovery") from exc
    evidence = adapter.load_authorized_test_features(
        grant=grant, contract_payload=source_payload,
        source_scope_sha256=scope_sha, gold_loader=loader,
        gold_contract=gold_contract, experiment_config=experiment,
        core_feature_order=core_order)
    runtime_payload = _runtime_contract(evidence, selection_payload=selection_payload,
        selection_sha256=selection_sha, frozen=frozen,
        approval_scope_sha256=scope_sha, test_run_id=test_run_id)
    dataset_publication = adapter.materialize_test_dataset(
        evidence=evidence, namespace=namespace, test_run_id=test_run_id,
        selection_sha256=selection_sha, approval_scope_sha256=scope_sha,
        grant=grant, contract_payload=runtime_payload)
    materialized_frame, _dataset_manifest = adapter.load_materialized_test_dataset(
        namespace=namespace, test_run_id=test_run_id,
        selection_sha256=selection_sha, approval_scope_sha256=scope_sha,
        grant=grant, contract_payload=runtime_payload)
    require(len(materialized_frame) == len(evidence.frame)
            and list(materialized_frame.columns) == list(evidence.frame.columns),
            "Materialized Test dataset differs from authorized feature evidence")
    for horizon in contract.HORIZONS:
        expected_membership, expected_count = adapter._membership_for_horizon(
            evidence.frame, horizon)
        actual_membership, actual_count = adapter._membership_for_horizon(
            materialized_frame, horizon)
        require((expected_membership, expected_count) == (actual_membership, actual_count),
                f"Published Test membership differs for +{horizon}h")
    config = validation._frozen_preprocessing_config(root)
    result_body = {"schema_name": RESULT_SCHEMA, "schema_version": 1,
        "status": "RUNNING", "test_run_id": test_run_id,
        "selection_manifest_sha256": selection_sha,
        "training_checkpoint_sha256": frozen["training_checkpoint_sha256"],
        "training_plan_sha256": frozen["training_plan_sha256"],
        "approval_evidence_sha256": hashlib.sha256(
            approval_path.read_bytes()).hexdigest(),
        "source_roster": list(evidence.source_roster),
        "source_roster_sha256": evidence.source_roster_sha256,
        "test_dataset_manifest_sha256": dataset_publication["manifest_sha256"],
        "test_dataset_manifest_path": dataset_publication["manifest_path"].relative_to(root).as_posix(),
        "membership_sha256_by_horizon": evidence.membership_sha256_by_horizon,
        "rows_by_horizon": evidence.rows_by_horizon,
        "evaluated_rows_by_horizon": evidence.evaluated_rows_by_horizon,
        "test_accessed": True, "test_participates_in_model_selection": False,
        "tuning_allowed": False, "cells": []}
    if test_run_id == contract.NEW_TEST_RUN_ID:
        result_body["previous_test_run_id"] = contract.PREVIOUS_TEST_RUN_ID
        result_body["previous_test_run_status"] = contract.PREVIOUS_TEST_RUN_STATUS
    _atomic_result(output_path, result_body, initial=True)
    use_worker = worker or (lambda **kwargs: _docker_predict_one(root, **kwargs))
    item_by_id = {item["task_id"]: item for item in selection_payload["approved_selection"]}
    for algorithm, feature_set, horizon, task_id in contract.EXPECTED_TASKS:
        result_body["cells"].append({"task_id": task_id, "algorithm": algorithm,
            "feature_set": feature_set, "horizon": horizon, "status": "RUNNING"})
        _atomic_result(output_path, result_body, initial=False)
        try:
            source_frame = materialized_frame.loc[
                materialized_frame["horizon_hours"].eq(horizon)
                & materialized_frame["target_is_valid"].fillna(False)
                & materialized_frame["target_usable"].fillna(False)
                & materialized_frame["target_water_level"].notna()].reset_index(drop=True)
            require(len(source_frame) == evidence.evaluated_rows_by_horizon[str(horizon)],
                    "Eligible Test membership count changed")
            task_state = validation._load_state(root, plan, feature_set, horizon)
            state_payload = task_state.validate()
            preprocessing_sha = _verified_preprocessing_sha(
                plan, task_id, feature_set, horizon,
                item_by_id[task_id]["preprocessing_state_sha256"])
            transformed = transform_authorized_test_frame(
                source_frame, grant=grant, contract_payload=runtime_payload,
                algorithm=algorithm, feature_set=feature_set, horizon=horizon,
                state=task_state, config=config)
            feature_order = list(state_payload["transformed_feature_order"])
            header = {"test_run_id": test_run_id, "split": "test", "target_year": 2025,
                "selection_manifest_sha256": selection_sha,
                "training_checkpoint_sha256": frozen["training_checkpoint_sha256"],
                "training_plan_sha256": plan.sha256,
                "model_metadata_sha256": item_by_id[task_id]["model_artifact_proof"]["metadata_sha256"],
                "preprocessing_state_sha256": preprocessing_sha,
                "source_roster_sha256": evidence.source_roster_sha256,
                "membership_sha256": evidence.evaluated_membership_sha256_by_horizon[str(horizon)],
                "eligible_membership_sha256": evidence.membership_sha256_by_horizon[str(horizon)],
                "feature_order": feature_order}
            output = _dispatch_test_worker(use_worker, algorithm=algorithm,
                feature_set=feature_set, horizon=horizon,
                task=(algorithm, feature_set, horizon, task_id),
                frame=transformed, feature_order=feature_order, header=header,
                test_run_id=test_run_id)
            valid = item_by_id[task_id]["validation_metrics"]
            test_metrics = dict(output["metrics"])
            test_metrics["n_evaluated"] = len(source_frame)
            test_metrics["n_eligible"] = evidence.rows_by_horizon[str(horizon)]
            test_metrics["coverage"] = len(source_frame) / evidence.rows_by_horizon[str(horizon)]
            cell = {"task_id": task_id, "algorithm": algorithm, "feature_set": feature_set,
                "horizon": horizon, "validation_metrics": valid,
                "test_metrics": test_metrics,
                "ordered_row_keys_sha256": output["ordered_row_keys_sha256"],
                "transformed_payload_sha256": output["transformed_payload_sha256"],
                "prediction_sha256": output["prediction_sha256"],
                "docker_image_id": output["docker_image_id"],
                "model_metadata_sha256": item_by_id[task_id]["model_artifact_proof"]["metadata_sha256"],
                "preprocessing_state_sha256": preprocessing_sha,
                "status": "SUCCESS"}
        except Exception as exc:
            result_body["cells"][-1].update({"status": "FAILED",
                "error_type": type(exc).__name__, "error": str(exc)[:2000]})
            result_body["status"] = "FAILED"
            _atomic_result(output_path, result_body, initial=False)
            raise
        result_body["cells"][-1] = cell
        result_body["status"] = "RUNNING" if len(result_body["cells"]) < 3 else "PASS"
        result_sha = _atomic_result(output_path, result_body, initial=False)
        print(f"TEST_PROGRESS: {len(result_body['cells'])}/3 SUCCESS")
    result_body["result_artifact_path"] = output_path.relative_to(root).as_posix()
    result_body["result_artifact_sha256"] = result_sha
    return result_body


def execute(*, project_root: Path, test_run_id: str) -> dict:
    root = Path(project_root).resolve(strict=True)
    require(root == ROOT.resolve(strict=True), "Canonical project root required")
    require(test_run_id == contract.NEW_TEST_RUN_ID,
            "The previous Test run is terminal; execute only the designated fresh run")
    scope, selection, checkpoint, status, plan = _selected_scope(root, test_run_id)
    namespace = _run_namespace(root, test_run_id)
    require(not os.path.lexists(namespace),
            "Test run namespace already exists; no retry/recovery or overwrite")
    # Check the exact pinned runtime/image and RAM before asking for Test access.
    _docker_metadata_preflight()
    session = contract.LocalTestApprovalSession._create(root, scope)
    grant = contract.authorize_test_access(project_root=root,
        operator_session=session, source_scope_sha256=digest(scope))
    _docker_runtime_probe(root)
    frozen = {"selection_sha256": scope["selection_manifest_sha256"],
              "training_checkpoint_sha256": scope["training_checkpoint_sha256"],
              "training_plan_sha256": scope["training_plan_sha256"],
              "verified_selected": [{"task_id": item["task_id"],
                  "model_artifact_proof": item["model_artifact_proof"],
                  "preprocessing_state_sha256": item["preprocessing_state_sha256"],
                  "preprocessing_state_manifest_sha256": item[
                      "preprocessing_state_manifest_sha256"]}
                  for item in scope["artifact_bindings"]]}
    return _execute_authorized(root=root, test_run_id=test_run_id, scope=scope,
        selection_payload=selection, selection_sha=scope["selection_manifest_sha256"],
        frozen=frozen, checkpoint=checkpoint, status=status, plan=plan, grant=grant)


def _require_approval_only_namespace(root: Path,
                                     test_run_id: str = contract.TEST_RUN_ID) -> Path:
    """Allow resume only when the prior run left the original approval alone."""
    namespace = _run_namespace(root, test_run_id)
    approval_path = _approval_path(root, test_run_id)
    require(not namespace.is_symlink() and namespace.is_dir(),
            "Existing Test run namespace is missing or unsafe")
    entries = list(namespace.iterdir())
    require(len(entries) == 1 and entries[0] == approval_path
            and not approval_path.is_symlink() and approval_path.is_file(),
            "Test run has start/output/orphan evidence; recovery is prohibited")
    return approval_path


def _prepare_resume(project_root: Path, test_run_id: str) -> dict:
    """Read-only resume prefix; stops before console confirmation and Test I/O."""
    root = Path(project_root).resolve(strict=True)
    require(root == ROOT.resolve(strict=True), "Canonical project root required")
    scope, selection, checkpoint, status, plan = _selected_scope(root, test_run_id)
    approval_path = _require_approval_only_namespace(root, test_run_id)
    try:
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("Existing Test approval evidence is unreadable") from exc
    contract.validate_local_approval_evidence(approval, scope, operator=getpass.getuser())
    approval_sha = hashlib.sha256(approval_path.read_bytes()).hexdigest()
    return {"root": root, "scope": scope, "selection": selection,
            "checkpoint": checkpoint, "status": status, "plan": plan,
            "approval_path": approval_path, "approval_sha256": approval_sha,
            "test_source_opened": False, "start_marker_created": False}


def resume(*, project_root: Path, test_run_id: str) -> dict:
    """Resume the same approval-only run, with new live operator confirmation."""
    prepared = _prepare_resume(project_root, test_run_id)
    root, scope = prepared["root"], prepared["scope"]
    selection, checkpoint = prepared["selection"], prepared["checkpoint"]
    status, plan = prepared["status"], prepared["plan"]
    _docker_metadata_preflight()
    session = contract.LocalTestApprovalSession._resume(root, scope)
    grant = contract.authorize_test_access(project_root=root,
        operator_session=session, source_scope_sha256=digest(scope))
    _docker_runtime_probe(root)
    frozen = {"selection_sha256": scope["selection_manifest_sha256"],
              "training_checkpoint_sha256": scope["training_checkpoint_sha256"],
              "training_plan_sha256": scope["training_plan_sha256"],
              "verified_selected": [{"task_id": item["task_id"],
                  "model_artifact_proof": item["model_artifact_proof"],
                  "preprocessing_state_sha256": item["preprocessing_state_sha256"],
                  "preprocessing_state_manifest_sha256": item[
                      "preprocessing_state_manifest_sha256"]}
                  for item in scope["artifact_bindings"]]}
    return _execute_authorized(root=root, test_run_id=test_run_id, scope=scope,
        selection_payload=selection, selection_sha=scope["selection_manifest_sha256"],
        frozen=frozen, checkpoint=checkpoint, status=status, plan=plan, grant=grant)


def _prepare_materialized_recovery(project_root: Path, test_run_id: str, *,
                                  allow_existing_recovery: bool = False) -> dict:
    """Read control metadata only; never opens a Parquet or Gold source."""
    root = Path(project_root).resolve(strict=True)
    require(root == ROOT.resolve(strict=True), "Canonical project root required")
    require(test_run_id == contract.NEW_TEST_RUN_ID,
            "Only the existing run 002 materialization can be recovered")
    scope, selection, checkpoint, status, plan = _selected_scope(root, test_run_id)
    namespace = _run_namespace(root, test_run_id)
    approval_path = _approval_path(root, test_run_id)
    marker_path = namespace / SOURCE_START_MARKER
    result_path = namespace / RESULT_NAME
    dataset_root = namespace / "test_dataset"
    source_manifest_path = dataset_root / "test_dataset_manifest.json"
    canonical_root = root / "ml/data/splits" / contract.EXPERIMENT_ID / "test"
    canonical_manifest_path = canonical_root / "test_split_manifest.json"
    recovery_dir = namespace / "recovery_001"
    if allow_existing_recovery:
        require(not recovery_dir.is_symlink() and recovery_dir.is_dir(),
                "Existing recovery_001 namespace is missing/unsafe")
    else:
        require(not os.path.lexists(recovery_dir),
                "Recovery namespace already exists; use per-cell continuation, no replay")
    require(not namespace.is_symlink() and namespace.is_dir(),
            "Existing Test run namespace is missing/unsafe")
    expected_entries = {"test_access_approval.json", SOURCE_START_MARKER,
                        RESULT_NAME, "test_dataset"}
    if allow_existing_recovery:
        expected_entries.add("recovery_001")
    require({p.name for p in namespace.iterdir()} == expected_entries,
            "Unexpected run 002 evidence; manual reconciliation required")
    for path in (approval_path, marker_path, result_path, source_manifest_path,
                 canonical_manifest_path):
        require(path.is_file() and not path.is_symlink(),
                f"Required recovery evidence is missing/unsafe: {path.relative_to(root)}")

    approval_raw = approval_path.read_bytes()
    approval_sha = hashlib.sha256(approval_raw).hexdigest()
    approval = json.loads(approval_raw)
    contract.validate_local_approval_evidence(approval, scope, operator=getpass.getuser())
    marker_raw = marker_path.read_bytes()
    marker_sha = hashlib.sha256(marker_raw).hexdigest()
    marker = json.loads(marker_raw)
    require(marker.get("schema_name") == "tlcn.final_test_source_access_started"
            and marker.get("status") == "TEST_SOURCE_ACCESS_STARTED_RECOVERY_REQUIRED_ON_RESTART"
            and marker.get("test_run_id") == test_run_id
            and marker.get("selection_manifest_sha256") == scope["selection_manifest_sha256"]
            and marker.get("approval_evidence_sha256") == approval_sha
            and marker.get("scope_sha256") == digest(scope)
            and marker.get("selected_task_ids") == [x[3] for x in contract.EXPECTED_TASKS],
            "Run 002 source-access marker does not match the frozen scope")
    result_raw = result_path.read_bytes()
    result_sha = hashlib.sha256(result_raw).hexdigest()
    result_envelope = json.loads(result_raw)
    result = result_envelope.get("payload")
    require(type(result) is dict and result_envelope.get("sha256") == digest(result)
            and result.get("status") == "FAILED"
            and result.get("test_run_id") == test_run_id
            and result.get("approval_evidence_sha256") == approval_sha
            and result.get("selection_manifest_sha256") == scope["selection_manifest_sha256"]
            and type(result.get("cells")) is list and len(result["cells"]) == 1,
            "Run 002 result is not the single failed pre-inference record")
    failed_cell = result["cells"][0]
    require(failed_cell.get("task_id") == contract.EXPECTED_TASKS[0][3]
            and failed_cell.get("status") == "FAILED"
            and failed_cell.get("error_type") == "TypeError"
            and failed_cell.get("error") ==
            "_docker_predict_one() got an unexpected keyword argument 'algorithm'"
            and "docker_image_id" not in failed_cell
            and "prediction_sha256" not in failed_cell,
            "Run 002 failure is not proven to be before Docker/model inference")
    require(result.get("rows_by_horizon") == {"1": 8760, "3": 8760, "6": 8760}
            and result.get("evaluated_rows_by_horizon") == {"1": 8506, "3": 8506, "6": 8506},
            "Run 002 materialized Test row counts changed")

    source_manifest_raw = source_manifest_path.read_bytes()
    source_manifest_file_sha = hashlib.sha256(source_manifest_raw).hexdigest()
    source_envelope = json.loads(source_manifest_raw)
    source = source_envelope.get("payload")
    require(type(source) is dict and source_envelope.get("sha256") == digest(source)
            and source.get("status") == "MATERIALIZED_READBACK_VERIFIED"
            and source.get("test_run_id") == test_run_id and source.get("split") == "test"
            and source.get("target_year") == 2025
            and source.get("selection_manifest_sha256") == scope["selection_manifest_sha256"]
            and source.get("approval_scope_sha256") == digest(scope)
            and result.get("test_dataset_manifest_path") == source_manifest_path.relative_to(root).as_posix()
            and result.get("test_dataset_manifest_sha256") == source_envelope.get("sha256"),
            "Run 002 published dataset manifest does not match its failed result")
    require(source.get("source_roster_sha256") == digest(source.get("source_roster"))
            and source.get("horizons", {}).keys() == {"1", "3", "6"},
            "Run 002 source roster/horizon manifest is invalid")

    canonical_raw = canonical_manifest_path.read_bytes()
    canonical_sha = hashlib.sha256(canonical_raw).hexdigest()
    canonical_envelope = json.loads(canonical_raw)
    canonical = canonical_envelope.get("payload")
    require(type(canonical) is dict and canonical_envelope.get("sha256") == digest(canonical)
            and canonical.get("schema_name") == "tlcn.final_test_split_manifest"
            and canonical.get("status") == "MATERIALIZED_LOCKED_READBACK_VERIFIED"
            and canonical.get("test_access_status") == "LOCKED"
            and canonical.get("training_validation_model_selection_access") == "FORBIDDEN"
            and canonical.get("test_run_id") == test_run_id
            and canonical.get("experiment_id") == contract.EXPERIMENT_ID
            and canonical.get("target_year") == 2025
            and canonical.get("source_dataset_manifest_file_sha256") == source_manifest_file_sha
            and canonical.get("source_dataset_manifest_payload_sha256") == source_envelope["sha256"]
            and canonical.get("selection_manifest_sha256") == scope["selection_manifest_sha256"]
            and canonical.get("approval_evidence_sha256") == approval_sha,
            "Canonical locked Test split does not match run 002 source evidence")
    source_content = {h: source["horizons"][h]["content_sha256"] for h in ("1", "3", "6")}
    source_membership = {h: source["horizons"][h]["membership_sha256"] for h in ("1", "3", "6")}
    canonical_horizons = canonical.get("horizons", {})
    require(set(canonical_horizons) == {"1", "3", "6"}
            and {h: canonical_horizons[h].get("content_sha256") for h in ("1", "3", "6")} == source_content
            and {h: canonical_horizons[h].get("membership_sha256") for h in ("1", "3", "6")} == source_membership
            and canonical.get("source_membership_sha256_by_horizon") == source_membership,
            "Canonical Test split hashes/membership differ from run 002")
    for h in ("1", "3", "6"):
        require(canonical_horizons[h].get("path") == f"horizon_{h}h/content.parquet"
                and canonical_horizons[h].get("rows") == source["horizons"][h].get("rows")
                and canonical_horizons[h].get("columns") == len(source["horizons"][h].get("columns", [])),
                f"Canonical Test horizon metadata mismatch: +{h}h")

    recovery_scope = {
        "schema_name": "tlcn.materialized_test_recovery_scope",
        "recovery_id": "recovery_001", "test_run_id": test_run_id,
        "test_year": 2025,
        "selected_task_ids": [x[3] for x in contract.EXPECTED_TASKS],
        "selection_manifest_sha256": scope["selection_manifest_sha256"],
        "training_checkpoint_sha256": scope["training_checkpoint_sha256"],
        "training_plan_sha256": scope["training_plan_sha256"],
        "original_approval_sha256": approval_sha,
        "source_start_marker_sha256": marker_sha,
        "failed_result_sha256": result_sha,
        "source_dataset_manifest_file_sha256": source_manifest_file_sha,
        "source_dataset_manifest_payload_sha256": source_envelope["sha256"],
        "canonical_test_split_manifest_file_sha256": canonical_sha,
        "content_sha256_by_horizon": source_content,
        "membership_sha256_by_horizon": source_membership,
        "rows_by_horizon": {h: int(source["horizons"][h]["rows"]) for h in ("1", "3", "6")},
        "eligible_rows_by_horizon": {h: int(result["evaluated_rows_by_horizon"][h]) for h in ("1", "3", "6")},
    }
    frozen = {"selection_sha256": scope["selection_manifest_sha256"],
              "training_checkpoint_sha256": scope["training_checkpoint_sha256"],
              "training_plan_sha256": scope["training_plan_sha256"],
              "verified_selected": [{"task_id": item["task_id"],
                  "model_artifact_proof": item["model_artifact_proof"],
                  "preprocessing_state_sha256": item["preprocessing_state_sha256"],
                  "preprocessing_state_manifest_sha256": item["preprocessing_state_manifest_sha256"]}
                  for item in scope["artifact_bindings"]]}
    recovery_result = None
    if allow_existing_recovery:
        recovery_approval_path = recovery_dir / "recovery_approval.json"
        recovery_start_path = recovery_dir / "recovery_started.json"
        recovery_result_path = recovery_dir / "recovery_result.json"
        for path in (recovery_approval_path, recovery_start_path, recovery_result_path):
            require(path.is_file() and not path.is_symlink(),
                    "Existing recovery evidence is missing/unsafe")
        recovery_approval_raw = recovery_approval_path.read_bytes()
        recovery_approval_sha = hashlib.sha256(recovery_approval_raw).hexdigest()
        recovery_approval = json.loads(recovery_approval_raw)
        require(recovery_approval.get("schema_name")
                == "tlcn.local_materialized_test_recovery_approval"
                and recovery_approval.get("status") == "APPROVED_FOR_SINGLE_RECOVERY_PROCESS"
                and recovery_approval.get("recovery_scope") == recovery_scope
                and recovery_approval.get("recovery_scope_sha256") == digest(recovery_scope)
                and recovery_approval.get("original_approval_sha256") == approval_sha,
                "Existing recovery approval does not match current materialized data")
        recovery_start = json.loads(recovery_start_path.read_text(encoding="utf-8"))
        require(recovery_start.get("schema_name") == "tlcn.materialized_test_recovery_started"
                and recovery_start.get("status") == "RECOVERY_STARTED_NO_RETRY"
                and recovery_start.get("test_run_id") == test_run_id
                and recovery_start.get("recovery_id") == "recovery_001"
                and recovery_start.get("recovery_scope_sha256") == digest(recovery_scope)
                and recovery_start.get("recovery_approval_sha256") == recovery_approval_sha
                and recovery_start.get("failed_result_sha256") == result_sha,
                "Existing recovery start evidence is inconsistent")
        recovery_result_envelope = json.loads(recovery_result_path.read_text(encoding="utf-8"))
        recovery_result = recovery_result_envelope.get("payload")
        require(type(recovery_result) is dict
                and recovery_result_envelope.get("sha256") == digest(recovery_result)
                and recovery_result.get("test_run_id") == test_run_id
                and recovery_result.get("recovery_id") == "recovery_001"
                and recovery_result.get("recovery_scope_sha256") == digest(recovery_scope)
                and recovery_result.get("recovery_approval_sha256") == recovery_approval_sha
                and recovery_result.get("original_failed_result_sha256") == result_sha,
                "Existing recovery result checksum/bindings are invalid")
    return {"root": root, "scope": scope, "selection": selection,
            "checkpoint": checkpoint, "status": status, "plan": plan,
            "source_manifest": source, "source_manifest_envelope_sha256": source_envelope["sha256"],
            "canonical_manifest": canonical, "canonical_manifest_path": canonical_manifest_path,
            "recovery_scope": recovery_scope, "frozen": frozen,
            "approval_path": approval_path, "namespace": namespace,
            "recovery_dir": recovery_dir, "recovery_result": recovery_result}


def _load_canonical_test_split(*, prepared: dict, grant: Any) -> tuple[pd.DataFrame, adapter.TestFeatureEvidence]:
    root = prepared["root"]
    scope = prepared["scope"]
    recovery_scope = prepared["recovery_scope"]
    contract.require_test_access_grant(grant, run_id=scope["test_run_id"],
        selection_sha256=scope["selection_manifest_sha256"],
        source_roster_sha256=digest(scope))
    manifest_path = prepared["canonical_manifest_path"]
    raw = manifest_path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()
            == recovery_scope["canonical_test_split_manifest_file_sha256"],
            "Canonical Test split manifest changed after recovery approval")
    envelope = json.loads(raw)
    payload = envelope.get("payload")
    require(type(payload) is dict and envelope.get("sha256") == digest(payload)
            and payload == prepared["canonical_manifest"],
            "Canonical Test split manifest changed after preflight")
    frames = []
    for horizon in contract.HORIZONS:
        key = str(horizon)
        entry = payload["horizons"][key]
        path = manifest_path.parent / entry["path"]
        require(not path.is_symlink() and path.is_file()
                and path.resolve(strict=True).is_relative_to(manifest_path.parent.resolve(strict=True)),
                f"Canonical Test Parquet path is missing/unsafe for +{horizon}h")
        require(hashlib.sha256(path.read_bytes()).hexdigest()
                == recovery_scope["content_sha256_by_horizon"][key],
                f"Canonical Test Parquet checksum mismatch for +{horizon}h")
        frame = pd.read_parquet(path, engine="pyarrow")
        source_record = prepared["source_manifest"]["horizons"][key]
        require(len(frame) == entry["rows"] and len(frame.columns) == entry["columns"]
                and list(frame.columns) == source_record.get("columns")
                and len(frame) == source_record.get("rows"),
                f"Canonical Test ordered schema/count mismatch for +{horizon}h")
        target = pd.to_datetime(frame["target_time"], errors="raise")
        origin = pd.to_datetime(frame["forecast_origin"], errors="raise")
        cutoff = pd.to_datetime(frame["feature_cutoff_time"], errors="raise")
        require(getattr(target.dt, "tz", None) is None
                and frame["horizon_hours"].eq(horizon).all()
                and frame["split"].eq("test").all()
                and frame["experiment_id"].eq(contract.EXPERIMENT_ID).all()
                and frame["location_id"].eq(LOCATION).all()
                and target.ge(pd.Timestamp("2025-01-01")).all()
                and target.lt(pd.Timestamp("2026-01-01")).all()
                and target.eq(origin + pd.Timedelta(hours=horizon)).all()
                and cutoff.eq(origin - pd.Timedelta(hours=1)).all()
                and not frame.duplicated(["location_id", "forecast_origin", "horizon_hours"]).any(),
                f"Canonical Test temporal/split/membership guard failed for +{horizon}h")
        membership, count = adapter._membership_for_horizon(frame, horizon)
        require(count == entry["rows"]
                and membership == recovery_scope["membership_sha256_by_horizon"][key],
                f"Canonical Test membership mismatch for +{horizon}h")
        frames.append(frame)
    all_rows = pd.concat(frames, ignore_index=True)
    evaluated_membership, evaluated_rows = adapter._evaluated_membership_by_horizon(all_rows)
    require(evaluated_rows == recovery_scope["eligible_rows_by_horizon"],
            "Canonical Test eligible row counts differ from the failed run evidence")
    memberships = dict(recovery_scope["membership_sha256_by_horizon"])
    row_counts = dict(recovery_scope["rows_by_horizon"])
    source_manifest = prepared["source_manifest"]
    evidence = adapter.TestFeatureEvidence(
        all_rows, tuple(source_manifest["source_roster"]),
        source_manifest["source_roster_sha256"], memberships, row_counts,
        evaluated_membership, evaluated_rows)
    return all_rows, evidence


def recover_materialized(*, project_root: Path, test_run_id: str,
                         worker=None) -> dict:
    """One-shot continuation from run 002's verified local Test split only.

    Gold is never opened here. Original approval, start marker and failed result
    remain immutable; the recovery has its own directory and result envelope.
    """
    prepared = _prepare_materialized_recovery(project_root, test_run_id)
    root, scope = prepared["root"], prepared["scope"]
    _docker_metadata_preflight()
    session = contract.LocalTestApprovalSession._recover_materialized(
        root, scope, prepared["recovery_scope"])
    grant = contract.authorize_test_access(project_root=root,
        operator_session=session, source_scope_sha256=digest(scope))
    recovery_dir = prepared["recovery_dir"]
    recovery_scope = prepared["recovery_scope"]
    approval_path = recovery_dir / "recovery_approval.json"
    approval_sha = hashlib.sha256(approval_path.read_bytes()).hexdigest()
    start_path = recovery_dir / "recovery_started.json"
    start_payload = {"schema_name": "tlcn.materialized_test_recovery_started",
        "schema_version": 1, "status": "RECOVERY_STARTED_NO_RETRY",
        "test_run_id": test_run_id, "recovery_id": "recovery_001",
        "recovery_scope_sha256": digest(recovery_scope),
        "recovery_approval_sha256": approval_sha,
        "failed_result_sha256": recovery_scope["failed_result_sha256"],
        "canonical_test_split_manifest_file_sha256": recovery_scope[
            "canonical_test_split_manifest_file_sha256"],
        "recorded_at": datetime.now(timezone.utc).isoformat()}
    try:
        with start_path.open("xb") as stream:
            stream.write(json.dumps(start_payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8"))
            stream.flush(); os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise ContractError("Materialized recovery already started; no retry") from exc
    result_path = recovery_dir / "recovery_result.json"
    result_body = {"schema_name": "tlcn.materialized_test_recovery_result",
        "schema_version": 1, "status": "RUNNING", "test_run_id": test_run_id,
        "recovery_id": "recovery_001", "test_year": 2025,
        "recovery_scope_sha256": digest(recovery_scope),
        "recovery_approval_sha256": approval_sha,
        "original_approval_sha256": recovery_scope["original_approval_sha256"],
        "original_start_marker_sha256": recovery_scope["source_start_marker_sha256"],
        "original_failed_result_sha256": recovery_scope["failed_result_sha256"],
        "source_dataset_manifest_file_sha256": recovery_scope["source_dataset_manifest_file_sha256"],
        "canonical_test_split_manifest_file_sha256": recovery_scope[
            "canonical_test_split_manifest_file_sha256"],
        "selection_manifest_sha256": scope["selection_manifest_sha256"],
        "training_checkpoint_sha256": scope["training_checkpoint_sha256"],
        "training_plan_sha256": scope["training_plan_sha256"],
        "test_accessed": True, "gold_reopened": False,
        "test_participates_in_model_selection": False, "tuning_allowed": False,
        "rows_by_horizon": recovery_scope["rows_by_horizon"],
        "evaluated_rows_by_horizon": recovery_scope["eligible_rows_by_horizon"],
        "cells": []}
    result_sha = _atomic_result(result_path, result_body, initial=True)
    try:
        all_rows, evidence = _load_canonical_test_split(prepared=prepared, grant=grant)
        runtime_payload = _runtime_contract(evidence,
            selection_payload=prepared["selection"],
            selection_sha256=scope["selection_manifest_sha256"],
            frozen=prepared["frozen"], approval_scope_sha256=digest(scope),
            test_run_id=test_run_id)
    except Exception as exc:
        result_body.update({"status": "FAILED", "failure_phase": "dataset_readback",
                            "error_type": type(exc).__name__, "error": str(exc)[:2000]})
        _atomic_result(result_path, result_body, initial=False)
        raise

    item_by_id = {item["task_id"]: item for item in prepared["selection"]["approved_selection"]}
    config = validation._frozen_preprocessing_config(root)
    for algorithm, feature_set, horizon, task_id in contract.EXPECTED_TASKS:
        cell = {"task_id": task_id, "algorithm": algorithm,
                "feature_set": feature_set, "horizon": horizon, "status": "RUNNING"}
        result_body["cells"].append(cell)
        _atomic_result(result_path, result_body, initial=False)
        try:
            source_frame = all_rows.loc[all_rows["horizon_hours"].eq(horizon)
                & all_rows["target_is_valid"].fillna(False)
                & all_rows["target_usable"].fillna(False)
                & all_rows["target_water_level"].notna()].reset_index(drop=True)
            require(len(source_frame) == recovery_scope["eligible_rows_by_horizon"][str(horizon)],
                    "Recovered Test eligible row count changed")
            state = validation._load_state(root, prepared["plan"], feature_set, horizon)
            state_payload = state.validate()
            preprocessing_sha = _verified_preprocessing_sha(
                prepared["plan"], task_id, feature_set, horizon,
                item_by_id[task_id]["preprocessing_state_sha256"])
            transformed = transform_authorized_test_frame(
                source_frame, grant=grant, contract_payload=runtime_payload,
                algorithm=algorithm, feature_set=feature_set, horizon=horizon,
                state=state, config=config)
            feature_order = list(state_payload["transformed_feature_order"])
            header = {"test_run_id": test_run_id, "split": "test", "target_year": 2025,
                "selection_manifest_sha256": scope["selection_manifest_sha256"],
                "training_checkpoint_sha256": scope["training_checkpoint_sha256"],
                "training_plan_sha256": prepared["plan"].sha256,
                "model_metadata_sha256": item_by_id[task_id]["model_artifact_proof"]["metadata_sha256"],
                "preprocessing_state_sha256": preprocessing_sha,
                "source_roster_sha256": evidence.source_roster_sha256,
                "membership_sha256": evidence.evaluated_membership_sha256_by_horizon[str(horizon)],
                "eligible_membership_sha256": evidence.membership_sha256_by_horizon[str(horizon)],
                "feature_order": feature_order}
            use_worker = worker or (lambda **kwargs: _docker_predict_one(root, **kwargs))
            output = _dispatch_test_worker(use_worker, algorithm=algorithm,
                feature_set=feature_set, horizon=horizon,
                task=(algorithm, feature_set, horizon, task_id), frame=transformed,
                feature_order=feature_order, header=header, test_run_id=test_run_id)
            metrics = dict(output["metrics"])
            require(metrics.get("n_samples") == len(source_frame),
                    "Recovery inference sample count mismatch")
            metrics.update(n_evaluated=len(source_frame),
                n_eligible=recovery_scope["rows_by_horizon"][str(horizon)],
                coverage=len(source_frame) / recovery_scope["rows_by_horizon"][str(horizon)])
            result_body["cells"][-1] = {**cell, "status": "SUCCESS",
                "metrics": metrics, "ordered_row_keys_sha256": output["ordered_row_keys_sha256"],
                "transformed_payload_sha256": output["transformed_payload_sha256"],
                "prediction_sha256": output["prediction_sha256"],
                "docker_image_id": output["docker_image_id"],
                "validation_metrics": item_by_id[task_id]["validation_metrics"],
                "model_metadata_sha256": item_by_id[task_id]["model_artifact_proof"]["metadata_sha256"],
                "preprocessing_state_sha256": preprocessing_sha}
            result_body["status"] = "RUNNING"
            result_sha = _atomic_result(result_path, result_body, initial=False)
            print(f"TEST_RECOVERY_PROGRESS: {len(result_body['cells'])}/3 SUCCESS")
        except Exception as exc:
            result_body["cells"][-1].update({"status": "FAILED",
                "error_type": type(exc).__name__, "error": str(exc)[:2000]})
            result_body["status"] = "FAILED"
            _atomic_result(result_path, result_body, initial=False)
            raise
    result_body["status"] = "PASS"
    result_body["recovery_result_path"] = result_path.relative_to(root).as_posix()
    result_body["recovery_result_sha256"] = _atomic_result(result_path, result_body, initial=False)
    return result_body


def continue_materialized_recovery_cell(*, project_root: Path, test_run_id: str,
                                        worker=None) -> dict:
    """Run at most the next safe cell, with an immutable per-cell receipt.

    The original recovery_result.json is read-only in this path. A fresh live
    confirmation authorizes only one task and one attempt. An inference-start
    marker without a verified result makes that task non-retryable.
    """
    prepared = _prepare_materialized_recovery(
        project_root, test_run_id, allow_existing_recovery=True)
    recovery_dir = prepared["recovery_dir"]
    completed, candidate = _recovery_cell_progress(
        recovery_dir, prepared["recovery_result"],
        sample_counts=prepared["recovery_scope"]["eligible_rows_by_horizon"])
    if candidate is None:
        return {"status": "PASS", "test_run_id": test_run_id,
                "completed_task_ids": [task[3] for task in completed],
                "cell": None}

    task, attempt_number = candidate
    # Check before confirmation and, critically, before opening any Test Parquet.
    _require_ram_gate()
    _docker_metadata_preflight()
    attempt_dir = (recovery_dir / "cells" / task[3]
                   / f"attempt_{attempt_number:04d}")
    session = contract.LocalTestApprovalSession._continue_materialized_cell(
        prepared["root"], prepared["scope"], prepared["recovery_scope"],
        recovery_dir / "recovery_approval.json", task, attempt_dir)
    grant = contract.authorize_test_access(project_root=prepared["root"],
        operator_session=session, source_scope_sha256=digest(prepared["scope"]))
    recovery_scope = prepared["recovery_scope"]
    task_id = task[3]
    attempt_start = {
        "schema_name": "tlcn.materialized_test_recovery_cell_attempt_started",
        "test_run_id": test_run_id, "recovery_id": "recovery_001",
        "task_id": task_id, "attempt_id": attempt_dir.name,
        "cell_approval_sha256": hashlib.sha256(
            (attempt_dir / "cell_approval.json").read_bytes()).hexdigest(),
        "recovery_scope_sha256": digest(recovery_scope),
        "canonical_test_split_manifest_file_sha256": recovery_scope[
            "canonical_test_split_manifest_file_sha256"],
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_recovery_evidence(attempt_dir / "attempt_started.json", attempt_start)
    try:
        _require_ram_gate()
        all_rows, evidence = _load_canonical_test_split(prepared=prepared, grant=grant)
        runtime_payload = _runtime_contract(evidence,
            selection_payload=prepared["selection"],
            selection_sha256=prepared["scope"]["selection_manifest_sha256"],
            frozen=prepared["frozen"], approval_scope_sha256=digest(prepared["scope"]),
            test_run_id=test_run_id)
        algorithm, feature_set, horizon, _ = task
        source_frame = all_rows.loc[all_rows["horizon_hours"].eq(horizon)
            & all_rows["target_is_valid"].fillna(False)
            & all_rows["target_usable"].fillna(False)
            & all_rows["target_water_level"].notna()].reset_index(drop=True)
        require(len(source_frame) == recovery_scope["eligible_rows_by_horizon"][str(horizon)],
                "Recovered Test eligible row count changed")
        item = next(item for item in prepared["selection"]["approved_selection"]
                    if item["task_id"] == task_id)
        state = validation._load_state(prepared["root"], prepared["plan"],
                                       feature_set, horizon)
        state_payload = state.validate()
        preprocessing_sha = _verified_preprocessing_sha(
            prepared["plan"], task_id, feature_set, horizon,
            item["preprocessing_state_sha256"])
        config = validation._frozen_preprocessing_config(prepared["root"])
        transformed = transform_authorized_test_frame(
            source_frame, grant=grant, contract_payload=runtime_payload,
            algorithm=algorithm, feature_set=feature_set, horizon=horizon,
            state=state, config=config)
        feature_order = list(state_payload["transformed_feature_order"])
        scope = prepared["scope"]
        header = {"test_run_id": test_run_id, "split": "test", "target_year": 2025,
            "selection_manifest_sha256": scope["selection_manifest_sha256"],
            "training_checkpoint_sha256": scope["training_checkpoint_sha256"],
            "training_plan_sha256": prepared["plan"].sha256,
            "model_metadata_sha256": item["model_artifact_proof"]["metadata_sha256"],
            "preprocessing_state_sha256": preprocessing_sha,
            "source_roster_sha256": evidence.source_roster_sha256,
            "membership_sha256": evidence.evaluated_membership_sha256_by_horizon[str(horizon)],
            "eligible_membership_sha256": evidence.membership_sha256_by_horizon[str(horizon)],
            "feature_order": feature_order}
        inference_marker = attempt_dir / "inference_started.json"
        def mark_inference_started():
            marker = {"schema_name": "tlcn.materialized_test_recovery_inference_started",
                "test_run_id": test_run_id, "recovery_id": "recovery_001",
                "task_id": task_id, "attempt_id": attempt_dir.name,
                "cell_approval_sha256": attempt_start["cell_approval_sha256"],
                "source_dataset_manifest_file_sha256": recovery_scope[
                    "source_dataset_manifest_file_sha256"],
                "canonical_test_split_manifest_file_sha256": recovery_scope[
                    "canonical_test_split_manifest_file_sha256"],
                "recorded_at": datetime.now(timezone.utc).isoformat()}
            _write_recovery_evidence(inference_marker, marker)

        use_worker = worker or (lambda **kwargs: _docker_predict_one(
            prepared["root"], **kwargs, on_inference_start=mark_inference_started))
        output = _dispatch_test_worker(use_worker, algorithm=algorithm,
            feature_set=feature_set, horizon=horizon, task=task, frame=transformed,
            feature_order=feature_order, header=header, test_run_id=test_run_id)
        metrics = dict(output["metrics"])
        require(metrics.get("n_samples") == len(source_frame)
                and len(source_frame) == recovery_scope["eligible_rows_by_horizon"][str(horizon)],
                "Recovery inference sample count mismatch")
        metrics.update(n_evaluated=len(source_frame),
            n_eligible=recovery_scope["rows_by_horizon"][str(horizon)],
            coverage=len(source_frame) / recovery_scope["rows_by_horizon"][str(horizon)])
        cell = {"task_id": task_id, "algorithm": algorithm,
            "feature_set": feature_set, "horizon": horizon, "status": "SUCCESS",
            "metrics": metrics,
            "ordered_row_keys_sha256": output["ordered_row_keys_sha256"],
            "transformed_payload_sha256": output["transformed_payload_sha256"],
            "prediction_sha256": output["prediction_sha256"],
            "docker_image_id": output["docker_image_id"],
            "validation_metrics": item["validation_metrics"],
            "model_metadata_sha256": item["model_artifact_proof"]["metadata_sha256"],
            "preprocessing_state_sha256": preprocessing_sha}
        _validate_recovery_success(task, cell, sample_count=len(source_frame))
        require(inference_marker.is_file(),
                "Inference worker returned without durable inference-start evidence")
        receipt = {"schema_name": "tlcn.materialized_test_recovery_cell_result",
            "schema_version": 1, "test_run_id": test_run_id,
            "recovery_id": "recovery_001", "attempt_id": attempt_dir.name,
            "cell_approval_sha256": attempt_start["cell_approval_sha256"],
            "inference_started_sha256": hashlib.sha256(
                inference_marker.read_bytes()).hexdigest(),
            "source_dataset_manifest_file_sha256": recovery_scope[
                "source_dataset_manifest_file_sha256"],
            "canonical_test_split_manifest_file_sha256": recovery_scope[
                "canonical_test_split_manifest_file_sha256"],
            "selection_manifest_sha256": scope["selection_manifest_sha256"],
            "training_checkpoint_sha256": scope["training_checkpoint_sha256"],
            "training_plan_sha256": prepared["plan"].sha256,
            "cell": cell, "recorded_at": datetime.now(timezone.utc).isoformat()}
        receipt_sha = _write_recovery_evidence(attempt_dir / "cell_result.json", receipt)
        done = len(completed) + 1
        print(f"TEST_RECOVERY_PROGRESS: {done}/3 SUCCESS")
        return {"status": "CELL_SUCCESS", "test_run_id": test_run_id,
                "completed_task_ids": [task[3] for task in completed] + [task_id],
                "cell": cell, "cell_result_path": (attempt_dir / "cell_result.json").relative_to(
                    prepared["root"]).as_posix(), "cell_result_file_sha256": receipt_sha}
    except Exception as exc:
        if not (attempt_dir / "cell_result.json").exists():
            event = {"schema_name": "tlcn.materialized_test_recovery_prelaunch_blocked"
                     if isinstance(exc, ContractError) and str(exc).startswith("BLOCKED_RAM:")
                     else "tlcn.materialized_test_recovery_prelaunch_failed",
                "test_run_id": test_run_id, "recovery_id": "recovery_001",
                "task_id": task_id, "attempt_id": attempt_dir.name,
                "reason": str(exc)[:2000], "error_type": type(exc).__name__,
                "inference_started": (attempt_dir / "inference_started.json").exists(),
                "recorded_at": datetime.now(timezone.utc).isoformat()}
            path = attempt_dir / ("prelaunch_blocked.json"
                if event["schema_name"].endswith("prelaunch_blocked") else "prelaunch_failed.json")
            if not path.exists():
                _write_recovery_evidence(path, event)
            if event["inference_started"] and not (attempt_dir / "cell_failed.json").exists():
                _write_recovery_evidence(attempt_dir / "cell_failed.json", event)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Guarded one-time Final V1 Test 2025 runner")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "execute", "resume", "recover-materialized",
                 "continue-recovery", "runtime-probe"):
        command = subparsers.add_parser(name)
        command.add_argument("--project-root", type=Path, default=ROOT)
        if name != "runtime-probe":
            command.add_argument("--test-run-id", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "runtime-probe":
            root = Path(args.project_root).resolve(strict=True)
            require(root == ROOT.resolve(strict=True), "Canonical project root required")
            result = {"stage_a_runtime": _verify_stage_a_runtime(),
                      "docker_preflight": _docker_metadata_preflight(),
                      "test_source_opened": False,
                      "runtime_probe": _docker_runtime_probe(root)}
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.command == "preflight":
            result = preflight(project_root=args.project_root, test_run_id=args.test_run_id)
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.command == "continue-recovery":
            result = continue_materialized_recovery_cell(
                project_root=args.project_root, test_run_id=args.test_run_id)
            print("TEST_RECOVERY_CELL_STATUS: " + result["status"])
            if result.get("cell") is not None:
                print("TASK_ID: " + result["cell"]["task_id"])
                print("CELL_RESULT_ARTIFACT: " + result["cell_result_path"])
                print("CELL_RESULT_SHA256: " + result["cell_result_file_sha256"])
            print("COMPLETED_TASKS: " + ",".join(result["completed_task_ids"]))
            return 0
        if args.command == "resume":
            result = resume(project_root=args.project_root, test_run_id=args.test_run_id)
        elif args.command == "recover-materialized":
            result = recover_materialized(project_root=args.project_root,
                                          test_run_id=args.test_run_id)
        else:
            result = execute(project_root=args.project_root, test_run_id=args.test_run_id)
        rows = []
        for cell in result["cells"]:
            valid = cell["validation_metrics"]
            test = cell.get("test_metrics", cell.get("metrics"))
            rows.append({"horizon": f"+{cell['horizon']}h",
                "model": f"{cell['algorithm'].upper()}/{cell['feature_set'].capitalize()}",
                "validation_mae": valid["mae"], "validation_rmse": valid["rmse"],
                "validation_r2": valid["r2"], "test_mae": test["mae"],
                "test_rmse": test["rmse"], "test_r2": test["r2"],
                "test_samples": test["n_samples"]})
        print("TLCN FINAL V1 — TEST 2025 RECOVERY" if args.command == "recover-materialized"
              else "TLCN FINAL V1 — TEST 2025")
        print(format_comparison(rows))
        if args.command == "recover-materialized":
            print(f"RECOVERY_RESULT_ARTIFACT: {(Path('ml/models/final_test_runs') / args.test_run_id / 'recovery_001' / 'recovery_result.json').as_posix()}")
            print(f"RECOVERY_RESULT_SHA256: {result['recovery_result_sha256']}")
            print("TOTAL RECOVERED CONFIGURATIONS: 3/3\nRECOVERY STATUS: PASS")
        else:
            print(f"TEST_RESULT_ARTIFACT: {(Path('ml/models/final_test_runs') / args.test_run_id / RESULT_NAME).as_posix()}")
            print(f"TEST_RESULT_SHA256: {result['result_artifact_sha256']}")
            print("TOTAL TEST CONFIGURATIONS: 3/3\nTEST STATUS: PASS")
        return 0
    except (ContractError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
