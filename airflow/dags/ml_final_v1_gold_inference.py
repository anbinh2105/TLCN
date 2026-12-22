"""Manual-only orchestration for the three frozen Final V1 predictions.

Airflow performs no feature engineering or model loading. It calls the existing
FastAPI worker and publishes only a complete, checksum-bound three-horizon result.
"""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import sys

from airflow.sdk import dag, get_current_context, task


PROJECT_ROOT = Path(os.environ.get("TLCN_PROJECT_ROOT", "/opt/project")).expanduser()
if not PROJECT_ROOT.is_absolute():
    raise RuntimeError("TLCN_PROJECT_ROOT must be an absolute path")
sys.path.insert(0, str(PROJECT_ROOT))

from ml.orchestration_v1.result_store import (  # noqa: E402
    find_existing_success, idempotency_key, publish_failure, publish_success,
)
from ml.orchestration_v1.worker_client import (  # noqa: E402
    WorkerClient, WorkerError, resolve_origin, validate_worker_url,
)


DAG_ID = "ml_final_v1_gold_inference"
DAG_OPTIONS = {
    "dag_id": DAG_ID,
    "schedule": None,
    "catchup": False,
    "max_active_runs": 1,
    "max_active_tasks": 1,
    "default_args": {"owner": "tlcn", "retries": 0},
    "tags": ["ml", "final-v1", "manual-inference"],
    "description": "Manual historical inference for the frozen Final V1 models",
}


def _runtime_config() -> dict:
    worker_url = validate_worker_url(os.environ.get(
        "TLCN_ML_WORKER_URL",
        "http://host.docker.internal:8000"),
        allow_local_docker=True)
    raw_timeout = os.environ.get("TLCN_ML_WORKER_TIMEOUT_SECONDS", "1800")
    try:
        timeout = float(raw_timeout)
    except ValueError as exc:
        raise WorkerError("TLCN_ML_WORKER_TIMEOUT_SECONDS must be numeric") from exc
    if not 1 <= timeout <= 1800:
        raise WorkerError("TLCN_ML_WORKER_TIMEOUT_SECONDS must be between 1 and 1800")
    raw_output = os.environ.get("TLCN_ML_INFERENCE_OUTPUT_DIR",
        "/opt/airflow/logs/ml-inference-results")
    if not raw_output:
        raise WorkerError("TLCN_ML_INFERENCE_OUTPUT_DIR must point to a writable persistent mount")
    output_dir = Path(raw_output).expanduser().resolve(strict=True)
    if not output_dir.is_dir() or not os.access(output_dir, os.W_OK):
        raise WorkerError("Configured inference output path must be an existing writable directory")
    project_root = Path(os.environ.get("TLCN_PROJECT_ROOT", "/opt/project")).expanduser().resolve()
    try:
        output_dir.relative_to(project_root)
    except ValueError:
        pass
    else:
        raise WorkerError("Inference output directory must be outside the read-only project mount")
    return {"worker_url": worker_url, "timeout": timeout, "output_dir": str(output_dir)}


@dag(**DAG_OPTIONS)
def ml_final_v1_gold_inference():
    @task(retries=0)
    def preflight() -> dict:
        return _runtime_config()

    @task(retries=0)
    def resolve_forecast_origin(_config: dict) -> dict:
        context = get_current_context()
        dag_run = context.get("dag_run")
        conf = getattr(dag_run, "conf", None) or {}
        return resolve_origin(conf)

    @task(retries=0)
    def validate_worker_readiness(config: dict, scope: dict) -> dict:
        client = WorkerClient(config["worker_url"], timeout=config["timeout"],
                              allow_local_docker=True)
        health = client.health()
        identities = client.models()
        return {"health": health, "model_identities": identities,
                "location_id": scope["location_id"],
                "forecast_origin": scope["forecast_origin"]}

    @task(retries=0)
    def run_three_horizons_sequentially(config: dict, scope: dict, readiness: dict) -> dict:
        key = idempotency_key(location_id=scope["location_id"],
            forecast_origin=scope["forecast_origin"],
            model_identities=readiness["model_identities"])
        existing = find_existing_success(config["output_dir"], key)
        if existing:
            return {"cached": True, "idempotency_key": key,
                    "stored_result": existing["payload"], "stored_path": existing["path"],
                    "stored_sha256": existing["sha256"]}
        client = WorkerClient(config["worker_url"], timeout=config["timeout"],
                              allow_local_docker=True)
        try:
            result = client.predict_three(location_id=scope["location_id"],
                forecast_origin=scope["forecast_origin"],
                expected_identities=readiness["model_identities"])
            return {"cached": False, "idempotency_key": key, "worker_result": result}
        except Exception as exc:
            try:
                context = get_current_context()
                airflow_run_id = str(context.get("run_id", "unknown"))
                publish_failure(config["output_dir"], key=key,
                    airflow_run_id=airflow_run_id, error_type=type(exc).__name__,
                    message=str(exc))
            except Exception:
                # Airflow still records the task failure if failure evidence cannot be written.
                pass
            raise

    @task(retries=0)
    def validate_and_publish_result(config: dict, scope: dict,
                                    readiness: dict, run_result: dict) -> dict:
        if run_result.get("cached") is True:
            payload = run_result.get("stored_result")
            if (type(payload) is not dict or payload.get("status") != "SUCCESS"
                    or payload.get("idempotency_key") != run_result.get("idempotency_key")):
                raise WorkerError("Cached result failed idempotency validation")
            return {"status": "SUCCESS", "reused": True,
                    "path": run_result["stored_path"], "sha256": run_result["stored_sha256"]}
        worker_result = run_result.get("worker_result")
        if type(worker_result) is not dict:
            raise WorkerError("Inference task did not return a complete worker result")
        if (worker_result.get("location_id") != scope["location_id"]
                or worker_result.get("forecast_origin") != scope["forecast_origin"]
                or worker_result.get("model_identities") != readiness["model_identities"]
                or worker_result.get("source_type") != "trino"
                or readiness["health"].get("source_type") != "trino"):
            raise WorkerError("Inference result provenance differs from preflight scope")
        payload = {"schema_name": "tlcn.final_v1.gold_inference_result", "schema_version": 2,
            "status": "SUCCESS", "airflow_run_id": str(get_current_context().get("run_id", "unknown")),
            "location_id": scope["location_id"], "forecast_origin": scope["forecast_origin"],
            "source_type": worker_result["source_type"], "predictions": worker_result["predictions"],
            "model_identities": readiness["model_identities"],
            "idempotency_key": run_result["idempotency_key"]}
        published = publish_success(config["output_dir"], payload)
        return {"status": "SUCCESS", "reused": published["reused"],
                "path": published["path"], "sha256": published["sha256"]}

    config = preflight()
    scope = resolve_forecast_origin(config)
    readiness = validate_worker_readiness(config, scope)
    run_result = run_three_horizons_sequentially(config, scope, readiness)
    validate_and_publish_result(config, scope, readiness, run_result)


ml_final_v1_gold_inference()
