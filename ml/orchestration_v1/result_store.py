"""Atomic, no-overwrite result storage for Airflow-orchestrated inference."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from .worker_client import EXPECTED_CELLS, EXPECTED_SOURCE, WorkerError


def canonical_json(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def idempotency_key(*, location_id: str, forecast_origin: str,
                    model_identities: list[dict]) -> str:
    scope = {"schema": "tlcn.final_v1.inference_idempotency", "version": 2,
        "source_type": EXPECTED_SOURCE,
        "location_id": location_id, "forecast_origin": forecast_origin,
        "model_identities": model_identities}
    return sha256(canonical_json(scope))


def _directory(output_dir: str | Path) -> Path:
    path = Path(output_dir).expanduser().resolve(strict=True)
    if not path.is_dir() or not os.access(path, os.W_OK):
        raise WorkerError("Inference output directory must exist and be writable")
    protected_roots = {Path("/opt/project").resolve()}
    protected_roots.add(Path(__file__).resolve().parents[2])
    configured_root = os.environ.get("TLCN_PROJECT_ROOT")
    if configured_root:
        protected_roots.add(Path(configured_root).expanduser().resolve())
    for protected_root in protected_roots:
        try:
            path.relative_to(protected_root)
        except ValueError:
            continue
        raise WorkerError("Inference output must be outside the read-only project mount")
    return path


def _decode_envelope(path: Path) -> dict:
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorkerError("Existing inference evidence is unreadable; refusing overwrite") from exc
    if (type(envelope) is not dict or set(envelope) != {"payload", "sha256"}
            or type(envelope["payload"]) is not dict
            or envelope["sha256"] != sha256(canonical_json(envelope["payload"]))):
        raise WorkerError("Existing inference evidence checksum mismatch; refusing overwrite")
    return envelope["payload"]


def find_existing_success(output_dir: str | Path, key: str) -> dict | None:
    directory = _directory(output_dir)
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise WorkerError("Invalid inference idempotency key")
    success_path = directory / f"{key}.json"
    if success_path.exists():
        payload = _decode_envelope(success_path)
        if payload.get("status") != "SUCCESS" or payload.get("idempotency_key") != key:
            raise WorkerError("Existing result is not a matching SUCCESS; refusing rerun")
        _validate_success_payload(payload)
        return {"payload": payload, "path": str(success_path),
                "sha256": sha256(success_path.read_bytes()), "reused": True}
    if any(directory.glob(f"{key}.failed.*.json")):
        raise WorkerError("A failed attempt exists for this inference key; manual review is required")
    return None


def _validate_success_payload(payload: dict) -> None:
    if payload.get("schema_version") != 2 or payload.get("source_type") != EXPECTED_SOURCE:
        raise WorkerError("Unexpected result source or schema version")
    if payload.get("status") != "SUCCESS" or not payload.get("location_id") or not payload.get("forecast_origin"):
        raise WorkerError("Only complete SUCCESS payloads can be published")
    predictions = payload.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != 3:
        raise WorkerError("A SUCCESS result must contain exactly three predictions")
    for row, (horizon, algorithm, feature_set) in zip(predictions, EXPECTED_CELLS):
        if type(row) is not dict:
            raise WorkerError("SUCCESS result contains a malformed prediction row")
        try:
            value = float(row["prediction"])
            target = datetime.fromisoformat(row["target_time"])
            origin = datetime.fromisoformat(payload["forecast_origin"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkerError("SUCCESS result has an invalid prediction or target_time") from exc
        if (not math.isfinite(value) or row.get("horizon_hours") != horizon
                or row.get("algorithm") != algorithm or row.get("feature_set") != feature_set
                or row.get("unit") != "m" or row.get("source_type") != EXPECTED_SOURCE or target != origin + timedelta(hours=horizon)):
            raise WorkerError("SUCCESS result has a missing, reordered, or mismatched horizon")
    identities = payload.get("model_identities")
    if not isinstance(identities, list) or len(identities) != 3:
        raise WorkerError("SUCCESS result is missing frozen model/preprocessing identities")
    for identity, (horizon, algorithm, feature_set) in zip(identities, EXPECTED_CELLS):
        if (type(identity) is not dict
                or identity.get("task_id") != f"{algorithm}__{feature_set}__{horizon}"
                or identity.get("horizon_hours") != horizon or identity.get("algorithm") != algorithm
                or identity.get("feature_set") != feature_set
                or not re.fullmatch(r"[0-9a-f]{64}", str(identity.get("model_metadata_sha256", "")))
                or not re.fullmatch(r"[0-9a-f]{64}", str(identity.get("preprocessing_state_sha256", "")))):
            raise WorkerError("SUCCESS result frozen identities are invalid or misordered")
    expected_key = idempotency_key(location_id=payload["location_id"],
        forecast_origin=payload["forecast_origin"], model_identities=identities)
    if payload.get("idempotency_key") != expected_key:
        raise WorkerError("SUCCESS result idempotency key does not match its model scope")


def _atomic_no_overwrite(directory: Path, destination: Path, envelope: dict) -> str:
    raw = canonical_json(envelope)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=directory, prefix=".inference-", suffix=".tmp",
                                         delete=False) as handle:
            temp_name = handle.name
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        # Same-directory hard-link publication is atomic and fails if the target exists.
        os.link(temp_name, destination)
        return sha256(raw)
    except FileExistsError as exc:
        raise WorkerError("Inference artifact already exists; no overwrite performed") from exc
    except OSError as exc:
        raise WorkerError("Atomic no-overwrite result publication is unavailable") from exc
    finally:
        if temp_name:
            try:
                os.unlink(temp_name)
            except OSError:
                pass


def publish_success(output_dir: str | Path, payload: dict) -> dict:
    directory = _directory(output_dir)
    _validate_success_payload(payload)
    key = payload.get("idempotency_key")
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise WorkerError("SUCCESS result is missing a valid idempotency key")
    existing = find_existing_success(directory, key)
    if existing:
        return existing
    if any(directory.glob(f"{key}.failed.*.json")):
        raise WorkerError("A failed attempt exists for this inference key; manual review is required")
    body = dict(payload)
    body.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    envelope = {"payload": body, "sha256": sha256(canonical_json(body))}
    target = directory / f"{key}.json"
    file_sha = _atomic_no_overwrite(directory, target, envelope)
    return {"payload": body, "path": str(target), "sha256": file_sha, "reused": False}


def publish_failure(output_dir: str | Path, *, key: str, airflow_run_id: str,
                    error_type: str, message: str) -> Path:
    directory = _directory(output_dir)
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise WorkerError("Invalid failed-attempt idempotency key")
    run_token = sha256(airflow_run_id.encode("utf-8"))[:16]
    target = directory / f"{key}.failed.{run_token}.json"
    if (directory / f"{key}.json").exists():
        raise WorkerError("A SUCCESS artifact already exists; refusing to publish failure over it")
    payload = {"schema_name": "tlcn.final_v1.inference_failure", "schema_version": 1,
        "status": "FAILED", "idempotency_key": key, "airflow_run_id": airflow_run_id,
        "error_type": error_type[:120], "message": message[:1000],
        "recorded_at": datetime.now(timezone.utc).isoformat()}
    envelope = {"payload": payload, "sha256": sha256(canonical_json(payload))}
    _atomic_no_overwrite(directory, target, envelope)
    return target
