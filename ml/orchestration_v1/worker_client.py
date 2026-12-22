"""Small stdlib-only HTTP adapter for the existing Final V1 FastAPI worker."""
from __future__ import annotations

import base64
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import re
import ssl
from typing import Callable
from urllib import error, parse, request

from ml.inference_v1.replay_scope import (
    ReplayScopeError, validate_replay_origin, validate_target_time,
)


EXPECTED_SOURCE = "trino"
LOCAL_DOCKER_URL = "http://host.docker.internal:8000"
LOCATION_ID = "CAN_THO_URBAN_CENTER"
DEFAULT_ORIGIN = "2021-02-27T11:00:00+07:00"
EXPECTED_CELLS = ((1, "xgboost", "core"), (3, "svr", "core"), (6, "svr", "core"))
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
class WorkerError(RuntimeError):
    """Worker configuration, transport, or response contract failure."""


def resolve_origin(conf: dict | None = None) -> dict[str, str]:
    conf = conf or {}
    if type(conf) is not dict or set(conf) - {"location_id", "forecast_origin"}:
        raise WorkerError("dag_run.conf must contain only location_id and forecast_origin")
    location = conf.get("location_id", LOCATION_ID)
    raw_origin = conf.get("forecast_origin", DEFAULT_ORIGIN)
    if location != LOCATION_ID:
        raise WorkerError("Unsupported Final V1 location_id")
    if not isinstance(raw_origin, str):
        raise WorkerError("forecast_origin must be an ISO-8601 string with timezone")
    try:
        origin = validate_replay_origin(raw_origin)
    except ReplayScopeError as exc:
        raise WorkerError(str(exc)) from exc
    return {"location_id": location, "forecast_origin": origin.isoformat()}


def validate_worker_url(raw: str, *, allow_local_docker: bool = False) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise WorkerError("TLCN_ML_WORKER_URL must be configured")
    value = raw.strip().rstrip("/")
    parsed = parse.urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise WorkerError("Worker URL must be an absolute HTTP(S) URL without embedded credentials")
    if parsed.query or parsed.fragment:
        raise WorkerError("Worker URL must not contain query or fragment components")
    local_names = {"localhost", "127.0.0.1", "::1"}
    if allow_local_docker and value == LOCAL_DOCKER_URL:
        return value
    if parsed.scheme != "https" and parsed.hostname.casefold() not in local_names:
        raise WorkerError("Remote ML worker connections require HTTPS")
    return value


def _sha(value: object, field: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise WorkerError(f"Worker /models returned invalid {field}")
    return value


class WorkerClient:
    def __init__(self, base_url: str, *, timeout: float = 60.0,
                 opener: Callable = request.urlopen,
                 allow_local_docker: bool = False):
        self.base_url = validate_worker_url(
            base_url, allow_local_docker=allow_local_docker)
        self._local_docker = (
            allow_local_docker and self.base_url == LOCAL_DOCKER_URL)
        if not 1 <= timeout <= 1800:
            raise WorkerError("Worker timeout must be between 1 and 1800 seconds")
        self.timeout = float(timeout)
        self._opener = (
            request.build_opener(request.ProxyHandler({})).open
            if self._local_docker and opener is request.urlopen
            else opener
        )
        parsed = parse.urlsplit(self.base_url)
        self._remote_worker = (not self._local_docker and
            parsed.hostname.casefold() not in {"localhost", "127.0.0.1", "::1"})

        self._authorization = None
        basic_file = os.environ.get("TLCN_ML_WORKER_BASIC_AUTH_FILE", "").strip()
        token_file = os.environ.get("TLCN_ML_WORKER_TOKEN_FILE", "").strip()
        if self._local_docker and (
                basic_file or token_file or
                os.environ.get("TLCN_ML_WORKER_CA_FILE", "").strip()):
            raise WorkerError("Do not send remote credentials over local HTTP")
        if basic_file and token_file:
            raise WorkerError("Configure either Basic Auth or Bearer token, not both")
        if basic_file:
            if parsed.scheme != "https":
                raise WorkerError("Basic Auth credentials may only be sent over HTTPS")
            try:
                auth_path = Path(basic_file).expanduser()
                if not auth_path.is_file():
                    raise OSError("not a regular file")
                auth_config = json.loads(auth_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise WorkerError("Configured ML worker Basic Auth file is unavailable or invalid") from exc
            if (type(auth_config) is not dict or set(auth_config) != {"username", "password"}
                    or not isinstance(auth_config["username"], str)
                    or not isinstance(auth_config["password"], str)):
                raise WorkerError("Configured ML worker Basic Auth file has an invalid schema")
            username, password = auth_config["username"], auth_config["password"]
            if (not username or not password or ":" in username
                    or any(char in username + password for char in "\r\n")):
                raise WorkerError("Configured ML worker Basic Auth values are malformed")
            try:
                encoded = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
            except UnicodeEncodeError as exc:
                raise WorkerError("Configured ML worker Basic Auth values are malformed") from exc
            self._authorization = f"Basic {encoded}"
        elif token_file:
            try:
                token_path = Path(token_file).expanduser()
                if not token_path.is_file():
                    raise OSError("not a regular file")
                token = token_path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError) as exc:
                raise WorkerError("Configured ML worker token file is unavailable") from exc
            if not token or "\n" in token or "\r" in token:
                raise WorkerError("Configured ML worker token file is empty or malformed")
            self._authorization = f"Bearer {token}"
        elif self._remote_worker:
            raise WorkerError("A Basic Auth file or Bearer token file is required for a remote ML worker")

        ca_file = os.environ.get("TLCN_ML_WORKER_CA_FILE", "").strip()
        self._ssl_context = None
        if ca_file:
            try:
                self._ssl_context = ssl.create_default_context(cafile=os.path.expanduser(ca_file))
            except (OSError, ssl.SSLError) as exc:
                raise WorkerError("Configured ML worker CA file is unavailable or invalid") from exc

    def _json(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self._authorization:
            headers["Authorization"] = self._authorization
        req = request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            if (self._ssl_context is not None and self._opener is request.urlopen
                    and parse.urlsplit(self.base_url).scheme == "https"):
                response_context = request.urlopen(req, timeout=self.timeout, context=self._ssl_context)
            else:
                response_context = self._opener(req, timeout=self.timeout)
            with response_context as response:
                status = response.status
                raw = response.read(2_000_001)
        except error.HTTPError as exc:
            raise WorkerError(f"ML worker returned HTTP {exc.code}") from exc
        except (error.URLError, TimeoutError, OSError) as exc:
            if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                raise WorkerError("ML worker request timed out") from exc
            raise WorkerError("Could not connect to the configured ML worker") from exc
        if not 200 <= status < 300:
            raise WorkerError(f"ML worker returned HTTP {status}")
        if len(raw) > 2_000_000:
            raise WorkerError("ML worker response exceeded the configured size limit")
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WorkerError("ML worker returned invalid JSON") from exc
        if type(value) is not dict:
            raise WorkerError("ML worker response must be a JSON object")
        return value

    def health(self) -> dict:
        value = self._json("GET", "/health")
        if (value.get("status") != "ok" or value.get("source_type") != EXPECTED_SOURCE
                or value.get("source_available") is not True):
            raise WorkerError("ML worker health/source preflight did not pass")
        return value

    def models(self) -> list[dict]:
        response = self._json("GET", "/models")
        if response.get("training_run_id") != "final_v1_train_001":
            raise WorkerError("ML worker did not verify the frozen Final V1 training run")
        rows = response.get("models")
        if not isinstance(rows, list) or len(rows) != 3:
            raise WorkerError("ML worker must expose exactly three frozen models")
        identities = []
        for row, (horizon, algorithm, feature_set) in zip(rows, EXPECTED_CELLS):
            if (type(row) is not dict or row.get("horizon_hours") != horizon
                    or row.get("algorithm") != algorithm or row.get("feature_set") != feature_set
                    or row.get("task_id") != f"{algorithm}__{feature_set}__{horizon}"
                    or row.get("status") != "verified"):
                raise WorkerError("ML worker model inventory differs from frozen Final V1 scope")
            identities.append({
                "task_id": f"{algorithm}__{feature_set}__{horizon}",
                "algorithm": algorithm, "feature_set": feature_set,
                "horizon_hours": horizon,
                "model_metadata_sha256": _sha(row.get("model_metadata_sha256"), "model metadata SHA256"),
                "preprocessing_state_sha256": _sha(row.get("preprocessing_state_sha256"), "preprocessing SHA256"),
            })
        return identities

    def predict_horizon(self, *, location_id: str, forecast_origin: str,
                        horizon_hours: int, expected_identities: list[dict]) -> dict:
        if type(horizon_hours) is not int or horizon_hours not in (1, 3, 6):
            raise WorkerError("horizon_hours must be 1, 3 or 6")
        scope = resolve_origin({"location_id": location_id, "forecast_origin": forecast_origin})
        before = self.models()
        if before != expected_identities:
            raise WorkerError("Worker model/preprocessing identity changed before inference")
        identity = before[(1, 3, 6).index(horizon_hours)]
        response = self._json("POST", "/predict/horizon", dict(scope, horizon_hours=horizon_hours))
        row = response.get("prediction")
        if set(response) != {"prediction"} or type(row) is not dict:
            raise WorkerError("Worker must return exactly one prediction")
        try:
            value = float(row["prediction"])
            target = validate_target_time(row["target_time"])
            origin = datetime.fromisoformat(scope["forecast_origin"])
            row_origin = datetime.fromisoformat(row["forecast_origin"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkerError("Invalid single-horizon prediction") from exc
        if (not math.isfinite(value) or row.get("location_id") != location_id
                or row_origin != origin or row.get("horizon_hours") != horizon_hours
                or row.get("algorithm") != identity["algorithm"] or row.get("feature_set") != "core"
                or row.get("unit") != "m" or row.get("source_type") != EXPECTED_SOURCE
                or target != origin + timedelta(hours=horizon_hours)
                or row.get("model_metadata_sha256") != identity["model_metadata_sha256"]
                or row.get("preprocessing_state_sha256") != identity["preprocessing_state_sha256"]):
            raise WorkerError("Single-horizon prediction identity mismatch")
        if self.models() != before:
            raise WorkerError("Worker model/preprocessing identity changed during inference")
        return {"location_id": location_id, "forecast_origin": origin.isoformat(),
                "prediction": dict(row, prediction=value), "model_identities": before}

    def predict_three(self, *, location_id: str, forecast_origin: str,
                      expected_identities: list[dict]) -> dict:
        request_origin = resolve_origin({"location_id": location_id, "forecast_origin": forecast_origin})
        before = self.models()
        if before != expected_identities:
            raise WorkerError("Worker model/preprocessing identity changed before inference")
        response = self._json("POST", "/predict", request_origin)
        rows = response.get("predictions")
        if not isinstance(rows, list) or len(rows) != 3:
            raise WorkerError("ML worker did not return exactly three predictions")
        parsed = []
        origin = datetime.fromisoformat(request_origin["forecast_origin"])
        for row, (horizon, algorithm, feature_set) in zip(rows, EXPECTED_CELLS):
            if type(row) is not dict:
                raise WorkerError("ML worker prediction row is malformed")
            try:
                value = float(row["prediction"])
                row_origin = datetime.fromisoformat(row["forecast_origin"])
                target = validate_target_time(row["target_time"])
            except (KeyError, TypeError, ValueError) as exc:
                raise WorkerError("ML worker prediction is missing a value or timestamp") from exc
            if not math.isfinite(value):
                raise WorkerError("ML worker prediction is nonfinite")
            expected_target = origin + timedelta(hours=horizon)
            if (row.get("location_id") != location_id or row_origin != origin
                    or row.get("horizon_hours") != horizon or row.get("algorithm") != algorithm
                    or row.get("unit") != "m" or row.get("source_type") != EXPECTED_SOURCE
                    or target != expected_target):
                raise WorkerError("ML worker prediction identity, order, or target_time mismatch")
            parsed.append({"horizon_hours": horizon, "algorithm": algorithm,
                "feature_set": feature_set, "target_time": target.isoformat(),
                "prediction": value, "unit": "m", "source_type": row["source_type"]})
        after = self.models()
        if after != before:
            raise WorkerError("Worker model/preprocessing identity changed during inference")
        return {"location_id": location_id, "forecast_origin": origin.isoformat(),
                "predictions": parsed, "model_identities": before,
                "source_type": EXPECTED_SOURCE}
