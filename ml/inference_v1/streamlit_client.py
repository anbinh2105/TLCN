"""HTTP-only client and response validation for the local Streamlit UI."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import os
from typing import Any

import requests
from ml.inference_v1.replay_scope import (
    REPLAY_END as REPLAY_END_INSTANT,
    REPLAY_START as REPLAY_START_INSTANT,
    ReplayScopeError,
    validate_replay_origin as _validate_replay_origin,
    validate_target_time,
)

DEFAULT_API_URL = "http://127.0.0.1:8000"
REPLAY_START = REPLAY_START_INSTANT.date()
REPLAY_END = (REPLAY_END_INSTANT - timedelta(days=1)).date()
REPLAY_END_EXCLUSIVE = REPLAY_END_INSTANT
EXPECTED = ((1, "xgboost"), (3, "svr"), (6, "svr"))


class ApiClientError(RuntimeError):
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class PredictionRow:
    location_id: str
    forecast_origin: str
    horizon_hours: int
    target_time: str
    algorithm: str
    prediction: float
    unit: str
    source_type: str


@dataclass(frozen=True)
class ObservationRow:
    location_id: str
    horizon_hours: int
    target_time: str
    observed_water_level_m: float | None
    quality_status: str


@dataclass(frozen=True)
class TestMetricRow:
    horizon_hours: int
    algorithm: str
    feature_set: str
    mae: float
    rmse: float
    r2: float
    n_samples: int
    coverage: float


def expected_source(environ=os.environ) -> str:
    mode = environ.get("TLCN_GOLD_SOURCE", "trino").strip().lower()
    if mode not in ("trino", "parquet"):
        raise ApiClientError("configuration", "Invalid Gold source")
    return mode


def api_base_url(environ=os.environ) -> str:
    return environ.get("TLCN_API_URL", DEFAULT_API_URL).rstrip("/")


def api_timeout(environ=os.environ) -> float:
    try:
        value = float(environ.get("TLCN_API_TIMEOUT_SECONDS", "1800"))
    except (TypeError, ValueError) as exc:
        raise ApiClientError("configuration", "TLCN_API_TIMEOUT_SECONDS phải là số giây") from exc
    if not 1 <= value <= 1800:
        raise ApiClientError("configuration", "API timeout phải nằm trong khoảng 1–1800 giây")
    return value


def validate_replay_origin(origin: datetime) -> datetime:
    try:
        return _validate_replay_origin(origin)
    except ReplayScopeError as exc:
        message = str(exc)
        category = "out_of_range" if "Historical Replay" in message or "target_time" in message else "invalid_request"
        raise ApiClientError(category, message) from exc


def _json_response(response: Any) -> dict:
    try:
        response.raise_for_status()
    except requests.Timeout as exc:
        raise ApiClientError("timeout", "API quá thời gian chờ; kiểm tra trạng thái server rồi thử lại") from exc
    except requests.ConnectionError as exc:
        raise ApiClientError("connection", "Không kết nối được FastAPI tại URL đã cấu hình") from exc
    except requests.HTTPError as exc:
        status = getattr(response, "status_code", None)
        try:
            body = response.json()
        except (ValueError, AttributeError):
            body = {}
        detail = str(body.get("detail", "")) if isinstance(body, dict) else ""
        if status == 422:
            raise ApiClientError("invalid_request", detail or "FastAPI từ chối dữ liệu đầu vào") from exc
        if status == 503:
            text = detail.casefold()
            if "ram" in text or "memory" in text:
                category = "insufficient_memory"
                message = "Không đủ RAM để chạy inference; kiểm tra thông báo ở server FastAPI"
            elif "trino" in text or "gold source" in text:
                category = "service_unavailable"
                message = "Gold source unavailable; check FastAPI and Trino"
            elif "history" in text or "feature" in text or "parquet" in text:
                category = "insufficient_history"
                message = "Không đủ dữ liệu lịch sử để tạo feature; kiểm tra Gold và log FastAPI"
            else:
                category = "service_unavailable"
                message = "Inference service chưa sẵn sàng; kiểm tra RAM, nguồn Gold và log FastAPI"
            raise ApiClientError(category, message) from exc
        raise ApiClientError("http_error", f"FastAPI trả lỗi HTTP {status}") from exc
    except requests.RequestException as exc:
        raise ApiClientError("connection", "Lỗi giao tiếp với FastAPI") from exc
    try:
        payload = response.json()
    except (ValueError, AttributeError) as exc:
        raise ApiClientError("invalid_response", "FastAPI trả về JSON không hợp lệ") from exc
    if not isinstance(payload, dict):
        raise ApiClientError("invalid_response", "Cấu trúc JSON từ FastAPI không hợp lệ")
    return payload


def get_health(*, base_url: str | None = None, timeout: float | None = None, session=requests) -> dict:
    try:
        response = session.get(f"{(base_url or api_base_url()).rstrip('/')}/health",
                               timeout=timeout or api_timeout())
    except requests.Timeout as exc:
        raise ApiClientError("timeout", "FastAPI health check bị timeout") from exc
    except requests.ConnectionError as exc:
        raise ApiClientError("connection", "FastAPI không hoạt động hoặc không truy cập được") from exc
    payload = _json_response(response)
    if payload.get("source_type") != expected_source():
        raise ApiClientError(
            "invalid_response",
            "API Gold source mismatch: expected " + expected_source()
        )
    return payload


def get_models(*, base_url: str | None = None, timeout: float | None = None, session=requests) -> list[dict]:
    try:
        response = session.get(f"{(base_url or api_base_url()).rstrip('/')}/models",
                               timeout=timeout or api_timeout())
    except requests.Timeout as exc:
        raise ApiClientError("timeout", "Models endpoint bị timeout") from exc
    except requests.ConnectionError as exc:
        raise ApiClientError("connection", "Không truy cập được models endpoint của FastAPI") from exc
    payload = _json_response(response)
    rows = payload.get("models")
    if not isinstance(rows, list):
        raise ApiClientError("invalid_response", "Models endpoint thiếu danh sách models")
    found = [(row.get("horizon_hours"), row.get("algorithm")) for row in rows if isinstance(row, dict)]
    if found != list(EXPECTED):
        raise ApiClientError("model_mismatch", "FastAPI không công bố đúng ba mô hình XGBoost/SVR đã chọn")
    return rows


def parse_predictions(payload: dict, *, location_id: str, forecast_origin: datetime) -> list[PredictionRow]:
    rows = payload.get("predictions")
    if not isinstance(rows, list) or len(rows) != 3:
        raise ApiClientError("invalid_response", "API phải trả đúng ba horizon")
    expected_origin = validate_replay_origin(forecast_origin)
    parsed: list[PredictionRow] = []
    for row, (horizon, algorithm) in zip(rows, EXPECTED):
        if not isinstance(row, dict):
            raise ApiClientError("invalid_response", "Prediction row không hợp lệ")
        try:
            value = float(row["prediction"])
            row_origin = datetime.fromisoformat(row["forecast_origin"])
            target = validate_target_time(row["target_time"])
            row_origin = validate_replay_origin(row_origin)
        except (KeyError, TypeError, ValueError) as exc:
            raise ApiClientError("invalid_response", "Thiếu trường hoặc timestamp prediction không hợp lệ") from exc
        if not math.isfinite(value):
            raise ApiClientError("invalid_response", "Prediction phải là số hữu hạn")
        if (row.get("location_id") != location_id or row_origin != expected_origin
                or row.get("horizon_hours") != horizon or row.get("algorithm") != algorithm
                or target != expected_origin + timedelta(hours=horizon)
                or row.get("unit") != "m" or row.get("source_type") != expected_source()):
            raise ApiClientError("invalid_response", "Prediction identity, thứ tự horizon hoặc target_time không khớp")
        parsed.append(PredictionRow(location_id, row_origin.isoformat(), horizon,
            target.isoformat(), algorithm, value, "m", row["source_type"]))
    return parsed


def post_predict(location_id: str, forecast_origin: datetime, *, base_url: str | None = None,
                 timeout: float | None = None, session=requests) -> list[PredictionRow]:
    origin = validate_replay_origin(forecast_origin)
    body = {"location_id": location_id, "forecast_origin": origin.isoformat()}
    try:
        response = session.post(f"{(base_url or api_base_url()).rstrip('/')}/predict",
                                json=body, timeout=timeout or api_timeout())
    except requests.Timeout as exc:
        raise ApiClientError("timeout", "Dự báo quá thời gian chờ; kiểm tra trạng thái server trước khi gửi lại") from exc
    except requests.ConnectionError as exc:
        raise ApiClientError("connection", "Không kết nối được FastAPI") from exc
    payload = _json_response(response)
    return parse_predictions(payload, location_id=location_id, forecast_origin=origin)


def parse_observations(payload: dict, *, location_id: str,
                       forecast_origin: datetime) -> list[ObservationRow]:
    rows = payload.get("observations")
    if not isinstance(rows, list) or len(rows) != 3:
        raise ApiClientError("invalid_response", "API phải trả đủ ba quan trắc mục tiêu")
    origin = validate_replay_origin(forecast_origin)
    parsed = []
    for row, horizon in zip(rows, (1, 3, 6)):
        if not isinstance(row, dict):
            raise ApiClientError("invalid_response", "Observation row không hợp lệ")
        target = origin + timedelta(hours=horizon)
        try:
            row_target = validate_target_time(row["target_time"])
            value = row.get("observed_water_level_m")
            value = None if value is None else float(value)
        except (KeyError, TypeError, ValueError) as exc:
            raise ApiClientError("invalid_response", "Quan trắc thiếu timestamp hoặc giá trị hợp lệ") from exc
        if (row.get("location_id") != location_id or row.get("horizon_hours") != horizon
                or row_target != target or (value is not None and not math.isfinite(value))):
            raise ApiClientError("invalid_response", "Quan trắc không khớp địa điểm, horizon hoặc target time")
        parsed.append(ObservationRow(location_id, horizon, target.isoformat(), value,
            "VALID" if value is not None else "MISSING_OR_INVALID"))
    return parsed


def post_observations(location_id: str, forecast_origin: datetime, *, base_url: str | None = None,
                      timeout: float | None = None, session=requests) -> list[ObservationRow]:
    origin = validate_replay_origin(forecast_origin)
    try:
        response = session.post(f"{(base_url or api_base_url()).rstrip('/')}/observations",
            json={"location_id": location_id, "forecast_origin": origin.isoformat()},
            timeout=timeout or api_timeout())
    except requests.Timeout as exc:
        raise ApiClientError("timeout", "Truy vấn quan trắc bị timeout") from exc
    except requests.ConnectionError as exc:
        raise ApiClientError("connection", "Không kết nối được FastAPI") from exc
    return parse_observations(_json_response(response), location_id=location_id, forecast_origin=origin)


def parse_test_metrics(payload: dict) -> list[TestMetricRow]:
    rows = payload.get("results")
    expected = ((1, "xgboost"), (3, "svr"), (6, "svr"))
    if payload.get("test_run_id") != "final_v1_test_2025_002" or not isinstance(rows, list) or len(rows) != 3:
        raise ApiClientError("invalid_response", "Metrics Test đã lưu không khớp run hoặc thiếu horizon")
    parsed = []
    for row, (horizon, algorithm) in zip(rows, expected):
        try:
            numbers = [float(row[key]) for key in ("mae", "rmse", "r2", "coverage")]
            n_samples = int(row["n_samples"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ApiClientError("invalid_response", "Metrics Test đã lưu không hợp lệ") from exc
        if (row.get("horizon_hours") != horizon or row.get("algorithm") != algorithm
                or row.get("feature_set") != "core" or not all(math.isfinite(x) for x in numbers)
                or n_samples <= 0):
            raise ApiClientError("invalid_response", "Metrics Test sai cấu hình hoặc chứa giá trị không hữu hạn")
        parsed.append(TestMetricRow(horizon, algorithm, "core", *numbers[:3], n_samples, numbers[3]))
    return parsed


def get_test_metrics(*, base_url: str | None = None, timeout: float | None = None,
                     session=requests) -> list[TestMetricRow]:
    try:
        response = session.get(f"{(base_url or api_base_url()).rstrip('/')}/test-metrics",
                               timeout=timeout or api_timeout())
    except requests.Timeout as exc:
        raise ApiClientError("timeout", "Truy vấn metrics Test bị timeout") from exc
    except requests.ConnectionError as exc:
        raise ApiClientError("connection", "Không kết nối được FastAPI") from exc
    return parse_test_metrics(_json_response(response))
