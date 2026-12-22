"""Local-only FastAPI facade for the frozen Final V1 inference engine."""
from __future__ import annotations

from datetime import datetime, timedelta
import json
import logging
import math
import os
from pathlib import Path
import threading
from typing import Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ml.inference_v1.engine import (
    InferenceEngine, ParquetSource, TrinoSource, ROOT, normalize_origin,
)
from ml.final_v1.policy import ContractError, digest

LOG = logging.getLogger("tlcn.inference")
MODEL_SCOPE = (
    ("xgboost", "core", 1),
    ("svr", "core", 3),
    ("svr", "core", 6),
)
EXPECTED_LOCATION = "CAN_THO_URBAN_CENTER"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    location_id: str = Field(min_length=1, max_length=100)
    forecast_origin: datetime

    @field_validator("location_id")
    @classmethod
    def validate_location(cls, value: str) -> str:
        if value != EXPECTED_LOCATION:
            raise ValueError(f"location_id phải là {EXPECTED_LOCATION}")
        return value

    @field_validator("forecast_origin")
    @classmethod
    def validate_hour(cls, value: datetime) -> datetime:
        try:
            normalize_origin(value)
        except Exception as exc:
            raise ValueError(
                "forecast_origin must use +07:00, align to the hour, and keep +1h/+3h/+6h targets "
                "inside Historical Replay [2021-01-01, 2026-01-01)"
            ) from exc
        return value


class PredictionItem(BaseModel):
    location_id: str
    forecast_origin: str
    horizon_hours: int
    target_time: str
    algorithm: str
    prediction: float
    unit: str = "m"
    source_type: str = "parquet"


class PredictResponse(BaseModel):
    predictions: list[PredictionItem]


class HorizonRequest(PredictRequest):
    horizon_hours: int = Field(strict=True)

    @field_validator("horizon_hours")
    @classmethod
    def validate_horizon(cls, value: int) -> int:
        if value not in (1, 3, 6):
            raise ValueError("horizon_hours must be 1, 3 or 6")
        return value


class HorizonPredictionItem(PredictionItem):
    feature_set: str
    model_metadata_sha256: str
    preprocessing_state_sha256: str


class HorizonResponse(BaseModel):
    prediction: HorizonPredictionItem


class ObservationItem(BaseModel):
    location_id: str
    horizon_hours: int
    target_time: str
    observed_water_level_m: float | None
    quality_status: str


class ObservationResponse(BaseModel):
    observations: list[ObservationItem]


class TestMetricItem(BaseModel):
    horizon_hours: int
    algorithm: str
    feature_set: str
    mae: float
    rmse: float
    r2: float
    n_samples: int
    coverage: float


class TestMetricsResponse(BaseModel):
    test_run_id: str
    results: list[TestMetricItem]


def _saved_test_metrics(root: Path = ROOT) -> dict:
    """Read and checksum-verify saved Test metrics; never recompute them."""
    base = root / "ml/models/final_test_runs/final_v1_test_2025_002/recovery_001"
    cells: dict[str, dict] = {}

    def load_envelope(path: Path) -> dict:
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ContractError(f"Saved Test metric evidence unavailable: {path.name}") from exc
        if (type(envelope) is not dict or set(envelope) != {"payload", "sha256"}
                or digest(envelope["payload"]) != envelope["sha256"]):
            raise ContractError(f"Saved Test metric checksum invalid: {path.name}")
        return envelope["payload"]

    recovery = load_envelope(base / "recovery_result.json")
    if recovery.get("test_run_id") != "final_v1_test_2025_002":
        raise ContractError("Saved Test metric run identity mismatch")
    for cell in recovery.get("cells", []):
        if cell.get("status") == "SUCCESS":
            cells[cell.get("task_id")] = cell
    for task_id, relative in (
        ("svr__core__3", "cells/svr__core__3/attempt_0001/cell_result.json"),
        ("svr__core__6", "cells/svr__core__6/attempt_0001/cell_result.json"),
    ):
        payload = load_envelope(base / relative)
        if payload.get("test_run_id") != "final_v1_test_2025_002":
            raise ContractError("Saved Test cell run identity mismatch")
        cell = payload.get("cell", {})
        if cell.get("status") == "SUCCESS":
            cells[task_id] = cell

    expected = (("xgboost__core__1", "xgboost", 1),
                ("svr__core__3", "svr", 3), ("svr__core__6", "svr", 6))
    results = []
    for task_id, algorithm, horizon in expected:
        cell = cells.get(task_id)
        if (not cell or cell.get("task_id") != task_id or cell.get("algorithm") != algorithm
                or cell.get("feature_set") != "core" or cell.get("horizon") != horizon):
            raise ContractError(f"Saved Test metric missing or mismatched: {task_id}")
        metrics = cell.get("metrics", {})
        if not all(key in metrics for key in ("mae", "rmse", "r2", "n_samples", "coverage")):
            raise ContractError(f"Saved Test metric fields incomplete: {task_id}")
        results.append({"horizon_hours": horizon, "algorithm": algorithm,
            "feature_set": "core", "mae": metrics["mae"], "rmse": metrics["rmse"],
            "r2": metrics["r2"], "n_samples": metrics["n_samples"],
            "coverage": metrics["coverage"]})
    return {"test_run_id": "final_v1_test_2025_002", "results": results}


def _configured_gold_path() -> Path | None:
    raw = os.environ.get("TLCN_GOLD_PARQUET")
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def create_app(*, engine_factory: Callable[[], InferenceEngine] | None = None,
               models_provider: Callable[[], dict] | None = None,
               test_metrics_provider: Callable[[], dict] | None = None,
               gold_path_provider: Callable[[], Path | None] = _configured_gold_path) -> FastAPI:
    app = FastAPI(title="TLCN Final V1 Inference", version="1.0.0")
    state = {"engine": None, "lock": threading.Lock()}

    legacy_injected = (
        engine_factory is not None
        or gold_path_provider is not _configured_gold_path
    )
    source_mode = os.environ.get(
        "TLCN_GOLD_SOURCE",
        "parquet" if legacy_injected else "trino"
    ).strip().lower()

    if source_mode not in ("trino", "parquet"):
        raise ContractError("TLCN_GOLD_SOURCE must be trino or parquet")

    def engine_source_type(engine) -> str:
        return (
            "trino"
            if isinstance(getattr(engine, "source", None), TrinoSource)
            else "parquet"
        )

    def get_engine() -> InferenceEngine:
        if state["engine"] is not None:
            return state["engine"]
        if engine_factory is not None:
            state["engine"] = engine_factory()
            return state["engine"]
        try:
            if source_mode == "trino":
                source = TrinoSource()
            else:
                path = gold_path_provider()
                if path is None:
                    raise HTTPException(
                        status_code=503,
                        detail="Gold Parquet source is not configured"
                    )
                source = ParquetSource(path)

            state["engine"] = InferenceEngine(
                source, project_root=ROOT
            )

        except HTTPException:
            raise
        except Exception as exc:
            LOG.exception("Could not initialize Gold source: %s", source_mode)
            raise HTTPException(
                status_code=503,
                detail="Configured Gold source unavailable: " + source_mode
            ) from exc

        return state["engine"]

    @app.get("/health")
    def health() -> dict:
        reported_source = source_mode

        if engine_factory is not None:
            configured = True
            available = True
            if state["engine"] is not None:
                reported_source = engine_source_type(state["engine"])

        elif source_mode == "trino":
            configured = True
            available = False

            try:
                source = get_engine().source
                result = source._query(
                    f"SELECT hour_start FROM {source._table_reference()} "
                    "WHERE location_id = ? LIMIT 1",
                    [EXPECTED_LOCATION]
                )
                available = (
                    len(result) == 1
                    and result["hour_start"].notna().all()
                )

            except Exception:
                LOG.exception("Trino Gold health check failed")

        else:
            source = gold_path_provider()
            configured = source is not None
            available = (
                source is not None and source.exists()
            )

        return {
            "status": "ok" if available else "degraded",
            "source_type": reported_source,
            "source_configured": bool(configured),
            "source_available": bool(available)
        }

    @app.get("/models")
    def models() -> dict:
        try:
            if models_provider is not None:
                return models_provider()
            engine = get_engine()
            _, status, plan, _ = engine._frozen_plan()
            rows = []
            for algorithm, feature_set, horizon in MODEL_SCOPE:
                task_id = f"{algorithm}__{feature_set}__{horizon}"
                state_binding = plan.body["states"][feature_set + "/" + str(horizon)]
                rows.append({
                    "task_id": task_id, "algorithm": algorithm,
                    "feature_set": feature_set, "horizon_hours": horizon,
                    "model_metadata_sha256": status["verified_artifacts"][task_id]["metadata_sha256"],
                    "preprocessing_state_sha256": state_binding["sha256"],
                    "status": "verified",
                })
            return {"training_run_id": "final_v1_train_001", "models": rows}
        except HTTPException:
            raise
        except Exception as exc:
            LOG.exception("Frozen model inventory verification failed")
            raise HTTPException(status_code=503, detail="Không thể xác minh danh sách mô hình đã đóng băng") from exc

    @app.get("/test-metrics", response_model=TestMetricsResponse)
    def test_metrics() -> TestMetricsResponse:
        try:
            payload = test_metrics_provider() if test_metrics_provider else _saved_test_metrics(ROOT)
            return TestMetricsResponse(**payload)
        except Exception as exc:
            LOG.exception("Saved Test metrics could not be verified")
            raise HTTPException(status_code=503,
                detail="Không thể xác minh bộ metrics Test 2025 đã lưu") from exc

    @app.post("/observations", response_model=ObservationResponse)
    def observations(request: PredictRequest) -> ObservationResponse:
        """Fetch measured target values separately, after prediction is returned."""
        lock: threading.Lock = state["lock"]
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="Một lượt xử lý đang chạy; vui lòng thử lại sau")
        try:
            engine = get_engine()
            reader = getattr(engine.source, "read_observations", None)
            if not callable(reader):
                raise ContractError("Configured source does not support target observations")
            origin = normalize_origin(request.forecast_origin)
            horizons = (1, 3, 6)
            target_times = [origin + timedelta(hours=horizon) for horizon in horizons]
            # normalize_origin enforces the shared Historical Replay range and
            # verifies that all three target times remain inside its end bound.
            measured = reader(request.location_id, target_times)
            rows = []
            for horizon, target in zip(horizons, target_times):
                key = target.isoformat()
                value = measured.get(key)
                rows.append(ObservationItem(
                    location_id=request.location_id, horizon_hours=horizon,
                    target_time=key, observed_water_level_m=value,
                    quality_status="VALID" if value is not None else "MISSING_OR_INVALID",
                ))
            return ObservationResponse(observations=rows)
        except HTTPException:
            raise
        except Exception as exc:
            LOG.exception("Could not read quality-gated historical observations")
            raise HTTPException(status_code=503,
                detail="Không thể truy xuất quan trắc lịch sử tại các thời điểm mục tiêu") from exc
        finally:
            lock.release()

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        lock: threading.Lock = state["lock"]
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="Một lượt dự báo đang chạy; vui lòng thử lại sau")
        try:
            engine = get_engine()
            results = engine.predict_all(location_id=request.location_id,
                                         forecast_origin=request.forecast_origin)
            if len(results) != len(MODEL_SCOPE):
                raise RuntimeError("Inference engine returned an incomplete horizon set")
            items = []
            for row in results:
                items.append(PredictionItem(
                    location_id=row.location_id, forecast_origin=row.forecast_origin,
                    horizon_hours=row.horizon_hours, target_time=row.target_time,
                    algorithm=row.algorithm, prediction=row.prediction,
                    unit="m", source_type=engine_source_type(engine),
                ))
            return PredictResponse(predictions=items)
        except HTTPException:
            raise
        except Exception as exc:
            LOG.exception("Final V1 inference request failed")
            raise HTTPException(status_code=503,
                detail="Không thể tạo dự báo; kiểm tra cấu hình nguồn và runtime phía máy chủ") from exc
        finally:
            lock.release()

    @app.post("/predict/horizon", response_model=HorizonResponse)
    def predict_horizon(request: HorizonRequest) -> HorizonResponse:
        lock = state["lock"]
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="An inference request is already running")
        try:
            engine = get_engine()
            origin = normalize_origin(request.forecast_origin)
            algorithm = "xgboost" if request.horizon_hours == 1 else "svr"
            prepared = engine.prepare(location_id=request.location_id,
                forecast_origin=origin, algorithm=algorithm, horizon=request.horizon_hours)
            row = engine.predict(prepared)
            if (row.location_id != request.location_id or row.forecast_origin != origin.isoformat()
                    or row.horizon_hours != request.horizon_hours or row.algorithm != algorithm
                    or row.feature_set != "core"
                    or row.target_time != (origin + timedelta(hours=request.horizon_hours)).isoformat()
                    or row.feature_cutoff_time != (origin - timedelta(hours=1)).isoformat()
                    or row.model_metadata_sha256 != prepared.model_metadata_sha256
                    or row.preprocessing_state_sha256 != prepared.preprocessing_sha256
                    or not math.isfinite(row.prediction)):
                raise ContractError("Single-horizon prediction identity mismatch")
            return HorizonResponse(prediction=HorizonPredictionItem(
                location_id=row.location_id, forecast_origin=row.forecast_origin,
                horizon_hours=row.horizon_hours, target_time=row.target_time,
                algorithm=row.algorithm, feature_set=row.feature_set, prediction=row.prediction,
                model_metadata_sha256=row.model_metadata_sha256,
                preprocessing_state_sha256=row.preprocessing_state_sha256,
                source_type=engine_source_type(engine)))
        except HTTPException:
            raise
        except Exception as exc:
            LOG.exception("Final V1 single-horizon inference failed")
            raise HTTPException(status_code=503, detail="Single-horizon inference unavailable") from exc
        finally:
            lock.release()

    return app


app = create_app()
