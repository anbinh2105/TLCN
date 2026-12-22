"""Gold-Parquet inference using the frozen Final V1 Core models and states.

Feature construction delegates to ``ml.src.build_features``; this module only
selects an origin and applies the already-fitted numeric state. Model
deserialization and prediction run in the pinned Training Docker image.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Protocol

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from ml.inference_v1.replay_scope import (
    ReplayScopeError, validate_replay_origin,
)

ROOT = Path(__file__).resolve().parents[2]
TRAINING_RUN_ID = "final_v1_train_001"
COHORT_RUN_ID = "final_v1_cohorts_002"
IMAGE_ID = "sha256:e58aa0a0ffe771fb8d6d0e030ec2bffc4a9033b1a82f2c54cc6b96a5aedacecc"
CPU_LIMIT = 2
MEMORY_LIMIT = "2g"
ALLOWED = (("xgboost", "core", 1), ("svr", "core", 3), ("svr", "core", 6))

sys.path.insert(0, str(ROOT / "ml/src"))
from ml.src import build_features as feature_builder  # noqa: E402
from ml.final_v1 import final_preprocessing_runner as frozen_prep  # noqa: E402
from ml.validation_v1 import final_validation_runner as validation  # noqa: E402
from ml.final_v1.policy import ContractError  # noqa: E402


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ContractError(message)


class Source(Protocol):
    def read_history(self, location_id: str, forecast_origin: pd.Timestamp) -> pd.DataFrame: ...


class ParquetSource:
    """Read a bounded local history window from Gold Parquet.

    Gold timestamps are stored as UTC-naive; the feature builder performs the
    same one-time UTC-to-business-time normalization used by Training. The
    returned frame contains only the requested location and timestamps from
    local midnight seven days before the origin through origin-1h.
    """

    def __init__(self, path: str | Path, *, batch_size: int = 8192):
        self.path = Path(path).expanduser().resolve(strict=True)
        require(batch_size > 0, "Parquet batch size must be positive")
        require(not self.path.is_symlink(), "Gold source symlinks are not supported")
        self.batch_size = batch_size

    def _files(self) -> list[Path]:
        files = sorted(self.path.rglob("*.parquet")) if self.path.is_dir() else [self.path]
        require(bool(files), "No Parquet files found in configured Gold source")
        require(all(p.is_file() and not p.is_symlink() for p in files), "Invalid Gold Parquet inventory")
        return files

    def read_history(self, location_id: str, forecast_origin: pd.Timestamp) -> pd.DataFrame:
        origin = normalize_origin(forecast_origin)
        cutoff = origin - pd.Timedelta(hours=1)
        start = origin.normalize() - pd.Timedelta(days=7)
        # The source contract stores UTC instants without tz metadata.
        lo = start.tz_convert("UTC").tz_localize(None)
        hi = cutoff.tz_convert("UTC").tz_localize(None)
        columns = sorted(feature_builder.required_gold_columns())
        retained: list[pd.DataFrame] = []
        for file in self._files():
            parquet = pq.ParquetFile(file)
            require(set(columns) <= set(parquet.schema_arrow.names),
                    f"Gold schema is missing required columns in {file.name}")
            for batch in parquet.iter_batches(batch_size=self.batch_size, columns=columns, use_threads=False):
                frame = batch.to_pandas()
                raw_time = pd.to_datetime(frame["hour_start"], errors="coerce")
                if raw_time.isna().any():
                    raise ContractError("Gold hour_start has null/unparseable values")
                if isinstance(raw_time.dtype, pd.DatetimeTZDtype):
                    utc_naive = raw_time.dt.tz_convert("UTC").dt.tz_localize(None)
                else:
                    utc_naive = raw_time
                keep = frame["location_id"].eq(location_id) & utc_naive.between(lo, hi, inclusive="both")
                if keep.any():
                    retained.append(frame.loc[keep].copy())
        require(bool(retained), "Gold source has no rows for requested historical context")
        result = pd.concat(retained, ignore_index=True)
        normalized = feature_builder.prepare_gold_frame(
            result, self._gold_contract(), location_id=location_id, timestamp_mode="utc_naive"
        )
        require(normalized["hour_start"].le(cutoff).all(), "Gold source returned post-cutoff rows")
        require(normalized["hour_start"].ge(start).all(), "Gold source returned rows before bounded context")
        return normalized

    def read_observations(self, location_id: str,
                          target_times: list[pd.Timestamp]) -> dict[str, float | None]:
        """Read quality-gated target observations for display after prediction.

        This is a separate evaluation/display path. ``read_history`` remains
        bounded at forecast_origin - 1h, so observed future targets never enter
        the model feature matrix.
        """
        require(location_id == feature_builder.EXPECTED_LOCATION, "Unsupported observation location")
        require(bool(target_times), "At least one target time is required")
        normalized_targets = [normalize_origin(value) for value in target_times]
        require(len(set(normalized_targets)) == len(normalized_targets), "Duplicate requested target times")
        target_utc_naive = {
            value.tz_convert("UTC").tz_localize(None): value.isoformat()
            for value in normalized_targets
        }
        columns = ["hour_start", "location_id", "water_level_mean",
                   "water_level_usable", "water_level_quality_flag"]
        retained: list[pd.DataFrame] = []
        for file in self._files():
            parquet = pq.ParquetFile(file)
            require(set(columns) <= set(parquet.schema_arrow.names),
                    f"Gold observation schema is missing required columns in {file.name}")
            for batch in parquet.iter_batches(batch_size=self.batch_size, columns=columns,
                                               use_threads=False):
                frame = batch.to_pandas()
                raw_time = pd.to_datetime(frame["hour_start"], errors="coerce")
                if raw_time.isna().any():
                    raise ContractError("Gold observation hour_start has null/unparseable values")
                if isinstance(raw_time.dtype, pd.DatetimeTZDtype):
                    utc_naive = raw_time.dt.tz_convert("UTC").dt.tz_localize(None)
                else:
                    utc_naive = raw_time
                keep = (frame["location_id"].eq(location_id)
                        & utc_naive.isin(target_utc_naive))
                if keep.any():
                    selected = frame.loc[keep].copy()
                    selected["hour_start"] = utc_naive.loc[keep]
                    retained.append(selected)
        result = pd.concat(retained, ignore_index=True) if retained else pd.DataFrame(columns=columns)
        if result.duplicated(["location_id", "hour_start"]).any():
            raise ContractError("Duplicate Gold observation keys at requested target times")
        contract = self._gold_contract()
        accepted = set(contract["sources"]["water_level"]["usable_flags"])
        values, valid = feature_builder.quality_gate(
            result["water_level_mean"], result["water_level_usable"],
            result["water_level_quality_flag"], accepted,
        )
        observations: dict[str, float | None] = {iso: None for iso in target_utc_naive.values()}
        for position, row in result.reset_index(drop=True).iterrows():
            utc_time = pd.Timestamp(row["hour_start"])
            local_iso = utc_time.tz_localize("UTC").tz_convert(feature_builder.BUSINESS_TZ).isoformat()
            if local_iso not in observations:
                raise ContractError("Gold observation timestamp does not match requested target time")
            if bool(valid.iloc[position]):
                observations[local_iso] = float(values.iloc[position])
        return observations

    @staticmethod
    def _gold_contract() -> dict:
        with (ROOT / "config/gold_hourly_hydrology_contract.yaml").open(encoding="utf-8-sig") as handle:
            return yaml.safe_load(handle)


class TrinoSource:
    """Read-only SQL access to the Gold ML Iceberg data product."""

    TABLE = "iceberg.gold.ml_hourly"
    source_type = "trino"

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        user: str = "ml_readonly",
        snapshot_id: int | None = None
    ):
        require(host in ("127.0.0.1", "localhost"),
                "Only local Trino connections are supported")
        require(type(port) is int and 1 <= port <= 65535,
                "Invalid Trino port")
        require(bool(user), "Trino user is required")
        require(snapshot_id is None or
                (type(snapshot_id) is int and snapshot_id > 0),
                "Invalid Iceberg snapshot ID")

        self.host = host
        self.port = port
        self.user = user
        self.snapshot_id = snapshot_id

    def _table_reference(self) -> str:
        if self.snapshot_id is None:
            return self.TABLE

        return f"{self.TABLE} FOR VERSION AS OF {self.snapshot_id}"

    def _query(self, sql, params=None) -> pd.DataFrame:
        import trino

        require(sql.lstrip().upper().startswith("SELECT "),
                "Only SELECT queries are supported")

        connection = trino.dbapi.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            catalog="iceberg",
            schema="gold",
            http_scheme="http",
            request_timeout=60
        )

        cursor = None

        try:
            cursor = connection.cursor()

            if params is None:
                cursor.execute(sql)
            else:
                cursor.execute(sql, params)

            rows = cursor.fetchall()
            columns = [item[0] for item in cursor.description]

            return pd.DataFrame(rows, columns=columns)

        finally:
            try:
                if cursor is not None:
                    cursor.close()
            finally:
                connection.close()

    @staticmethod
    def _gold_contract() -> dict:
        return ParquetSource._gold_contract()

    @staticmethod
    def _utc_naive(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()

        frame["hour_start"] = pd.to_datetime(
            frame["hour_start"],
            utc=True,
            errors="raise"
        ).dt.tz_localize(None)

        require(not frame["hour_start"].isna().any(),
                "Gold hour_start contains null timestamps")

        return frame

    def read_history(
        self,
        location_id: str,
        forecast_origin: pd.Timestamp
    ) -> pd.DataFrame:

        require(location_id == feature_builder.EXPECTED_LOCATION,
                "Unsupported history location")

        origin = normalize_origin(forecast_origin)
        start = origin.normalize() - pd.Timedelta(days=7)
        cutoff = origin - pd.Timedelta(hours=1)

        columns = sorted(feature_builder.required_gold_columns())

        projection = ", ".join(
            chr(34) + name.replace(chr(34), chr(34) * 2) + chr(34)
            for name in columns
        )

        sql = f"""
            SELECT {projection}
            FROM {self._table_reference()}
            WHERE location_id = ?
              AND hour_start >= from_iso8601_timestamp(?)
              AND hour_start <= from_iso8601_timestamp(?)
            ORDER BY hour_start
        """

        raw = self._query(sql, [
            location_id,
            start.tz_convert("UTC").isoformat(),
            cutoff.tz_convert("UTC").isoformat()
        ])

        require(not raw.empty,
                "No Trino Gold history for requested origin")

        require(set(raw.columns) == set(columns),
                "Trino Gold projection mismatch")

        raw = self._utc_naive(raw)

        require(raw["location_id"].eq(location_id).all(),
                "Unexpected Gold location")

        require(not raw.duplicated(
            ["location_id", "hour_start"]
        ).any(), "Duplicate Trino Gold history keys")

        normalized = feature_builder.prepare_gold_frame(
            raw,
            self._gold_contract(),
            location_id=location_id,
            timestamp_mode="utc_naive"
        )

        require(not normalized.empty,
                "Normalized Trino history is empty")

        require(normalized["hour_start"].between(
            start, cutoff
        ).all(), "Trino history outside bounded feature scope")

        return normalized

    def read_observations(
        self,
        location_id: str,
        target_times: list[pd.Timestamp]
    ) -> dict[str, float | None]:

        require(location_id == feature_builder.EXPECTED_LOCATION,
                "Unsupported observation location")
        require(bool(target_times),
                "At least one target time is required")

        targets = [
            normalize_origin(value)
            for value in target_times
        ]

        require(len(set(targets)) == len(targets),
                "Duplicate requested target times")

        observations = {
            target.isoformat(): None
            for target in targets
        }

        placeholders = ", ".join(
            ["from_iso8601_timestamp(?)"] * len(targets)
        )

        sql = f"""
            SELECT hour_start,
                   location_id,
                   water_level_mean,
                   water_level_usable,
                   water_level_quality_flag
            FROM {self._table_reference()}
            WHERE location_id = ?
              AND hour_start IN ({placeholders})
            ORDER BY hour_start
        """

        parameters = [location_id] + [
            target.tz_convert("UTC").isoformat()
            for target in targets
        ]

        raw = self._query(sql, parameters)

        if raw.empty:
            return observations

        raw = self._utc_naive(raw).reset_index(drop=True)

        require(raw["location_id"].eq(location_id).all(),
                "Unexpected observation location")

        require(not raw.duplicated(
            ["location_id", "hour_start"]
        ).any(), "Duplicate Trino observation keys")

        accepted = set(
            self._gold_contract()["sources"]
            ["water_level"]["usable_flags"]
        )

        values, valid = feature_builder.quality_gate(
            raw["water_level_mean"],
            raw["water_level_usable"],
            raw["water_level_quality_flag"],
            accepted
        )

        for position, row in raw.iterrows():

            local_iso = (
                pd.Timestamp(row["hour_start"])
                .tz_localize("UTC")
                .tz_convert(feature_builder.BUSINESS_TZ)
                .isoformat()
            )

            require(local_iso in observations,
                    "Unexpected observation timestamp")

            if bool(valid.iloc[position]):

                value = float(values.iloc[position])

                require(np.isfinite(value),
                        "Nonfinite observed water level")

                observations[local_iso] = value

        return observations


def normalize_origin(value: str | pd.Timestamp) -> pd.Timestamp:
    try:
        normalized = validate_replay_origin(value.to_pydatetime() if isinstance(value, pd.Timestamp) else value)
    except ReplayScopeError as exc:
        raise ContractError(str(exc)) from exc
    return pd.Timestamp(normalized)


@dataclass(frozen=True)
class InferenceInput:
    location_id: str
    forecast_origin: str
    horizon: int
    algorithm: str
    feature_set: str
    features: tuple[str, ...]
    values: tuple[float, ...]
    transformed_features: tuple[str, ...]
    transformed_values: tuple[float, ...]
    preprocessing_sha256: str
    model_metadata_sha256: str


@dataclass(frozen=True)
class Prediction:
    experiment_id: str
    training_run_id: str
    location_id: str
    forecast_origin: str
    feature_cutoff_time: str
    horizon_hours: int
    target_time: str
    algorithm: str
    feature_set: str
    prediction: float
    model_metadata_sha256: str
    preprocessing_state_sha256: str


class InferenceEngine:
    def __init__(self, source: Source, *, project_root: str | Path = ROOT):
        self.source = source
        self.root = Path(project_root).resolve(strict=True)
        self._checkpoint = None
        self._status = None
        self._plan = None
        self._config = None

    def _frozen_plan(self):
        if self._plan is None:
            self._checkpoint, self._status, self._plan = validation._checkpoint_plan(
                self.root, TRAINING_RUN_ID
            )
            require(self._status["counts"] == {"SUCCESS": 36}, "Final training checkpoint is not 36/36 verified")
            self._config = validation._frozen_preprocessing_config(self.root)
        return self._checkpoint, self._status, self._plan, self._config

    def prepare(self, *, location_id: str, forecast_origin: str | pd.Timestamp,
                algorithm: str, horizon: int) -> InferenceInput:
        require((algorithm, "core", horizon) in ALLOWED, "Only the three frozen Final V1 Core cells are supported")
        origin = normalize_origin(forecast_origin)
        raw = self.source.read_history(location_id, origin)
        cutoff = origin - pd.Timedelta(hours=1)
        require(raw["hour_start"].le(cutoff).all(), "Future values are outside the feature-source scope")
        values, experiment_id = build_core_features(
            raw, location_id=location_id, forecast_origin=origin, horizon=horizon,
            project_root=self.root,
        )
        require(experiment_id == "ml_v1_tide_2021_2025", "Unexpected feature experiment identity")
        checkpoint, status, plan, config = self._frozen_plan()
        names = tuple(config.names("core", horizon))
        require(len(names) == 19, "Core feature manifest must contain exactly 19 predictors")
        require(not np.isinf(values).any(), "Infinite source feature values are not imputable")
        state = validation._load_state(self.root, plan, "core", horizon)
        state_payload = state.validate()
        require(state_payload["raw_feature_order"] == list(names), "Frozen preprocessing Core feature ordering mismatch")
        model = algorithm
        scaling = state_payload["policy"]["model_scaling"][model]
        mask = np.isnan(values)
        imputed = np.where(mask, np.asarray(state_payload["medians"], dtype=float), values)
        if scaling:
            imputed = (imputed - np.asarray(state_payload["scaler"]["mean"], dtype=float)) / np.asarray(
                state_payload["scaler"]["scale"], dtype=float
            )
        indicator_positions = [names.index(n) for n in state_payload["indicator_feature_names"]]
        transformed = np.concatenate([imputed, mask[indicator_positions].astype(float)])
        require(np.isfinite(transformed).all(), "Frozen preprocessing produced nonfinite features")
        task = next((t for t in plan.body["tasks"] if
                     (t["algorithm"], t["feature_set"], t["horizon"]) == (algorithm, "core", horizon)), None)
        require(task is not None, "Frozen plan lacks requested model")
        metadata_sha = status["verified_artifacts"][task["id"]]["metadata_sha256"]
        sample = dict(location_id=location_id, forecast_origin=origin, horizon_hours=horizon,
                      target_time=origin + pd.Timedelta(hours=horizon),
                      feature_cutoff_time=cutoff)
        feature_builder.check_timestamp_alignment(pd.DataFrame([sample]), horizons=(horizon,))
        return InferenceInput(
            location_id=location_id, forecast_origin=origin.isoformat(), horizon=horizon,
            algorithm=algorithm, feature_set="core", features=names,
            values=tuple(float(v) if np.isfinite(v) else float("nan") for v in values),
            transformed_features=tuple(state_payload["transformed_feature_order"]),
            transformed_values=tuple(float(v) for v in transformed),
            preprocessing_sha256=hashlib.sha256(state.raw).hexdigest(), model_metadata_sha256=metadata_sha,
        )

    def predict(self, request: InferenceInput) -> Prediction:
        checkpoint, status, plan, _ = self._frozen_plan()
        predicted = _docker_predict(self.root, checkpoint, plan, request)
        origin = pd.Timestamp(request.forecast_origin)
        return Prediction(
            experiment_id="ml_v1_tide_2021_2025", training_run_id=TRAINING_RUN_ID,
            location_id=request.location_id, forecast_origin=request.forecast_origin,
            feature_cutoff_time=(origin - pd.Timedelta(hours=1)).isoformat(),
            horizon_hours=request.horizon, target_time=(origin + pd.Timedelta(hours=request.horizon)).isoformat(),
            algorithm=request.algorithm, feature_set=request.feature_set, prediction=predicted,
            model_metadata_sha256=request.model_metadata_sha256,
            preprocessing_state_sha256=request.preprocessing_sha256,
        )

    def predict_all(self, *, location_id: str, forecast_origin: str | pd.Timestamp) -> list[Prediction]:
        results = []
        for algorithm, feature_set, horizon in ALLOWED:
            request = self.prepare(location_id=location_id, forecast_origin=forecast_origin,
                                   algorithm=algorithm, horizon=horizon)
            results.append(self.predict(request))
        return results


def build_core_features(raw: pd.DataFrame, *, location_id: str,
                        forecast_origin: str | pd.Timestamp, horizon: int,
                        project_root: str | Path = ROOT) -> tuple[np.ndarray, str]:
    """Build one Core row with the exact alignment/quality helpers used in Training.

    This path intentionally does not call the dataset builder's Train/Validation
    target-scope gate: inference has no target row and must also support origins
    outside the historical training interval.
    """
    origin = normalize_origin(forecast_origin)
    require(horizon in (1, 3, 6), "Unsupported horizon")
    require(not raw.empty and raw["location_id"].eq(location_id).all(), "History source location mismatch")
    cutoff = origin - pd.Timedelta(hours=1)
    gold_contract = feature_builder.load_configuration(project_root)[1]
    frame = feature_builder.prepare_gold_frame(
        raw, gold_contract, location_id=location_id, timestamp_mode="utc_naive"
    )
    times = frame["hour_start"]
    require(isinstance(times.dtype, pd.DatetimeTZDtype), "Gold timestamps were not normalized to business time")
    local_times = times.dt.tz_convert(feature_builder.BUSINESS_TZ)
    require(local_times.le(cutoff).all(), "Feature source contains data after forecast cutoff")
    require(local_times.ge(origin.normalize() - pd.Timedelta(days=7)).all(), "History context exceeds declared window")
    require(local_times.max() == cutoff, "History must contain the exact forecast cutoff timestamp")
    experiment, _ = feature_builder.load_configuration(project_root)
    feature_values, _ = feature_builder._source_masked_series(
        frame, feature_builder.declared_wind_direction_unit(project_root)
    )
    locations = pd.Series([location_id], index=[0])
    origins = pd.Series([origin], index=[0])
    computed: dict[str, float] = {
        "hour_sin": float(np.sin(2 * np.pi * origin.hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * origin.hour / 24.0)),
    }
    day_count = 366.0 if origin.is_leap_year else 365.0
    annual_phase = 2 * np.pi * (origin.day_of_year - 1) / day_count
    computed["doy_sin"] = float(np.sin(annual_phase))
    computed["doy_cos"] = float(np.cos(annual_phase))
    for lag in (1, 3, 6, 12, 24):
        computed[f"wl_mean_lag_{lag}h"] = float(feature_builder._align_exact(
            feature_values["wl_mean"], locations, origins - pd.Timedelta(hours=lag)
        ).iloc[0])
    computed["rain_lag_1h"] = float(feature_builder._align_exact(
        feature_values["rain"], locations, origins - pd.Timedelta(hours=1)
    ).iloc[0])
    for window in (6, 24):
        computed[f"rain_sum_roll_{window}h"] = float(feature_builder._rolling_align(
            feature_values["rain"], locations, origins, window, "sum"
        ).iloc[0])
    discharge_values, _, discharge_dates = feature_builder._daily_discharge(frame)
    for days in (1, 7):
        value, _, _ = feature_builder._align_discharge_by_day(
            discharge_values, discharge_dates, locations, origins, days
        )
        computed[f"discharge_lag_{days}d"] = float(value.iloc[0])
    for source_name in ("temperature", "humidity", "pressure"):
        computed[f"{source_name}_lag_1h"] = float(feature_builder._align_exact(
            feature_values[source_name], locations, origins - pd.Timedelta(hours=1)
        ).iloc[0])
    tide_valid = feature_builder.tide_valid_mask(frame)
    tide_values = pd.to_numeric(frame["tide_height_m"], errors="coerce").where(tide_valid)
    tide_index = pd.MultiIndex.from_arrays(
        [frame["location_id"], frame["hour_start"]], names=["location_id", "time"]
    )
    tide_series = pd.Series(tide_values.to_numpy(), index=tide_index, name="tide_height_m")
    for lag in (1, 24):
        computed[f"tide_lag_{lag}h"] = float(feature_builder._align_exact(
            tide_series, locations, origins - pd.Timedelta(hours=lag)
        ).iloc[0])
    config = validation._frozen_preprocessing_config(Path(project_root).resolve())
    names = tuple(config.names("core", horizon))
    require(len(names) == 19, "Frozen Core manifest must contain exactly 19 predictors")
    values = np.asarray([computed[name] for name in names], dtype=float)
    metadata, _, _ = feature_builder._make_feature_metadata(include_tide=True)
    selected_metadata = {name: metadata[name] for name in names}
    sample = pd.DataFrame([dict(location_id=location_id, forecast_origin=origin,
        horizon_hours=horizon, feature_cutoff_time=cutoff,
        target_time=origin + pd.Timedelta(hours=horizon))])
    source_times = {}
    for name in names:
        if name.startswith(("hour_", "doy_")):
            continue
        if name.startswith("discharge_lag_"):
            days = int(name.rsplit("_", 1)[1][:-1])
            used = origin.normalize() - pd.Timedelta(days=days)
        elif "roll_" in name:
            used = cutoff
        else:
            lag = int(name.rsplit("_", 1)[1][:-1])
            used = origin - pd.Timedelta(hours=lag)
        source_times[name] = pd.Series([used])
    feature_builder.check_no_future_feature_leakage(sample, selected_metadata, source_times)
    return values, experiment["experiment_id"]


def _docker_predict(root: Path, checkpoint: Path, plan, request: InferenceInput) -> float:
    """One-cell, read-only model inference; no Gold or split data is mounted."""
    from ml.validation_v1 import docker_validation_runner as docker
    available = docker._windows_available_memory()
    require(available >= 4 * 1024**3, f"BLOCKED_RAM: {available // (1024**2)} MiB available; 4096 MiB required")
    daemon = int(docker._docker_value(["docker", "info", "--format", "{{.MemTotal}}"], subprocess.run))
    require(daemon >= 2 * 1024**3, "Docker daemon has less than 2 GiB")
    image = docker._docker_value(["docker", "image", "inspect", IMAGE_ID, "--format", "{{.Id}}"], subprocess.run)
    require(image == IMAGE_ID, "Pinned Training image missing/mismatched; no pull/build")
    state_binding = plan.body["states"][request.feature_set + "/" + str(request.horizon)]
    task = next(t for t in plan.body["tasks"] if t["id"] == f"{request.algorithm}__core__{request.horizon}")
    payload = json.dumps(dict(algorithm=request.algorithm, feature_set=request.feature_set,
        horizon=request.horizon, values=list(request.transformed_values),
        features=list(request.transformed_features), state_sha256=state_binding["sha256"],
        metadata_sha256=request.model_metadata_sha256), allow_nan=False, separators=(",", ":")).encode()
    with tempfile.TemporaryDirectory(prefix="tlcn-inference-projection-") as td:
        projection = Path(td)
        _make_projection(root, projection)
        mounts = [
            (projection / "ml", "/opt/project/ml"),
            (root / "ml/src", "/opt/project/ml/src"),
            (root / "ml/final_v1", "/opt/project/ml/final_v1"),
            (root / "ml/validation_v1", "/opt/project/ml/validation_v1"),
            (root / "ml/inference_v1", "/opt/project/ml/inference_v1"),
            (root / "ml/config", "/opt/project/ml/config"),
            (root / "ml/reports/feature_selection", "/opt/project/ml/reports/feature_selection"),
            (root / "ml/models/final_runs" / TRAINING_RUN_ID / "checkpoint.sqlite3",
             f"/opt/project/ml/models/final_runs/{TRAINING_RUN_ID}/checkpoint.sqlite3"),
            (root / "ml/models/final_runs" / TRAINING_RUN_ID / "models",
             f"/opt/project/ml/models/final_runs/{TRAINING_RUN_ID}/models"),
        ]
        code = (
            "import sys,os,platform,importlib.metadata as md; "
            "sys.path.insert(0,'/opt/project/ml/src'); import pyspark,train_models; "
            "runtime=train_models.library_versions('xgboost'); runtime['scipy']=md.version('scipy'); "
            "from ml.validation_v1.docker_validation_runner import verify_pinned_runtime; "
            "verify_pinned_runtime(runtime,python_executable=sys.executable,python_version=platform.python_version(),"
            "image_id=os.environ.get('TLCN_VALIDATION_IMAGE_ID'),pyspark_version=pyspark.__version__); "
            "from ml.inference_v1.worker import worker_main; raise SystemExit(worker_main())"
        )
        args = ["docker", "run", "-i", "--pull=never", "--rm", "--network=none", "--read-only",
            "--cpus=2", "--memory=2g", "--memory-swap=2g", "--hostname=localhost",
            "--workdir=/opt/project", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=256m",
            "--tmpfs", "/opt/project/ml:rw,nosuid,nodev,size=16m",
            "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "CUDA_VISIBLE_DEVICES=",
            "--env", "OMP_NUM_THREADS=2", "--env", "OPENBLAS_NUM_THREADS=2", "--env", "MKL_NUM_THREADS=2",
            "--env", "TLCN_VALIDATION_IMAGE_ID=" + IMAGE_ID,
            "--env", "TLCN_VALIDATION_HOST_PROJECT_ROOT=" + str(root.resolve())]
        if os.environ.get("TLCN_INFERENCE_RELOCATION") == "1":
            args.extend(("--env", "TLCN_INFERENCE_RELOCATION=1"))

        for source, target in mounts:
            args.extend(("--mount", f"type=bind,source={source.resolve(strict=True)},target={target},readonly"))
        args.extend(("--entrypoint", "/usr/bin/timeout", IMAGE_ID, "--signal=TERM", "--kill-after=30s",
                     "1800", "/opt/ml-venv/bin/python", "-B", "-u", "-c", code))
        result = subprocess.run(args, input=payload, capture_output=True, check=False, timeout=1860)
    if result.returncode != 0:
        raise ContractError("Pinned Docker inference failed: " + result.stderr.decode("utf-8", "replace")[-4000:])
    marker = b"TLCN_INFERENCE_RESULT:"
    lines = [line[len(marker):] for line in result.stdout.splitlines() if line.startswith(marker)]
    require(len(lines) == 1, "Docker worker did not return one inference result")
    response = json.loads(lines[0])
    require(response.get("task_id") == task["id"] and response.get("state_sha256") == state_binding["sha256"]
            and response.get("model_metadata_sha256") == request.model_metadata_sha256,
            "Docker inference result identity mismatch")
    value = float(response["prediction"])
    require(np.isfinite(value), "Model prediction is nonfinite")
    return value


def _make_projection(root: Path, projection: Path) -> None:
    """Create a minimal deny-by-absence project view for Docker mount targets."""
    ml = projection / "ml"
    for relative in (
        "src", "final_v1", "validation_v1", "inference_v1", "config",
        "reports/feature_selection", f"models/final_runs/{TRAINING_RUN_ID}/models",
    ):
        (ml / relative).mkdir(parents=True, exist_ok=True)
    (ml / f"models/final_runs/{TRAINING_RUN_ID}/checkpoint.sqlite3").touch()
    for relative in (
        "ml/config/tabular_protocol.yaml", "ml/config/experiment.yaml",
        "ml/reports/feature_selection/selected_features.yaml",
    ):
        source = root / relative
        target = ml / relative.removeprefix("ml/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Frozen Final V1 three-horizon Gold-Parquet inference")
    parser.add_argument("--location-id", required=True)
    parser.add_argument("--forecast-origin", required=True,
        help="Timezone-aware Asia/Ho_Chi_Minh hour; targets must remain in [2021-01-01, 2026-01-01)")
    parser.add_argument("--gold-parquet", default=os.environ.get("TLCN_GOLD_PARQUET"))
    args = parser.parse_args(argv)
    require(bool(args.gold_parquet), "Set TLCN_GOLD_PARQUET or pass --gold-parquet")
    engine = InferenceEngine(ParquetSource(args.gold_parquet))
    for prediction in engine.predict_all(location_id=args.location_id, forecast_origin=args.forecast_origin):
        print(json.dumps(prediction.__dict__, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

