"""Test-only feature generation using the reviewed ML V1 feature primitives.

This module never opens a source on import. ``load_authorized_test_features``
checks the process-bound Test grant before invoking the caller's Gold loader.
The feature builder below mirrors the orchestration in ``build_features`` but
uses an explicit Test target interval; the Validation-only entrypoint and its
guards remain untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence
import uuid

import numpy as np
import pandas as pd
import yaml

from ml.final_v1.policy import ContractError, HISTORICAL_ITEMS, digest
from ml.final_v1.cohort import BoundaryRow, membership_digest
from ml.validation_v1 import test_contract as access

# Match the established standalone import used by the Final preprocessing code.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ML_SRC = _PROJECT_ROOT / "ml" / "src"
if str(_ML_SRC) not in sys.path:
    sys.path.insert(0, str(_ML_SRC))

import build_features as feature_engine
if Path(feature_engine.__file__).resolve() != (_ML_SRC / "build_features.py").resolve():
    raise ImportError("Test adapter did not resolve the canonical ML V1 feature builder")
from build_features import (
    BUSINESS_TZ, DISCHARGE_LAGS_DAYS, EXPECTED_LOCATION, HORIZONS_HOURS,
    LAGS_HOURS, ROLLING_HOURS, _align_discharge_by_day, _align_exact,
    _daily_discharge, _make_feature_metadata, _rolling_align,
    _source_masked_series, _tide_provenance, _validate_generated_quality,
    check_no_future_feature_leakage, check_timestamp_alignment,
    declared_wind_direction_unit, prepare_gold_frame, quality_gate,
    tide_valid_mask, validate_implementation_config,
)


TEST_START = pd.Timestamp("2025-01-01 00:00:00", tz=BUSINESS_TZ)
TEST_END = pd.Timestamp("2026-01-01 00:00:00", tz=BUSINESS_TZ)
CORE_FEATURES_PATH = Path("ml/reports/feature_selection/selected_features.yaml")
CORE_FEATURES_SHA256 = dict(HISTORICAL_ITEMS)["feature_manifest_sha256"]
SAMPLE_COLUMNS = ["location_id", "forecast_origin", "horizon_hours",
                  "feature_cutoff_time", "target_time", "target_water_level",
                  "target_usable", "target_is_valid", "split", "experiment_id"]


@dataclass(frozen=True)
class TestFeatureEvidence:
    frame: pd.DataFrame
    source_roster: tuple[dict, ...]
    source_roster_sha256: str
    membership_sha256_by_horizon: dict[str, str]
    rows_by_horizon: dict[str, int]
    evaluated_membership_sha256_by_horizon: dict[str, str]
    evaluated_rows_by_horizon: dict[str, int]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def load_core_feature_order(project_root: Path = _PROJECT_ROOT) -> tuple[str, ...]:
    """Read and authenticate the frozen feature manifest, never split data."""
    root = Path(project_root).resolve(strict=True)
    path = root / CORE_FEATURES_PATH
    require(not path.is_symlink() and path.is_file(), "Frozen feature manifest is missing/unsafe")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == CORE_FEATURES_SHA256,
            "Frozen feature manifest checksum mismatch")
    payload = yaml.safe_load(raw)
    columns = payload.get("feature_sets", {}).get("core", {}).get("columns")
    require(type(columns) is list and bool(columns)
            and all(type(name) is str for name in columns)
            and len(columns) == len(set(columns)), "Frozen Core feature order is invalid")
    return tuple(columns)


def _build_samples(raw: pd.DataFrame, *, gold_contract: Mapping[str, Any],
                   experiment_config: Mapping[str, Any],
                   target_start: pd.Timestamp, target_end: pd.Timestamp,
                   location_id: str = EXPECTED_LOCATION,
                   horizons: Sequence[int] = HORIZONS_HOURS,
                   timestamp_mode: str = "utc_naive") -> pd.DataFrame:
    """Same candidate feature calculations as build_features, with explicit bounds.

    ``target_start``/``target_end`` are parameters only for synthetic parity
    tests. Production always enters through ``build_test_samples`` below, which
    pins them to the Test 2025 interval.
    """
    require(type(raw) is pd.DataFrame, "Gold loader must return a pandas DataFrame")
    require(horizons and all(type(h) is int and h in HORIZONS_HOURS for h in horizons)
            and len(set(horizons)) == len(horizons), "Invalid requested horizons")
    validate_implementation_config(experiment_config)
    start, end = pd.Timestamp(target_start), pd.Timestamp(target_end)
    if start.tzinfo is None:
        start = start.tz_localize(BUSINESS_TZ)
    else:
        start = start.tz_convert(BUSINESS_TZ)
    if end.tzinfo is None:
        end = end.tz_localize(BUSINESS_TZ)
    else:
        end = end.tz_convert(BUSINESS_TZ)
    require(start < end, "Invalid target interval")

    frame = prepare_gold_frame(raw, gold_contract, location_id=location_id,
                               timestamp_mode=timestamp_mode)
    require(frame["hour_start"].lt(end).all(),
            "Gold context contains post-target-interval timestamps")
    locations = frame["location_id"].reset_index(drop=True)
    times = frame["hour_start"].reset_index(drop=True)
    source_values, _ = _source_masked_series(frame, declared_wind_direction_unit())

    feature_data: dict[str, Any] = {
        "location_id": locations,
        "forecast_origin": times,
        "hour_sin": np.sin(2 * np.pi * times.dt.hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * times.dt.hour / 24.0),
        "dow_sin": np.sin(2 * np.pi * times.dt.day_of_week / 7.0),
        "dow_cos": np.cos(2 * np.pi * times.dt.day_of_week / 7.0),
    }
    day_count = np.where(times.dt.is_leap_year, 366.0, 365.0)
    annual_phase = 2 * np.pi * (times.dt.day_of_year - 1) / day_count
    feature_data["doy_sin"] = np.sin(annual_phase)
    feature_data["doy_cos"] = np.cos(annual_phase)

    lag_sources = (("wl_mean", "wl_mean"), ("wl_range", "wl_range"),
                   ("wl_completeness", "wl_completeness"),
                   ("wl_obs_count", "wl_obs_count"), ("rain", "rain"),
                   ("temperature", "temperature"), ("humidity", "humidity"),
                   ("pressure", "pressure"), ("wind_speed", "wind_speed"),
                   ("wind_sin", "wind_sin"), ("wind_cos", "wind_cos"))
    for lag in LAGS_HOURS:
        lookup_time = times - pd.Timedelta(hours=lag)
        for source_name, prefix in lag_sources:
            feature_data[f"{prefix}_lag_{lag}h"] = _align_exact(
                source_values[source_name], locations, lookup_time).to_numpy()

    rolling_definitions = {
        "wl_mean": ("wl_mean", ("mean", "std", "min", "max")),
        "rain": ("rain", ("sum", "max", "wet_hours")),
        "temperature": ("temperature", ("mean", "std", "min", "max")),
        "humidity": ("humidity", ("mean", "std", "min", "max")),
        "pressure": ("pressure", ("mean", "std", "min", "max")),
        "wind_speed": ("wind_speed", ("mean", "std", "min", "max")),
        "wind_sin": ("wind_sin", ("mean",)), "wind_cos": ("wind_cos", ("mean",)),
    }
    for source_name, (prefix, statistics) in rolling_definitions.items():
        for window in ROLLING_HOURS:
            for statistic in statistics:
                name = (f"{prefix}_{statistic}_roll_{window}h" if source_name == "rain"
                        else f"{prefix}_roll_{statistic}_{window}h")
                feature_data[name] = _rolling_align(source_values[source_name], locations,
                    times, window, statistic).to_numpy()

    discharge_values, _, discharge_dates = _daily_discharge(frame)
    for lag_days in DISCHARGE_LAGS_DAYS:
        name = f"discharge_lag_{lag_days}d"
        value, used_date, age = _align_discharge_by_day(
            discharge_values, discharge_dates, locations, times, lag_days)
        feature_data[name] = value.to_numpy()
        feature_data[f"{name}_source_date"] = used_date.to_numpy()
        feature_data[f"{name}_source_age_days"] = age.to_numpy()
    feature_data["discharge_delta_1d"] = (
        feature_data["discharge_lag_1d"] - feature_data["discharge_lag_2d"])

    tide_valid = tide_valid_mask(frame)
    tide_values = pd.to_numeric(frame["tide_height_m"], errors="coerce").where(tide_valid)
    provenance = _tide_provenance(frame, tide_valid)
    tide_index = pd.MultiIndex.from_arrays([locations, times], names=["location_id", "time"])
    tide_series = pd.Series(tide_values.to_numpy(), index=tide_index, name="tide_height_m")
    tide_columns: list[str] = []
    for lag in LAGS_HOURS:
        name = f"tide_lag_{lag}h"
        feature_data[name] = _align_exact(tide_series, locations,
            times - pd.Timedelta(hours=lag)).to_numpy()
        feature_data[f"{name}_provenance"] = [
            provenance.get((loc, t - pd.Timedelta(hours=lag))) for loc, t in zip(locations, times)]
        tide_columns.append(name)
    for window in ROLLING_HOURS:
        feature_data[f"tide_roll_{window}h_provenance"] = [
            [provenance[(loc, t - pd.Timedelta(hours=lag))]
             for lag in range(window, 0, -1)
             if (loc, t - pd.Timedelta(hours=lag)) in provenance]
            for loc, t in zip(locations, times)]
        for statistic in ("mean", "std", "min", "max"):
            name = f"tide_roll_{statistic}_{window}h"
            feature_data[name] = _rolling_align(tide_series, locations, times,
                                                window, statistic).to_numpy()
            tide_columns.append(name)

    origins = pd.DataFrame(feature_data)
    metadata, feature_columns, metadata_tide = _make_feature_metadata(True)
    require(set(tide_columns) == set(metadata_tide), "Tide feature metadata differs from builder")
    target_values, target_valid = build_features_quality_target(frame)
    target_index = pd.MultiIndex.from_arrays([locations, times], names=["location_id", "time"])
    target_series = pd.Series(target_values.to_numpy(), index=target_index,
                              name="target_water_level")
    target_usable = pd.Series(target_valid.to_numpy(), index=target_index,
                              name="target_usable")
    samples = pd.concat([origins.assign(horizon_hours=int(h)) for h in horizons], ignore_index=True)
    samples["target_time"] = samples["forecast_origin"] + pd.to_timedelta(
        samples["horizon_hours"], unit="h")
    target_key = pd.MultiIndex.from_arrays([samples["location_id"], samples["target_time"]],
                                           names=["location_id", "time"])
    samples["target_water_level"] = target_series.reindex(target_key).to_numpy()
    samples["target_usable"] = target_usable.reindex(target_key).fillna(False).to_numpy()
    samples["target_is_valid"] = samples["target_usable"] & samples["target_water_level"].notna()
    samples["split"] = "test"
    samples["experiment_id"] = experiment_config["experiment_id"]
    samples["feature_cutoff_time"] = samples["forecast_origin"] - pd.Timedelta(hours=1)
    samples = samples.loc[samples["target_time"].ge(start)
                          & samples["target_time"].lt(end)].reset_index(drop=True)
    for lag_days in DISCHARGE_LAGS_DAYS:
        date_col = f"discharge_lag_{lag_days}d_source_date"
        samples[date_col] = pd.to_datetime(samples[date_col], errors="coerce").dt.date
    check_timestamp_alignment(samples, horizons=horizons)
    check_no_future_feature_leakage(samples, metadata)
    _validate_generated_quality(frame, samples, True, tide_columns)
    samples.attrs.update(feature_metadata=metadata, feature_columns=feature_columns,
        tide_feature_columns=tide_columns, business_timezone=BUSINESS_TZ,
        experiment_id=experiment_config["experiment_id"], feature_sets_status="pending_selection",
        tide_available_at_status="not_verified; usable/recovered does not prove availability at origin",
        rolling_min_periods="full window; every hourly timestamp must be present and usable",
        discharge_availability_assumption=(
            "source_date < local_date(forecast_origin); unverified fallback assumption"))
    return samples


def build_features_quality_target(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Reuse the builder's exact target quality gate."""
    return quality_gate(frame["water_level_mean"], frame["water_level_usable"],
                        frame["water_level_quality_flag"], feature_engine.WATER_LEVEL_QUALITY)


def build_test_samples(raw: pd.DataFrame, *, gold_contract: Mapping[str, Any],
                       experiment_config: Mapping[str, Any],
                       core_feature_order: Sequence[str],
                       timestamp_mode: str = "utc_naive") -> pd.DataFrame:
    """Build all valid-candidate horizons for Test target year 2025 in memory."""
    intervals = experiment_config["splitting"]["intervals"]

    def local_bound(value):
        stamp = pd.Timestamp(value)
        return stamp.tz_localize(BUSINESS_TZ) if stamp.tzinfo is None else stamp.tz_convert(BUSINESS_TZ)

    require(local_bound(intervals["test"]["start_inclusive"]) == TEST_START
            and local_bound(intervals["test"]["end_exclusive"]) == TEST_END,
            "Test interval differs from the frozen 2025 target-time split")
    for split_name in ("train", "validation"):
        train_val_end = local_bound(intervals[split_name]["end_exclusive"])
        require(train_val_end <= TEST_START,
                "Test target interval overlaps a frozen Train/Validation interval")
    expected_core = load_core_feature_order()
    require(type(core_feature_order) in (list, tuple)
            and tuple(core_feature_order) == expected_core,
            "Core feature order differs from the frozen ML V1 manifest")
    samples = _build_samples(raw, gold_contract=gold_contract,
        experiment_config=experiment_config, target_start=TEST_START, target_end=TEST_END,
        horizons=HORIZONS_HOURS, timestamp_mode=timestamp_mode)
    target_time = pd.to_datetime(samples["target_time"])
    require((target_time >= TEST_START).all() and (target_time < TEST_END).all(),
            "Test adapter emitted a target outside calendar year 2025")
    require(samples["feature_cutoff_time"].eq(
        samples["forecast_origin"] - pd.Timedelta(hours=1)).all(),
        "Test feature cutoff differs from frozen t-1h rule")
    require(not set(core_feature_order) & set(SAMPLE_COLUMNS),
            "Core feature order includes sample/target metadata")
    require(set(core_feature_order) <= set(samples.columns),
            "Generated Test samples lack frozen Core features")
    output = samples[SAMPLE_COLUMNS + list(core_feature_order)].copy()
    # Match the already-validated Validation handoff representation: business
    # wall-clock timestamps without timezone metadata (no conversion/rounding).
    for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
        series = pd.to_datetime(output[name], errors="raise")
        if series.dt.tz is not None:
            series = series.dt.tz_localize(None)
        output[name] = series
    return output


def _membership_by_horizon(frame: pd.DataFrame) -> tuple[dict[str, str], dict[str, int]]:
    digests, counts = {}, {}
    for horizon in HORIZONS_HOURS:
        part = frame.loc[frame["horizon_hours"].eq(horizon)]
        require(not part.duplicated(["location_id", "forecast_origin", "horizon_hours"]).any(),
                "Duplicate Test sample keys")
        def wall(value):
            stamp = pd.Timestamp(value)
            return (stamp.tz_localize(None) if stamp.tzinfo is not None else stamp).to_pydatetime()
        rows = [BoundaryRow(location_id=row.location_id,
            forecast_origin=wall(row.forecast_origin),
            horizon_hours=int(row.horizon_hours),
            target_time=wall(row.target_time),
            feature_cutoff_time=wall(row.feature_cutoff_time),
            target_is_valid=bool(row.target_is_valid), target_usable=bool(row.target_usable),
            split="test", experiment_id=row.experiment_id)
            for row in part[SAMPLE_COLUMNS].itertuples(index=False)]
        counts[str(horizon)] = len(rows)
        require(counts[str(horizon)] > 0, f"No Test target rows for +{horizon}h")
        digests[str(horizon)] = membership_digest(rows)
    return digests, counts


def _evaluated_membership_by_horizon(frame: pd.DataFrame) -> tuple[dict[str, str], dict[str, int]]:
    digests, counts = {}, {}
    for horizon in HORIZONS_HOURS:
        part = frame.loc[frame["horizon_hours"].eq(horizon)
            & frame["target_is_valid"].fillna(False)
            & frame["target_usable"].fillna(False)
            & frame["target_water_level"].notna()]
        require(not part.duplicated(["location_id", "forecast_origin", "horizon_hours"]).any(),
                "Duplicate evaluated Test sample keys")
        rows = []
        for row in part[SAMPLE_COLUMNS].itertuples(index=False):
            def wall(value):
                stamp = pd.Timestamp(value)
                return (stamp.tz_localize(None) if stamp.tzinfo is not None else stamp).to_pydatetime()
            rows.append(BoundaryRow(location_id=row.location_id,
                forecast_origin=wall(row.forecast_origin), horizon_hours=int(row.horizon_hours),
                target_time=wall(row.target_time), feature_cutoff_time=wall(row.feature_cutoff_time),
                target_is_valid=bool(row.target_is_valid), target_usable=bool(row.target_usable),
                split="test", experiment_id=row.experiment_id))
        counts[str(horizon)] = len(rows)
        require(counts[str(horizon)] > 0,
                f"No valid target rows available for +{horizon}h")
        digests[str(horizon)] = membership_digest(rows)
    return digests, counts


def load_authorized_test_features(*, grant: Any, contract_payload: dict,
                                  source_scope_sha256: str,
                                  gold_loader: Callable[[], tuple[pd.DataFrame, Sequence[dict]]],
                                  gold_contract: Mapping[str, Any],
                                  experiment_config: Mapping[str, Any],
                                  core_feature_order: Sequence[str]) -> TestFeatureEvidence:
    """Call Gold I/O only after checking the run-scoped, process-bound grant.

    ``gold_loader`` returns an in-memory Gold frame and a source roster whose
    entries are ``{path, sha256, size_bytes}``. The loader itself is invoked
    strictly after the access guard.
    """
    access.require_test_access_grant(grant, run_id=contract_payload.get("test_run_id"),
        selection_sha256=contract_payload.get("selection_manifest_sha256"),
        source_roster_sha256=source_scope_sha256)
    raw, roster = gold_loader()
    require(type(raw) is pd.DataFrame and type(roster) in (list, tuple) and roster,
            "Authorized Gold loader returned invalid data/roster")
    normalized = []
    seen = set()
    for item in roster:
        require(type(item) is dict and set(item) == {"path", "sha256", "size_bytes"},
                "Invalid Gold source roster entry")
        require(type(item["path"]) is str and "\\" not in item["path"]
                and ":" not in item["path"], "Gold roster path must use project-relative POSIX form")
        relative = Path(item["path"])
        require(not relative.is_absolute() and ".." not in relative.parts
                and relative.as_posix() == item["path"] and relative.suffix == ".parquet",
                "Gold roster path must be project-relative")
        unresolved = _PROJECT_ROOT / relative
        require(not unresolved.is_symlink(), "Linked Gold source is forbidden")
        path = unresolved.resolve(strict=True)
        gold_root = (_PROJECT_ROOT / access.TEST_SOURCE_ROOT).resolve(strict=True)
        require(path.is_relative_to(gold_root) and not path.is_symlink(),
                "Gold roster path escaped the authenticated Gold namespace")
        require(path.is_file() and path not in seen, "Missing/duplicate Gold roster file")
        seen.add(path)
        raw_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        require(raw_hash == item["sha256"] and path.stat().st_size == item["size_bytes"],
                "Gold source changed after roster creation")
        normalized.append({"path": relative.as_posix(), "sha256": raw_hash,
                           "size_bytes": item["size_bytes"]})
    normalized.sort(key=lambda row: row["path"])
    source_sha = digest(normalized)
    samples = build_test_samples(raw, gold_contract=gold_contract,
        experiment_config=experiment_config, core_feature_order=core_feature_order)
    memberships, counts = _membership_by_horizon(samples)
    evaluated_memberships, evaluated_counts = _evaluated_membership_by_horizon(samples)
    return TestFeatureEvidence(samples, tuple(normalized), source_sha, memberships, counts,
                               evaluated_memberships, evaluated_counts)


def gold_source_loader(project_root: Path = _PROJECT_ROOT, *, grant: Any,
                       test_run_id: str, selection_sha256: str,
                       source_scope_sha256: str) -> tuple[pd.DataFrame, list[dict]]:
    """Read authorized Gold row groups and select Test context by actual timestamps.

    This function must only be called by ``load_authorized_test_features``'s
    callback, after the process-bound local Test grant has been checked. It
    does not use the development-only ``read_gold_parquet`` API, whose guard
    intentionally rejects Test. Optional row-group statistics are not assumed;
    decoded timestamps are checked against the exact context interval.
    """
    access.require_test_access_grant(grant, run_id=test_run_id,
        selection_sha256=selection_sha256,
        source_roster_sha256=source_scope_sha256)
    import pyarrow.parquet as pq

    root = Path(project_root).resolve(strict=True)
    gold_root = root / access.TEST_SOURCE_ROOT
    require(not gold_root.is_symlink() and gold_root.is_dir(),
            "Authorized Gold source root is missing or unsafe")
    experiment, _gold_contract = feature_engine.load_configuration(root)
    intervals = experiment["splitting"]["intervals"]
    target_start = pd.Timestamp(intervals["test"]["start_inclusive"]).tz_convert(BUSINESS_TZ)
    target_end = pd.Timestamp(intervals["test"]["end_exclusive"]).tz_convert(BUSINESS_TZ)
    earliest_origin = min(target_start - pd.Timedelta(hours=h) for h in HORIZONS_HOURS)
    max_rolling = max(ROLLING_HOURS)
    max_daily = max(DISCHARGE_LAGS_DAYS)
    source_start = min(earliest_origin - pd.Timedelta(hours=max_rolling),
                       earliest_origin.normalize() - pd.Timedelta(days=max_daily + 1))

    files = sorted(gold_root.rglob("*.parquet"))
    require(bool(files), "No Gold Parquet sources are available after Test approval")
    selected_frames = []
    roster = []
    for path in files:
        require(path.is_file() and not path.is_symlink(),
                "Gold source contains a missing or linked Parquet file")
        source_sha_before = _sha256_path(path)
        parquet = pq.ParquetFile(path)
        index = parquet.schema_arrow.get_field_index("hour_start")
        require(index >= 0, "Gold Parquet is missing hour_start")
        file_frames = []
        for group_index in range(parquet.num_row_groups):
            group = parquet.metadata.row_group(group_index)
            if not group.num_rows:
                continue
            # Statistics are optional. This loader runs only after the
            # process-bound Test grant; validate decoded timestamps directly.
            frame = parquet.read_row_group(group_index).to_pandas()
            require("hour_start" in frame, "Gold Parquet is missing hour_start values")
            time = pd.to_datetime(frame["hour_start"], errors="raise")
            if time.dt.tz is None:
                time_local = time.dt.tz_localize("UTC").dt.tz_convert(BUSINESS_TZ)
            else:
                time_local = time.dt.tz_convert(BUSINESS_TZ)
            allowed = (time_local >= source_start) & (time_local < target_end)
            if bool(allowed.any()):
                selected = frame.loc[allowed].copy().reset_index(drop=True)
                selected["hour_start"] = time_local.loc[allowed].reset_index(drop=True)
                file_frames.append(selected)
        parquet.close()
        selected_frames.extend(file_frames)
        source_sha_after = _sha256_path(path)
        require(source_sha_before == source_sha_after,
                "Gold source changed while authorized rows were being read")
        roster.append({"path": path.relative_to(root).as_posix(),
                       "sha256": source_sha_after, "size_bytes": path.stat().st_size})
    require(bool(selected_frames), "No Gold row groups overlap the required Test context")
    columns = set(selected_frames[0].columns)
    require(all(set(frame.columns) == columns for frame in selected_frames),
            "Gold source Parquet schemas differ")
    raw = pd.concat(selected_frames, ignore_index=True)
    require(not raw.duplicated(["location_id", "hour_start"]).any(),
            "Gold Test context has duplicate location/hour keys")
    time_local = pd.DatetimeIndex(raw["hour_start"])
    require((time_local >= source_start).all() and (time_local < target_end).all(),
            "Gold source filter produced rows outside authorized Test context")
    require(len(raw) > 0, "Gold context is empty after the authorized time filter")
    return raw, roster


def _sha256_path(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _membership_for_horizon(frame: pd.DataFrame, horizon: int) -> tuple[str, int]:
    part = frame.loc[frame["horizon_hours"].eq(horizon)]
    require(not part.duplicated(["location_id", "forecast_origin", "horizon_hours"]).any(),
            f"Duplicate Test sample keys for +{horizon}h")

    def wall(value):
        stamp = pd.Timestamp(value)
        return (stamp.tz_localize(None) if stamp.tzinfo is not None else stamp).to_pydatetime()

    rows = [BoundaryRow(location_id=row.location_id,
        forecast_origin=wall(row.forecast_origin), horizon_hours=int(row.horizon_hours),
        target_time=wall(row.target_time), feature_cutoff_time=wall(row.feature_cutoff_time),
        target_is_valid=bool(row.target_is_valid), target_usable=bool(row.target_usable),
        split="test", experiment_id=row.experiment_id)
        for row in part[SAMPLE_COLUMNS].itertuples(index=False)]
    return membership_digest(rows), len(rows)


TEST_DATASET_SCHEMA = "tlcn.final_test_dataset"
TEST_DATASET_VERSION = 1


def materialize_test_dataset(*, evidence: TestFeatureEvidence, namespace: Path,
                             test_run_id: str, selection_sha256: str,
                             approval_scope_sha256: str, grant: Any,
                             contract_payload: dict) -> dict:
    """Publish three authorized Test horizons atomically, without overwrite.

    The run namespace and irreversible source-start marker must already exist.
    A failed staging directory is retained as evidence and is never auto-cleaned.
    """
    require(type(evidence) is TestFeatureEvidence, "Invalid authorized Test feature evidence")
    require(test_run_id == access.NEW_TEST_RUN_ID,
            "Test materialization is allowed only for the designated fresh run")
    require(len(selection_sha256) == 64 and len(approval_scope_sha256) == 64,
            "Test materialization scope digest is invalid")
    access.require_test_access_grant(grant, run_id=test_run_id,
        selection_sha256=selection_sha256,
        source_roster_sha256=approval_scope_sha256)
    access.validate_contract_payload(contract_payload)
    source_contract = contract_payload["test_source"]
    require(contract_payload.get("test_run_id") == test_run_id
            and contract_payload.get("selection_manifest_sha256") == selection_sha256
            and contract_payload.get("split") == "test"
            and contract_payload.get("target_year") == 2025
            and source_contract.get("roster_sha256") == evidence.source_roster_sha256
            and source_contract.get("membership_sha256_by_horizon") == evidence.membership_sha256_by_horizon
            and source_contract.get("rows_by_horizon") == evidence.rows_by_horizon,
            "Materialization evidence does not match the authorized Test contract")
    require(evidence.source_roster_sha256 == digest(list(evidence.source_roster))
            and source_contract.get("source_manifest_sha256") == evidence.source_roster_sha256,
            "Materialization source roster checksum mismatch")
    namespace = Path(namespace).resolve(strict=True)
    require(namespace.is_dir() and not namespace.is_symlink(),
            "Approved Test run namespace is missing or unsafe")
    destination = namespace / "test_dataset"
    require(not os.path.lexists(destination), "Test dataset destination already exists")
    stage = Path(tempfile.mkdtemp(prefix=".test_dataset.staging-", dir=namespace))
    horizons: dict[str, dict] = {}
    for horizon in HORIZONS_HOURS:
        part = evidence.frame.loc[evidence.frame["horizon_hours"].eq(horizon)].reset_index(drop=True)
        require(len(part) == evidence.rows_by_horizon[str(horizon)] and len(part) > 0,
                f"Test materialization row count mismatch for +{horizon}h")
        membership, count = _membership_for_horizon(part, horizon)
        require(count == len(part)
                and membership == evidence.membership_sha256_by_horizon[str(horizon)],
                f"Test materialization membership mismatch for +{horizon}h")
        target_dir = stage / f"horizon_{horizon}h"
        target_dir.mkdir(parents=True, exist_ok=False)
        parquet_path = target_dir / "content.parquet"
        part.to_parquet(parquet_path, index=False, engine="pyarrow")
        readback = pd.read_parquet(parquet_path, engine="pyarrow")
        require(list(readback.columns) == list(part.columns) and len(readback) == len(part),
                f"Test Parquet read-back schema/count mismatch for +{horizon}h")
        pd.testing.assert_frame_equal(part, readback, check_dtype=False, check_exact=True)
        readback_membership, readback_count = _membership_for_horizon(readback, horizon)
        require(readback_count == len(part) and readback_membership == membership,
                f"Test Parquet read-back membership mismatch for +{horizon}h")
        horizons[str(horizon)] = {
            "path": f"horizon_{horizon}h/content.parquet",
            "rows": len(part), "columns": list(part.columns),
            "content_sha256": _sha256_path(parquet_path),
            "membership_sha256": membership,
        }
    payload = {
        "schema_name": TEST_DATASET_SCHEMA, "schema_version": TEST_DATASET_VERSION,
        "status": "MATERIALIZED_READBACK_VERIFIED",
        "test_run_id": test_run_id, "split": "test", "target_year": 2025,
        "previous_test_run_id": access.PREVIOUS_TEST_RUN_ID,
        "previous_test_run_status": access.PREVIOUS_TEST_RUN_STATUS,
        "selection_manifest_sha256": selection_sha256,
        "approval_scope_sha256": approval_scope_sha256,
        "source_roster": list(evidence.source_roster),
        "source_roster_sha256": evidence.source_roster_sha256,
        "horizons": horizons,
    }
    envelope = {"payload": payload, "sha256": digest(payload)}
    raw = json.dumps(envelope, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True, allow_nan=False).encode("utf-8")
    with (stage / "test_dataset_manifest.json").open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    # Same-volume directory rename is the publication boundary; no replace.
    os.rename(stage, destination)
    return {**payload, "manifest_sha256": envelope["sha256"],
            "manifest_path": destination / "test_dataset_manifest.json"}


def load_materialized_test_dataset(*, namespace: Path, test_run_id: str,
                                   selection_sha256: str,
                                   approval_scope_sha256: str, grant: Any,
                                   contract_payload: dict) -> tuple[pd.DataFrame, dict]:
    """Verify the published manifest, payload hashes, membership and time scope."""
    require(test_run_id == access.NEW_TEST_RUN_ID,
            "Unsupported materialized Test run ID")
    access.require_test_access_grant(grant, run_id=test_run_id,
        selection_sha256=selection_sha256,
        source_roster_sha256=approval_scope_sha256)
    access.validate_contract_payload(contract_payload)
    require(contract_payload.get("test_run_id") == test_run_id
            and contract_payload.get("selection_manifest_sha256") == selection_sha256,
            "Materialized Test read scope mismatch")
    namespace = Path(namespace).resolve(strict=True)
    root = namespace / "test_dataset"
    require(root.is_dir() and not root.is_symlink(), "Materialized Test dataset is missing/unsafe")
    manifest_path = root / "test_dataset_manifest.json"
    require(manifest_path.is_file() and not manifest_path.is_symlink(),
            "Materialized Test manifest is missing/unsafe")
    envelope = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(type(envelope) is dict and type(envelope.get("payload")) is dict
            and envelope.get("sha256") == digest(envelope["payload"]),
            "Materialized Test manifest checksum mismatch")
    payload = envelope["payload"]
    require(payload.get("schema_name") == TEST_DATASET_SCHEMA
            and payload.get("schema_version") == TEST_DATASET_VERSION
            and payload.get("status") == "MATERIALIZED_READBACK_VERIFIED"
            and payload.get("test_run_id") == test_run_id
            and payload.get("split") == "test" and payload.get("target_year") == 2025
            and payload.get("previous_test_run_id") == access.PREVIOUS_TEST_RUN_ID
            and payload.get("previous_test_run_status") == access.PREVIOUS_TEST_RUN_STATUS
            and payload.get("selection_manifest_sha256") == selection_sha256
            and payload.get("approval_scope_sha256") == approval_scope_sha256
            and set(payload.get("horizons", {})) == {"1", "3", "6"},
            "Materialized Test manifest scope mismatch")
    frames = []
    for horizon in HORIZONS_HOURS:
        record = payload["horizons"][str(horizon)]
        path = root / record["path"]
        require(not path.is_symlink() and path.resolve(strict=True).is_relative_to(root.resolve(strict=True))
                and path.is_file(), "Materialized Test Parquet path is missing/unsafe")
        require(_sha256_path(path) == record.get("content_sha256"),
                f"Materialized Test content checksum mismatch for +{horizon}h")
        frame = pd.read_parquet(path, engine="pyarrow")
        require(list(frame.columns) == record.get("columns") and len(frame) == record.get("rows"),
                f"Materialized Test schema/count mismatch for +{horizon}h")
        target = pd.to_datetime(frame["target_time"])
        require(frame["horizon_hours"].eq(horizon).all()
                and frame["split"].eq("test").all()
                and (target >= TEST_START.tz_localize(None)).all()
                and (target < TEST_END.tz_localize(None)).all(),
                f"Materialized Test time/split mismatch for +{horizon}h")
        membership, count = _membership_for_horizon(frame, horizon)
        require(count == len(frame) and membership == record.get("membership_sha256"),
                f"Materialized Test membership mismatch for +{horizon}h")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), payload
