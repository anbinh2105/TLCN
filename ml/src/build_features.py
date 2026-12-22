"""Build TLCN ML V1 feature samples in memory (no output files are written).

The module deliberately separates:
* one-time timestamp normalization;
* quality gating;
* exact timestamp alignment for lags, rolling windows and targets;
* leakage/alignment validation.

Synthetic DataFrames can be passed directly to ``build_features``. Parquet
entrypoints require physically isolated development row groups; the mixed Gold
audit exception does not apply here. Nothing writes datasets or artifacts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


LAGS_HOURS = (1, 2, 3, 6, 12, 24, 48, 72)
ROLLING_HOURS = (3, 6, 12, 24)
DISCHARGE_LAGS_DAYS = (1, 2, 3, 7)
HORIZONS_HOURS = (1, 3, 6)
BUSINESS_TZ = "Asia/Ho_Chi_Minh"
EXPECTED_LOCATION = "CAN_THO_URBAN_CENTER"

WATER_LEVEL_QUALITY: set[str] | None = None
OBSERVED_QUALITY = {"OBSERVED"}
TIDE_QUALITY = {"OBSERVED", "RECOVERED"}
EXPERIMENT_ID = "ml_v1_tide_2021_2025"


def find_project_root(start: str | Path | None = None) -> Path:
    """Find the repository root from cwd or this file's location."""
    starts = [Path(start or Path.cwd()).resolve(), Path(__file__).resolve()]
    for initial in starts:
        for candidate in (initial, *initial.parents):
            if (
                (candidate / "ml/config/experiment.yaml").is_file()
                and (candidate / "config/gold_hourly_hydrology_contract.yaml").is_file()
            ):
                return candidate
    raise FileNotFoundError("Could not locate the TLCN repository root")


def load_configuration(
    project_root: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load experiment and Gold time contracts; this function is read-only."""
    root = Path(project_root).resolve() if project_root else find_project_root()
    with (root / "ml/config/experiment.yaml").open(encoding="utf-8-sig") as f:
        experiment = yaml.safe_load(f)
    with (root / "config/gold_hourly_hydrology_contract.yaml").open(
        encoding="utf-8-sig"
    ) as f:
        gold_contract = yaml.safe_load(f)
    return experiment, gold_contract


def declared_wind_direction_unit(project_root: str | Path | None = None) -> str | None:
    """Read the documented wind-direction unit; return None if unavailable."""
    try:
        root = Path(project_root).resolve() if project_root else find_project_root()
        with (root / "contracts/ml_hourly/data_contract.yaml").open(
            encoding="utf-8-sig"
        ) as f:
            contract = yaml.safe_load(f)
        unit = contract.get("units", {}).get("wind_direction")
        return str(unit).strip().lower() if unit else None
    except (FileNotFoundError, AttributeError, TypeError):
        return None


def required_gold_columns() -> set[str]:
    """Return source columns needed for the current candidate specification."""
    return {
        "hour_start", "location_id",
        "water_level_mean", "water_level_min", "water_level_max",
        "water_level_completeness", "water_level_obs_count",
        "water_level_quality_flag", "water_level_usable",
        "rainfall_mm", "rainfall_quality_flag", "rainfall_usable",
        "discharge_m3s", "discharge_quality_flag", "discharge_source_date",
        "discharge_source_temporal_grain", "discharge_alignment_method",
        "discharge_is_hourly_observation", "discharge_usable",
        "temperature_c", "humidity_pct", "pressure_hpa", "wind_speed",
        "wind_direction", "weather_quality_flag", "weather_usable",
        "tide_height_m", "tide_quality_flag", "tide_is_recovered",
        "tide_usable", "tide_present", "tide_recovery_method",
    }


def development_interval(experiment: Mapping[str, Any], scope: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Only development target intervals; never infer an interval from origins."""
    scopes = {"train": ("train",), "validation": ("validation",),
              "train-validation": ("train", "validation")}
    if scope not in scopes:
        raise PermissionError("Feature development permits Train/Validation only; Test is prohibited")
    intervals = experiment["splitting"]["intervals"]
    start = pd.Timestamp(intervals[scopes[scope][0]]["start_inclusive"])
    end = pd.Timestamp(intervals[scopes[scope][-1]]["end_exclusive"])
    if start.tzinfo is None or end.tzinfo is None or start >= end or end > pd.Timestamp(intervals["test"]["start_inclusive"]):
        raise PermissionError("Unsafe development interval")
    return start.tz_convert(BUSINESS_TZ), end.tz_convert(BUSINESS_TZ)


def candidate_source_window(experiment: Mapping[str, Any], scope: str = "train-validation") -> dict[str, Any]:
    """Derive source context from actual candidates and target/origin arithmetic.

    A daily D-day lag needs midnight of origin.date()-D, including that day's
    expanded copies for consistency checks. A constant 198h is not the rule.
    """
    validate_implementation_config(experiment)
    start, end = development_interval(experiment, scope)
    if start < pd.Timestamp("2021-01-01", tz=BUSINESS_TZ) or end > pd.Timestamp("2025-01-01", tz=BUSINESS_TZ):
        raise PermissionError("ML V1 candidate targets must remain within 2021-2024")
    definitions, _, _ = _make_feature_metadata()
    hourly_offsets, rolling_offsets, daily_lags = [], [], []
    for definition in definitions.values():
        if definition["known_at_origin"]:
            continue
        offset = definition["latest_source_offset_hours"]
        if offset is None or offset > -1:
            raise ValueError("Candidate definition violates the observation cutoff")
        if "source_date_lag_days" in definition:
            daily_lags.append(int(definition["source_date_lag_days"]))
        elif "full_window_hours" in definition:
            rolling_offsets.append(-int(offset) + int(definition["full_window_hours"]) - 1)
        elif definition["group"] != "discharge":
            hourly_offsets.append(-int(offset))
    max_lag, max_rolling, max_day = max(hourly_offsets, default=0), max(rolling_offsets, default=0), max(daily_lags, default=0)
    horizons = tuple(int(h) for h in experiment["problem"]["horizons_hours"])
    earliest_origin = start - pd.Timedelta(hours=max(horizons))
    candidates = [earliest_origin - pd.Timedelta(hours=max(max_lag, max_rolling))]
    if max_day:
        candidates.append(earliest_origin.normalize() - pd.Timedelta(days=max_day))
    source_start = min(candidates)
    return {"target_start": start, "target_end_exclusive": end,
            "source_start": source_start, "source_end_exclusive": end,
            "earliest_origin": earliest_origin, "max_hourly_lag_hours": max_lag,
            "max_rolling_lookback_hours": max_rolling, "max_discharge_lag_days": max_day,
            "max_daily_lookback_at_hourly_origin_hours": 24 * max_day + 23 if max_day else 0,
            "max_source_age_relative_to_target_hours": max(max_lag, max_rolling, 24 * max_day + 23 if max_day else 0) + max(horizons),
            "context_hours_before_target_start": int((start - source_start) / pd.Timedelta(hours=1)),
            "horizons_hours": list(horizons)}


def development_parquet_plan(source: str | Path, experiment: Mapping[str, Any],
                             scope: str = "train-validation") -> list[tuple[Path, list[int]]]:
    """Footer-only permission check BEFORE any reader decodes source values.

    The Gold-audit mixed-row-group exception does not apply here. Unknown or
    mixed row groups fail closed. UTC-naive is the verified handoff convention.
    """
    import pyarrow.parquet as pq
    window = candidate_source_window(experiment, scope)
    lower, end = window["source_start"], window["source_end_exclusive"]
    path = Path(source)
    files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    if not files or any(not p.is_file() or p.is_symlink() for p in files):
        raise PermissionError("Missing/unsupported source Parquet")
    plan = []
    for p in files:
        indices = []
        with pq.ParquetFile(p) as parquet:
            index = parquet.schema_arrow.get_field_index("hour_start")
            if index < 0:
                raise PermissionError("Missing hour_start schema")
            for i in range(parquet.num_row_groups):
                group = parquet.metadata.row_group(i)
                if not group.num_rows:
                    continue
                stats = group.column(index).statistics
                if stats is None or not stats.has_min_max or stats.null_count != 0:
                    raise PermissionError("Feature source scan denied: unknown row-group timestamps; audit exception is not transferable")
                bounds = pd.DatetimeIndex([stats.min, stats.max])
                local = bounds.tz_localize("UTC").tz_convert(BUSINESS_TZ) if bounds.tz is None else bounds.tz_convert(BUSINESS_TZ)
                if local[-1] < lower or local[0] >= end:
                    continue
                if local[0] < lower or local[-1] >= end:
                    raise PermissionError("Feature source scan denied: mixed permitted/Test or history interval")
                indices.append(i)
        if indices:
            plan.append((p, indices))
    if not plan:
        raise PermissionError("No physically isolated development source available")
    return plan


def read_gold_parquet(
    data_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    scope: str = "train-validation",
) -> pd.DataFrame:
    """Read the TV1 Gold Parquet files without changing or writing any data."""
    root = Path(project_root).resolve() if project_root else find_project_root()
    source = Path(data_dir) if data_dir else root / "ml/data/gold/ml_hourly_parquet"
    import pyarrow.parquet as pq
    experiment, _ = load_configuration(root)
    plan = development_parquet_plan(source, experiment, scope)
    files = [p for p, _ in plan]
    frames = [pq.ParquetFile(p).read_row_groups(groups).to_pandas() for p, groups in plan]
    columns = set(frames[0].columns)
    for path, frame in zip(files[1:], frames[1:]):
        if set(frame.columns) != columns:
            raise ValueError(f"Parquet schema differs in {path}")
    result = pd.concat(frames, ignore_index=True)
    missing = required_gold_columns() - set(result.columns)
    if missing:
        raise ValueError(f"Gold Parquet is missing required columns: {sorted(missing)}")
    return result


def _contract_bounds(gold_contract: Mapping[str, Any]) -> tuple[pd.Timestamp, pd.Timestamp]:
    time_cfg = gold_contract["time"]
    contract_tz = time_cfg.get("timezone")
    if contract_tz != BUSINESS_TZ:
        raise ValueError(
            f"Gold contract timezone {contract_tz!r} does not match implementation "
            f"timezone {BUSINESS_TZ!r}"
        )
    start = pd.Timestamp(time_cfg["start"])
    end = pd.Timestamp(time_cfg["end"])
    return start.tz_localize(BUSINESS_TZ), end.tz_localize(BUSINESS_TZ)


def normalize_hour_start_once(
    hour_start: pd.Series,
    gold_contract: Mapping[str, Any],
    timestamp_mode: str | None = None,
) -> pd.Series:
    """Apply Notebook 01's contract-matching interpretation exactly once.

    Without an explicit mode, naive INT96 values are tested as UTC-instants and as local wall times. One
    candidate must match both Gold contract endpoints. Already-aware local
    timestamps are preserved without another shift; timestamps with a
    different explicit timezone are converted once to business time.
    """
    values = pd.to_datetime(hour_start, errors="coerce")
    if values.isna().any():
        raise ValueError("hour_start contains null or unparseable timestamps")
    start, end = _contract_bounds(gold_contract)

    if isinstance(values.dtype, pd.DatetimeTZDtype):
        if str(values.dt.tz) == BUSINESS_TZ:
            normalized = values.copy()
        else:
            normalized = values.dt.tz_convert(BUSINESS_TZ)
    elif timestamp_mode is not None:
        if timestamp_mode not in ("utc_naive", "local_naive"):
            raise ValueError("Unknown timestamp interpretation")
        normalized = values.dt.tz_localize("UTC" if timestamp_mode == "utc_naive" else BUSINESS_TZ).dt.tz_convert(BUSINESS_TZ)
    else:
        utc_interpretation = values.dt.tz_localize("UTC").dt.tz_convert(BUSINESS_TZ)
        local_interpretation = values.dt.tz_localize(BUSINESS_TZ)
        utc_matches = utc_interpretation.min() == start and utc_interpretation.max() == end
        local_matches = local_interpretation.min() == start and local_interpretation.max() == end
        if utc_matches == local_matches:
            raise ValueError(
                "Naive hour_start does not uniquely match the Gold contract endpoints; "
                "refusing to guess a timezone interpretation."
            )
        normalized = utc_interpretation if utc_matches else local_interpretation

    if str(normalized.dt.tz) != BUSINESS_TZ:
        raise ValueError(f"Timestamp normalization did not produce {BUSINESS_TZ}")
    return normalized


def prepare_gold_frame(
    raw: pd.DataFrame,
    gold_contract: Mapping[str, Any],
    location_id: str | None = EXPECTED_LOCATION,
    timestamp_mode: str | None = None,
) -> pd.DataFrame:
    """Validate key/timeline, normalize timestamp once, and optionally select location."""
    missing = required_gold_columns() - set(raw.columns)
    if missing:
        raise ValueError(f"Gold input is missing required columns: {sorted(missing)}")
    frame = raw.copy()
    frame["hour_start"] = normalize_hour_start_once(frame["hour_start"], gold_contract, timestamp_mode)
    if location_id is not None:
        frame = frame.loc[frame["location_id"].eq(location_id)].copy()
        if frame.empty:
            raise ValueError(f"No rows for configured location_id={location_id}")
    if frame[["location_id", "hour_start"]].isna().any().any():
        raise ValueError("Null location_id/hour_start keys are not allowed")
    if frame.duplicated(["location_id", "hour_start"]).any():
        raise ValueError("Duplicate (location_id, hour_start) keys in Gold input")
    frame = frame.sort_values(["location_id", "hour_start"]).reset_index(drop=True)
    minute = frame["hour_start"].dt.minute
    second = frame["hour_start"].dt.second
    microsecond = frame["hour_start"].dt.microsecond
    nanosecond = frame["hour_start"].dt.nanosecond
    if minute.ne(0).any() or second.ne(0).any() or microsecond.ne(0).any() or nanosecond.ne(0).any():
        raise ValueError("Gold hour_start values must be aligned to the hour")
    return frame


def _boolean_true(series: pd.Series) -> pd.Series:
    """Strict nullable-boolean gate; null and non-true values fail closed."""
    return series.eq(True).fillna(False)


def quality_gate(
    values: pd.Series,
    usable: pd.Series,
    quality_flag: pd.Series | None = None,
    accepted_flags: set[str] | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Mask unusable/null values and return (masked values, validity mask)."""
    values = pd.to_numeric(values, errors="coerce")
    valid = _boolean_true(usable) & np.isfinite(values)
    if accepted_flags is not None:
        if quality_flag is None:
            raise ValueError("quality_flag is required when accepted_flags is set")
        valid &= quality_flag.isin(accepted_flags).fillna(False)
    masked = values.where(valid)
    validate_quality_gates(masked, valid, "quality-gated value")
    return masked, valid


def validate_quality_gates(values: pd.Series, valid_mask: pd.Series, name: str) -> None:
    """Assert that a value rejected by its quality gate is represented as null."""
    invalid_non_null = (~valid_mask) & values.notna()
    if invalid_non_null.any():
        raise AssertionError(f"{name} has non-null values despite a failed quality gate")


def _make_series(
    frame: pd.DataFrame,
    value_column: str,
    usable_column: str,
    quality_column: str,
    accepted_flags: set[str],
) -> tuple[pd.Series, pd.Series]:
    values, valid = quality_gate(
        frame[value_column], frame[usable_column], frame[quality_column], accepted_flags
    )
    index = pd.MultiIndex.from_arrays(
        [frame["location_id"], frame["hour_start"]], names=["location_id", "time"]
    )
    return pd.Series(values.to_numpy(), index=index, name=value_column), pd.Series(
        valid.to_numpy(), index=index, name=f"{value_column}_valid"
    )


def _align_exact(
    source: pd.Series,
    locations: pd.Series,
    source_times: pd.Series,
) -> pd.Series:
    """Align a MultiIndex source series by exact (location, timestamp) keys."""
    keys = pd.MultiIndex.from_arrays(
        [locations.to_numpy(), source_times.to_numpy()], names=["location_id", "time"]
    )
    result = source.reindex(keys)
    result.index = locations.index
    return result


def check_timestamp_alignment(
    samples: pd.DataFrame,
    horizons: Sequence[int] | None = None,
) -> None:
    """Validate sample key uniqueness and exact target timestamp arithmetic."""
    required = {"location_id", "forecast_origin", "horizon_hours", "target_time"}
    missing = required - set(samples.columns)
    if missing:
        raise ValueError(f"Cannot check sample alignment; missing columns: {sorted(missing)}")
    if samples.duplicated(["location_id", "forecast_origin", "horizon_hours"]).any():
        raise AssertionError("Duplicate sample key (location_id, forecast_origin, horizon_hours)")
    expected = samples["forecast_origin"] + pd.to_timedelta(
        samples["horizon_hours"], unit="h"
    )
    mismatch = samples["target_time"].notna() & samples["target_time"].ne(expected)
    if mismatch.any():
        raise AssertionError("target_time does not equal forecast_origin + horizon")
    if horizons is not None and not samples["horizon_hours"].isin(horizons).all():
        raise AssertionError("Unexpected horizon value")


def check_no_future_feature_leakage(
    samples: pd.DataFrame,
    feature_metadata: Mapping[str, Mapping[str, Any]],
    feature_source_times: Mapping[str, pd.Series] | None = None,
) -> None:
    """Check declared source cutoffs and, when supplied, actual provenance times.

    Time/calendar features are marked ``known_at_origin`` because they are
    deterministic and known at t; observed-data features must have latest source
    offset <= -1 hour. Target columns are forbidden from the feature manifest.
    """
    forbidden = {"target_water_level", "target_usable", "target_is_valid", "target_time"}
    for name, metadata in feature_metadata.items():
        if name in forbidden or metadata.get("role") == "target":
            raise AssertionError(f"Target field {name!r} cannot be a feature")
        if metadata.get("known_at_origin"):
            continue
        latest_offset = metadata.get("latest_source_offset_hours")
        if latest_offset is None or latest_offset > -1:
            raise AssertionError(f"Feature {name!r} may use data later than t-1h")
    if "feature_cutoff_time" in samples:
        expected_cutoff = samples["forecast_origin"] - pd.Timedelta(hours=1)
        if not samples["feature_cutoff_time"].eq(expected_cutoff).all():
            raise AssertionError("feature_cutoff_time must be exactly forecast_origin - 1h")
    if feature_source_times:
        cutoff = samples["forecast_origin"] - pd.Timedelta(hours=1)
        for name, source_times in feature_source_times.items():
            observed = source_times.notna()
            if (source_times.loc[observed] > cutoff.loc[observed]).any():
                raise AssertionError(f"Feature {name!r} uses a source timestamp after t-1h")


def validate_implementation_config(experiment: Mapping[str, Any]) -> None:
    """Fail early if implementation grids drift from the reviewed YAML spec."""
    problem = experiment["problem"]
    if experiment.get("schema_version") != 2 or experiment.get("experiment_id") != EXPERIMENT_ID or set(experiment["experiments"]) != {EXPERIMENT_ID}:
        raise ValueError("Expected the single ML V1 schema-v2 experiment")
    grid = experiment["features"]["existing_candidate_grid"]
    configured_lags = tuple(int(x) for x in grid["hourly_lag_hours"])
    configured_horizons = tuple(int(x) for x in problem["horizons_hours"])
    configured_windows = tuple(
        int(x) for x in grid["rolling_window_hours"]
    )
    if configured_lags != LAGS_HOURS:
        raise ValueError(f"Implementation lags {LAGS_HOURS} differ from experiment.yaml {configured_lags}")
    if configured_horizons != HORIZONS_HOURS:
        raise ValueError(
            f"Implementation horizons {HORIZONS_HOURS} differ from experiment.yaml {configured_horizons}"
        )
    if configured_windows != ROLLING_HOURS:
        raise ValueError(
            f"Implementation rolling windows {ROLLING_HOURS} differ from experiment.yaml {configured_windows}"
        )
    configured_tz = experiment["time"]["business_timezone"]
    if configured_tz != BUSINESS_TZ:
        raise ValueError(f"Implementation timezone {BUSINESS_TZ} differs from experiment.yaml {configured_tz}")
    if tuple(grid["discharge_lag_days"]) != DISCHARGE_LAGS_DAYS or set(experiment["features"]["tide"]["allowed_quality_flags"]) != TIDE_QUALITY:
        raise ValueError("Candidate grid/Tide policy differs from the approved implementation")


def _source_masked_series(
    frame: pd.DataFrame,
    wind_direction_unit: str | None,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    values: dict[str, pd.Series] = {}
    valid: dict[str, pd.Series] = {}
    source_definitions = {
        "wl_mean": ("water_level_mean", "water_level_usable", "water_level_quality_flag", WATER_LEVEL_QUALITY),
        "wl_min": ("water_level_min", "water_level_usable", "water_level_quality_flag", WATER_LEVEL_QUALITY),
        "wl_max": ("water_level_max", "water_level_usable", "water_level_quality_flag", WATER_LEVEL_QUALITY),
        "wl_completeness": ("water_level_completeness", "water_level_usable", "water_level_quality_flag", WATER_LEVEL_QUALITY),
        "wl_obs_count": ("water_level_obs_count", "water_level_usable", "water_level_quality_flag", WATER_LEVEL_QUALITY),
        "rain": ("rainfall_mm", "rainfall_usable", "rainfall_quality_flag", OBSERVED_QUALITY),
        "temperature": ("temperature_c", "weather_usable", "weather_quality_flag", OBSERVED_QUALITY),
        "humidity": ("humidity_pct", "weather_usable", "weather_quality_flag", OBSERVED_QUALITY),
        "pressure": ("pressure_hpa", "weather_usable", "weather_quality_flag", OBSERVED_QUALITY),
        "wind_speed": ("wind_speed", "weather_usable", "weather_quality_flag", OBSERVED_QUALITY),
    }
    for alias, (value_col, usable_col, quality_col, accepted) in source_definitions.items():
        values[alias], valid[alias] = _make_series(
            frame, value_col, usable_col, quality_col, accepted
        )

    # Range exists only where both extrema pass the Water Level quality gate.
    range_valid = (
        _boolean_true(frame["water_level_usable"])
        & np.isfinite(pd.to_numeric(frame["water_level_min"], errors="coerce"))
        & np.isfinite(pd.to_numeric(frame["water_level_max"], errors="coerce"))
    )
    range_values = (frame["water_level_max"] - frame["water_level_min"]).where(range_valid)
    idx = pd.MultiIndex.from_arrays(
        [frame["location_id"], frame["hour_start"]], names=["location_id", "time"]
    )
    values["wl_range"] = pd.Series(range_values.to_numpy(), index=idx, name="wl_range")
    valid["wl_range"] = pd.Series(range_valid.to_numpy(), index=idx, name="wl_range_valid")
    validate_quality_gates(values["wl_range"], valid["wl_range"], "wl_range")

    # Direction is transformed only when its documented contract unit is
    # degrees and the observed value is in range; no unit conversion is guessed.
    direction_numeric = pd.to_numeric(frame["wind_direction"], errors="coerce")
    unit_is_degrees = wind_direction_unit in {"degree", "degrees", "deg"}
    direction_valid = pd.Series(False, index=frame.index)
    if unit_is_degrees:
        direction_valid = (
            _boolean_true(frame["weather_usable"])
            & frame["weather_quality_flag"].isin(OBSERVED_QUALITY).fillna(False)
            & direction_numeric.between(0.0, 360.0, inclusive="both")
        )
    theta = np.deg2rad(direction_numeric) if unit_is_degrees else pd.Series(np.nan, index=frame.index)
    for alias, transformed in (("wind_sin", np.sin(theta)), ("wind_cos", np.cos(theta))):
        values[alias] = pd.Series(transformed.where(direction_valid).to_numpy(), index=idx, name=alias)
        valid[alias] = pd.Series(direction_valid.to_numpy(), index=idx, name=f"{alias}_valid")
        validate_quality_gates(values[alias], valid[alias], alias)
    return values, valid


def _rolling_align(
    source: pd.Series,
    locations: pd.Series,
    origin_times: pd.Series,
    window: int,
    statistic: str,
) -> pd.Series:
    """Compute strict full-hour trailing rolling statistic ending at t-1h."""
    output = pd.Series(np.nan, index=locations.index, dtype="float64")
    requested_end = origin_times - pd.Timedelta(hours=1)
    for location in locations.drop_duplicates():
        positions = locations.index[locations.eq(location)]
        group = source.xs(location, level="location_id").sort_index()
        if group.empty:
            continue
        complete_index = pd.date_range(group.index.min(), group.index.max(), freq="h")
        hourly = group.reindex(complete_index)
        rolled = hourly.rolling(window=window, min_periods=window)
        if statistic == "mean":
            result = rolled.mean()
        elif statistic == "std":
            result = rolled.std(ddof=1)
        elif statistic == "min":
            result = rolled.min()
        elif statistic == "max":
            result = rolled.max()
        elif statistic == "sum":
            result = rolled.sum()
        elif statistic == "wet_hours":
            # NaN remains NaN in a strict full window; valid zero rain maps to 0.
            result = hourly.gt(0).astype("float64").where(hourly.notna()).rolling(
                window=window, min_periods=window
            ).sum()
        else:
            raise ValueError(f"Unsupported rolling statistic: {statistic}")
        key = pd.MultiIndex.from_arrays(
            [locations.loc[positions], requested_end.loc[positions]],
            names=["location_id", "time"],
        )
        end_values = result.reindex(pd.DatetimeIndex(key.get_level_values("time")))
        output.loc[positions] = end_values.to_numpy()
    return output


def _reference_rolling_from_source(
    source: pd.Series,
    locations: pd.Series,
    origin_times: pd.Series,
    window: int,
    statistic: str,
) -> np.ndarray:
    """Independently derive reference rolling values from gated source hours.

    This validation path deliberately does not call ``_rolling_align`` so it
    can catch a feature builder alignment error rather than repeat it.
    """
    expected = np.full(len(locations), np.nan, dtype="float64")
    requested_end = origin_times - pd.Timedelta(hours=1)
    for location in locations.drop_duplicates():
        positions = np.flatnonzero(locations.eq(location).to_numpy())
        try:
            observed = source.xs(location, level="location_id").sort_index()
        except KeyError:
            continue
        if observed.empty:
            continue
        hourly_index = pd.date_range(observed.index.min(), observed.index.max(), freq="h")
        hourly_values = observed.reindex(hourly_index)
        reference = hourly_values.rolling(window=window, min_periods=window)
        if statistic == "mean":
            reference_values = reference.mean()
        elif statistic == "std":
            reference_values = reference.std(ddof=1)
        elif statistic == "min":
            reference_values = reference.min()
        elif statistic == "max":
            reference_values = reference.max()
        else:
            raise ValueError(f"Unsupported reference rolling statistic: {statistic}")
        end_times = pd.DatetimeIndex(requested_end.iloc[positions])
        expected[positions] = reference_values.reindex(end_times).to_numpy(dtype="float64")
    return expected


def _daily_discharge(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Collapse aligned copies into one validated record per source date."""
    work = frame.copy()
    source_dates = pd.to_datetime(work["discharge_source_date"], errors="coerce")
    if source_dates.isna().any():
        raise ValueError("discharge_source_date contains null or invalid dates")
    work["_source_day"] = source_dates.dt.date
    expanded_hour_day = work["hour_start"].dt.date
    if work["_source_day"].ne(expanded_hour_day).any():
        raise ValueError(
            "Discharge source_date does not match the local date of its expanded hour"
        )
    if not work["discharge_source_temporal_grain"].eq("DAILY").all():
        raise ValueError("Unexpected Discharge temporal grain; expected DAILY")
    if not work["discharge_alignment_method"].eq("DAILY_EXPANDED").all():
        raise ValueError("Unexpected Discharge alignment; expected DAILY_EXPANDED")
    if _boolean_true(work["discharge_is_hourly_observation"]).any():
        raise ValueError("DAILY_EXPANDED values must not be marked hourly observations")

    group_cols = ["location_id", "_source_day"]
    for col in ["discharge_m3s", "discharge_quality_flag", "discharge_usable"]:
        inconsistent = work.groupby(group_cols, dropna=False)[col].nunique(dropna=False).gt(1)
        if inconsistent.any():
            raise ValueError(f"Discharge expanded copies disagree within a source day: {col}")

    daily = work.sort_values("hour_start").drop_duplicates(group_cols).copy()
    values, valid = quality_gate(
        daily["discharge_m3s"],
        daily["discharge_usable"],
        daily["discharge_quality_flag"],
        OBSERVED_QUALITY,
    )
    day_index = pd.MultiIndex.from_arrays(
        [daily["location_id"], pd.to_datetime(daily["_source_day"]).dt.tz_localize(BUSINESS_TZ)],
        names=["location_id", "time"],
    )
    value_series = pd.Series(values.to_numpy(), index=day_index, name="discharge_m3s")
    valid_series = pd.Series(valid.to_numpy(), index=day_index, name="discharge_valid")
    provenance = pd.Series(daily["_source_day"].to_numpy(), index=day_index, name="source_date")
    return value_series, valid_series, provenance


def _align_discharge_by_day(
    daily_values: pd.Series,
    daily_dates: pd.Series,
    locations: pd.Series,
    origin_times: pd.Series,
    lag_days: int,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Exact source-date lookup; source date is strictly earlier than origin date."""
    origin_day = origin_times.dt.normalize()
    used_day = origin_day - pd.Timedelta(days=lag_days)
    aligned = _align_exact(daily_values, locations, used_day)
    source_date_values = _align_exact(daily_dates, locations, used_day)
    is_prior_day = used_day.lt(origin_day)
    aligned = aligned.where(is_prior_day)
    source_date_values = source_date_values.where(is_prior_day)
    age_days = pd.Series((origin_day - used_day).dt.days.to_numpy(), index=locations.index)
    age_days = age_days.where(aligned.notna())
    return aligned, source_date_values, age_days


def tide_valid_mask(frame: pd.DataFrame) -> pd.Series:
    """One shared gate for construction and validation; metadata conflicts fail."""
    flag = frame["tide_quality_flag"]
    supported = flag.isin(TIDE_QUALITY)
    recovered = flag.eq("RECOVERED").fillna(False)
    method = frame["tide_recovery_method"]
    has_method = method.notna() & method.astype("string").str.strip().ne("").fillna(False)
    consistent = (frame["tide_is_recovered"].notna()
                  & frame["tide_is_recovered"].eq(recovered)
                  & has_method.eq(recovered))
    if (supported & ~consistent).any():
        raise ValueError("Tide quality/recovered/recovery_method metadata disagree")
    return (_boolean_true(frame["tide_usable"]) & supported & consistent
            & np.isfinite(pd.to_numeric(frame["tide_height_m"], errors="coerce"))).fillna(False)


def _tide_provenance(frame: pd.DataFrame, valid: pd.Series) -> dict:
    """Lineage belongs to each observation, never the forecast-origin record."""
    records = {}
    for i, row in frame.iterrows():
        record = {"source_time": row["hour_start"], "quality_flag": row["tide_quality_flag"],
                  "is_recovered": row["tide_is_recovered"], "recovery_method": row["tide_recovery_method"],
                  "present": row["tide_present"], "usable": row["tide_usable"], "value_valid": bool(valid.loc[i])}
        if "tide_source_file" in frame:
            record["source_file"] = row["tide_source_file"]
        records[(row["location_id"], row["hour_start"])] = {
            k: None if v is pd.NA or v is pd.NaT or (not isinstance(v, pd.Timestamp) and pd.isna(v)) else v
            for k, v in record.items()}
    return records


def _make_feature_metadata(
    include_tide: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    metadata: dict[str, dict[str, Any]] = {}
    feature_columns: list[str] = []
    tide_columns: list[str] = []

    def add(name: str, group: str, latest_offset: int | None = -1, **extra: Any) -> None:
        metadata[name] = {
            "group": group,
            "latest_source_offset_hours": latest_offset,
            "known_at_origin": latest_offset is None,
            **extra,
        }
        feature_columns.append(name)
        if group == "tide":
            tide_columns.append(name)

    for lag in LAGS_HOURS:
        add(f"wl_mean_lag_{lag}h", "water_level", -lag, source="water_level_mean")
        add(f"wl_range_lag_{lag}h", "water_level", -lag, source="water_level_max-water_level_min")
        add(f"wl_completeness_lag_{lag}h", "water_level_quality", -lag, source="water_level_completeness")
        add(f"wl_obs_count_lag_{lag}h", "water_level_quality", -lag, source="water_level_obs_count")
        add(f"rain_lag_{lag}h", "rainfall", -lag, source="rainfall_mm")
        for name, alias in (("temperature", "temperature"), ("humidity", "humidity"),
                            ("pressure", "pressure"), ("wind_speed", "wind_speed"),
                            ("wind_sin", "wind_sin"), ("wind_cos", "wind_cos")):
            add(f"{name}_lag_{lag}h", "weather", -lag, source=alias)
        if include_tide:
            add(f"tide_lag_{lag}h", "tide", -lag, source="tide_height_m",
                provenance_column=f"tide_lag_{lag}h_provenance", available_at_status="not_verified")

    for window in ROLLING_HOURS:
        for stat in ("mean", "std", "min", "max"):
            add(f"wl_mean_roll_{stat}_{window}h", "water_level", -1,
                source="water_level_mean", full_window_hours=window)
        for stat in ("sum", "max", "wet_hours"):
            add(f"rain_{stat}_roll_{window}h", "rainfall", -1,
                source="rainfall_mm", full_window_hours=window)
        for name in ("temperature", "humidity", "pressure", "wind_speed"):
            for stat in ("mean", "std", "min", "max"):
                add(f"{name}_roll_{stat}_{window}h", "weather", -1,
                    source=name, full_window_hours=window)
        for name in ("wind_sin", "wind_cos"):
            add(f"{name}_roll_mean_{window}h", "weather", -1,
                source=name, full_window_hours=window,
                interpretation="strict rolling component mean; circular direction candidate")
        if include_tide:
            for stat in ("mean", "std", "min", "max"):
                add(f"tide_roll_{stat}_{window}h", "tide", -1,
                    source="tide_height_m", full_window_hours=window,
                    provenance_column=f"tide_roll_{window}h_provenance", available_at_status="not_verified")

    for days in DISCHARGE_LAGS_DAYS:
        add(f"discharge_lag_{days}d", "discharge", -1,
            source="discharge_m3s", source_date_lag_days=days,
            availability_assumption="source_date < local_date(forecast_origin)")
    add("discharge_delta_1d", "discharge", -1,
        source="discharge_lag_1d-discharge_lag_2d")

    for name in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"):
        add(name, "time", None, source="forecast_origin")
    return metadata, feature_columns, tide_columns


def build_features(
    raw: pd.DataFrame,
    *,
    gold_contract: Mapping[str, Any] | None = None,
    experiment_config: Mapping[str, Any] | None = None,
    location_id: str | None = EXPECTED_LOCATION,
    horizons: Sequence[int] = HORIZONS_HOURS,
    include_tide: bool = True,
    validate: bool = True,
    scope: str = "train-validation",
    timestamp_mode: str = "utc_naive",
) -> pd.DataFrame:
    """Build candidate features and exact future targets in memory.

    One candidate dataset with Tide. Official feature sets/order remain pending.
    Invalid targets/features remain null; missing Tide never removes a sample.
    """
    if not include_tide:
        raise ValueError("ML V1 has one Tide-enabled experiment; legacy branches are unsupported")
    if not horizons or any(h not in HORIZONS_HOURS or isinstance(h, bool) for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be distinct members of {1, 3, 6}")
    if experiment_config is None or gold_contract is None:
        loaded_experiment, loaded_gold_contract = load_configuration()
        experiment_config = experiment_config or loaded_experiment
        gold_contract = gold_contract or loaded_gold_contract
    validate_implementation_config(experiment_config)
    start, end = development_interval(experiment_config, scope)
    frame = prepare_gold_frame(raw, gold_contract, location_id=location_id, timestamp_mode=timestamp_mode)
    if frame["hour_start"].ge(end).any():
        raise PermissionError("Development builder refuses out-of-scope/Test source timestamps")
    locations = frame["location_id"].reset_index(drop=True)
    times = frame["hour_start"].reset_index(drop=True)
    direction_unit = declared_wind_direction_unit()
    source_values, _ = _source_masked_series(frame, direction_unit)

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

    for lag in LAGS_HOURS:
        lookup_time = times - pd.Timedelta(hours=lag)
        for source_name, prefix in (
            ("wl_mean", "wl_mean"), ("wl_range", "wl_range"),
            ("wl_completeness", "wl_completeness"), ("wl_obs_count", "wl_obs_count"),
            ("rain", "rain"), ("temperature", "temperature"),
            ("humidity", "humidity"), ("pressure", "pressure"),
            ("wind_speed", "wind_speed"), ("wind_sin", "wind_sin"),
            ("wind_cos", "wind_cos"),
        ):
            feature_data[f"{prefix}_lag_{lag}h"] = _align_exact(
                source_values[source_name], locations, lookup_time
            ).to_numpy()

    rolling_definitions = {
        "wl_mean": ("wl_mean", ("mean", "std", "min", "max")),
        "rain": ("rain", ("sum", "max", "wet_hours")),
        "temperature": ("temperature", ("mean", "std", "min", "max")),
        "humidity": ("humidity", ("mean", "std", "min", "max")),
        "pressure": ("pressure", ("mean", "std", "min", "max")),
        "wind_speed": ("wind_speed", ("mean", "std", "min", "max")),
        "wind_sin": ("wind_sin", ("mean",)),
        "wind_cos": ("wind_cos", ("mean",)),
    }
    for source_name, (prefix, statistics) in rolling_definitions.items():
        for window in ROLLING_HOURS:
            for statistic in statistics:
                if source_name == "rain":
                    feature_name = f"{prefix}_{statistic}_roll_{window}h"
                else:
                    feature_name = f"{prefix}_roll_{statistic}_{window}h"
                feature_data[feature_name] = _rolling_align(
                    source_values[source_name], locations, times, window, statistic
                ).to_numpy()

    # Daily source table: one (location, source_date) record after checking
    # repeated hourly copies agree. Use calendar-date lookups, never row shifts.
    discharge_values, _, discharge_source_dates = _daily_discharge(frame)
    for lag_days in DISCHARGE_LAGS_DAYS:
        name = f"discharge_lag_{lag_days}d"
        value, used_date, age = _align_discharge_by_day(
            discharge_values, discharge_source_dates, locations, times, lag_days
        )
        feature_data[name] = value.to_numpy()
        feature_data[f"{name}_source_date"] = used_date.to_numpy()
        feature_data[f"{name}_source_age_days"] = age.to_numpy()
    feature_data["discharge_delta_1d"] = (
        feature_data["discharge_lag_1d"] - feature_data["discharge_lag_2d"]
    )

    tide_columns: list[str] = []
    if include_tide:
        tide_valid = tide_valid_mask(frame)
        tide_values = pd.to_numeric(frame["tide_height_m"], errors="coerce").where(tide_valid)
        provenance = _tide_provenance(frame, tide_valid)
        tide_index = pd.MultiIndex.from_arrays(
            [locations, times], names=["location_id", "time"]
        )
        tide_series = pd.Series(tide_values.to_numpy(), index=tide_index, name="tide_height_m")
        for lag in LAGS_HOURS:
            name = f"tide_lag_{lag}h"
            feature_data[name] = _align_exact(
                tide_series, locations, times - pd.Timedelta(hours=lag)
            ).to_numpy()
            feature_data[f"{name}_provenance"] = [provenance.get((loc, t - pd.Timedelta(hours=lag)))
                                                  for loc, t in zip(locations, times)]
            tide_columns.append(name)
        for window in ROLLING_HOURS:
            feature_data[f"tide_roll_{window}h_provenance"] = [
                [provenance[(loc, t - pd.Timedelta(hours=lag))] for lag in range(window, 0, -1)
                 if (loc, t - pd.Timedelta(hours=lag)) in provenance]
                for loc, t in zip(locations, times)]
            for statistic in ("mean", "std", "min", "max"):
                name = f"tide_roll_{statistic}_{window}h"
                feature_data[name] = _rolling_align(
                    tide_series, locations, times, window, statistic
                ).to_numpy()
                tide_columns.append(name)

    origins = pd.DataFrame(feature_data)

    feature_metadata, feature_columns, metadata_tide_columns = _make_feature_metadata(include_tide)
    assert set(tide_columns) == set(metadata_tide_columns)
    if not include_tide:
        feature_columns = [c for c in feature_columns if feature_metadata[c]["group"] != "tide"]

    # Expand each origin into one row per requested horizon. Targets are an
    # exact key lookup; invalid/missing targets stay null and rows are retained.
    target_values, target_valid = quality_gate(
        frame["water_level_mean"],
        frame["water_level_usable"],
        frame["water_level_quality_flag"],
        WATER_LEVEL_QUALITY,
    )
    target_index = pd.MultiIndex.from_arrays(
        [locations, times], names=["location_id", "time"]
    )
    target_series = pd.Series(target_values.to_numpy(), index=target_index, name="target_water_level")
    target_usable_series = pd.Series(target_valid.to_numpy(), index=target_index, name="target_usable")

    samples = pd.concat([origins.assign(horizon_hours=int(h)) for h in horizons], ignore_index=True)
    samples["target_time"] = samples["forecast_origin"] + pd.to_timedelta(
        samples["horizon_hours"], unit="h"
    )
    target_key = pd.MultiIndex.from_arrays(
        [samples["location_id"], samples["target_time"]], names=["location_id", "time"]
    )
    samples["target_water_level"] = target_series.reindex(target_key).to_numpy()
    samples["target_usable"] = target_usable_series.reindex(target_key).fillna(False).to_numpy()
    samples["target_is_valid"] = samples["target_usable"] & samples["target_water_level"].notna()
    samples["experiment_id"] = experiment_config["experiment_id"]
    samples["feature_cutoff_time"] = samples["forecast_origin"] - pd.Timedelta(hours=1)
    samples = samples.loc[samples["target_time"].ge(start) & samples["target_time"].lt(end)].reset_index(drop=True)

    # Date provenance is explanatory metadata, not a predictor.
    for lag_days in DISCHARGE_LAGS_DAYS:
        date_col = f"discharge_lag_{lag_days}d_source_date"
        samples[date_col] = pd.to_datetime(samples[date_col], errors="coerce").dt.date

    if validate:
        check_timestamp_alignment(samples, horizons=horizons)
        check_no_future_feature_leakage(samples, feature_metadata)
        _validate_generated_quality(frame, samples, include_tide, tide_columns)

    samples.attrs["feature_metadata"] = feature_metadata
    samples.attrs["feature_columns"] = feature_columns
    samples.attrs["tide_feature_columns"] = tide_columns
    samples.attrs["business_timezone"] = BUSINESS_TZ
    samples.attrs["experiment_id"] = experiment_config["experiment_id"]
    samples.attrs["feature_sets_status"] = "pending_selection"
    samples.attrs["tide_available_at_status"] = "not_verified; usable/recovered does not prove availability at origin"
    samples.attrs["rolling_min_periods"] = "full window; every hourly timestamp must be present and usable"
    samples.attrs["discharge_availability_assumption"] = (
        "source_date < local_date(forecast_origin); unverified fallback assumption"
    )
    return samples


def _validate_generated_quality(
    frame: pd.DataFrame,
    samples: pd.DataFrame,
    include_tide: bool,
    tide_columns: Sequence[str] = (),
) -> None:
    """Validate finite targets and the same Tide gate used by construction."""
    expected_target, _ = quality_gate(
        frame["water_level_mean"], frame["water_level_usable"],
        frame["water_level_quality_flag"], WATER_LEVEL_QUALITY,
    )
    valid_keys = pd.MultiIndex.from_arrays(
        [frame["location_id"], frame["hour_start"]], names=["location_id", "time"]
    )
    valid_target = pd.Series(expected_target.to_numpy(), index=valid_keys)
    target_keys = pd.MultiIndex.from_arrays(
        [samples["location_id"], samples["target_time"]], names=["location_id", "time"]
    )
    expected = valid_target.reindex(target_keys).to_numpy()
    if not np.allclose(
        pd.to_numeric(samples["target_water_level"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(pd.Series(expected), errors="coerce").to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise AssertionError("Target values do not match quality-gated exact target timestamps")
    if samples.loc[~samples["target_is_valid"], "target_water_level"].notna().any():
        raise AssertionError("Invalid targets must remain null")

    if include_tide:
        tide_valid = tide_valid_mask(frame)
        tide_source = pd.to_numeric(frame["tide_height_m"], errors="coerce").where(tide_valid)
        tide_index = pd.MultiIndex.from_arrays(
            [frame["location_id"], frame["hour_start"]], names=["location_id", "time"]
        )
        tide_series = pd.Series(tide_source.to_numpy(), index=tide_index)
        locations = samples["location_id"].reset_index(drop=True)
        origins = samples["forecast_origin"].reset_index(drop=True)
        for lag in LAGS_HOURS:
            col = f"tide_lag_{lag}h"
            if col not in tide_columns or col not in samples:
                raise AssertionError(f"Missing Tide lag feature column: {col}")
            expected = _align_exact(
                tide_series, locations, origins - pd.Timedelta(hours=lag)
            ).to_numpy()
            actual = samples[col].reset_index(drop=True).to_numpy(dtype=float)
            if not np.allclose(actual, pd.to_numeric(pd.Series(expected), errors="coerce").to_numpy(dtype=float), equal_nan=True):
                raise AssertionError(f"Tide lag feature {col} violates quality/alignment gate")
        for window in ROLLING_HOURS:
            for statistic in ("mean", "std", "min", "max"):
                col = f"tide_roll_{statistic}_{window}h"
                if col not in tide_columns or col not in samples:
                    raise AssertionError(f"Missing Tide rolling feature column: {col}")
                expected = _reference_rolling_from_source(
                    tide_series, locations, origins, window, statistic
                )
                actual = samples[col].reset_index(drop=True).to_numpy(dtype=float)
                if not np.allclose(actual, expected, equal_nan=True):
                    raise AssertionError(
                        f"Tide rolling feature {col} differs from the quality-gated "
                        "source window ending at forecast_origin - 1h"
                    )


def paired_comparison_keys(
    primary_samples: pd.DataFrame,
    tide_samples: pd.DataFrame,
    *,
    common_feature_columns: Sequence[str] = (),
    tide_feature_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return paired sample keys valid in both branches for a chosen feature set.

    This helper does not drop data from either branch; it returns only the key
    table to apply later when evaluating paired model variants.
    """
    keys = ["location_id", "forecast_origin", "horizon_hours"]
    for name, frame in (("primary", primary_samples), ("tide", tide_samples)):
        missing = set(keys + ["target_is_valid", "target_water_level"]) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} samples lack required columns: {sorted(missing)}")
    if tide_feature_columns is None:
        raise ValueError(
            "Pass tide_feature_columns for the feature set being compared; "
            "do not intersect every exploratory Tide candidate by default."
        )
    if not tide_feature_columns:
        raise ValueError("At least one selected Tide feature is required for a Tide comparison")
    for name, columns, frame in (
        ("common", common_feature_columns, primary_samples),
        ("tide", tide_feature_columns, tide_samples),
    ):
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing {name} feature columns for paired comparison: {sorted(missing)}")

    for name, frame in (("primary", primary_samples), ("tide", tide_samples)):
        if frame.duplicated(keys).any():
            raise ValueError(f"{name} branch contains duplicate sample keys")
    primary_valid = (
        primary_samples["target_is_valid"].fillna(False)
        & primary_samples["target_water_level"].notna()
    )
    tide_valid = (
        tide_samples["target_is_valid"].fillna(False)
        & tide_samples["target_water_level"].notna()
    )
    if common_feature_columns:
        primary_valid &= primary_samples[list(common_feature_columns)].notna().all(axis=1)
        tide_valid &= tide_samples[list(common_feature_columns)].notna().all(axis=1)
    if tide_feature_columns:
        tide_valid &= tide_samples[list(tide_feature_columns)].notna().all(axis=1)
    paired = primary_samples.loc[primary_valid, keys + ["target_water_level"]].merge(
        tide_samples.loc[tide_valid, keys + ["target_water_level"]],
        on=keys,
        how="inner",
        validate="one_to_one",
        suffixes=("_primary", "_tide"),
    )
    if not np.allclose(
        pd.to_numeric(paired["target_water_level_primary"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(paired["target_water_level_tide"], errors="coerce").to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise ValueError("Paired branches do not carry identical target values for shared sample keys")
    return paired[keys]


def build_features_from_parquet(
    data_dir: str | Path | None = None,
    *,
    project_root: str | Path | None = None,
    include_tide: bool = True,
    horizons: Sequence[int] = HORIZONS_HOURS,
    location_id: str | None = EXPECTED_LOCATION,
    scope: str = "train-validation",
) -> pd.DataFrame:
    """Read official Gold Parquet and return features in memory (no writes)."""
    root = Path(project_root).resolve() if project_root else find_project_root()
    experiment, gold_contract = load_configuration(root)
    raw = read_gold_parquet(data_dir=data_dir, project_root=root, scope=scope)
    return build_features(
        raw,
        gold_contract=gold_contract,
        experiment_config=experiment,
        location_id=location_id,
        horizons=horizons,
        include_tide=include_tide,
        scope=scope,
    )


def feature_count(include_tide: bool = True) -> dict[str, int]:
    """Return the number of defined candidate feature columns by group."""
    if not include_tide:
        raise ValueError("ML V1 has one Tide-enabled candidate schema")
    metadata, columns, tide_columns = _make_feature_metadata(include_tide)
    counts: dict[str, int] = {}
    for name in columns:
        group = metadata[name]["group"]
        counts[group] = counts.get(group, 0) + 1
    counts["total"] = len(columns)
    counts["model_feature_columns"] = len(columns)
    counts["tide_candidates"] = len(tide_columns)
    counts["sample_key_columns"] = 3
    counts["target_columns"] = 4  # target_time, target value, target usable, target validity
    counts["sample_diagnostic_columns"] = 2  # experiment_id and cutoff
    # Provenance columns emitted for daily discharge are not model predictors.
    counts["discharge_provenance_columns"] = len(DISCHARGE_LAGS_DAYS) * 2
    counts["tide_provenance_columns"] = len(LAGS_HOURS) + len(ROLLING_HOURS)
    counts["non_feature_columns"] = (
        counts["sample_key_columns"]
        + counts["target_columns"]
        + counts["sample_diagnostic_columns"]
        + counts["discharge_provenance_columns"]
        + counts["tide_provenance_columns"]
    )
    counts["total_output_columns"] = counts["model_feature_columns"] + counts["non_feature_columns"]
    return counts

