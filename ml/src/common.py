"""Shared experiment configuration, feature-manifest and split guards."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METADATA_COLUMNS = {
    "location_id", "forecast_origin", "feature_cutoff_time", "target_time",
    "horizon_hours", "target_water_level", "target_usable", "target_is_valid",
    "experiment_id", "split",
}
FORBIDDEN_PREDICTORS = METADATA_COLUMNS | {
    "water_level_mean", "water_level_usable", "target", "label", "y", "feature_branch",
}
SPLIT_NAMES = ("train", "validation", "test")
EXPERIMENT_ID = "ml_v1_tide_2021_2025"
FEATURE_SETS = ("minimal", "core", "extended")
FEATURE_TIMESTAMP_REPRESENTATION = "business wall-clock columns in UTC Spark session"


def require_split_access(
    split: str, *, purpose: str,
    project_root: str | Path = PROJECT_ROOT,
    lock_manifest: str | Path | None = None,
) -> None:
    """Check access BEFORE opening a split or starting evaluation.

    Preprocessing/selection checks never access Test. Final evaluation requires
    an existing JSON lock (default: ml/config/test_lock.json), created only when
    selection is complete. This helper never creates a lock.

    Lock schema v1: schema_version=1, status="locked", locked_at_utc=<UTC ISO
    timestamp>, files={<repository-relative path>: <SHA-256>}. The files mapping
    must cover experiment.yaml, selected_features.yaml and every ml/src/*.py.
    Extra entries are rejected, so verifying a lock cannot read Test datasets.
    These hashes freeze feature order, split config and code-defined parameters;
    they are an integrity check, not proof that Test was never viewed before.
    """
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLIT_NAMES}")
    if purpose not in ("evaluation", "preprocessing"):
        raise ValueError(f"Unknown split-access purpose: {purpose!r}")
    if split != "test":
        return
    if purpose != "evaluation":
        raise PermissionError("Test is prohibited in preprocessing checks; use Train/Validation only")

    root = Path(project_root).resolve()
    manifest_path = Path(lock_manifest) if lock_manifest is not None else Path("ml/config/test_lock.json")
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    if not manifest_path.is_file():
        raise PermissionError(f"Test access denied: locked configuration manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int \
                or manifest["schema_version"] != 1 or manifest.get("status") != "locked":
            raise ValueError("expected schema_version=1 and status=locked")
        locked_at = datetime.fromisoformat(manifest["locked_at_utc"].replace("Z", "+00:00"))
        if locked_at.utcoffset() != timezone.utc.utcoffset(locked_at) \
                or locked_at > datetime.now(timezone.utc):
            raise ValueError("locked_at_utc must be a non-future UTC timestamp")
        sources = list((root / "ml/src").glob("*.py"))
        if not sources:
            raise ValueError("ML source files are missing")
        required = {
            "ml/config/experiment.yaml",
            "ml/reports/feature_selection/selected_features.yaml",
            *(p.relative_to(root).as_posix() for p in sources),
        }
        hashes = manifest["files"]
        if not isinstance(hashes, dict) or set(hashes) != required:
            raise ValueError("files must hash experiment.yaml, selected_features.yaml and all ml/src/*.py")
        for relative in sorted(required):
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"locked file resolves outside project: {relative}")
            expected = hashes[relative]
            if not isinstance(expected, str) or len(expected) != 64 \
                    or any(c not in "0123456789abcdefABCDEF" for c in expected):
                raise ValueError(f"invalid SHA-256: {relative}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected.lower():
                raise ValueError(f"locked file changed: {relative}")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise PermissionError(f"Test access denied: invalid or stale lock manifest: {exc}") from exc


def read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open(encoding="utf-8-sig") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def load_experiment(project_root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    return read_yaml(Path(project_root) / "ml/config/experiment.yaml")


def load_feature_selection(project_root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    return read_yaml(
        Path(project_root) / "ml/reports/feature_selection/selected_features.yaml"
    )


def load_candidate_schema(
    selection: dict[str, Any], project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Read the pinned development sidecar only; never open Gold/Test records."""
    root = Path(project_root).resolve()
    expected = root / f"ml/data/features/{EXPERIMENT_ID}/train-validation/candidates/_candidate_schema.json"
    path = (root / selection["provenance"]["candidate_schema_path"]).resolve()
    if path != expected.resolve() or not path.is_relative_to(root):
        raise ValueError("Candidate schema must be the ML V1 Train/Validation sidecar")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != selection["provenance"]["candidate_schema_sha256"]:
        raise ValueError("Candidate schema hash differs from the confirmed feature manifest")
    schema = json.loads(data)
    if (schema.get("experiment_id") != EXPERIMENT_ID
            or schema.get("scope") != "train-validation"
            or schema.get("test_features_exported") is not False
            or schema.get("timestamp_representation") != FEATURE_TIMESTAMP_REPRESENTATION
            or schema.get("business_timezone") != "Asia/Ho_Chi_Minh"):
        raise ValueError("Candidate sidecar identity, development scope or clock contract is invalid")
    names = validate_feature_names(schema["candidate_columns"])
    if set(names) & set(schema["metadata_columns"]):
        raise ValueError("Candidate and metadata roles overlap")
    return schema


def validate_feature_selection(
    selection: dict[str, Any], experiment_id: str, candidate_columns: Iterable[str],
) -> dict[str, list[str]]:
    """Validate the whole ordered manifest, with no legacy branch aliases."""
    if (experiment_id != EXPERIMENT_ID or selection.get("experiment_id") != experiment_id
            or selection.get("artifact_version") != 2
            or selection.get("status") != "confirmed_for_ml_v1_comparison"):
        raise ValueError("Expected the confirmed ML V1 manifest schema v2 and experiment ID")
    if selection.get("horizons_hours") != [1, 3, 6] or selection.get("shared_across_horizons") is not True:
        raise ValueError("Expected shared feature sets for horizons 1/3/6")
    if selection.get("feature_order", {}).get("authoritative_field") != "feature_sets.<set>.columns":
        raise ValueError("Manifest does not declare authoritative feature order")
    sets = selection.get("feature_sets", {})
    if set(sets) != set(FEATURE_SETS):
        raise ValueError("Only minimal/core/extended feature sets are supported")
    # Definitions are code-only; passing frame.columns cannot authorize metadata.
    from build_features import _make_feature_metadata
    _, defined, _ = _make_feature_metadata()
    available = set(validate_feature_names(candidate_columns)) & set(defined)
    resolved = {}
    for name, expected_count in zip(FEATURE_SETS, (9, 19, 26)):
        columns = sets[name].get("columns")
        if not isinstance(columns, list):
            raise ValueError(f"{name}: ordered columns must be a list")
        resolved[name] = validate_feature_names(columns, available)
        if type(sets[name].get("count")) is not int or sets[name]["count"] != len(columns) or len(columns) != expected_count:
            raise ValueError(f"{name}: count differs from confirmed Step 5B contract")
    for parent, child in zip(FEATURE_SETS, FEATURE_SETS[1:]):
        a, b = resolved[parent], resolved[child]
        if not set(a) < set(b) or b[:len(a)] != a or sets[child].get("inherits") != parent:
            raise ValueError(f"{parent} must be a strict ordered prefix of {child}")
    return resolved


def get_feature_names(
    selection: dict[str, Any], experiment_id: str, feature_set: str, horizon: int,
    *, candidate_columns: Iterable[str] | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> list[str]:
    """Resolve an ordered ML V1 list; validate all three sets before returning."""
    if type(horizon) is not int or horizon not in (1, 3, 6):
        raise ValueError(f"Unsupported configured horizon: {horizon}")
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown ML V1 feature set: {feature_set!r}")
    if candidate_columns is None:
        candidate_columns = load_candidate_schema(selection, project_root)["candidate_columns"]
    return list(validate_feature_selection(selection, experiment_id, candidate_columns)[feature_set])


def validate_feature_names(
    feature_names: Iterable[str], available_columns: Iterable[str] | None = None,
) -> list[str]:
    names = list(feature_names)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Feature names must be non-empty strings")
    if not names or len(names) != len(set(names)):
        raise ValueError("Feature list must be non-empty and contain no duplicates")
    leaked = sorted({name for name in names if name in FORBIDDEN_PREDICTORS
                     or name.endswith(("_provenance", "_source_date", "_source_age_days"))})
    if leaked:
        raise ValueError(f"Metadata/target columns cannot be predictors: {leaked}")
    if available_columns is not None:
        missing = sorted(set(names) - set(available_columns))
        if missing:
            raise ValueError(f"Selected feature columns absent from Parquet: {missing}")
    return names


def assert_train_only(frame: Any) -> int:
    """Reject fitting preprocessing on anything except the Train split."""
    if isinstance(frame, pd.DataFrame):
        if "split" not in frame.columns:
            raise ValueError("A split column is required to prove Train-only fitting")
        values = set(frame["split"].dropna().astype(str).unique())
        count = len(frame)
    else:
        if "split" not in frame.columns:
            raise ValueError("A split column is required to prove Train-only fitting")
        values = {str(row["split"]) for row in frame.select("split").distinct().collect()}
        count = frame.count()
    if values != {"train"}:
        raise ValueError(f"Preprocessor fit requires Train only; got split values {values}")
    if count == 0:
        raise ValueError("Cannot fit preprocessing on an empty Train frame")
    return count


def target_years(config: dict[str, Any], experiment_id: str, split: str) -> list[int]:
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown split: {split}")
    if (config.get("schema_version") != 2 or experiment_id != EXPERIMENT_ID
            or config.get("experiment_id") != experiment_id
            or set(config.get("experiments", {})) != {experiment_id}):
        raise ValueError("Expected single ML V1 experiment schema v2; legacy branches are prohibited")
    exp = config["experiments"][experiment_id]
    key = f"{split}_target_years"
    return list(exp[key])


def feature_wall_time(values: Any) -> pd.Series:
    """Exported timestamps already encode VN clock hours; strip tags, never shift."""
    result = pd.to_datetime(values, errors="raise")
    if not isinstance(result, pd.Series):
        result = pd.Series(result)
    tz = result.dt.tz
    if tz is not None:
        if str(tz) not in {"UTC", "Asia/Ho_Chi_Minh", "Asia/Saigon"}:
            raise ValueError("Unexpected timezone tag on exported business wall-clock timestamps")
        result = result.dt.tz_localize(None)
    if result.isna().any():
        raise ValueError("Null sample timestamp")
    return result


def split_interval(config: dict[str, Any], experiment_id: str, split: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    years = target_years(config, experiment_id, split)
    if config["time"]["business_timezone"] != "Asia/Ho_Chi_Minh" or config["splitting"]["assignment_column"] != "target_time":
        raise ValueError("Splits require VN business target_time")
    if (config["splitting"]["method"] != "chronological_by_target_timestamp"
            or config["splitting"]["interval_semantics"] != "half_open_business_time"):
        raise ValueError("Splits require chronological half-open business intervals")
    interval = config["splitting"]["intervals"][split]
    bounds = [pd.Timestamp(interval[k]) for k in ("start_inclusive", "end_exclusive")]
    if any(t.tzinfo is None for t in bounds):
        raise ValueError("Configured split boundaries must specify business timezone")
    start, end = [t.tz_convert("Asia/Ho_Chi_Minh").tz_localize(None) for t in bounds]
    if not years or years != list(range(years[0], years[-1]+1)) or start != pd.Timestamp(year=years[0], month=1, day=1) or end != pd.Timestamp(year=years[-1]+1, month=1, day=1):
        raise ValueError("Configured target years and half-open intervals disagree")
    return start, end


def validate_discharge_asof(frame: Any, feature_names: Iterable[str]) -> int:
    """Check stored DAILY discharge provenance against local forecast origin."""
    names = list(feature_names)
    discharge_names = [name for name in names if name.startswith("discharge_")]
    if not discharge_names:
        return 0
    cols = set(frame.columns)
    if "forecast_origin" not in cols:
        raise ValueError("Discharge availability check requires forecast_origin")
    source_dates = sorted({
        f"{name}_source_date" for name in discharge_names
        if name.startswith("discharge_lag_")
    })
    # Delta uses the two daily source dates from the corresponding lag features.
    if "discharge_delta_1d" in discharge_names:
        source_dates.extend([
            "discharge_lag_1d_source_date", "discharge_lag_2d_source_date"
        ])
    source_dates = sorted(set(source_dates))
    missing = sorted(set(source_dates) - cols)
    if missing:
        raise ValueError(f"Missing Discharge provenance columns: {missing}")

    if isinstance(frame, pd.DataFrame):
        origins = pd.to_datetime(frame["forecast_origin"])
        invalid = pd.Series(False, index=frame.index)
        for source_col in source_dates:
            source = pd.to_datetime(frame[source_col], errors="coerce")
            value_col = source_col.removesuffix("_source_date")
            if value_col not in cols:
                continue
            has_value = frame[value_col].notna()
            invalid |= has_value & (source.isna() | (source.dt.date >= origins.dt.date))
        count = int(invalid.sum())
    else:
        from pyspark.sql import functions as F

        bad = F.lit(False)
        origin_day = F.to_date("forecast_origin")
        for source_col in source_dates:
            value_col = source_col.removesuffix("_source_date")
            if value_col in cols:
                bad = bad | (
                    F.col(value_col).isNotNull()
                    & (F.col(source_col).isNull() | (F.to_date(source_col) >= origin_day))
                )
        count = frame.filter(bad).count()
    if count:
        raise ValueError(f"Found {count} usable Discharge values violating source_date < local_date(origin)")
    return count


def validate_split_frame(
    frame: pd.DataFrame, *, config: dict[str, Any], experiment_id: str, split: str,
    horizon: int, feature_names: Iterable[str],
) -> dict[str, int]:
    if type(horizon) is not int or horizon not in (1, 3, 6):
        raise ValueError("Unsupported split horizon")
    names = validate_feature_names(feature_names, frame.columns)
    required = METADATA_COLUMNS | {"target_water_level"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Split frame is missing required metadata: {missing}")
    if split not in ("train", "validation"):
        raise PermissionError("This development split validator does not access Test")
    if not frame["split"].eq(split).all() or not frame["experiment_id"].eq(experiment_id).all():
        raise ValueError(f"Unexpected split/experiment values in {experiment_id}/{split}")
    if not frame["horizon_hours"].eq(horizon).all():
        raise ValueError(f"Unexpected horizon values in {experiment_id}/{split}/+{horizon}h")
    if not frame["target_is_valid"].eq(True).all() or not frame["target_usable"].eq(True).all():
        raise ValueError("Split contains target rows that are not valid and usable")
    if not np.isfinite(pd.to_numeric(frame["target_water_level"], errors="raise").to_numpy(dtype=float)).all():
        raise ValueError("Split contains non-finite target values")
    if frame.duplicated(["location_id", "forecast_origin", "horizon_hours"]).any():
        raise ValueError("Duplicate sample keys in split")
    if frame.duplicated(["location_id", "target_time", "horizon_hours"]).any():
        raise ValueError("Duplicate target keys in split")
    if not frame["location_id"].eq(config["problem"]["location_id"]).all():
        raise ValueError("Unexpected split location")
    origin = feature_wall_time(frame["forecast_origin"])
    cutoff = feature_wall_time(frame["feature_cutoff_time"])
    target = feature_wall_time(frame["target_time"])
    if (cutoff != origin - pd.Timedelta(hours=1)).any():
        raise ValueError("feature_cutoff_time is not exactly forecast_origin - 1h")
    if (target != origin + pd.Timedelta(hours=horizon)).any():
        raise ValueError("target_time does not equal forecast_origin + horizon")
    if ((cutoff >= origin) | (origin >= target)).any():
        raise ValueError("Timestamp ordering/leakage guard failed")
    start, end = split_interval(config, experiment_id, split)
    if not ((target >= start) & (target < end)).all():
        raise ValueError(f"target_time is outside the configured {split} interval")
    discharge_violations = validate_discharge_asof(frame, names)
    return {
        "rows": len(frame),
        "feature_count": len(names),
        "rows_with_any_feature_missing": int(frame[names].isna().any(axis=1).sum()),
        "discharge_availability_violations": discharge_violations,
    }
