"""Gold quality audit with the explicitly authorized mixed-source scan exception.

Source row groups may physically contain Test. Normalize timestamps using the
verified legacy convention, then discard records outside the permitted interval
BEFORE quality analysis. This exception is exclusive to this source audit; it
does not authorize Test statistics, preprocessing, training or model evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCOPES = {"train": ("train",), "validation": ("validation",),
          "train-validation": ("train", "validation")}
SOURCE_VALUES = {
    "water_level": ("water_level_mean",),
    "rainfall": ("rainfall_mm",),
    "discharge": ("discharge_m3s",),
    "weather": ("temperature_c", "humidity_pct", "pressure_hpa", "wind_speed", "wind_direction"),
    "tide": ("tide_height_m",),
}
TIDE_METADATA = ("tide_quality_flag", "tide_is_recovered", "tide_recovery_method")
DISCHARGE_METADATA = ("discharge_source_date", "discharge_source_temporal_grain",
                      "discharge_alignment_method", "discharge_is_hourly_observation")
COLUMNS = tuple(dict.fromkeys(
    ["hour_start", "location_id"]
    + [name for names in SOURCE_VALUES.values() for name in names]
    + [f"{source}_{flag}" for source in SOURCE_VALUES for flag in ("present", "usable", "quality_flag")]
    + list(TIDE_METADATA) + list(DISCHARGE_METADATA)
))
MAX_SCAN_ROWS = 200_000


class AuditBlocked(RuntimeError):
    """Audit cannot establish safe access/interpretation; never guess."""


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8-sig") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise AuditBlocked(f"Expected mapping in contract/config: {path}")
    return value


def load_settings(root: Path, scope: str) -> dict[str, Any]:
    if scope not in SCOPES:
        raise AuditBlocked("Only train, validation or train-validation audit is permitted; Test is prohibited")
    config = read_yaml(root / "ml/config/experiment.yaml")
    gold = read_yaml(root / config["data_checks"]["gold_contract"])
    contract = read_yaml(root / config["data_checks"]["ml_source_contract"])
    tz = config["time"]["business_timezone"]
    if tz != gold["time"]["timezone"] or tz != contract["time"]["timezone_for_interpretation"]:
        raise AuditBlocked("Experiment and source contracts disagree about business timezone")
    eid = config["experiment_id"]
    if config["schema_version"] != 2 or set(config["experiments"]) != {eid}:
        raise AuditBlocked("Expected schema v2 with one experiment")
    selected = [config["splitting"]["intervals"][s] for s in SCOPES[scope]]
    intervals = [(pd.Timestamp(x["start_inclusive"]), pd.Timestamp(x["end_exclusive"]))
                 for x in selected]
    test_start = pd.Timestamp(config["splitting"]["intervals"]["test"]["start_inclusive"])
    if any(a.tzinfo is None or b.tzinfo is None or a >= b or b > test_start
           for a, b in intervals):
        raise AuditBlocked("Audit intervals must be timezone-aware, half-open and entirely before Test")
    if any(intervals[i][1] != intervals[i + 1][0] for i in range(len(intervals) - 1)):
        raise AuditBlocked("Requested audit intervals must be contiguous")
    grid = config["features"]["existing_candidate_grid"]
    horizons = config["problem"]["horizons_hours"]
    # Context only, not feature construction: include max lag/window and daily lookback.
    history_hours = max(
        max(grid["hourly_lag_hours"]) + max(horizons),
        max(grid["rolling_window_hours"]) + max(horizons),
        24 + max(horizons),
        24 * max(grid["discharge_lag_days"]) + max(horizons) + 24,
    )
    start, end = intervals[0][0].tz_convert(tz), intervals[-1][1].tz_convert(tz)
    return {"config": config, "gold_contract": gold, "ml_contract": contract,
            "experiment_id": eid, "timezone": tz, "scope": scope,
            "start": start, "end": end, "history_start": start - pd.Timedelta(hours=history_hours),
            "history_hours": history_hours, "horizons": horizons,
            "location_id": config["problem"]["location_id"]}


def legacy_timezone_evidence(root: Path, settings: dict) -> dict:
    """Verify saved Notebook 01 evidence and the corresponding builder, not Test values."""
    policy = "notebook_01_gold_contract_convention_selected_for_experiment"
    if settings["config"]["time"].get("timestamp_interpretation") != policy:
        raise AuditBlocked("Experiment no longer selects the verified legacy timestamp convention")
    notebook_path = root / "ml/notebooks/01_eda_visualization.ipynb"
    builder_path = root / "ml/src/build_features.py"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8-sig"))
    builder = builder_path.read_text(encoding="utf-8-sig")
    expected = "Timezone interpretation: INT96 values matched contract after one UTC-to-business-time conversion."
    verified = False
    for cell in notebook.get("cells", []):
        code = "".join(cell.get("source", []))
        output = "".join("".join(x.get("text", [])) for x in cell.get("outputs", []))
        if expected in output and 'tz_localize("UTC").dt.tz_convert(BUSINESS_TZ)' in code:
            verified = True
    if not verified or 'tz_localize("UTC").dt.tz_convert(BUSINESS_TZ)' not in builder:
        raise AuditBlocked("Notebook/builder evidence contradicts or no longer proves the approved UTC-naive convention")
    return {"mode": "utc_naive", "basis": "User-confirmed legacy convention, saved Notebook 01 output and builder",
            "evidence_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (notebook_path, builder_path)}}


def resolve_timestamp_mode(
    arrow_type: pa.DataType, gold_contract: dict, ml_contract: dict,
    raw_bounds: tuple | None = None, policy: str | None = None, verified_evidence: dict | None = None,
) -> dict[str, str]:
    """Resolve storage interpretation from annotation, explicit contract or footer endpoints."""
    tz = gold_contract["time"]["timezone"]
    if tz != ml_contract["time"]["timezone_for_interpretation"]:
        raise AuditBlocked("Conflicting timezone contracts")
    if not pa.types.is_timestamp(arrow_type):
        raise AuditBlocked("hour_start is not an Arrow timestamp")
    if arrow_type.tz:
        return {"mode": "aware", "stored_timezone": arrow_type.tz,
                "basis": "Arrow timestamp timezone annotation"}
    explicit = ml_contract["time"].get("parquet_naive_timezone")
    if verified_evidence is not None:
        if verified_evidence.get("mode") != "utc_naive" or explicit not in (None, "UTC"):
            raise AuditBlocked("Source contract/evidence contradicts the approved legacy UTC-naive convention")
        return dict(verified_evidence)
    if explicit in ("UTC", tz):
        return {"mode": "utc_naive" if explicit == "UTC" else "local_naive",
                "basis": "Explicit parquet_naive_timezone in source contract"}
    if explicit is not None:
        raise AuditBlocked("Unsupported parquet_naive_timezone in source contract")
    if raw_bounds is None or policy != "notebook_01_gold_contract_convention_selected_for_experiment":
        raise AuditBlocked(
            "Naive/INT96 encoding is ambiguous: no timezone annotation or explicit storage contract, "
            "and contract-matching footer endpoints are unavailable; no +7h guess is allowed")
    start = pd.Timestamp(gold_contract["time"]["start"]).tz_localize(tz)
    end = pd.Timestamp(gold_contract["time"]["end"]).tz_localize(tz)
    raw = pd.DatetimeIndex(raw_bounds)
    matches = []
    for zone, mode in (("UTC", "utc_naive"), (tz, "local_naive")):
        candidate = raw.tz_localize(zone).tz_convert(tz)
        if candidate[0] == start and candidate[-1] == end:
            matches.append(mode)
    if len(matches) != 1:
        raise AuditBlocked("Footer endpoints do not uniquely match both Gold contract endpoints")
    return {"mode": matches[0], "basis": "Unique footer endpoint match under configured experiment convention"}


def normalize_timestamps(values, mode: dict, tz: str) -> pd.DatetimeIndex:
    """Return a new business-time index; never modify the raw timestamp column."""
    result = pd.DatetimeIndex(pd.to_datetime(values))
    if result.isna().any():
        raise AuditBlocked("Null/unparseable timestamp")
    if result.tz is not None:
        return result.tz_convert(tz)  # Already-aware local time must not be shifted again.
    if mode["mode"] not in ("utc_naive", "local_naive"):
        raise AuditBlocked("Naive values contradict timezone-annotated schema")
    return result.tz_localize("UTC" if mode["mode"] == "utc_naive" else tz).tz_convert(tz)


def inspect_and_plan(files: list[Path], settings: dict, evidence: dict,
                     *, mixed_source_audit: bool = False) -> list[tuple]:
    """Read schema/footer only. Validate the complete plan BEFORE any record decoding."""
    groups, types = [], []
    metadata = []
    for path in files:
        with pq.ParquetFile(path) as parquet:
            schema = parquet.schema_arrow
            missing = sorted(set(COLUMNS) - set(schema.names))
            if missing:
                raise AuditBlocked(f"Required source columns missing: {missing}")
            types.append(schema.field("hour_start").type)
            info = {"file": str(path), "rows": parquet.metadata.num_rows,
                    "schema": str(schema.remove_metadata()), "row_groups": []}
            for i in range(parquet.num_row_groups):
                rg = parquet.metadata.row_group(i)
                column = rg.column(schema.get_field_index("hour_start"))
                stats = column.statistics
                bounds = (stats.min, stats.max) if stats and stats.has_min_max else None
                entry = {"index": i, "rows": rg.num_rows, "timestamp_physical_type": column.physical_type,
                         "timestamp_bounds_available": bounds is not None,
                         "timestamp_null_count": stats.null_count if stats else None,
                         "has_column_index": column.has_column_index,
                         "has_offset_index": column.has_offset_index}
                info["row_groups"].append(entry)
                groups.append((path, i, rg.num_rows, bounds, entry))
            metadata.append(info)
    evidence["parquet_metadata"] = metadata
    if not types or any(t != types[0] for t in types):
        raise AuditBlocked("Missing or inconsistent timestamp schema")
    if mixed_source_audit:
        evidence["timestamp_interpretation"] = resolve_timestamp_mode(
            types[0], settings["gold_contract"], settings["ml_contract"],
            verified_evidence=evidence["legacy_timezone_evidence"])
        selected = []
        for path, i, rows, _, entry in groups:
            entry["scan_decision"] = "authorized_source_audit_decode_then_scope_filter"
            if rows:
                selected.append((path, i, rows))
        if not selected or sum(x[2] for x in selected) > MAX_SCAN_ROWS:
            raise AuditBlocked("Mixed source scan is empty or exceeds lightweight audit row budget")
        return selected
    known = [g[3] for g in groups if g[2]]
    raw_bounds = (min(b[0] for b in known), max(b[1] for b in known)) if known and all(known) else None
    reasons = []
    try:
        mode = resolve_timestamp_mode(
            types[0], settings["gold_contract"], settings["ml_contract"], raw_bounds,
            settings["config"]["time"]["timestamp_interpretation"])
        evidence["timestamp_interpretation"] = mode
    except AuditBlocked as exc:
        mode = None
        reasons.append(str(exc))
    selected = []
    for path, i, rows, bounds, entry in groups:
        if not rows:
            continue
        if bounds is None or entry["timestamp_null_count"] != 0:
            entry["scan_decision"] = "blocked_unknown_timestamp_range"
            reasons.append(f"{path.name} row group {i}: cannot prove the group excludes Test records")
            continue
        if mode is None:
            entry["scan_decision"] = "blocked_unresolved_timezone"
            continue
        first, last = normalize_timestamps(bounds, mode, settings["timezone"])
        entry["business_time_min"] = first.isoformat()
        entry["business_time_max"] = last.isoformat()
        if last < settings["history_start"] or first >= settings["end"]:
            entry["scan_decision"] = "skip_outside_scope"
        elif first >= settings["history_start"] and last < settings["end"]:
            entry["scan_decision"] = "read_wholly_within_allowed_scope"
            selected.append((path, i, rows))
        else:
            entry["scan_decision"] = "blocked_mixed_scope"
            reasons.append(f"{path.name} row group {i}: crosses permitted interval; row-level filters are insufficient")
    if reasons:
        raise AuditBlocked("; ".join(reasons))
    if not selected:
        raise AuditBlocked("No row groups proven safe for the requested scope")
    if sum(x[2] for x in selected) > MAX_SCAN_ROWS:
        raise AuditBlocked(f"Planned scan exceeds lightweight audit limit {MAX_SCAN_ROWS} rows")
    return selected


def read_safe_groups(plan: list[tuple], evidence: dict) -> pa.Table:
    """Decode the approved plan; mixed-source audit must filter before analysis."""
    tables = []
    for path, i, _ in plan:
        with pq.ParquetFile(path) as parquet:
            tables.append(parquet.read_row_groups([i], columns=list(COLUMNS), use_threads=False))
        evidence["decoded_row_groups"].append({"file": str(path), "row_group": i})
    return pa.concat_tables(tables)


def restrict_analysis_scope(table: pa.Table, settings: dict, mode: dict) -> tuple[pa.Table, pd.DatetimeIndex]:
    """Only timestamp interpretation precedes filtering; never summarize excluded records."""
    local = normalize_timestamps(table["hour_start"].to_pandas(), mode, settings["timezone"])
    # Recheck the existing convention using only the initial historical timestamp
    # anchor. No Test range/count/quality statistic is computed or exported.
    anchor = pd.Timestamp(settings["gold_contract"]["time"]["start"]).tz_localize(settings["timezone"])
    initial = local[local <= settings["start"]]
    if initial.empty or initial.min() != anchor:
        raise AuditBlocked("Initial historical timestamp contradicts the verified Gold contract anchor; no alternative timezone is selected")
    permitted = (local >= settings["history_start"]) & (local < settings["end"])
    return table.filter(pa.array(permitted)), local[permitted]


def numeric_profile(values: pd.Series, nulls: np.ndarray) -> dict:
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return {"null_in_gold": int(nulls.sum()),
            "nan_or_non_numeric_in_gold": int((np.isnan(numbers) & ~nulls).sum()),
            "positive_infinity": int(np.isposinf(numbers).sum()),
            "negative_infinity": int(np.isneginf(numbers).sum()),
            "finite": int(np.isfinite(numbers).sum())}


def source_valid(frame: pd.DataFrame, source: str) -> pd.Series:
    finite = pd.Series(True, index=frame.index)
    for column in SOURCE_VALUES[source]:
        finite &= np.isfinite(pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float))
    valid = frame[f"{source}_usable"].eq(True) & finite
    if source == "tide":
        valid &= frame["tide_quality_flag"].isin(["OBSERVED", "RECOVERED"])
    return valid.fillna(False)


def value_counts(values: pd.Series) -> dict:
    return {str(k): int(v) for k, v in values.astype(object).where(values.notna(), "<NULL>").value_counts().items()}


def invalid_runs(valid: pd.Series) -> list[dict]:
    """Input is a real-hour calendar. A false slot includes missing Gold or invalid target."""
    runs, start = [], None
    for timestamp, good in valid.items():
        if not good and start is None:
            start = timestamp
        if good and start is not None:
            end = timestamp - pd.Timedelta(hours=1)
            runs.append({"start": start.isoformat(), "end_inclusive": end.isoformat(),
                         "hours": int((end - start) / pd.Timedelta(hours=1)) + 1})
            start = None
    if start is not None:
        end = valid.index[-1]
        runs.append({"start": start.isoformat(), "end_inclusive": end.isoformat(),
                     "hours": int((end - start) / pd.Timedelta(hours=1)) + 1})
    return runs


def summarize_quality(table: pa.Table, settings: dict, mode: dict,
                      business_times: pd.DatetimeIndex | None = None) -> dict:
    """Quality-only summaries; no correlations, features, predictions or metrics."""
    frame = table.to_pandas()
    frame["business_time"] = (business_times if business_times is not None else
                              normalize_timestamps(frame["hour_start"], mode, settings["timezone"]))
    if ((frame["business_time"] < settings["history_start"])
            | (frame["business_time"] >= settings["end"])).any():
        raise AuditBlocked("Analysis records violate the permitted half-open interval")
    if frame["location_id"].isna().any() or not frame["location_id"].eq(settings["location_id"]).all():
        raise AuditBlocked("Null or unexpected location; audit does not silently mix locations")
    duplicate = int(frame.duplicated(["location_id", "business_time"]).sum())
    if duplicate:
        raise AuditBlocked(f"Duplicate location/hour keys: {duplicate}; cannot build unambiguous calendar")
    if not (frame["business_time"] == frame["business_time"].dt.floor("h")).all():
        raise AuditBlocked("Off-hour timestamp in source")
    out_of_order = int(frame["business_time"].diff().lt(pd.Timedelta(0)).sum())
    null_masks = {name: table[name].is_null().to_numpy() for name in COLUMNS}
    frame = frame.set_index("business_time", drop=False)
    flags = {source: source_valid(frame, source).sort_index() for source in SOURCE_VALUES}
    history_grid = pd.date_range(settings["history_start"], settings["end"], freq="h", inclusive="left")
    wl = flags["water_level"].reindex(history_grid, fill_value=False)
    tide = flags["tide"].reindex(history_grid, fill_value=False)
    strict24 = wl.astype(int).rolling(24, min_periods=24).sum().eq(24)
    joint24 = (wl & tide).astype(int).rolling(24, min_periods=24).sum().eq(24)
    years, windows, issues = [], [], []
    for year in range(settings["start"].year, settings["end"].year + 1):
        start = max(settings["start"], pd.Timestamp(f"{year}-01-01", tz=settings["timezone"]))
        end = min(settings["end"], pd.Timestamp(f"{year+1}-01-01", tz=settings["timezone"]))
        if start >= end:
            continue
        calendar = pd.date_range(start, end, freq="h", inclusive="left")
        mask = (frame.index >= start) & (frame.index < end)
        part = frame.loc[mask]
        valid = flags["water_level"].reindex(calendar, fill_value=False)
        runs = invalid_runs(valid)
        distribution = pd.Series([r["hours"] for r in runs], dtype="int64").value_counts().sort_index()
        row = {"year": year, "expected_hours": len(calendar), "gold_rows": len(part),
               "missing_gold_hours": len(calendar) - len(part),
               "water_level_present": int(part.water_level_present.eq(True).sum()),
               "water_level_missing_source_hours": len(calendar) - int(part.water_level_present.eq(True).sum()),
               "water_level_present_but_unusable_flag": int((part.water_level_present.eq(True) & ~part.water_level_usable.eq(True)).sum()),
               "water_level_present_but_invalid_target": int((part.water_level_present.eq(True) & ~source_valid(part, "water_level")).sum()),
               "target_valid": int(valid.sum()), "target_invalid_hours": int((~valid).sum()),
               "first_7_business_hours_target_valid": int(valid.iloc[:7].sum()),
               "last_7_business_hours_target_valid": int(valid.iloc[-7:].sum()),
               "target_numeric": numeric_profile(part.water_level_mean, null_masks["water_level_mean"][mask]),
               "invalid_target_run_count": len(runs), "invalid_target_runs": runs,
               "invalid_target_run_length_distribution": {str(k): int(v) for k, v in distribution.items()},
               "longest_invalid_target_run": max(runs, key=lambda r: r["hours"]) if runs else None,
               "sources": {}}
        # Explain old stored-year vs business-year differences using permitted
        # records only. Never inspect next year's Test boundary for reconciliation.
        raw_years = pd.to_datetime(part.hour_start).dt.year
        row["raw_timestamp_year_counts_for_valid_targets_in_allowed_year"] = value_counts(
            raw_years[source_valid(part, "water_level")])
        for source, columns in SOURCE_VALUES.items():
            source_ok = source_valid(part, source)
            usable = part[f"{source}_usable"].eq(True)
            present = part[f"{source}_present"].eq(True)
            quality = {"present": int(present.sum()), "usable_flag": int(usable.sum()),
                       "valid_numeric_usable": int(source_ok.sum()), "unusable_flag": int((~usable).sum()),
                       "usable_but_not_present": int((usable & ~present).sum()),
                       "usable_but_invalid": int((usable & ~source_ok).sum()),
                       "quality_flags": value_counts(part[f"{source}_quality_flag"]),
                       "numeric_columns": {c: numeric_profile(part[c], null_masks[c][mask]) for c in columns}}
            quality["usable_without_quality_flag"] = int((usable & part[f"{source}_quality_flag"].isna()).sum())
            accepted = settings["gold_contract"].get("sources", {}).get(source, {}).get("usable_flags")
            quality["usable_outside_gold_quality_flags"] = (
                int((usable & ~part[f"{source}_quality_flag"].isin(accepted)).sum()) if accepted else None)
            if quality["usable_but_not_present"] or quality["usable_but_invalid"]:
                issues.append(f"{year}/{source}: inconsistent usable/present/finite/quality flags")
            if quality["usable_without_quality_flag"] or quality["usable_outside_gold_quality_flags"]:
                issues.append(f"{year}/{source}: usable flag contradicts source quality metadata")
            row["sources"][source] = quality
        tq = row["sources"]["tide"]
        supported = part.tide_quality_flag.isin(["OBSERVED", "RECOVERED"])
        recovered = part.tide_quality_flag.eq("RECOVERED")
        tq.update({"observed": int(part.tide_quality_flag.eq("OBSERVED").sum()),
                   "recovered": int(recovered.sum()),
                   "invalid_under_ml_policy": int((~source_valid(part, "tide")).sum()),
                   "metadata_counts": {c: value_counts(part[c]) for c in TIDE_METADATA + ("tide_present", "tide_usable")},
                   "recovered_flag_mismatch": int((supported & (part.tide_is_recovered.isna() | recovered.ne(part.tide_is_recovered.eq(True)))).sum()),
                   "recovered_without_method": int((recovered & (part.tide_recovery_method.isna() | part.tide_recovery_method.eq(""))).sum()),
                   "method_without_recovered": int((~recovered & part.tide_recovery_method.notna()).sum())})
        if any(tq[k] for k in ("recovered_flag_mismatch", "recovered_without_method", "method_without_recovered")):
            issues.append(f"{year}/tide: inconsistent recovery metadata")
        dq = row["sources"]["discharge"]
        dates = pd.to_datetime(part.discharge_source_date, errors="coerce")
        dq["metadata_violations"] = {
            "source_date_missing_or_not_expanded_local_day": int((dates.isna() | dates.dt.date.ne(pd.Series(part.index.date, index=part.index))).sum()),
            "not_daily": int((~part.discharge_source_temporal_grain.eq("DAILY")).sum()),
            "not_daily_expanded": int((~part.discharge_alignment_method.eq("DAILY_EXPANDED")).sum()),
            "not_hourly_observation_false": int((~part.discharge_is_hourly_observation.eq(False)).sum())}
        if any(dq["metadata_violations"].values()):
            issues.append(f"{year}/discharge: inconsistent daily metadata")
        daily = part.groupby(dates.dt.date, dropna=False)[["discharge_m3s", "discharge_quality_flag", "discharge_usable"]].nunique(dropna=False)
        dq["days_with_conflicting_expanded_copies"] = int(daily.gt(1).any(axis=1).sum())
        if dq["days_with_conflicting_expanded_copies"]:
            issues.append(f"{year}/discharge: expanded copies disagree within source date")
        if row["missing_gold_hours"]:
            issues.append(f"{year}: missing Gold timeline slots")
        years.append(row)
        targets = valid.index[valid]
        for horizon in settings["horizons"]:
            cutoff = targets - pd.Timedelta(hours=int(horizon) + 1)
            windows.append({"target_year": year, "horizon_hours": horizon,
                            "target_valid": len(targets), "history_hours": 24,
                            "cutoff_rule": "target_time - horizon - 1h",
                            "all24_water_level_valid": int(strict24.reindex(cutoff, fill_value=False).sum()),
                            "all24_water_level_and_tide_valid": int(joint24.reindex(cutoff, fill_value=False).sum()),
                            "water_level_coverage_pct": round(100 * strict24.reindex(cutoff, fill_value=False).mean(), 4) if len(targets) else None})
    before = frame[frame.index < settings["start"]]
    # Parquet has no row-order guarantee, and neither source contract requires
    # sorted physical storage. Preserve the finding; calendar calculations above
    # already use exact timestamps, sorted flags and a complete real-hour grid.
    warnings = (["Physical rows are not timestamp-sorted; use timestamp ordering before sequence construction"]
                if out_of_order else [])
    return {"status": "REVIEW" if issues else "PASS", "quality_issues": issues,
            "quality_warnings": warnings,
            "yearly": years, "strict24_history_quality_only": windows,
            "timeline": {"duplicate_location_hour": duplicate, "out_of_order_transitions": out_of_order,
                         "history_start": settings["history_start"].isoformat(),
                         "audit_start": settings["start"].isoformat(), "audit_end_exclusive": settings["end"].isoformat(),
                         "actual_allowed_time_min": frame.index.min().isoformat() if len(frame) else None,
                         "actual_allowed_time_max": frame.index.max().isoformat() if len(frame) else None,
                         "permitted_history_hours_read": len(before),
                         "history_water_level_valid_hours": int(source_valid(before, "water_level").sum()),
                         "history_tide_valid_hours": int(source_valid(before, "tide").sum()),
                         "missing_history_clock_slots": int((~history_grid[history_grid < settings["start"]].isin(before.index)).sum()),
                         "raw_hour_start_preserved": True},
            "availability": {
                "tide_gold_usable_is_not_lag_window_completeness": True,
                "complete_history_is_not_proof_of_available_at": True,
                "tide_available_at": "not_verified",
                "tide_source_file": "not_present_in_current_Gold_export",
                "discharge_rule": settings["config"]["features"]["discharge"]["availability_rule"],
                "discharge_publication_time": "unverified; no rule change in this audit",
                "wind_speed_unit": settings["ml_contract"].get("units", {}).get("wind_speed"),
                "lstm_missingness_policy": "not_selected_by_this_audit"}}


def write_outputs(report: dict, root: Path, output: Path | None) -> Path:
    audit_root = (root / "ml/outputs/audit").resolve()
    destination = output.resolve() if output else audit_root / (
        report["experiment_id"] + "_step3_gold_quality_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8])
    if destination == audit_root or not destination.is_relative_to(audit_root):
        raise AuditBlocked("Output must be a new experiment/step directory under ml/outputs/audit")
    if destination.exists():
        raise AuditBlocked(f"Refusing to overwrite existing audit output: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Gold Quality Audit - Step 3", "", f"- Experiment: {report['experiment_id']}",
             f"- Status: **{report['status']}**", f"- Scope: {report['scope']}",
             f"- Allowed business-time records: [{report['history_start']}, {report['audit_end_exclusive']})",
             f"- Decoded row groups: {len(report['decoded_row_groups'])}",
             "- Mixed row groups may be physically decoded under the source-audit-only exception.",
             "- All quality analysis and outputs exclude Test; no Test statistics/records are exported.",
             "- No authorization for Test preprocessing, feature selection, training or evaluation.", ""]
    if report.get("blocked_reason"):
        lines += ["## Blocked", "", report["blocked_reason"], "",
                  "No quality counts were inferred from old reports. Resolve the recorded evidence",
                  "conflict without changing Gold or broadening the analysis interval.", ""]
    else:
        lines += ["## Target quality", "", "| Year | Hours | Valid target | Invalid target | Longest invalid run |",
                  "|---|---:|---:|---:|---:|"]
        for row in report["quality"]["yearly"]:
            longest = row["longest_invalid_target_run"]
            lines.append(f"| {row['year']} | {row['expected_hours']} | {row['target_valid']} | {row['target_invalid_hours']} | {longest['hours'] if longest else 0} |")
        pd.DataFrame(report["quality"]["strict24_history_quality_only"]).to_csv(
            destination / "strict24_history_quality.csv", index=False)
        runs = [{"year": row["year"], **run} for row in report["quality"]["yearly"]
                for run in row["invalid_target_runs"]]
        pd.DataFrame(runs, columns=["year", "start", "end_inclusive", "hours"]).to_csv(
            destination / "invalid_target_runs.csv", index=False)
        lines += ["", "## Strict 24-hour history (quality only)", "",
                  "| Target year | Horizon | Valid targets | Complete WL history | Coverage (%) | Complete WL + Tide history |",
                  "|---|---:|---:|---:|---:|---:|"]
        for w in report["quality"]["strict24_history_quality_only"]:
            lines.append(f"| {w['target_year']} | +{w['horizon_hours']}h | {w['target_valid']} | {w['all24_water_level_valid']} | {w['water_level_coverage_pct']} | {w['all24_water_level_and_tide_valid']} |")
        lines += ["", "Coverage denominator is the valid targets of that year; this is not an LSTM dataset or policy.",
                  "", "## Source quality", "", "| Year | Rain valid | Discharge valid | Weather valid | Tide OBSERVED | Tide RECOVERED | Tide invalid |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for row in report["quality"]["yearly"]:
            s = row["sources"]
            lines.append(f"| {row['year']} | {s['rainfall']['valid_numeric_usable']} | {s['discharge']['valid_numeric_usable']} | {s['weather']['valid_numeric_usable']} | {s['tide']['observed']} | {s['tide']['recovered']} | {s['tide']['invalid_under_ml_policy']} |")
        lines += ["", "## Timeline and historical context", "", "```json",
                  json.dumps(report["quality"]["timeline"], indent=2), "```", "",
                  "## Availability and provenance limits", "", "```json",
                  json.dumps(report["quality"]["availability"], indent=2), "```", "",
                  "Full yearly flags, null/non-finite counts, recovery metadata and missing-run lengths are in audit_report.json.",
                  "", "## Findings", ""]
        lines += [f"- {issue}" for issue in report["quality"]["quality_issues"]] or ["- No quality metadata contradictions detected."]
        lines += [f"- WARNING: {warning}" for warning in report["quality"]["quality_warnings"]]
    lines += ["## Limits", "", "- INT96 writer semantics require evidence; no automatic +7h guess.",
              "- Usable Tide / complete lag history / proven source availability are distinct.",
              "- No feature engineering, LSTM dataset, imputation policy or model selection is performed.", ""]
    (destination / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    return destination


def run_audit(root: Path, scope: str = "train-validation",
              input_path: Path | None = None, output: Path | None = None,
              *, mixed_source_audit: bool = True) -> tuple[dict, Path]:
    settings = load_settings(root, scope)  # Contract and safe scope BEFORE Parquet interpretation.
    source = input_path or root / settings["config"]["data_checks"]["expected_dataset"]
    files = sorted(source.rglob("*.parquet")) if source.is_dir() else [source]
    if not files or any(not p.is_file() or p.is_symlink() for p in files):
        raise AuditBlocked("Missing input Parquet files or unsupported symbolic link")
    # Integrity hashes are byte-level verification, not decoding target records.
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    report = {"experiment_id": settings["experiment_id"], "step": "step3_gold_quality",
              "generated_at_utc": datetime.now(timezone.utc).isoformat(), "scope": scope,
              "business_timezone": settings["timezone"], "audit_start": settings["start"].isoformat(),
              "audit_end_exclusive": settings["end"].isoformat(),
              "history_start": settings["history_start"].isoformat(),
              "decoded_row_groups": [], "status": "BLOCKED",
              "scan_strategy": "authorized_mixed_source_decode_normalize_then_filter" if mixed_source_audit else "metadata_proven_whole_row_groups_only",
              "test_use_policy": {"physical_decode_allowed_for_source_audit_only": mixed_source_audit,
                                  "quality_statistics": False, "record_export": False,
                                  "preprocessing_fit": False, "feature_selection": False,
                                  "training": False, "model_evaluation": False},
              "integrity_sha256_before": hashes}
    try:
        if mixed_source_audit:
            report["legacy_timezone_evidence"] = legacy_timezone_evidence(root, settings)
        plan = inspect_and_plan(files, settings, report, mixed_source_audit=mixed_source_audit)
        table = read_safe_groups(plan, report)
        business_times = None
        if mixed_source_audit:
            table, business_times = restrict_analysis_scope(table, settings, report["timestamp_interpretation"])
        report["quality"] = summarize_quality(table, settings, report["timestamp_interpretation"], business_times)
        report["status"] = report["quality"]["status"]
    except AuditBlocked as exc:
        report["blocked_reason"] = str(exc)
    after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    report["gold_hash_unchanged"] = hashes == after
    if hashes != after:
        report["status"] = "BLOCKED"
        report["blocked_reason"] = "Gold changed during audit"
    return report, write_outputs(report, root, output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--input", type=Path, default=None, help="Gold source; mixed row groups are authorized for this quality audit only")
    parser.add_argument("--scope", choices=tuple(SCOPES), default="train-validation",
                        help="Allowed quality scope only; no Test option")
    parser.add_argument("--output", type=Path, default=None,
                        help="New directory under ml/outputs/audit; default contains experiment ID, step and unique run ID")
    args = parser.parse_args()
    print(f"Analysis scope: {args.scope}; mixed source decoding is authorized ONLY for this audit. Test analysis/export is prohibited.")
    try:
        report, output = run_audit(args.project_root.resolve(), args.scope, args.input, args.output)
    except (AuditBlocked, KeyError, ValueError, OSError) as exc:
        print(f"BLOCKED: {exc}")
        return 2
    print(f"Status: {report['status']}; decoded row groups: {len(report['decoded_row_groups'])}")
    print(f"Gold hash unchanged: {report['gold_hash_unchanged']}")
    print(f"Audit output: {output}")
    if report.get("blocked_reason"):
        print(f"BLOCKED: {report['blocked_reason']}")
    return 0 if report["status"] == "PASS" else 2 if report["status"] == "BLOCKED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
