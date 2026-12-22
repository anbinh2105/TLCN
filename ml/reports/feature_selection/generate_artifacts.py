"""Train-only descriptive feature analysis for ML V1. No fitting or official manifest writes.

Input: validated candidate Parquet, whose UTC annotation encodes business wall-clock
values. Strip that annotation without shifting hours. Filter target_time and valid
target BEFORE constructing numeric/lineage analysis arrays. Mixed Train/Validation
row groups may be decoded physically; no Validation statistic is calculated.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import uuid
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ml/src"))
import build_features as builder

TRAIN_START = np.datetime64("2021-01-01", "us")
TRAIN_END = np.datetime64("2024-01-01", "us")
HORIZONS = (1, 3, 6)
REDUNDANCY_THRESHOLD = .98
NEAR_CONSTANT_SHARE = .99
WALL_CLOCK_REPRESENTATION = "business wall-clock columns in UTC Spark session"


def wall_time(column):
    """UTC session values already represent Vietnam wall-clock hours; do not tz_convert."""
    return pc.cast(column, pa.timestamp("us")).to_numpy(zero_copy_only=False)


def train_mask(times, horizons):
    return ((times >= TRAIN_START) & (times < TRAIN_END)
            & np.isin(horizons, HORIZONS))


def finite_association(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return n, np.nan, np.nan
    r = float(np.corrcoef(x, y)[0, 1])
    rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    return n, r, rho


def column_roles(columns, candidates):
    sample = {"location_id", "forecast_origin", "horizon_hours", "experiment_id", "feature_cutoff_time"}
    target = {"target_time", "target_water_level", "target_usable", "target_is_valid"}
    if set(candidates) & (sample | target) or any(n.endswith(("_provenance", "_source_date", "_source_age_days")) for n in candidates):
        raise ValueError("Sample, target and provenance columns cannot be predictors")
    roles = {}
    for name in columns:
        if name in candidates: role = "candidate_predictor"
        elif name in sample: role = "sample_identifier_or_cutoff"
        elif name in target: role = "current_target_or_target_validity"
        elif name.endswith(("_provenance", "_source_date", "_source_age_days")): role = "lineage_only"
        else: raise ValueError(f"Unclassified column: {name}")
        roles[name] = role
    return roles


def load_train(root=ROOT, input_path=None):
    """Return three separate valid-Train cohorts; no pooled-horizon inference."""
    config, _ = builder.load_configuration(root)
    path = Path(input_path) if input_path else root / "ml/data/features" / builder.EXPERIMENT_ID / "train-validation/candidates"
    manifest = json.loads((path / "_candidate_schema.json").read_text(encoding="utf-8"))
    validation = json.loads((path / "_export_validation.json").read_text(encoding="utf-8"))
    if manifest["experiment_id"] != builder.EXPERIMENT_ID or validation["status"] != "PASS":
        raise ValueError("Input must be the validated ML V1 candidate dataset")
    if manifest["timestamp_representation"] != WALL_CLOCK_REPRESENTATION or manifest["test_features_exported"]:
        raise ValueError("Unexpected timestamp representation or Test-containing artifact")
    definitions, names, _ = builder._make_feature_metadata()
    names = list(manifest["candidate_columns"])
    if set(names) != set(definitions) or len(names) != len(set(names)):
        raise ValueError("Candidate manifest does not match actual builder definitions")
    schema = pq.ParquetDataset(path).schema
    for time_column in ["target_time", "forecast_origin", "feature_cutoff_time"]:
        time_type = schema.field(time_column).type
        if not pa.types.is_timestamp(time_type) or time_type.tz not in (None, "UTC"):
            raise ValueError("Candidate timestamp schema conflicts with the UTC-session business-clock convention")
    roles = column_roles(schema.names, names)
    if len(schema) != builder.feature_count()["total_output_columns"]:
        raise ValueError("Candidate schema size drift")
    for name, d in definitions.items():
        if d["group"] != "time" and d["latest_source_offset_hours"] > -1:
            raise ValueError(f"Future-observation definition: {name}")
    groups, counts = defaultdict(list), defaultdict(lambda: {"candidate_train_rows": 0, "valid_target_rows": 0})
    metadata = ["location_id", "experiment_id", "forecast_origin", "feature_cutoff_time", "target_time",
                "horizon_hours", "target_water_level", "target_usable", "target_is_valid"]
    lineage = [f"tide_lag_{lag}h_provenance" for lag in builder.LAGS_HOURS]
    lineage += [f"tide_roll_{w}h_provenance" for w in builder.ROLLING_HOURS]
    dates = [f"discharge_lag_{d}d_source_date" for d in builder.DISCHARGE_LAGS_DAYS]
    for file in sorted(path.glob("*.parquet")):
        with pq.ParquetFile(file) as parquet:
            for batch in parquet.iter_batches(batch_size=1024, columns=metadata + names + lineage + dates, use_threads=False):
                times = wall_time(batch["target_time"])
                h = batch["horizon_hours"].to_numpy(zero_copy_only=False)
                scoped = batch.filter(pa.array(train_mask(times, h)))
                if not scoped.num_rows:
                    continue
                # Target quality is checked ONLY after the Train interval filter.
                y = scoped["target_water_level"].to_numpy(zero_copy_only=False)
                usable = scoped["target_usable"].to_numpy(zero_copy_only=False).astype(bool)
                flagged = scoped["target_is_valid"].to_numpy(zero_copy_only=False).astype(bool)
                valid = usable & np.isfinite(y)
                if not np.array_equal(flagged, valid):
                    raise ValueError("Inconsistent Train target validity")
                for horizon in HORIZONS:
                    counts[horizon]["candidate_train_rows"] += int(pc.sum(pc.cast(pc.equal(scoped["horizon_hours"], horizon), pa.int64())).as_py() or 0)
                selected = scoped.filter(pa.array(valid))
                if not selected.num_rows:
                    continue
                columns = {c: selected[c].to_numpy(zero_copy_only=False) for c in names}
                columns["target_water_level"] = selected["target_water_level"].to_numpy(zero_copy_only=False)
                columns["target_time"] = wall_time(selected["target_time"])
                columns["forecast_origin"] = wall_time(selected["forecast_origin"])
                columns["horizon_hours"] = selected["horizon_hours"].to_numpy(zero_copy_only=False)
                pdf = pd.DataFrame(columns)
                if not (selected["location_id"].to_pylist() == [config["problem"]["location_id"]] * selected.num_rows):
                    raise ValueError("Unexpected location")
                if set(selected["experiment_id"].to_pylist()) != {builder.EXPERIMENT_ID}:
                    raise ValueError("Unexpected experiment ID")
                origins = pdf.forecast_origin.to_numpy(dtype="datetime64[us]")
                if not np.all(wall_time(selected["feature_cutoff_time"]) == origins - np.timedelta64(1, "h")):
                    raise ValueError("Observed cutoff is not origin-1h")
                if not np.all(pdf.target_time.to_numpy(dtype="datetime64[us]") == origins + pdf.horizon_hours.to_numpy() * np.timedelta64(1, "h")):
                    raise ValueError("Incorrect target alignment")
                for lag in builder.LAGS_HOURS:
                    source = selected[f"tide_lag_{lag}h_provenance"]
                    source_time = wall_time(pc.struct_field(source, "source_time"))
                    known = ~np.isnat(source_time)
                    if not np.all(source_time[known] == origins[known] - np.timedelta64(lag, "h")):
                        raise ValueError("Tide lag provenance alignment")
                    recovered = pc.fill_null(pc.struct_field(source, "is_recovered"), False).to_numpy(zero_copy_only=False)
                    finite = np.isfinite(pdf[f"tide_lag_{lag}h"].to_numpy(dtype=float))
                    pdf[f"_lineage_tide_lag_{lag}h"] = np.where(finite, recovered.astype(np.int8), -1)
                for window in builder.ROLLING_HOURS:
                    array = selected[f"tide_roll_{window}h_provenance"]
                    offsets = array.offsets.to_numpy(zero_copy_only=False)
                    flat = array.flatten()
                    offsets = offsets - offsets[0]
                    recovered = pc.fill_null(pc.struct_field(flat, "is_recovered"), False).to_numpy(zero_copy_only=False)
                    prefix = np.r_[0, np.cumsum(recovered, dtype=np.int64)]
                    recovered_count = prefix[offsets[1:]] - prefix[offsets[:-1]]
                    finite = np.isfinite(pdf[f"tide_roll_mean_{window}h"].to_numpy(dtype=float))
                    pdf[f"_lineage_tide_roll_{window}h"] = np.where(finite, (recovered_count > 0).astype(np.int8), -1)
                for days in builder.DISCHARGE_LAGS_DAYS:
                    source = selected[f"discharge_lag_{days}d_source_date"].to_numpy(zero_copy_only=False).astype("datetime64[D]")
                    finite = np.isfinite(pdf[f"discharge_lag_{days}d"].to_numpy(dtype=float))
                    if not np.all(source[finite] == origins[finite].astype("datetime64[D]") - np.timedelta64(days, "D")):
                        raise ValueError("Discharge source_date availability violation")
                for horizon, part in pdf.groupby("horizon_hours"):
                    groups[int(horizon)].append(part)
                    counts[int(horizon)]["valid_target_rows"] += len(part)
    data = {}
    for horizon in HORIZONS:
        if not groups[horizon]: raise ValueError(f"No valid Train data for horizon {horizon}")
        frame = pd.concat(groups[horizon], ignore_index=True).sort_values("target_time").reset_index(drop=True)
        if frame.duplicated(["target_time", "horizon_hours"]).any(): raise ValueError("Duplicate Train target keys")
        if frame.duplicated(["forecast_origin", "horizon_hours"]).any(): raise ValueError("Duplicate Train origin keys")
        if not frame.target_time.dt.year.isin([2021, 2022, 2023]).all(): raise ValueError("Train isolation failure")
        data[horizon] = frame
    return data, names, definitions, schema, roles, counts, path


def feature_risks(name, definition):
    if definition["group"] == "tide":
        return "conditional_hindcast", "available_at_unverified;recovered_not_proof_of_availability;external_tide_reference"
    if definition["group"] == "discharge":
        return "conditional_hindcast", "publication_time_unverified;source_date_strictly_before_origin_day"
    if name.startswith("wind_speed"):
        return "review_before_selection", "wind_speed_unit_TO_BE_VERIFIED;hourly_publication_latency_unverified"
    if definition["group"] == "time":
        return "known_at_origin", ""
    return "conditional_hindcast", "hourly_aggregate_publication_latency_unverified;timestamp_cutoff_verified"


def analyze_features(data, names, definitions):
    rows, coverage = [], []
    subsets = {g: [n for n in names if definitions[n]["group"] == g] for g in sorted({d["group"] for d in definitions.values()})}
    subsets.update({"water_level_lags": [n for n in names if n.startswith(("wl_mean_lag_", "wl_range_lag_"))],
                    "tide_lags": [n for n in names if n.startswith("tide_lag_")],
                    "tide_rolling": [n for n in names if n.startswith("tide_roll_")]})
    for w in [6, 12, 24]:
        subsets[f"water_level_rolling_{w}h"] = [n for n in names if n.startswith("wl_mean_roll_") and n.endswith(f"_{w}h")]
    subsets["all_candidates"] = names
    for h, frame in data.items():
        for period in ["train_all", 2021, 2022, 2023]:
            part = frame if period == "train_all" else frame[frame.target_time.dt.year.eq(period)]
            y = part.target_water_level.to_numpy(dtype=float)
            for name in names:
                values = part[name].to_numpy(dtype=float)
                finite = np.isfinite(values)
                x = values[finite]
                unique, frequency = np.unique(x, return_counts=True)
                share = float(frequency.max() / len(x)) if len(x) else np.nan
                n, r, rho = finite_association(values, y)
                q = np.quantile(x, [.05, .25, .5, .75, .95]) if len(x) else [np.nan] * 5
                rows.append({"period": str(period), "horizon_hours": h, "feature": name, "group": definitions[name]["group"],
                             "target_valid_n": len(part), "finite_n": len(x), "missing_n": int(part[name].isna().sum()),
                             "nonfinite_nonnull_n": int((~finite & part[name].notna().to_numpy()).sum()),
                             "missing_pct": 100 * (1 - len(x) / len(part)), "n_unique": len(unique),
                             "all_null": not len(x), "constant_nonnull": len(unique) == 1, "dominant_value_share": share,
                             "near_constant_99pct": bool(len(unique) > 1 and share >= NEAR_CONSTANT_SHARE),
                             "mean": float(np.mean(x)) if len(x) else np.nan, "std": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
                             "min": float(np.min(x)) if len(x) else np.nan, "p05": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4],
                             "max": float(np.max(x)) if len(x) else np.nan, "n_pairs": n, "pair_coverage_pct": 100*n/len(part),
                             "pearson_r": r, "spearman_rho": rho})
            for group, columns in subsets.items():
                values = part[columns].to_numpy(dtype=float)
                finite = np.isfinite(values)
                coverage.append({"record_type": "group_completeness", "period": str(period), "horizon_hours": h,
                                 "group_or_feature": group, "cohort": "all_valid_targets", "target_valid_n": len(part),
                                 "feature_count": len(columns), "n": int(finite.all(axis=1).sum()), "coverage_pct": 100*finite.all(axis=1).mean(),
                                 "mean_missing_pct": 100*(~finite).mean(), "pearson_r": np.nan, "spearman_rho": np.nan})
            for name in [n for n in names if definitions[n]["group"] == "tide"]:
                provenance = definitions[name]["provenance_column"].replace("_provenance", "")
                status = part["_lineage_" + provenance]
                for flag, label in [(0, "OBSERVED_only"), (1, "RECOVERED_in_source_or_window")]:
                    cohort = part[status.eq(flag)]
                    n, r, rho = finite_association(cohort[name], cohort.target_water_level)
                    coverage.append({"record_type": "tide_recovery_association", "period": str(period), "horizon_hours": h,
                                     "group_or_feature": name, "cohort": label, "target_valid_n": len(part), "feature_count": 1,
                                     "n": n, "coverage_pct": 100*n/len(part), "mean_missing_pct": np.nan, "pearson_r": r, "spearman_rho": rho})
        print(f"Train analysis completed: +{h}h, {len(frame)} valid targets", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def redundancy(data, names, definitions):
    """Pairwise-complete Pearson, centered for numeric stability; constants excluded."""
    rows = []
    for h, frame in data.items():
        variable = [n for n in names if frame[n].nunique(dropna=True) > 1]
        values = frame[variable].to_numpy(dtype=float)
        mask = np.isfinite(values)
        means = np.divide(np.where(mask, values, 0.).sum(axis=0), mask.sum(axis=0))
        centered = np.where(mask, values - means, 0.)
        valid = mask.astype(float)
        n = valid.T @ valid
        sums = centered.T @ valid
        squares = (centered*centered).T @ valid
        cross = centered.T @ centered
        denominator = np.maximum(n, 1)
        cov = cross - sums*sums.T/denominator
        var = np.maximum(squares-sums*sums/denominator, 0)
        den = np.sqrt(var*var.T)
        matrix = np.divide(cov, den, out=np.full_like(cov, np.nan), where=(den > 0) & (n >= 3))
        for i, j in zip(*np.where(np.triu(np.abs(matrix) >= REDUNDANCY_THRESHOLD, 1))):
            left, right = variable[i], variable[j]
            rows.append({"horizon_hours": h, "feature_a": left, "feature_b": right,
                         "group_a": definitions[left]["group"], "group_b": definitions[right]["group"],
                         "n_pairs": int(n[i,j]), "pair_coverage_pct": 100*n[i,j]/len(frame), "pearson_r": float(np.clip(matrix[i,j], -1, 1)),
                         "same_source": definitions[left].get("source") == definitions[right].get("source")})
    return pd.DataFrame(rows, columns=["horizon_hours","feature_a","feature_b","group_a","group_b","n_pairs","pair_coverage_pct","pearson_r","same_source"])


def validate_proposal(sets, names, definitions, statistics):
    candidates = set(names)
    for label, selected in sets.items():
        if len(selected) != len(set(selected)) or not set(selected) <= candidates:
            raise ValueError(f"Duplicate or non-candidate in {label}")
        forbidden = [n for n in selected if feature_risks(n, definitions[n])[0] == "review_before_selection"]
        if forbidden: raise ValueError(f"Unresolved default-selection risk: {forbidden}")
        for n in selected:
            stat = statistics[(statistics.feature == n) & (statistics.period == "train_all")]
            if stat.empty or stat.all_null.any() or stat.constant_nonnull.any():
                raise ValueError(f"Uninformative proposed feature: {n}")
    if not set(sets["minimal"]) < set(sets["core"]) < set(sets["extended"]):
        raise ValueError("Feature sets must be strict nested subsets")
    if any(definitions[n]["group"] not in {"water_level","time"} for n in sets["minimal"]):
        raise ValueError("Minimal contains a non-water/time group")
    if not {"rainfall","discharge","weather","tide"} <= {definitions[n]["group"] for n in sets["core"]}:
        raise ValueError("Core must represent every added source")
    if any(definitions[n]["group"] not in {"water_level","tide"} for n in set(sets["extended"])-set(sets["core"])):
        raise ValueError("Extended additions must be water level/Tide history")


def propose_feature_sets(statistics, pairs, names, definitions):
    """Reviewed Train evidence plus source/time-scale roles, not top-k ranking.

    No legacy manifest is read. Counts follow the nominated measurement roles;
    this is a common proposal for all horizons, never an official feature order.
    """
    minimal = ["wl_mean_lag_1h", "wl_mean_lag_3h", "wl_mean_lag_6h", "wl_mean_lag_12h", "wl_mean_lag_24h",
               "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
    multisource = ["rain_lag_1h", "rain_sum_roll_6h", "rain_sum_roll_24h",
                   "discharge_lag_1d", "discharge_lag_7d",
                   "temperature_lag_1h", "humidity_lag_1h", "pressure_lag_1h",
                   "tide_lag_1h", "tide_lag_24h"]
    additional_history = ["wl_mean_lag_48h", "wl_mean_lag_72h", "wl_mean_roll_mean_24h", "wl_mean_roll_std_12h",
                          "tide_lag_48h", "tide_lag_72h", "tide_roll_std_12h"]
    sets = {"minimal": minimal, "core": minimal + multisource, "extended": minimal + multisource + additional_history}
    validate_proposal(sets, names, definitions, statistics)
    reasons = {
        "recent_water_level": "Mực nước tại 1/3/6h mô tả mức hiện tại và diễn biến gần. Không loại lag chỉ vì r đổi dấu theo horizon; không đồng thời chọn lag 2h và rolling mean 3h gần trùng nhau.",
        "half_day_and_day_history": "Lag 12/24h biểu diễn lịch sử ở thang nửa ngày/ngày. Lag 24h có liên hệ mạnh, ổn định theo năm ở +1h; đây không phải khẳng định chu kỳ triều đúng bằng 24h.",
        "cycles": "Giữ từng cặp sin/cos giờ và ngày trong năm để biểu diễn pha, biết trước tại origin. Không ưu tiên chu kỳ tuần vì thiếu cơ sở thủy văn trong bài toán này; r thấp không đủ để bác bỏ giá trị của chu kỳ giờ.",
        "rainfall": "Ba thang mưa gần nhất, tích lũy 6h và 24h; coverage Train đầy đủ. Giữ nguồn mưa dù liên hệ đơn biến thấp vì cơ chế có thể phi tuyến và nhiệm vụ cần kiểm tra đa nguồn.",
        "discharge": "Lag 1 ngày và 7 ngày đại diện mức gần nhất và lịch sử tuần, đầy đủ trên Train. Không nhân thêm lag 2/3 ngày vốn tương quan rất cao với lag liền kề. Availability công bố vẫn chỉ là giả định hindcast.",
        "weather": "Giữ quan trắc mới nhất của nhiệt độ, độ ẩm, áp suất với đơn vị đã khai báo và coverage đầy đủ. Chưa đề xuất wind_speed vì đơn vị chưa xác minh; chưa nhân toàn bộ lag/rolling weather. Không khẳng định các weather candidates còn lại vô ích.",
        "core_tide": "Tide lag 1h và 24h mô tả nguồn ngoại sinh gần nhất và lịch sử ngày; hữu ích khác nhau theo horizon. OBSERVED và RECOVERED đều được nhận; chỉ có giá trị cho hindcast khi availability chưa được chứng minh.",
        "extended_water_level": "Thêm lag 48/72h và rolling mean 24h/std 12h. Lags nhiều ngày bổ sung bộ nhớ, mean/std mô tả nền và biến động; rolling 24h và std 12h có association nổi bật ở +6h với coverage Train còn cao.",
        "extended_tide": "Thêm Tide lag 48/72h và std 12h để thử lợi ích của lịch sử dài hơn/biến động. Lag 72h nổi bật ở +6h; không suy ra đây là phương án dự báo tốt nhất trước kiểm chứng mô hình."
    }
    memberships = {}
    for name in sets["extended"]:
        if name in minimal:
            reason = "cycles" if definitions[name]["group"] == "time" else "half_day_and_day_history" if name.endswith(("12h", "24h")) else "recent_water_level"
        elif name in multisource:
            reason = {"rainfall": "rainfall", "discharge": "discharge", "weather": "weather", "tide": "core_tide"}[definitions[name]["group"]]
        else:
            reason = "extended_tide" if definitions[name]["group"] == "tide" else "extended_water_level"
        evidence = statistics[(statistics.feature == name) & (statistics.period == "train_all")]
        memberships[name] = {"rationale_group": reason, "missing_pct_by_horizon": {str(int(r.horizon_hours)): r.missing_pct for r in evidence.itertuples()},
                             "pearson_by_horizon": {str(int(r.horizon_hours)): r.pearson_r for r in evidence.itertuples()},
                             "finite_n_by_horizon": {str(int(r.horizon_hours)): int(r.finite_n) for r in evidence.itertuples()},
                             "availability": feature_risks(name, definitions[name])[1]}
    selected_pairs = {label: pairs[pairs.feature_a.isin(selected) & pairs.feature_b.isin(selected)].to_dict("records")
                      for label, selected in sets.items()}
    return {"status": "proposal_only_train_review_not_official", "shared_across_horizons": True,
            "official_feature_order": None, "list_order_semantics": "presentation_only_not_model_input_order",
            "sets": sets, "counts": {k: len(v) for k,v in sets.items()}, "reasons": reasons,
            "per_feature_evidence": memberships, "selected_high_redundancy_pairs": selected_pairs,
            "selection_is_not_validation_performance_ranking": True}


def clean_json(value):
    if isinstance(value, dict): return {str(k): clean_json(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)): return [clean_json(v) for v in value]
    if isinstance(value, np.generic): return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    if isinstance(value, (pd.Timestamp, Path)): return str(value)
    return value


def make_inventory(names, definitions, schema, statistics):
    rows = []
    mapping = {"temperature": "temperature_c", "humidity": "humidity_pct", "pressure": "pressure_hpa",
               "wind_sin": "sin(wind_direction_degrees)", "wind_cos": "cos(wind_direction_degrees)"}
    for name in names:
        d = definitions[name]
        risk_class, risk = feature_risks(name, d)
        lag = re.search(r"_lag_(\d+)h$", name)
        row = {"feature": name, "role": "candidate_predictor", "group": d["group"], "dtype": str(schema.field(name).type),
               "source": mapping.get(d.get("source"), d.get("source")), "lag_hours": int(lag.group(1)) if lag else None,
               "rolling_window_hours": d.get("full_window_hours"), "source_date_lag_days": d.get("source_date_lag_days"),
               "latest_source_offset_hours": d["latest_source_offset_hours"], "known_at_origin": d["known_at_origin"],
               "provenance_column": d.get("provenance_column", ""), "availability_class": risk_class, "risk_flags": risk,
               "leakage_definition_check": "PASS"}
        for h in HORIZONS:
            total = statistics[(statistics.feature == name) & (statistics.period == "train_all") & (statistics.horizon_hours == h)].iloc[0]
            years = statistics[(statistics.feature == name) & (statistics.period != "train_all") & (statistics.horizon_hours == h)]
            row.update({f"h{h}_finite_n": int(total.finite_n), f"h{h}_missing_pct": total.missing_pct,
                        f"h{h}_constant_nonnull": bool(total.constant_nonnull), f"h{h}_all_null": bool(total.all_null),
                        f"h{h}_near_constant": bool(total.near_constant_99pct), f"h{h}_nonfinite_nonnull_n": int(total.nonfinite_nonnull_n),
                        f"h{h}_annual_mean_range_over_train_std": (years["mean"].max()-years["mean"].min())/total["std"] if total["std"] > 0 else np.nan,
                        f"h{h}_annual_pearson_min": years.pearson_r.min(), f"h{h}_annual_pearson_max": years.pearson_r.max(),
                        f"h{h}_annual_missing_pct_max": years.missing_pct.max()})
        rows.append(row)
    return pd.DataFrame(rows)


def table(rows, columns):
    def cell(v):
        if v is None or isinstance(v, (float, np.floating)) and not np.isfinite(v): return ""
        return f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(columns) + " |", "|" + "---|"*len(columns)]
                     + ["| " + " | ".join(cell(row.get(c)) for c in columns) + " |" for row in rows])


def write_report(output, metadata, inventory, statistics, coverage, pairs, proposal):
    all_train = statistics[statistics.period.eq("train_all")]
    lines = ["# TLCN ML V1 — Bước 5A: Train-only feature analysis", "",
             "**Trạng thái: PASS — chỉ đề xuất, chưa phải manifest chính thức.**", "",
             f"Experiment: {builder.EXPERIMENT_ID}. Scope: Train 2021–2023; horizons 1/3/6, phân tích tách riêng.",
             "Chưa đánh giá Validation 2024 hoặc Test 2025. Không fit model/preprocessing, không tạo ML splits; selected_features.yaml giữ nguyên.", "",
             "## Nguồn, timezone và lọc dữ liệu", "",
             "Đọc candidate Parquet đã được Bước 4B.2 kiểm tra. UTC annotation của output biểu diễn giờ Việt Nam dạng wall-clock trong session UTC; chỉ bỏ annotation, không cộng thêm 7 giờ.",
             "Lọc target_time thuộc [2021-01-01, 2024-01-01), horizon 1/3/6 trước khi đưa vào các phép phân tích. Chỉ giữ target_usable=True và target_water_level hữu hạn; target_is_valid phải nhất quán.",
             "Row group có thể giải mã vật lý cả Validation 2024, nhưng dữ liệu đó không đi vào thống kê hoặc đề xuất. Không mở Gold hoặc dataset Test.", "",
             table(metadata["sample_counts"], ["horizon_hours", "candidate_train_rows", "valid_target_rows"]), "",
             "Mỗi horizon dùng riêng cohort target. Không gộp 66.402 hàng từ ba horizon thành các quan sát độc lập. n_pairs dưới đây là số cặp hữu hạn, không phải effective sample size sau điều chỉnh tự tương quan.", "",
             "## Inventory, missingness và hằng số", "",
             f"Có {len(inventory)} predictors từ definitions; {len(metadata['column_roles'])-len(inventory)} cột identifiers/target/lineage được phân loại riêng và không trở thành predictors.",
             "Inventory ghi source, lag/window, dtype, cutoff, provenance, missingness và availability risk. Thống kê chỉ trên Train có target hợp lệ; không drop mẫu vì feature missing.", ""]
    group = coverage[(coverage.record_type == "group_completeness") & (coverage.period == "train_all")]
    lines += [table(group.to_dict("records"), ["horizon_hours", "group_or_feature", "feature_count", "target_valid_n", "n", "coverage_pct", "mean_missing_pct"]), ""]
    constants = sorted(all_train.loc[all_train.constant_nonnull, "feature"].unique())
    lines += [f"Constant non-null trên Train: {len(constants)}. All-null: {int(all_train.groupby('feature').all_null.any().sum())}. Near-constant (dominant share >=99%, chỉ mô tả): {int(all_train.groupby('feature').near_constant_99pct.any().sum())}.",
              ", ".join(constants), "",
              "Các quality-lag hằng số khi có giá trị không được đề xuất. Missingness của chúng vẫn có thể chứa thông tin; không suy ra chúng hằng số ngoài Train hoặc dùng target quality tại target_time làm feature.", "",
              "## Feature–target association", "",
              "Pearson/Spearman dùng đúng các cặp hữu hạn; không nội suy hoặc impute để tính r. Không báo p-value với giả định độc lập. Correlation chỉ mô tả, không chứng minh nhân quả hoặc khả năng dự báo ngoài mẫu.", ""]
    for h in HORIZONS:
        part = all_train[(all_train.horizon_hours == h) & ~all_train.constant_nonnull & ~all_train.all_null]
        top = part.reindex(part.pearson_r.abs().sort_values(ascending=False).index).head(8)
        lines += [f"### Horizon +{h}h", "", table(top.to_dict("records"), ["feature", "pearson_r", "spearman_rho", "n_pairs", "pair_coverage_pct"]), ""]
    lines += ["## Redundancy", "",
              f"Có {len(pairs)} bản ghi cặp/horizon đạt |Pearson| >= {REDUNDANCY_THRESHOLD}; đây là ngưỡng sàng lọc mô tả, không phải quy tắc tự động loại feature. Hằng số không được đưa vào ma trận correlation.", "",
              table(pairs.reindex(pairs.pearson_r.abs().sort_values(ascending=False).index).head(12).to_dict("records"), ["horizon_hours", "feature_a", "feature_b", "pearson_r", "n_pairs", "pair_coverage_pct"]), "",
              "Các lag gần nhau và rolling cửa sổ chồng lấn cần cân nhắc cùng nguồn/ý nghĩa. Không loại nguồn chỉ vì r với target thấp; chưa có bằng chứng conditional predictive gain trước thí nghiệm mô hình.", "",
              "## Temporal stability 2021–2023", "",
              "train_feature_statistics.csv có missingness, mean/std, min/max, quantiles và Pearson/Spearman từng năm; inventory có range mean chia Train std và khoảng r theo năm. Không dùng năm 2024 để xác định shift hay ngưỡng.",
              "Cohort năm 2021 thiếu nhiều target, nên khác biệt phân phối có thể phản ánh phần mùa được quan sát; không tự quy cho climate shift hoặc RECOVERED sai số.", ""]
    examples = statistics[(statistics.period != "train_all") & (statistics.horizon_hours == 1)
                          & statistics.feature.isin(["wl_mean_lag_24h", "wl_mean_roll_mean_24h", "tide_lag_1h", "discharge_lag_1d", "temperature_lag_1h"])]
    lines += [table(examples.to_dict("records"), ["period", "feature", "finite_n", "missing_pct", "mean", "std", "pearson_r"]), "",
              "### Tide RECOVERED", "",
              "Train coverage/lineage table tách OBSERVED-only và RECOVERED-in-source/window theo năm/horizon. Không dùng recovered flag làm predictor. Hai cohort có thể khác về thời kỳ, mùa, biên độ và target coverage; chênh r không chứng minh tác động của phương pháp recovery.", ""]
    recovered = coverage[(coverage.record_type == "tide_recovery_association") & coverage.period.eq("2021") & coverage.group_or_feature.eq("tide_lag_1h")]
    lines += [table(recovered.to_dict("records"), ["horizon_hours", "cohort", "n", "coverage_pct", "pearson_r", "spearman_rho"]), "",
              "## Ba feature sets đề xuất", "",
              "Dùng cùng cấu trúc cho cả ba horizon để so sánh có kiểm soát. Số lượng xuất phát từ vai trò nguồn/thang lịch sử đã xem trên Train, không phải giới hạn top-k. Thứ tự bên dưới chỉ để trình bày; official feature order chưa chốt.", ""]
    for name, selected in proposal["sets"].items():
        lines += [f"### {name.upper()} ({len(selected)})", "", ", ".join(chr(96)+n+chr(96) for n in selected), ""]
    lines += ["### Lý do chọn", ""]
    for group, reason in proposal["reasons"].items(): lines += [f"- {group}: {reason}"]
    proposed_coverage = coverage[coverage.record_type == "proposal_complete_cases"]
    lines += ["", "### Complete cases của các bộ đề xuất", "",
              table(proposed_coverage[proposed_coverage.period.eq("train_all")].to_dict("records"), ["horizon_hours", "group_or_feature", "target_valid_n", "n", "coverage_pct"]), "",
              "Complete cases chỉ là mô tả; chưa loại các mẫu thiếu feature hoặc chốt imputation/LSTM mask.", "",
              "## Availability và leakage", "",
              "- Water Level: chỉ lịch sử <=t-1h; historical quality-lags khác target validity tại t+h. Không đưa current target/flags vào predictors.",
              "- Tide: OBSERVED/RECOVERED hợp lệ có timestamp lag/window; available_at chưa có bằng chứng. Đề xuất chỉ mang điều kiện hindcast, không chứng minh khả dụng operational.",
              "- Discharge: metadata Train kiểm tra source_date=local_date(origin)-lag_days, luôn trước origin day; thời điểm công bố thực tế chưa xác minh.",
              "- Rainfall/Weather/Water Level: cutoff timestamp được xác minh bằng definitions và Bước 4B.2; publication latency chưa được chứng minh. Không đồng nhất giờ quan trắc với giờ nhận dữ liệu.",
              "- Wind speed: đơn vị TO_BE_VERIFIED, đưa vào nhóm review-before-selection; không mặc định chọn. Source-file lineage chỉ có khi upstream cung cấp.",
              "- Thông tin recovered là metadata kiểm tra cohort, không tự biến thành feature số.", "",
              "## Pending cho Bước 5B", "",
              "1. Review/chấp thuận hoặc chỉnh proposal và feature order chính thức bằng bằng chứng Train; selected_features.yaml chưa sửa.",
              "2. Xác nhận điều kiện hindcast, đơn vị gió và publication/available_at trước khi tuyên bố triển khai thật.",
              "3. Chốt imputation, missing indicators và chính sách sequence/LSTM/cohort bằng protocol riêng; không chọn theo complete-case coverage đơn thuần.",
              "4. Khóa các feature sets ứng viên trước khi so sánh Validation 2024; baseline có thể thắng ML. Chưa chứng minh bộ nào tốt nhất theo horizon.",
              "5. Quyết định có cần Train-only blocked/yearly resampling và ablation từng nguồn; không suy ra independent N từ các hàng giờ hoặc DAILY_EXPANDED.",
              "6. Test 2025 không được dùng để sửa proposal; không mở khóa Test hoặc training trong bước này.", "",
              "## Artifacts", "",
              "candidate_inventory.csv; train_feature_statistics.csv; train_redundancy.csv; train_coverage_and_lineage.csv; feature_selection_proposal.json; feature_analysis_report.md.",
              "Bằng chứng cũ ở thư mục cha được giữ nguyên; không tái dùng Core14 hoặc kết quả Primary/Tide comparison làm kết luận mới."]
    (output / "feature_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def inspect_summary(statistics, coverage, pairs):
    all_train = statistics[statistics.period == "train_all"]
    summary = {"constant_candidates": sorted(all_train.loc[all_train.constant_nonnull, "feature"].unique().tolist()),
               "all_null_candidates": sorted(all_train.loc[all_train.all_null, "feature"].unique().tolist()),
               "near_constant_candidates": sorted(all_train.loc[all_train.near_constant_99pct, "feature"].unique().tolist()),
               "top_associations": {}, "anchors": [], "group_completeness": coverage[coverage.record_type == "group_completeness"].to_dict("records"),
               "redundancy_pairs": len(pairs), "redundancy_examples": pairs.reindex(pairs.pearson_r.abs().sort_values(ascending=False).index).head(30).to_dict("records")}
    for h in HORIZONS:
        part = all_train[(all_train.horizon_hours == h) & ~all_train.constant_nonnull & ~all_train.all_null].copy()
        summary["top_associations"][str(h)] = part.reindex(part.pearson_r.abs().sort_values(ascending=False).index).head(12).to_dict("records")
    anchors = ["wl_mean_lag_1h","wl_mean_lag_2h","wl_mean_lag_3h","wl_mean_lag_6h","wl_mean_lag_12h","wl_mean_lag_24h","wl_mean_lag_48h","wl_mean_lag_72h",
               "wl_mean_roll_mean_3h","wl_mean_roll_mean_6h","wl_mean_roll_std_6h","wl_mean_roll_mean_12h","wl_mean_roll_std_12h","wl_mean_roll_mean_24h",
               "rain_lag_1h","rain_sum_roll_6h","rain_sum_roll_24h","discharge_lag_1d","discharge_lag_7d","discharge_delta_1d",
               "temperature_lag_1h","humidity_lag_1h","pressure_lag_1h","tide_lag_1h","tide_lag_6h","tide_lag_12h","tide_lag_24h","tide_lag_48h","tide_lag_72h",
               "tide_roll_mean_6h","tide_roll_std_6h","tide_roll_mean_12h","tide_roll_mean_24h","hour_sin","hour_cos","dow_sin","dow_cos","doy_sin","doy_cos"]
    summary["anchors"] = statistics[statistics.feature.isin(anchors)][["period","horizon_hours","feature","finite_n","missing_pct","pearson_r","spearman_rho","mean","std"]].to_dict("records")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inspect-only", action="store_true", help="Print Train evidence without writing proposal or reports")
    args = parser.parse_args(argv)
    data, names, definitions, schema, roles, counts, source = load_train(args.project_root, args.input)
    print("Train valid target counts:", {h: len(f) for h,f in data.items()}, flush=True)
    statistics, coverage = analyze_features(data, names, definitions)
    pairs = redundancy(data, names, definitions)
    if args.inspect_only:
        print(json.dumps(clean_json(inspect_summary(statistics, coverage, pairs)), ensure_ascii=True, allow_nan=False), flush=True)
        return
    proposal = propose_feature_sets(statistics, pairs, names, definitions)
    inventory = make_inventory(names, definitions, schema, statistics)
    if len(inventory) != len(names) or inventory.feature.duplicated().any():
        raise ValueError("Inventory does not map one-to-one to candidate definitions")
    if statistics.nonfinite_nonnull_n.sum():
        raise ValueError("Unexpected non-finite Train candidates require review before selection")
    # References provide quality counts, not feature-selection results. Ignore
    # their Validation year entirely; do not hardcode the supplied sample counts.
    audits = []
    for path in (args.project_root / "ml/outputs/audit").glob("ml_v1_tide_2021_2025_step3_gold_quality_*/audit_report.json"):
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("status") == "PASS": audits.append((path, item))
    if not audits: raise ValueError("Missing PASS source-quality reference")
    audit_path, audit = sorted(audits, key=lambda x: str(x[0]))[-1]
    expected = {x["year"]: x for x in audit["quality"]["yearly"] if x["year"] in [2021, 2022, 2023]}
    if set(expected) != {2021, 2022, 2023}: raise ValueError("Incomplete Train audit reference")
    source_marker = json.loads((source / "_export_validation.json").read_text(encoding="utf-8"))
    if source_marker["gold_sha256_after"] not in audit["integrity_sha256_before"].values():
        raise ValueError("Candidate and Gold audit refer to different snapshots")
    for h, frame in data.items():
        if counts[h]["candidate_train_rows"] != sum(x["gold_rows"] for x in expected.values()):
            raise ValueError("Train candidate rows do not match audited timeline")
        for year, row in expected.items():
            if int(frame.target_time.dt.year.eq(year).sum()) != row["target_valid"]:
                raise ValueError(f"Unexpected valid target cohort: +{h}h/{year}")
    target_keys = [set(frame.target_time) for frame in data.values()]
    if any(keys != target_keys[0] for keys in target_keys[1:]):
        raise ValueError("Different valid-target cohorts across horizons")
    extra = []
    for h, frame in data.items():
        for period in ["train_all", 2021, 2022, 2023]:
            part = frame if period == "train_all" else frame[frame.target_time.dt.year.eq(period)]
            for label, selected in proposal["sets"].items():
                complete = np.isfinite(part[selected].to_numpy(dtype=float)).all(axis=1)
                extra.append({"record_type": "proposal_complete_cases", "period": str(period), "horizon_hours": h,
                              "group_or_feature": label, "cohort": "all_valid_targets", "target_valid_n": len(part),
                              "feature_count": len(selected), "n": int(complete.sum()), "coverage_pct": 100*complete.mean(),
                              "mean_missing_pct": 100*(~np.isfinite(part[selected].to_numpy(dtype=float))).mean(),
                              "pearson_r": np.nan, "spearman_rho": np.nan})
    coverage = pd.concat([coverage, pd.DataFrame(extra)], ignore_index=True)
    base = (args.project_root / "ml/reports/feature_selection").resolve()
    output = args.output.resolve() if args.output else base / (
        builder.EXPERIMENT_ID + "_step5a_train_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8])
    if output == base or not output.is_relative_to(base) or output.exists():
        raise PermissionError("Output must be a new directory inside ml/reports/feature_selection; no historical overwrite")
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"experiment_id": builder.EXPERIMENT_ID, "analysis_scope": "Train only", "target_years": [2021, 2022, 2023],
                "horizons_hours": list(HORIZONS), "validation_used": False, "test_used": False,
                "physical_validation_decode_possible": True, "feature_analysis_after_train_and_valid_target_filter": True,
                "timestamp_representation": WALL_CLOCK_REPRESENTATION, "timezone": builder.BUSINESS_TZ,
                "sample_counts": [{"horizon_hours": h, **counts[h]} for h in HORIZONS],
                "unique_target_timestamps_across_horizons": len(target_keys[0]), "column_roles": roles,
                "candidate_count": len(names), "association_scope": "separate horizons; finite pairs; no p-values/independence assumption",
                "redundancy_reporting_abs_pearson_threshold": REDUNDANCY_THRESHOLD,
                "near_constant_reporting_dominant_share": NEAR_CONSTANT_SHARE,
                "candidate_directory": str(source), "gold_audit_reference": str(audit_path),
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "input_parquet_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob("*.parquet")},
                "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "selected_features_yaml_untouched": True,
                "legacy_artifacts_usage": "method reference only; no legacy selected list or statistics used by this script"}
    result = {**metadata, "proposal": proposal}
    inventory.to_csv(output / "candidate_inventory.csv", index=False, float_format="%.10g")
    statistics.to_csv(output / "train_feature_statistics.csv", index=False, float_format="%.10g")
    pairs.to_csv(output / "train_redundancy.csv", index=False, float_format="%.10g")
    coverage.to_csv(output / "train_coverage_and_lineage.csv", index=False, float_format="%.10g")
    (output / "feature_selection_proposal.json").write_text(json.dumps(clean_json(result), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    write_report(output, metadata, inventory, statistics, coverage, pairs, proposal)
    print(json.dumps(clean_json({"status": "PASS_PROPOSAL_ONLY", "output": output, "sample_counts": metadata["sample_counts"],
                                "proposed_counts": proposal["counts"], "constant_candidates": sorted(statistics.loc[statistics.constant_nonnull, "feature"].unique()),
                                "redundancy_pair_records": len(pairs), "selected_high_redundancy_pairs": proposal["selected_high_redundancy_pairs"],
                                "sets_complete_cases": extra,
                                "tide_lag1_recovery": coverage[(coverage.record_type == "tide_recovery_association") & coverage.period.eq("2021") & coverage.group_or_feature.eq("tide_lag_1h")].to_dict("records")}), ensure_ascii=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

