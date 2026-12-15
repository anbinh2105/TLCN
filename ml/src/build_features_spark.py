"""TLCN ML V1: PySpark candidate feature builder (read-only, no dataset writes).

The ML V1 handoff uses the verified UTC-naive interpretation exactly once.
The normalizer retains contract-endpoint matching for legacy callers that do
not supply an explicit interpretation. Spark uses business wall-clock columns
in a UTC session; these columns must not be converted a second time downstream.
The reference Pandas implementation remains the acceptance oracle.
"""
from __future__ import annotations

from typing import Sequence
from pathlib import Path
import yaml
import build_features as reference

from pyspark.sql import DataFrame, SparkSession, Window, functions as F

LAGS = (1, 2, 3, 6, 12, 24, 48, 72)
WINDOWS = (3, 6, 12, 24)
HORIZONS = (1, 3, 6)
DISCHARGE_DAYS = (1, 2, 3, 7)
TZ = "Asia/Ho_Chi_Minh"
LOCATION = "CAN_THO_URBAN_CENTER"


def load_gold_contract(project_root: str | Path) -> dict:
    path = Path(project_root) / "config/gold_hourly_hydrology_contract.yaml"
    with path.open(encoding="utf-8-sig") as stream:
        return yaml.safe_load(stream)


def load_wind_direction_unit(project_root: str | Path) -> str | None:
    path = Path(project_root) / "contracts/ml_hourly/data_contract.yaml"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig") as stream:
        contract = yaml.safe_load(stream)
    unit = (contract or {}).get("units", {}).get("wind_direction")
    return str(unit).strip().lower() if unit else None


def normalize_gold_timestamp(raw: DataFrame, contract: dict, timestamp_mode: str | None = None) -> DataFrame:
    """Validate the two official local endpoints before selecting an interpretation.

    Spark session timezone must be UTC; this routine expects the Gold INT96
    timestamp representation used by the reference Pandas audit.
    """
    if contract["time"]["timezone"] != TZ:
        raise ValueError("Gold contract timezone differs from the approved business timezone")
    if timestamp_mode is not None:
        if timestamp_mode not in ("utc_naive", "local_naive"):
            raise ValueError("Unknown timestamp interpretation")
        # Explicit verified storage convention also supports physically isolated
        # development exports that no longer contain both full Gold endpoints.
        return raw.withColumn("local_hour", F.from_utc_timestamp("hour_start", TZ)
                              if timestamp_mode == "utc_naive" else F.col("hour_start"))
    bounds = contract["time"]
    start, end = str(bounds["start"]), str(bounds["end"])
    # The contract's ISO-like timestamps may include a T separator.
    expected = (start.replace("T", " "), end.replace("T", " "))
    candidates = raw.select("hour_start").agg(
        F.min("hour_start").alias("first"), F.max("hour_start").alias("last")
    ).first()
    if candidates["first"] is None or candidates["last"] is None:
        raise ValueError("Gold hour_start is empty or null")
    def local_string(ts):
        return ts.strftime("%Y-%m-%d %H:%M:%S")
    actual = (local_string(candidates["first"]), local_string(candidates["last"]))
    from datetime import timedelta
    utc_as_naive = tuple(local_string(x + timedelta(hours=7)) for x in candidates)
    def canonical(v):
        return v[:19] if len(v) >= 19 else v
    utc_match = tuple(map(canonical, utc_as_naive)) == tuple(map(canonical, expected))
    local_match = tuple(map(canonical, actual)) == tuple(map(canonical, expected))
    if utc_match == local_match:
        raise ValueError(f"Ambiguous Gold INT96 timezone: raw={actual}, contract={expected}")
    local_expr = F.from_utc_timestamp("hour_start", TZ) if utc_match else F.col("hour_start")
    return raw.withColumn("local_hour", local_expr)


def spark_session(master: str | None = None) -> SparkSession:
    builder = SparkSession.builder.appName("TLCN-ML-V1-Feature-Engineering")
    if master:
        builder = builder.master(master)
    return builder.config("spark.sql.session.timeZone", "UTC").getOrCreate()


def read_gold(spark: SparkSession, path: str, *, project_root: str | Path | None = None,
              scope: str = "train-validation", experiment_config: dict | None = None) -> DataFrame:
    import pyarrow.parquet as pq
    experiment = experiment_config or reference.load_configuration(project_root)[0]
    plan = reference.development_parquet_plan(path, experiment, scope)
    # Spark's file reader cannot select a row-group list. Require the entire
    # selected file to be safe, rather than silently decoding excluded groups.
    for p, groups in plan:
        with pq.ParquetFile(p) as parquet:
            nonempty = [i for i in range(parquet.num_row_groups) if parquet.metadata.row_group(i).num_rows]
        if groups != nonempty:
            raise PermissionError("Spark feature reader requires wholly isolated source files")
    return spark.read.parquet(*(str(p) for p, _ in plan))


def _valid(value: str, usable: str, quality: str | None = None,
           accepted: tuple[str, ...] = ("OBSERVED",)) -> F.Column:
    numeric = F.col(value).cast("double")
    condition = ((F.col(usable) == F.lit(True)) & numeric.isNotNull()
                 & ~F.isnan(numeric) & (F.abs(numeric) < F.lit(float("inf"))))
    if quality is not None:
        condition = condition & F.col(quality).isin(*accepted)
    return F.coalesce(condition, F.lit(False))


def build_features_spark(
    raw: DataFrame,
    *,
    include_tide: bool = True,
    horizons: Sequence[int] = HORIZONS,
    wind_direction_unit: str | None = None,
    gold_contract: dict | None = None,
    location_id: str = LOCATION,
    experiment_config: dict | None = None,
    scope: str = "train-validation",
    timestamp_mode: str = "utc_naive",
) -> tuple[DataFrame, list[str]]:
    """Return (Spark samples, feature column names), without writing files.

    Requires official Gold contract to resolve timestamp interpretation.
    """
    if not include_tide:
        raise ValueError("ML V1 has one Tide-enabled experiment; legacy branches are unsupported")
    if not horizons or any(h not in HORIZONS or isinstance(h, bool) for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError("Only configured horizons +1h, +3h, +6h are supported")
    experiment_config = experiment_config or reference.load_configuration()[0]
    reference.validate_implementation_config(experiment_config)
    start, end = reference.development_interval(experiment_config, scope)
    required = {
        "hour_start", "location_id", "water_level_mean", "water_level_min",
        "water_level_max", "water_level_completeness", "water_level_obs_count",
        "water_level_usable", "rainfall_mm", "rainfall_usable", "rainfall_quality_flag",
        "temperature_c", "humidity_pct", "pressure_hpa", "wind_speed",
        "wind_direction", "weather_usable", "weather_quality_flag",
        "discharge_m3s", "discharge_source_date", "discharge_usable",
        "discharge_quality_flag", "discharge_source_temporal_grain",
        "discharge_alignment_method", "discharge_is_hourly_observation",
        "tide_height_m", "tide_usable", "tide_quality_flag", "tide_is_recovered",
        "tide_recovery_method", "tide_present",
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing Gold columns: {sorted(missing)}")
    if raw.sparkSession.conf.get("spark.sql.session.timeZone") != "UTC":
        raise ValueError("Set spark.sql.session.timeZone=UTC before reading Gold")

    if gold_contract is None:
        raise ValueError("gold_contract is required for timestamp validation")
    gold = normalize_gold_timestamp(raw.filter(F.col("location_id") == location_id), gold_contract, timestamp_mode)
    # local_hour is a business wall-clock column in the UTC Spark session.
    # Parse wall-clock strings inside the UTC Spark session. Python datetime
    # literals are affected by the host timezone and can shift year boundaries.
    start_wall, end_wall = (F.lit(x.strftime("%Y-%m-%d %H:%M:%S")).cast("timestamp") for x in (start, end))
    if gold.filter(F.col("local_hour") >= end_wall).limit(1).count():
        raise PermissionError("Development builder refuses out-of-scope/Test source timestamps")
    gold = gold.withColumn("local_day", F.to_date("local_hour"))
    if gold.filter(F.col("hour_start").isNull() | (F.minute("local_hour") != 0) |
                   (F.second("local_hour") != 0)).limit(1).count():
        raise ValueError("Null or non-hourly Gold timestamp")
    if gold.filter(F.col("local_hour").isNull()).limit(1).count():
        raise ValueError("Null hour_start")
    if gold.groupBy("location_id", "local_hour").count().filter("count > 1").limit(1).count():
        raise ValueError("Duplicate hourly keys")

    # Quality-gated source values. Invalid observations remain null.
    definitions = {
        "wl_mean": ("water_level_mean", "water_level_usable", None),
        "wl_min": ("water_level_min", "water_level_usable", None),
        "wl_max": ("water_level_max", "water_level_usable", None),
        "wl_completeness": ("water_level_completeness", "water_level_usable", None),
        "wl_obs_count": ("water_level_obs_count", "water_level_usable", None),
        "rain": ("rainfall_mm", "rainfall_usable", "rainfall_quality_flag"),
        "temperature": ("temperature_c", "weather_usable", "weather_quality_flag"),
        "humidity": ("humidity_pct", "weather_usable", "weather_quality_flag"),
        "pressure": ("pressure_hpa", "weather_usable", "weather_quality_flag"),
        "wind_speed": ("wind_speed", "weather_usable", "weather_quality_flag"),
    }
    source_expressions = [
        F.when(_valid(value, usable, quality), F.col(value).cast("double")).alias(alias)
        for alias, (value, usable, quality) in definitions.items()
    ]
    source_expressions.append(
        F.when(
            _valid("water_level_min", "water_level_usable")
            & _valid("water_level_max", "water_level_usable"),
            (F.col("water_level_max") - F.col("water_level_min")).cast("double"),
        ).alias("wl_range")
    )
    degrees = wind_direction_unit in {"degree", "degrees", "deg"}
    angle = F.col("wind_direction").cast("double")
    wind_ok = (_valid("wind_direction", "weather_usable", "weather_quality_flag") &
               angle.between(0.0, 360.0)) if degrees else F.lit(False)
    source_expressions.extend([
        F.when(wind_ok, F.sin(F.radians(angle))).cast("double").alias("wind_sin"),
        F.when(wind_ok, F.cos(F.radians(angle))).cast("double").alias("wind_cos"),
    ])
    if include_tide:
        recovered = F.col("tide_quality_flag") == "RECOVERED"
        supported = F.col("tide_quality_flag").isin("OBSERVED", "RECOVERED")
        has_method = F.col("tide_recovery_method").isNotNull() & (F.length(F.trim("tide_recovery_method")) > 0)
        consistent = (F.col("tide_is_recovered").eqNullSafe(recovered)
                      & has_method.eqNullSafe(recovered))
        if gold.filter(supported & ~consistent).limit(1).count():
            raise ValueError("Tide quality/recovered/recovery_method metadata disagree")
        tide_ok = _valid("tide_height_m", "tide_usable", "tide_quality_flag", ("OBSERVED", "RECOVERED")) & consistent
        source_expressions.append(
            F.when(tide_ok, F.col("tide_height_m").cast("double")).alias("tide")
        )
        provenance = [F.col("local_hour").alias("source_time"), F.col("tide_quality_flag").alias("quality_flag"),
                      F.col("tide_is_recovered").alias("is_recovered"), F.col("tide_recovery_method").alias("recovery_method"),
                      F.col("tide_present").alias("present"), F.col("tide_usable").alias("usable"),
                      F.coalesce(tide_ok, F.lit(False)).alias("value_valid")]
        if "tide_source_file" in gold.columns:
            provenance.append(F.col("tide_source_file").alias("source_file"))
        source_expressions.append(F.struct(*provenance).alias("tide_provenance"))

    source = gold.select(
        "location_id",
        F.col("local_hour").alias("source_time"),
        *source_expressions,
    ).withColumn("source_epoch", F.unix_timestamp("source_time"))

    # Make one hourly row the forecast-origin row. All observed features are
    # derived from timestamp-range windows on this base, never row offsets.
    lag_aliases = ("wl_mean", "wl_range", "wl_completeness", "wl_obs_count", "rain",
                   "temperature", "humidity", "pressure", "wind_speed", "wind_sin", "wind_cos")
    if include_tide:
        lag_aliases = (*lag_aliases, "tide")
    feature_columns: list[str] = []
    feature_expressions = []
    for lag in LAGS:
        # A one-timestamp range frame selects only the value exactly `lag`
        # hours before this origin. Missing timestamps or unusable values stay null.
        exact_lag = (
            Window.partitionBy("location_id")
            .orderBy(F.col("source_epoch"))
            .rangeBetween(-lag * 3600, -lag * 3600)
        )
        for alias in lag_aliases:
            name = f"{alias}_lag_{lag}h"
            feature_expressions.append(F.max(F.col(alias)).over(exact_lag).alias(name))
            feature_columns.append(name)
        feature_expressions.append(F.first("tide_provenance", ignorenulls=False).over(exact_lag)
                                   .alias(f"tide_lag_{lag}h_provenance"))

    rolling = {
        "wl_mean": ("mean", "std", "min", "max"),
        "rain": ("sum", "max", "wet_hours"),
        "temperature": ("mean", "std", "min", "max"),
        "humidity": ("mean", "std", "min", "max"),
        "pressure": ("mean", "std", "min", "max"),
        "wind_speed": ("mean", "std", "min", "max"),
        "wind_sin": ("mean",),
        "wind_cos": ("mean",),
    }
    if include_tide:
        rolling["tide"] = ("mean", "std", "min", "max")
    for alias, stats in rolling.items():
        for window in WINDOWS:
            # At origin t, this frame is exactly [t-window, t-1h]. The
            # count gate rejects gaps and quality-masked observations.
            trailing = (
                Window.partitionBy("location_id")
                .orderBy(F.col("source_epoch"))
                .rangeBetween(-window * 3600, -3600)
            )
            value = F.col(alias)
            for stat in stats:
                name = (f"rain_{stat}_roll_{window}h" if alias == "rain" else
                        f"{alias}_roll_{stat}_{window}h")
                if stat == "mean":
                    aggregate = F.avg(value).over(trailing)
                elif stat == "std":
                    aggregate = F.stddev_samp(value).over(trailing)
                elif stat == "min":
                    aggregate = F.min(value).over(trailing)
                elif stat == "max":
                    aggregate = F.max(value).over(trailing)
                elif stat == "sum":
                    aggregate = F.sum(value).over(trailing)
                elif stat == "wet_hours":
                    aggregate = F.sum(F.when(value > 0, 1.0).otherwise(0.0)).over(trailing)
                else:
                    raise ValueError(f"Unsupported rolling statistic: {stat}")
                feature_expressions.append(
                    F.when(F.count(value).over(trailing) == window, aggregate)
                    .otherwise(F.lit(None).cast("double")).alias(name)
                )
                feature_columns.append(name)
            if alias == "tide":
                feature_expressions.append(F.sort_array(F.collect_list("tide_provenance").over(trailing))
                                           .alias(f"tide_roll_{window}h_provenance"))

    origin_fields = [
        "location_id",
        F.col("source_time").alias("forecast_origin"),
        F.expr("source_time - INTERVAL 1 HOUR").alias("feature_cutoff_time"),
    ]
    hour = F.hour("source_time")
    dow = F.pmod(F.dayofweek("source_time") + 5, 7)  # Monday = 0
    doy = F.dayofyear("source_time")
    days_in_year = F.when(
        F.dayofyear(F.make_date(F.year("source_time"), F.lit(12), F.lit(31))) == 366,
        366.0,
    ).otherwise(365.0)
    time_expressions = {
        "hour_sin": F.sin(2 * F.lit(3.141592653589793) * hour / 24.0),
        "hour_cos": F.cos(2 * F.lit(3.141592653589793) * hour / 24.0),
        "dow_sin": F.sin(2 * F.lit(3.141592653589793) * dow / 7.0),
        "dow_cos": F.cos(2 * F.lit(3.141592653589793) * dow / 7.0),
        "doy_sin": F.sin(2 * F.lit(3.141592653589793) * (doy - 1) / days_in_year),
        "doy_cos": F.cos(2 * F.lit(3.141592653589793) * (doy - 1) / days_in_year),
    }
    feature_expressions.extend(expr.alias(name) for name, expr in time_expressions.items())
    feature_columns.extend(time_expressions)
    origins = source.select(*origin_fields, *feature_expressions)
    feature_cols: list[str] = feature_columns

    # Validate expanded DAILY source before collapsing. Metadata inconsistency is fatal.
    bad_meta = gold.filter(
        F.col("discharge_source_temporal_grain").isNull() |
        (F.col("discharge_source_temporal_grain") != "DAILY") |
        F.col("discharge_alignment_method").isNull() |
        (F.col("discharge_alignment_method") != "DAILY_EXPANDED") |
        F.col("discharge_is_hourly_observation").isNull() |
        (F.col("discharge_is_hourly_observation") != F.lit(False)) |
        F.col("discharge_source_date").isNull() |
        (F.to_date("discharge_source_date") != F.col("local_day"))
    )
    if bad_meta.limit(1).count():
        raise ValueError("Discharge DAILY metadata/date mismatch")
    daily_groups = gold.groupBy("location_id", "local_day")
    daily = daily_groups.agg(
        F.countDistinct(F.struct("discharge_m3s", "discharge_quality_flag", "discharge_usable")).alias("variants"),
        F.first("discharge_m3s", ignorenulls=False).alias("value"),
        F.first("discharge_quality_flag", ignorenulls=False).alias("quality"),
        F.first("discharge_usable", ignorenulls=False).alias("usable"),
    )
    if daily.filter(F.col("variants") != 1).limit(1).count():
        raise ValueError("Discharge expanded copies disagree within a day")
    daily = daily.withColumn("value", F.when(_valid("value", "usable", "quality"), F.col("value").cast("double")))
    origins = origins.withColumn("origin_day", F.to_date("forecast_origin"))
    for days in DISCHARGE_DAYS:
        name = f"discharge_lag_{days}d"
        lookup = daily.select(
            "location_id", F.date_add("local_day", days).alias("origin_day"),
            F.col("value").alias(name),
            F.when(F.col("value").isNotNull(), F.col("local_day")).alias(f"{name}_source_date"),
        )
        origins = origins.join(lookup, ["location_id", "origin_day"], "left")
        origins = origins.withColumn(
            f"{name}_source_age_days",
            F.when(F.col(name).isNotNull(), F.lit(days)),
        )
        feature_cols.append(name)
    origins = origins.withColumn("discharge_delta_1d", F.col("discharge_lag_1d") - F.col("discharge_lag_2d"))
    feature_cols.append("discharge_delta_1d")

    origins = origins.drop("origin_day")

    horizons_df = raw.sparkSession.createDataFrame([(int(h),) for h in horizons], ["horizon_hours"])
    samples = origins.crossJoin(F.broadcast(horizons_df))
    samples = samples.withColumn(
        "target_time", F.expr("forecast_origin + make_interval(0, 0, 0, 0, horizon_hours)"))
    targets = gold.select(
        "location_id", F.col("local_hour").alias("target_time"),
        F.when(_valid("water_level_mean", "water_level_usable"),
               F.col("water_level_mean").cast("double")).alias("target_water_level"),
        _valid("water_level_mean", "water_level_usable").alias("target_usable"),
    )
    samples = samples.join(targets, ["location_id", "target_time"], "left")
    samples = (samples.withColumn("target_usable", F.coalesce("target_usable", F.lit(False)))
               .withColumn("target_is_valid", F.col("target_usable") & F.col("target_water_level").isNotNull())
               .withColumn("experiment_id", F.lit(experiment_config["experiment_id"])))
    samples = samples.filter((F.col("target_time") >= start_wall) & (F.col("target_time") < end_wall))
    if not feature_cols or len(feature_cols) != len(set(feature_cols)) or not set(feature_cols).issubset(samples.columns):
        raise AssertionError("Invalid candidate definitions/schema")
    return samples, feature_cols


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True, help="Parquet directory visible to Spark driver and workers")
    parser.add_argument("--scope", choices=["train", "validation", "train-validation"], default="train-validation")
    parser.add_argument("--wind-direction-unit", default=None)
    parser.add_argument("--project-root", required=True,
                        help="Repository root visible inside the driver container")
    args = parser.parse_args()
    experiment, _ = reference.load_configuration(args.project_root)
    if not experiment["migration"]["execution_ready"]:
        raise PermissionError("Real feature execution is disabled pending downstream migration; use synthetic fixtures")
    reference.development_parquet_plan(args.gold, experiment, args.scope)
    spark = spark_session()
    raw = read_gold(spark, args.gold, project_root=args.project_root, scope=args.scope, experiment_config=experiment)
    contract = load_gold_contract(args.project_root)
    wind_unit = args.wind_direction_unit or load_wind_direction_unit(args.project_root)
    samples, feature_cols = build_features_spark(
        raw, wind_direction_unit=wind_unit, gold_contract=contract,
        experiment_config=experiment, scope=args.scope)
    print("Gold rows:", raw.count(), "Gold columns:", len(raw.columns))
    print("Feature count:", len(feature_cols), "Output columns:", len(samples.columns))
    print("Sample rows:", samples.count())
    samples.groupBy("horizon_hours").agg(
        F.count("*").alias("samples"),
        F.sum(F.col("target_is_valid").cast("long")).alias("valid_targets")
    ).orderBy("horizon_hours").show()
    spark.stop()


if __name__ == "__main__":
    main()
