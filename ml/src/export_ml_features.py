"""Export ML V1 candidates with an explicit development-preparation mode.

Default execution remains closed while pipeline execution_ready=false. Only
--prepare-development-export authorizes this exporter to physically decode a
mixed source. Test records may be decoded, but are filtered before any feature
calculation; this does not authorize any downstream runner or Test evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import build_features as reference

CANDIDATE_SCHEMA_FILENAME = "_candidate_schema.json"


def write_candidate_schema(destination: Path, manifest: dict) -> None:
    """Keep metadata hidden from Spark/Arrow Parquet file discovery."""
    (destination / CANDIDATE_SCHEMA_FILENAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(reference.find_project_root()))
    parser.add_argument("--gold", default=None)
    parser.add_argument("--output", default="/tmp/tlcn_ml_features")
    parser.add_argument("--scope", choices=["train", "validation", "train-validation"],
                        default="train-validation")
    parser.add_argument("--prepare-development-export", action="store_true",
                        help="Explicit ML V1 preparation only: mixed source/Test rows may be physically decoded; filter before features, no Test output or downstream authorization")
    parser.add_argument("--shuffle-partitions", type=int, default=4)
    parser.add_argument("--output-partitions", type=int, default=4)
    return parser.parse_args(argv)


def validate_export_request(root: Path, source: Path, output: Path, config: dict, scope: str,
                            *, prepare_development: bool = False) -> Path:
    """All authorization/path checks precede Spark startup and source decoding."""
    reference.validate_implementation_config(config)
    reference.candidate_source_window(config, scope)
    if not prepare_development and not config["migration"]["execution_ready"]:
        raise PermissionError("Real feature export is disabled pending migration; use synthetic fixtures only")
    destination = output.resolve() / config["experiment_id"] / scope / "candidates"
    official_gold = (root / "ml/data/gold").resolve()
    for protected in (root.resolve(), source.resolve(), official_gold):
        if destination == protected or destination.is_relative_to(protected) or protected.is_relative_to(destination):
            raise PermissionError("Feature output overlaps protected source/project; use a separate writable /tmp path")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite candidate output: {destination}")
    return destination


def prepare_development_source(raw, config: dict, scope: str, *, authorized: bool = False):
    """Timestamp projection + range filter only; no raw counts, joins or statistics.

    Input is the technically decoded mixed source. Return local-naive business
    wall-clock timestamps, so the builder must use timestamp_mode=local_naive
    and must not add the UTC+7 offset a second time.
    """
    if not authorized:
        raise PermissionError("Explicit candidate-export preparation authorization is required")
    from pyspark.sql import functions as F, types as T

    window = reference.candidate_source_window(config, scope)
    if raw.sparkSession.conf.get("spark.sql.session.timeZone") != "UTC":
        raise ValueError("Controlled source preparation requires Spark session UTC")
    if not isinstance(raw.schema["hour_start"].dataType, T.TimestampType):
        raise ValueError("Expected the verified Gold timestamp/UTC-naive handoff representation")
    required = reference.required_gold_columns()
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing source schema: {sorted(required - set(raw.columns))}")
    columns = sorted(required) + (["tide_source_file"] if "tide_source_file" in raw.columns else [])
    local = raw.select(*columns, F.from_utc_timestamp("hour_start", reference.BUSINESS_TZ).alias("_business_time"))
    lower, upper = (F.lit(window[k].strftime("%Y-%m-%d %H:%M:%S")).cast("timestamp")
                    for k in ("source_start", "source_end_exclusive"))
    # This filter is in the builder's input plan, BEFORE all quality checks,
    # duplicate detection, daily collapsing, lag/window expressions and joins.
    permitted = local.filter((F.col("_business_time") >= lower) & (F.col("_business_time") < upper))
    return permitted.drop("hour_start").withColumnRenamed("_business_time", "hour_start")


def read_development_source(spark, source: Path, config: dict, scope: str,
                            *, authorized: bool = False):
    """The only mixed-source reader added; exclusively used by this exporter."""
    if not authorized:
        raise PermissionError("Explicit candidate-export preparation authorization is required before reading")
    reference.candidate_source_window(config, scope)  # Validate scope BEFORE read.
    raw = spark.read.parquet(str(source))
    return prepare_development_source(raw, config, scope, authorized=True)


def validate_candidate_frame(frame, config, scope, candidates):
    """Validate target scope and actual lineage before any output write."""
    from pyspark.sql import functions as F

    reference.candidate_source_window(config, scope)
    if not candidates or len(candidates) != len(set(candidates)) or not set(candidates).issubset(frame.columns):
        raise RuntimeError("Invalid dynamic candidate schema")
    required = {"location_id", "forecast_origin", "feature_cutoff_time", "horizon_hours",
                "target_time", "target_water_level", "target_usable", "target_is_valid", "experiment_id"}
    if not required.issubset(frame.columns):
        raise RuntimeError("Missing sample/experiment metadata")
    start, end = reference.development_interval(config, scope)
    lower, upper = (F.lit(x.strftime("%Y-%m-%d %H:%M:%S")).cast("timestamp") for x in (start, end))
    if frame.filter(F.col("target_time").isNull() | (F.col("target_time") < lower) | (F.col("target_time") >= upper)).limit(1).count():
        raise PermissionError("Out-of-scope target; refusing output")
    if frame.filter(F.col("horizon_hours").isNull() | ~F.col("horizon_hours").isin(*reference.HORIZONS_HOURS)
                    | (F.col("target_time") != F.expr("forecast_origin + make_interval(0, 0, 0, 0, horizon_hours)"))).limit(1).count():
        raise RuntimeError("Invalid horizon/target alignment")
    if frame.groupBy("location_id", "forecast_origin", "horizon_hours").count().filter("count > 1").limit(1).count():
        raise RuntimeError("Duplicate candidate sample keys")
    if frame.filter(F.col("feature_cutoff_time") != F.expr("forecast_origin - INTERVAL 1 HOUR")).limit(1).count():
        raise RuntimeError("Incorrect observation cutoff")
    # Validate actual provenance as well as the feature definitions. Nothing
    # with an observation at/after the origin or Test boundary may be written.
    definitions, _, _ = reference._make_feature_metadata()
    bad_provenance = F.lit(False)
    checked = set()
    for name in candidates:
        definition = definitions[name]
        column = definition.get("provenance_column")
        if not column or column in checked:
            continue
        checked.add(column)
        if "full_window_hours" in definition:
            window_start = F.col("forecast_origin") - F.expr(f"INTERVAL {definition['full_window_hours']} HOURS")
            bad_provenance = bad_provenance | F.exists(F.col(column), lambda item:
                (item.source_time > F.col("feature_cutoff_time")) | (item.source_time < window_start)
                | (item.source_time >= upper))
        else:
            source_time = F.col(column + ".source_time")
            expected_time = F.col("forecast_origin") + F.expr(f"INTERVAL {definition['latest_source_offset_hours']} HOURS")
            bad_provenance = bad_provenance | (source_time > F.col("feature_cutoff_time")) | (source_time != expected_time) | (source_time >= upper)
    for days in reference.DISCHARGE_LAGS_DAYS:
        bad_provenance = bad_provenance | (F.col(f"discharge_lag_{days}d_source_date") >= F.to_date("forecast_origin"))
    if frame.filter(bad_provenance).limit(1).count():
        raise PermissionError("Future/out-of-scope feature provenance; refusing output")


def candidate_export_metadata(config, scope, candidates, output_columns, *, controlled=False):
    """Preparation evidence, not a model/feature-selection or Test lock manifest."""
    return {"experiment_id": config["experiment_id"], "scope": scope,
            "feature_sets_status": "pending_selection", "candidate_columns": candidates,
            "metadata_columns": [c for c in output_columns if c not in candidates],
            "timestamp_representation": "business wall-clock columns in UTC Spark session",
            "business_timezone": reference.BUSINESS_TZ, "tide_available_at": "not_verified",
            "test_features_exported": False,
            "export_mode": "controlled_development_preparation" if controlled else "isolated_source",
            "physical_test_decode_possible": controlled,
            "test_records_used_for_feature_calculations": False,
            "pipeline_execution_ready": config["migration"]["execution_ready"],
            "source_window": {k: v.isoformat() if hasattr(v, "isoformat") else v
                              for k, v in reference.candidate_source_window(config, scope).items()}}


def export_candidates(spark, builder, raw, config, contract, wind_unit, destination, args):
    """One candidate pool; no selected-feature manifest, splits or Test export."""
    controlled = getattr(args, "prepare_development_export", False)
    if not controlled and not config["migration"]["execution_ready"]:
        raise PermissionError("Candidate export is disabled without explicit development preparation")
    frame, candidates = builder.build_features_spark(
        raw, gold_contract=contract, experiment_config=config,
        scope=args.scope, wind_direction_unit=wind_unit,
        timestamp_mode="local_naive" if controlled else "utc_naive")
    validate_candidate_frame(frame, config, args.scope, candidates)
    (frame.repartition(args.output_partitions, "horizon_hours")
          .write.mode("errorifexists").option("compression", "snappy").parquet(str(destination)))
    manifest = candidate_export_metadata(config, args.scope, candidates, frame.columns, controlled=controlled)
    write_candidate_schema(destination, manifest)
    # Read back the complete final directory, including its metadata sidecar.
    check = spark.read.parquet(str(destination))
    if set(check.columns) != set(frame.columns) or check.count() != frame.count():
        raise RuntimeError("Candidate readback differs from the generated dataset")
    return manifest


def main(argv=None):
    args = arguments(argv)
    root = Path(args.project_root).resolve()
    config, contract = reference.load_configuration(root)
    source = Path(args.gold) if args.gold else root / config["data_checks"]["expected_dataset"]
    if args.shuffle_partitions < 1 or args.output_partitions < 1:
        raise ValueError("Partition counts must be positive")
    destination = validate_export_request(root, source, Path(args.output), config, args.scope,
                                          prepare_development=args.prepare_development_export)
    # Plan the entire input before starting Spark or decoding any source values.
    if not args.prepare_development_export:
        reference.development_parquet_plan(source, config, args.scope)
    else:
        print("CONTROLLED CANDIDATE PREPARATION: source row groups may physically decode Test 2025. "
              "Normalize once and filter to development/context before feature calculations. "
              "No Test analysis/output; downstream execution remains locked.")
    import build_features_spark as builder
    from pyspark.sql import SparkSession

    spark = (SparkSession.builder.appName("TLCN-ML-V1-Candidate-Export")
             .master("local[2]").config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
             .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS").getOrCreate())
    try:
        if args.prepare_development_export:
            raw = read_development_source(spark, source, config, args.scope, authorized=True)
        else:
            raw = builder.read_gold(spark, str(source), project_root=root,
                                    experiment_config=config, scope=args.scope)
        manifest = export_candidates(spark, builder, raw, config, contract,
                                     builder.load_wind_direction_unit(root), destination, args)
        print(json.dumps({"experiment_id": config["experiment_id"], "scope": args.scope,
                          "output": str(destination), "candidate_count": len(manifest["candidate_columns"])}))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

