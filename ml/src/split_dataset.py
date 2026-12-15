"""Prepare six ML V1 development datasets; never creates a Test split.

Explicit --prepare-development-splits authorizes only this preparation task.
It does not enable execution_ready or any training/evaluation runner.
_split_manifest.json is a required operational lineage/column-order contract.
No optional reports, analysis tables or model metrics are produced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

import pandas as pd

from common import (
    PROJECT_ROOT, EXPERIMENT_ID, METADATA_COLUMNS, FEATURE_TIMESTAMP_REPRESENTATION,
    load_experiment, load_feature_selection, load_candidate_schema,
    validate_feature_selection, split_interval,
)

SPLITS = ("train", "validation")
HORIZONS = (1, 3, 6)
KEYS = ("location_id", "forecast_origin", "horizon_hours")


def output_columns(features: list[str], definitions: dict) -> list[str]:
    """Ordered predictors + sample fields + selected source lineage only.

    Future Seasonal Naive/LSTM need a separately guarded continuous history
    source; valid-target rows cannot reconstruct that history. Original
    candidates remain immutable, including invalid-target context.
    """
    sample = ["location_id", "forecast_origin", "feature_cutoff_time", "target_time",
              "horizon_hours", "target_water_level", "target_usable", "target_is_valid",
              "experiment_id", "split"]
    lineage = []
    for name in features:
        definition = definitions[name]
        if definition.get("provenance_column"):
            lineage.append(definition["provenance_column"])
        if name.startswith("discharge_lag_"):
            lineage += [name + "_source_date", name + "_source_age_days"]
    return features + sample + list(dict.fromkeys(lineage))


def split_plan(output_root: Path, experiment_id: str = EXPERIMENT_ID) -> dict:
    if experiment_id != EXPERIMENT_ID:
        raise ValueError("Legacy branches are not supported")
    return {(split, h): Path(output_root) / experiment_id / split / f"horizon_{h}h"
            for split in SPLITS for h in HORIZONS}


def _footer_preflight(source: Path, schema: dict, lower, upper) -> list[Path]:
    """Prove development-only row groups BEFORE Spark decodes candidate values."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    files = sorted(source.glob("*.parquet"))
    if not files:
        raise FileNotFoundError("No candidate Parquet parts")
    expected = set(schema["candidate_columns"]) | set(schema["metadata_columns"])
    for path in files:
        if path.resolve().parent != source.resolve():
            raise PermissionError("Candidate part resolves outside source")
        footer = pq.ParquetFile(path)
        if set(footer.schema_arrow.names) != expected:
            raise ValueError("Candidate schema differs from pinned sidecar")
        for column in ("forecast_origin", "feature_cutoff_time", "target_time"):
            typ = footer.schema_arrow.field(column).type
            if not pa.types.is_timestamp(typ) or typ.tz not in (None, "UTC"):
                raise ValueError("Unsupported business wall-clock representation")
        # Parquet leaf indices include struct descendants; use the leaf name.
        target_index = footer.schema.names.index("target_time")
        for group in range(footer.metadata.num_row_groups):
            rg = footer.metadata.row_group(group)
            if rg.num_rows == 0:
                continue
            stats = rg.column(target_index).statistics
            if stats is None or not stats.has_min_max:
                raise PermissionError("No target-time footer bounds; refuse decoding")
            start, end = (pd.Timestamp(v).tz_localize(None) for v in (stats.min, stats.max))
            if start < lower or end >= upper:
                raise PermissionError("Candidate row group crosses development scope; refuse decoding")
    return files


def prepare_split_request(
    *, project_root: Path, output_root: Path, input_path: Path | None = None,
    prepare_development_splits: bool = False,
) -> dict[str, Any]:
    """Authorization, manifests, destination and footers checked before Spark."""
    if not prepare_development_splits:
        raise PermissionError("Explicit --prepare-development-splits required; pipeline remains disabled")
    root, out = Path(project_root).resolve(), Path(output_root).resolve()
    config, selection = load_experiment(root), load_feature_selection(root)
    eid = config["experiment_id"]
    intervals = {name: split_interval(config, eid, name) for name in SPLITS}
    if intervals != {
        "train": (pd.Timestamp("2021-01-01"), pd.Timestamp("2024-01-01")),
        "validation": (pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")),
    } or config["problem"]["horizons_hours"] != list(HORIZONS):
        raise ValueError("Unexpected ML V1 development intervals/horizons")
    if config["migration"]["execution_ready"] is not False:
        raise PermissionError("Preparation requires execution_ready=false")
    schema = load_candidate_schema(selection, root)
    source = (root / selection["provenance"]["candidate_schema_path"]).resolve().parent
    if input_path is not None and Path(input_path).resolve() != source:
        raise PermissionError("Only the pinned Train/Validation candidate path may be read")
    features = validate_feature_selection(selection, eid, schema["candidate_columns"])
    if any(config["features"]["sets"][k]["count"] != len(v) for k, v in features.items()):
        raise ValueError("Config/manifest feature counts disagree")
    allowed = [root / "ml/data/splits", Path(tempfile.gettempdir()).resolve()]
    if str(out).startswith("/tmp/"):
        allowed.append(Path("/tmp"))
    if not any(out.is_relative_to(p) and out != p for p in allowed):
        raise PermissionError("Use a new directory under ml/data/splits or runtime temporary directory")
    if out.exists():
        raise FileExistsError("Refuse to overwrite split output")
    for protected in (source, root / "ml/data/gold"):
        if out.is_relative_to(protected) or protected.is_relative_to(out):
            raise PermissionError("Output overlaps protected input")
    from build_features import _make_feature_metadata
    definitions, _, _ = _make_feature_metadata()
    columns = output_columns(features["extended"], definitions)
    if not set(columns) - {"split"} <= set(schema["candidate_columns"]) | set(schema["metadata_columns"]):
        raise ValueError("Missing required output lineage")
    files = _footer_preflight(source, schema, intervals["train"][0], intervals["validation"][1])
    return dict(root=root, output=out, source=source, config=config, selection=selection,
                schema=schema, feature_sets=features, columns=columns, intervals=intervals,
                files=files, paths=split_plan(out, eid), definitions=definitions)


def _finite(column):
    from pyspark.sql import functions as F
    value = F.col(column).cast("double")
    return value.isNotNull() & ~F.isnan(value) & (F.abs(value) != F.lit(float("inf")))


def _target_valid():
    from pyspark.sql import functions as F
    return F.coalesce(F.col("target_usable"), F.lit(False)) & _finite("target_water_level")


def _clock_literal(timestamp):
    """Parse the VN clock in the required UTC session, independent of host TZ."""
    from pyspark.sql import functions as F
    return F.lit(timestamp.strftime("%Y-%m-%d %H:%M:%S")).cast("timestamp")


def validate_candidates(frame, request: dict) -> None:
    """Check all input rows before filtering invalid targets or writing output."""
    from pyspark.sql import functions as F
    from common import validate_discharge_asof
    if frame.sparkSession.conf.get("spark.sql.session.timeZone") != "UTC":
        raise ValueError("Exported VN wall-clock columns require Spark session UTC")
    required = set(request["columns"]) - {"split"}
    if not required <= set(frame.columns):
        raise ValueError(f"Missing features/metadata: {sorted(required-set(frame.columns))}")
    lower, upper = (_clock_literal(t) for t in
                    (request["intervals"]["train"][0], request["intervals"]["validation"][1]))
    bad = F.lit(False)
    for name in METADATA_COLUMNS - {"split", "target_water_level", "target_usable", "target_is_valid"}:
        bad = bad | F.col(name).isNull()
    for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
        bad = bad | (F.date_trunc("hour", F.col(name)) != F.col(name))
    bad = (bad | (F.col("experiment_id") != EXPERIMENT_ID)
           | (F.col("location_id") != request["config"]["problem"]["location_id"])
           | ~F.col("horizon_hours").isin(*HORIZONS)
           | (F.col("target_time") < lower) | (F.col("target_time") >= upper)
           | (F.col("target_time") != F.expr("forecast_origin + make_interval(0, 0, 0, 0, horizon_hours)"))
           | (F.col("feature_cutoff_time") != F.expr("forecast_origin - INTERVAL 1 HOUR"))
           | (F.coalesce(F.col("target_is_valid"), F.lit(False)) != _target_valid()))
    for name in request["feature_sets"]["extended"]:
        definition = request["definitions"][name]
        value = F.col(name).cast("double")
        bad = bad | (value.isNotNull() & (F.abs(value) == F.lit(float("inf"))))
        provenance = definition.get("provenance_column")
        if not provenance:
            continue
        if "full_window_hours" in definition:
            window = int(definition["full_window_hours"])
            start = F.col("forecast_origin") - F.expr(f"INTERVAL {window} HOURS")
            entries = F.col(provenance)
            invalid = F.exists(entries, lambda item: item.source_time.isNull()
                               | (item.source_time < start) | (item.source_time > F.col("feature_cutoff_time"))
                               | (F.date_trunc("hour", item.source_time) != item.source_time))
            times = F.transform(entries, lambda item: item.source_time)
            complete = (F.size(entries) == window) & (F.size(F.array_distinct(times)) == window)
            bad = bad | F.coalesce(invalid, F.lit(False))
            bad = bad | (_finite(name) & ~F.coalesce(complete, F.lit(False)))
        else:
            expected = F.col("forecast_origin") + F.expr(f"INTERVAL {int(definition['latest_source_offset_hours'])} HOURS")
            time = F.col(provenance + ".source_time")
            bad = bad | (time.isNotNull() & ((time != expected) | (time > F.col("feature_cutoff_time"))))
            bad = bad | (_finite(name) & time.isNull())
    if frame.filter(bad).limit(1).count():
        raise ValueError("Candidate scope/alignment/validity/source lineage validation failed")
    for keys in (KEYS, ("location_id", "target_time", "horizon_hours")):
        if frame.groupBy(*keys).count().filter(F.col("count") > 1).limit(1).count():
            raise ValueError("Duplicate candidate sample keys")
    validate_discharge_asof(frame, request["feature_sets"]["extended"])


def build_split_frames(frame, request: dict) -> tuple[dict, dict]:
    """Six logical frames plus operational rejection counts; never fits/writes."""
    from pyspark.sql import functions as F
    validate_candidates(frame, request)
    outputs, excluded = {}, {}
    for split, (start, end) in request["intervals"].items():
        within = frame.filter((F.col("target_time") >= _clock_literal(start))
                              & (F.col("target_time") < _clock_literal(end)))
        for horizon in HORIZONS:
            subset = within.filter(F.col("horizon_hours") == horizon)
            excluded[(split, horizon)] = subset.filter(~_target_valid()).count()
            outputs[(split, horizon)] = (subset.filter(_target_valid())
                                        .withColumn("split", F.lit(split)).select(*request["columns"]))
    return outputs, excluded


def run_splits(spark, *, project_root: Path, output_root: Path,
               input_path: Path | None = None, prepare_development_splits: bool = False) -> dict:
    """Preparation only; error-if-exists writes and no optional report files."""
    request = prepare_split_request(project_root=project_root, output_root=output_root,
                                    input_path=input_path, prepare_development_splits=prepare_development_splits)
    from pyspark import StorageLevel
    source = spark.read.parquet(*[str(p) for p in request["files"]]).persist(StorageLevel.MEMORY_AND_DISK)
    try:
        frames, excluded = build_split_frames(source, request)
        contract = {
            "schema_version": 1, "experiment_id": EXPERIMENT_ID,
            "timestamp_representation": FEATURE_TIMESTAMP_REPRESENTATION,
            "business_timezone": "Asia/Ho_Chi_Minh",
            "feature_sets": request["feature_sets"], "columns": request["columns"],
            "split_assignment": "target_time", "test_included": False,
            "input_sha256": {p.relative_to(request["root"]).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in request["files"]},
            "config_sha256": hashlib.sha256((request["root"] / "ml/config/experiment.yaml").read_bytes()).hexdigest(),
            "feature_manifest_sha256": hashlib.sha256((request["root"] / "ml/reports/feature_selection/selected_features.yaml").read_bytes()).hexdigest(),
            "code_sha256": {name: hashlib.sha256((request["root"] / "ml/src" / name).read_bytes()).hexdigest()
                            for name in ("common.py", "split_dataset.py")},
            "datasets": {},
            "history_contract": "Seasonal Naive/LSTM history requires separately guarded continuous source; not valid-target rows.",
        }
        request["output"].mkdir(parents=True, exist_ok=False)
        for key, part in frames.items():
            destination = request["paths"][key]
            count = part.count()
            if count == 0:
                raise ValueError(f"Empty required development dataset: {key}")
            part.write.mode("errorifexists").parquet(str(destination))
            readback = spark.read.parquet(str(destination))
            if readback.columns != request["columns"] or readback.count() != count:
                raise RuntimeError("Split readback schema/row-count mismatch")
            contract["datasets"][str(destination.relative_to(request["output"]))] = {
                "split": key[0], "horizon_hours": key[1], "rows": count,
                "invalid_targets_excluded": excluded[key],
                "interval": [str(v) for v in request["intervals"][key[0]]],
            }
        with (request["output"] / "_split_manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(contract, stream, indent=2)
        return contract
    finally:
        source.unpersist()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--candidates", help="Must match pinned Train/Validation candidate directory")
    parser.add_argument("--output-root", type=Path, required=True, help="New private staging/output directory; never overwritten")
    parser.add_argument("--prepare-development-splits", action="store_true",
                        help="Authorize Train/Validation preparation only, keeping pipeline disabled")
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    kwargs = dict(project_root=Path(args.project_root), output_root=args.output_root,
                  input_path=Path(args.candidates) if args.candidates else None,
                  prepare_development_splits=args.prepare_development_splits)
    prepare_split_request(**kwargs)
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[2]").appName("TLCN-ML-V1-Development-Splits")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "4").getOrCreate())
    try:
        run_splits(spark, **kwargs)
        print("PASS: development splits and operational manifest complete; Test excluded.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
