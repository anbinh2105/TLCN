"""Pinned three-object Open-Meteo sample: read-only dry-run or approved apply.

Apply execution requires separate N6.4.2 approval, an explicit CLI switch and
reviewed scoped permissions for the nifi-silver account. No execution is part of
N6.4.1. Reports go to stdout. Dry-run never calls the apply/catalog helpers.
Submit with SPARK_MODE=docker and reviewed Spark credentials injected into
MINIO_ACCESS_KEY/MINIO_SECRET_KEY, not NiFi's write-only account or root.
Before importing common (which loads .env), require explicit runtime values so
its credential defaults cannot be selected. Never print secrets or exceptions
from infrastructure libraries.

Quality rules: null measurement -> MISSING; malformed/non-finite/out-of-domain
measurement -> INVALID; otherwise VALID. Structural/lineage/unit/time failures
are INVALID. All MISSING/INVALID inputs fail BEFORE flattening; consequently
accepted normalized rows are VALID. No forecast is labelled OBSERVED.

FileIO contract: Hive SparkCatalog with HadoopFileIO over S3A. Scoped policy
review must retain Bronze reads and add GetObject/PutObject and prefix listing
for ONLY the three APPLY_LOCATIONS subtrees. Hadoop/Iceberg failure cleanup
may need DeleteObject and AbortMultipartUpload within those same subtrees;
there is no application delete/rollback path. Do not grant bucket-wide data
access or ListBucketMultipartUploads just to silence NiFi's unrelated warning.
Flags record review, not S3 authorization. The existing silver namespace must
exist. No namespace creation, maintenance, schema evolution or input discovery.

Commits are per table, NOT cross-table atomic. Apply checks all targets first,
does not retry or roll back failures, and reports ambiguous commit outcomes.
Run with one writer: rechecks detect drift but are not a distributed lock.
Future recurring ingestion needs separately approved bounded inputs/validation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
from uuid import UUID
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config/nifi_open_meteo_silver.json"
BUCKET = "flood-lakehouse"
KEYS = {
    "forecast": [
        "bronze/nifi_mvp/open_meteo/forecast/ingest_date=2026-12-11/forecast_1823f9d7-b1ae-4cef-95dd-9d00b9f8600d.json",
        "bronze/nifi_mvp/open_meteo/forecast/ingest_date=2026-12-11/forecast_8b9dffed-c5e0-43af-9f29-9fb27da4b46f.json",
    ],
    "flood": [
        "bronze/nifi_mvp/open_meteo/flood/ingest_date=2026-12-11/flood_654dd270-2189-4fab-bc93-eae163d3b92b.json",
    ],
}
EXPECTED_CONFIG = {
    "contract_version": 1, "mode": "dry-run", "bucket": BUCKET,
    "input_objects": KEYS, "location_id": "CAN_THO_URBAN_CENTER",
    "mapping_status": "PENDING_VERIFICATION",
    "proposed_targets_only": {
        s: f"lakehouse.silver.{s}_forecast"
        for s in ("weather", "rainfall", "river_discharge")
    },
    "expected_rows": {"weather": 48, "rainfall": 48, "river_discharge": 3},
    "expected_distinct_valid_times": {"weather": 24, "rainfall": 24, "river_discharge": 3},
}
WEATHER = {
    "temperature_2m": "temperature_c", "relative_humidity_2m": "humidity_pct",
    "pressure_msl": "pressure_hpa", "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
}
HOURLY_UNITS = {
    "time": "iso8601", "temperature_2m": "°C", "relative_humidity_2m": "%",
    "pressure_msl": "hPa", "wind_speed_10m": "m/s", "wind_direction_10m": "°", "rain": "mm",
}
DAILY_UNITS = {"time": "iso8601", "river_discharge": "m³/s"}
TOP = {
    "latitude", "longitude", "generationtime_ms", "utc_offset_seconds",
    "timezone", "timezone_abbreviation", "elevation",
}
SHARED_TYPES = {
    "source_file": "string", "fetch_id": "string", "ingest_date": "date",
    "provider": "string", "source": "string", "data_type": "string",
    "location_id": "string", "mapping_status": "string", "latitude": "double",
    "longitude": "double", "source_timezone": "string", "utc_offset_seconds": "int",
    "source_granularity": "string", "quality_flag": "string",
    "silver_processed_at": "timestamp", "fetched_at_utc": "timestamp",
    "forecast_issued_at_utc": "timestamp",
}


class ValidationError(ValueError):
    """Safe contract diagnostic; never include raw content or credentials."""


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "INVALID: duplicate JSON member")
            result[key] = value
        return result

    def constant(_):
        raise ValidationError("INVALID: non-standard JSON numeric constant")

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, TypeError, RecursionError) as exc:
        if isinstance(exc, ValidationError):
            raise
        raise ValidationError("INVALID: malformed JSON") from None


def load_config(path):
    require(Path(path).resolve() == CONFIG_PATH.resolve(), "Only approved config path is allowed")
    config = strict_json(CONFIG_PATH.read_text(encoding="utf-8"))
    # Canonical comparison also distinguishes JSON booleans from integer counts.
    require(json.dumps(config, sort_keys=True) == json.dumps(EXPECTED_CONFIG, sort_keys=True),
            "Config differs from pinned input/validation contract")
    # Construct URIs only after checking the entire config; no discovery/globbing.
    return {f"s3a://{BUCKET}/{key}": kind for kind, keys in KEYS.items() for key in keys}


def lineage(uri, kind):
    pattern = (rf"s3a://{BUCKET}/bronze/nifi_mvp/open_meteo/{kind}/"
               rf"ingest_date=(\d{{4}}-\d{{2}}-\d{{2}})/{kind}_([0-9a-f-]{{36}})\.json")
    match = re.fullmatch(pattern, uri)
    require(match is not None, "INVALID: source object structure")
    ingest_date, fetch_id = match.groups()
    try:
        require(date.fromisoformat(ingest_date).isoformat() == ingest_date, "INVALID: ingest date")
        require(str(UUID(fetch_id)) == fetch_id, "INVALID: fetch UUID")
    except ValueError:
        raise ValidationError("INVALID: source date/UUID") from None
    return ingest_date, fetch_id


def number(value, name, lower=None, upper=None):
    require(value is not None, f"MISSING: {name}")
    require(type(value) in (int, float), f"INVALID: numeric type for {name}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    require(finite, f"INVALID: non-finite {name}")
    require(lower is None or value >= lower, f"INVALID: lower bound for {name}")
    require(upper is None or value <= upper, f"INVALID: upper bound for {name}")


def validate_response(data, kind):
    hourly = kind == "forecast"
    group, units = ("hourly", HOURLY_UNITS) if hourly else ("daily", DAILY_UNITS)
    require(type(data) is dict and set(data) == TOP | {group, group + "_units"},
            "INVALID: response fields (one JSON object required)")
    number(data["latitude"], "latitude", -90, 90)
    number(data["longitude"], "longitude", -180, 180)
    grid = (10.017574, 105.76182) if hourly else (10.025002, 105.775024)
    require((data["latitude"], data["longitude"]) == grid, "INVALID: approved response grid")
    number(data["generationtime_ms"], "generationtime_ms", 0)
    number(data["elevation"], "elevation")
    zone, offset = ("Asia/Ho_Chi_Minh", 25200) if hourly else ("GMT", 0)
    require(data["timezone"] == zone and type(data["utc_offset_seconds"]) is int
            and data["utc_offset_seconds"] == offset, "INVALID: timezone/offset")
    require(isinstance(data["timezone_abbreviation"], str) and bool(data["timezone_abbreviation"]),
            "INVALID: timezone abbreviation")
    require(data[group + "_units"] == units, "INVALID: units contract")
    arrays = data[group]
    require(type(arrays) is dict and set(arrays) == set(units), "INVALID: nested arrays")
    length = 24 if hourly else 3
    require(all(type(arrays[k]) is list and len(arrays[k]) == length for k in units),
            "INVALID: arrays must have equal approved lengths BEFORE flattening")
    expected = ([f"2026-12-11T{h:02d}:00" for h in range(24)] if hourly
                else ["2026-12-10", "2026-12-11", "2026-12-12"])
    require(arrays["time"] == expected, "INVALID: valid-time sequence/duplicates")
    if hourly:
        instants = [datetime.strptime(t, "%Y-%m-%dT%H:%M").replace(tzinfo=ZoneInfo(zone))
                    .astimezone(timezone.utc) for t in arrays["time"]]
        require(instants[0] == datetime(2026, 12, 10, 17, tzinfo=timezone.utc)
                and instants[-1] == datetime(2026, 12, 11, 16, tzinfo=timezone.utc),
                "INVALID: hourly UTC conversion")
    else:
        require([date.fromisoformat(t).isoformat() for t in arrays["time"]] == expected,
                "INVALID: daily dates")
    bounds = {"relative_humidity_2m": (0, 100), "wind_speed_10m": (0, None),
              "wind_direction_10m": (0, 360), "rain": (0, None), "river_discharge": (0, None)}
    for field in set(units) - {"time"}:
        for value in arrays[field]:
            number(value, field, *bounds.get(field, (None, None)))
    if not hourly:
        require(arrays["river_discharge"] == [5901.01, 5532.50, 5235.01],
                "INVALID: discharge sample values")


def response_schema(kind):
    from pyspark.sql import types as T
    units = HOURLY_UNITS if kind == "forecast" else DAILY_UNITS
    group = "hourly" if kind == "forecast" else "daily"
    return T.StructType([
        T.StructField("latitude", T.DoubleType()), T.StructField("longitude", T.DoubleType()),
        T.StructField("generationtime_ms", T.DoubleType()),
        T.StructField("utc_offset_seconds", T.IntegerType()),
        T.StructField("timezone", T.StringType()), T.StructField("timezone_abbreviation", T.StringType()),
        T.StructField("elevation", T.DoubleType()),
        T.StructField(group + "_units", T.StructType([T.StructField(k, T.StringType()) for k in units])),
        T.StructField(group, T.StructType([
            T.StructField(k, T.ArrayType(T.StringType() if k == "time" else T.DoubleType()))
            for k in units
        ])),
    ])


def read_validated_objects(spark, approved):
    # One bounded scan; binaryFile returns exactly one record per file and never
    # silently skips malformed JSON. Strict Python checks precede Spark parsing.
    rows = (spark.read.format("binaryFile").option("ignoreMissingFiles", "false")
            .option("ignoreCorruptFiles", "false").option("recursiveFileLookup", "false")
            .load(list(approved)).select("path", "length", "content").collect())
    require(Counter(r.path for r in rows) == Counter(approved.keys()), "INVALID: object coverage/duplicates")
    records, payloads = [], []
    for row in rows:
        require(0 < row.length <= 65536 and row.length == len(row.content), "INVALID: response size")
        uri, kind = row.path, approved[row.path]
        ingest_date, fetch_id = lineage(uri, kind)
        try:
            text = bytes(row.content).decode("utf-8", errors="strict")
        except UnicodeError:
            raise ValidationError("INVALID: response encoding") from None
        data = strict_json(text)
        validate_response(data, kind)
        records.append((uri, kind, ingest_date, fetch_id, text))
        if kind == "forecast":
            payloads.append(data["hourly"])
    require(len(payloads) == 2 and payloads[0] == payloads[1],
            "INVALID: forecast snapshots differ in times or meteorological values")
    return spark.createDataFrame(records, "source_file string, kind string, ingest_date_raw string, fetch_id string, json_text string")


def normalize(spark, raw):
    from pyspark.sql import functions as F
    frames = {}
    processed_at = datetime.now(timezone.utc)
    for kind in ("forecast", "flood"):
        group = "hourly" if kind == "forecast" else "daily"
        fields = HOURLY_UNITS if kind == "forecast" else DAILY_UNITS
        parsed = raw.filter(F.col("kind") == kind).withColumn(
            "response", F.from_json("json_text", response_schema(kind), {"mode": "FAILFAST"}))
        # All arrays were checked before this operation; no padded/null rows.
        zipped = F.arrays_zip(*[F.col(f"response.{group}.{k}") for k in fields])
        flat = parsed.withColumn("point", F.explode(zipped))
        sources = ("weather", "rainfall") if kind == "forecast" else ("river_discharge",)
        for source in sources:
            mappings = WEATHER if source == "weather" else ({"rain": "rainfall_mm"} if source == "rainfall"
                                                           else {"river_discharge": "discharge_m3s"})
            metadata = [F.col("source_file"), F.col("fetch_id"),
                        F.to_date("ingest_date_raw", "yyyy-MM-dd").alias("ingest_date"),
                        F.lit("open_meteo").alias("provider"), F.lit(source).alias("source"),
                        F.lit("FORECAST").alias("data_type"),
                        F.lit(EXPECTED_CONFIG["location_id"]).alias("location_id"),
                        F.lit("PENDING_VERIFICATION").alias("mapping_status"),
                        F.col("response.latitude").alias("latitude"), F.col("response.longitude").alias("longitude"),
                        F.col("response.timezone").alias("source_timezone"),
                        F.col("response.utc_offset_seconds").alias("utc_offset_seconds"),
                        F.lit("HOURLY" if kind == "forecast" else "DAILY").alias("source_granularity"),
                        F.lit("VALID").alias("quality_flag"),
                        F.lit(processed_at).cast("timestamp").alias("silver_processed_at"),
                        F.lit(None).cast("timestamp").alias("fetched_at_utc"),
                        F.lit(None).cast("timestamp").alias("forecast_issued_at_utc")]
            if kind == "forecast":
                temporal = [F.to_utc_timestamp(F.to_timestamp(F.col("point.time"), "yyyy-MM-dd'T'HH:mm"),
                                               "Asia/Ho_Chi_Minh").alias("valid_time_utc"),
                            F.col("point.time").alias("valid_time_local")]
            else:
                temporal = [F.to_date(F.col("point.time"), "yyyy-MM-dd").alias("valid_date")]
            frames[source] = flat.select(*metadata, *temporal,
                                        *[F.col(f"point.{k}").alias(v) for k, v in mappings.items()])
    return frames


def validate_normalized(frames):
    # Collect only the 99 normalized sample rows (already read into memory).
    # No caching, re-reading S3, catalog queries, output files or table writes.
    report = {"mode": "dry-run", "status": "PASS", "snapshots_meteorologically_identical": True,
              "proposed_targets_only": EXPECTED_CONFIG["proposed_targets_only"], "sources": {}}
    for source, df in frames.items():
        hourly = source != "river_discharge"
        values = list(WEATHER.values()) if source == "weather" else ["rainfall_mm" if hourly else "discharge_m3s"]
        temporal = {"valid_time_utc": "timestamp", "valid_time_local": "string"} if hourly else {"valid_date": "date"}
        expected_types = SHARED_TYPES | temporal | {v: "double" for v in values}
        require(dict(df.dtypes) == expected_types, "INVALID: normalized schema " + source)
        rows = [r.asDict() for r in df.collect()]
        time_key = "valid_time_utc" if hourly else "valid_date"
        require(len(rows) == EXPECTED_CONFIG["expected_rows"][source], "INVALID: normalized row count " + source)
        keys = [(r["source_file"], r[time_key]) for r in rows]
        require(all(t is not None for _, t in keys) and len(set(keys)) == len(keys), "INVALID: normalized technical keys")
        times = sorted({r[time_key] for r in rows})
        require(len(times) == EXPECTED_CONFIG["expected_distinct_valid_times"][source], "INVALID: distinct valid times")
        counts = Counter(r["source_file"] for r in rows)
        expected_files = {f"s3a://{BUCKET}/{k}" for k in KEYS["forecast" if hourly else "flood"]}
        require(set(counts) == expected_files and set(counts.values()) == {24 if hourly else 3}, "INVALID: normalized lineage")
        for row in rows:
            require(all(row[c] is not None for c in SHARED_TYPES if c not in {"fetched_at_utc", "forecast_issued_at_utc"}),
                    "MISSING: normalized metadata")
            require(row["fetched_at_utc"] is None and row["forecast_issued_at_utc"] is None,
                    "INVALID: unsupported issuance/fetch metadata")
            for value in values:
                number(row[value], value)
        if hourly:
            # Spark collect returns naive Python datetimes; runtime pins the
            # driver OS timezone and Spark session to UTC before any Spark import.
            require(times[0] == datetime(2026, 12, 10, 17) and times[-1] == datetime(2026, 12, 11, 16),
                    "INVALID: normalized UTC range")
            require(all(r["valid_time_utc"] == datetime.strptime(r["valid_time_local"], "%Y-%m-%dT%H:%M")
                        - timedelta(hours=7) for r in rows), "INVALID: double/missing UTC conversion")
        else:
            require(times == [date(2026, 12, d) for d in (10, 11, 12)], "INVALID: normalized daily dates")
        quality = Counter(r["quality_flag"] for r in rows)
        require(quality == {"VALID": len(rows)}, "MISSING/INVALID: normalized quality")
        report["sources"][source] = {
            "rows": len(rows), "distinct_valid_times": len(times), "snapshot_count": len(counts),
            "quality_counts": {flag: quality[flag] for flag in ("VALID", "MISSING", "INVALID")},
            "lineage": [{"source_file": uri, "fetch_id": lineage(uri, "forecast" if hourly else "flood")[1],
                         "rows": count} for uri, count in sorted(counts.items())],
            "utc_range" if hourly else "daily_dates": ([t.isoformat() + "Z" for t in (times[0], times[-1])]
                                                       if hourly else [t.isoformat() for t in times]),
        }
    report["total_rows"] = sum(x["rows"] for x in report["sources"].values())
    report["total_distinct_valid_times"] = sum(x["distinct_valid_times"] for x in report["sources"].values())
    require(report["total_rows"] == 99 and report["total_distinct_valid_times"] == 51, "INVALID: sample totals")
    return report


def require_runtime():
    require(os.environ.get("SPARK_MODE") == "docker", "Runtime blocker: explicitly set SPARK_MODE=docker")
    # This flag records a separate N6.3 access review; it grants no permissions.
    require(os.environ.get("NIFI_SILVER_READ_CREDENTIALS_REVIEWED") == "true",
            "Runtime blocker: Spark read credentials require separate review; do not use NiFi write-only account")
    for name in ("MINIO_ACCESS_KEY", "MINIO_SECRET_KEY"):
        require(bool(os.environ.get(name, "").strip()), "Runtime blocker: explicit Spark credentials required")
    require(os.environ.get("MINIO_ENDPOINT") == "minio:9000" and os.environ.get("MINIO_BUCKET") == BUCKET,
            "Runtime blocker: explicit approved MinIO endpoint/bucket required")
    require(os.environ.get("HIVE_METASTORE_URI") == "thrift://hive-metastore:9083",
            "Runtime blocker: explicit Hive URI required")
    # Pin Python timestamp deserialization without changing shared utilities.
    os.environ["TZ"] = "UTC"
    import time
    require(hasattr(time, "tzset"), "Runtime blocker: use the Linux Docker Spark driver")
    time.tzset()


APPLY_TARGETS = {
    "weather": "lakehouse.silver.weather_forecast",
    "rainfall": "lakehouse.silver.rainfall_forecast",
    "river_discharge": "lakehouse.silver.river_discharge_forecast",
}
APPLY_LOCATIONS = {
    "weather": "s3a://flood-lakehouse/warehouse/silver/weather_forecast",
    "rainfall": "s3a://flood-lakehouse/warehouse/silver/rainfall_forecast",
    "river_discharge": "s3a://flood-lakehouse/warehouse/silver/river_discharge_forecast",
}
APPLY_PROPERTIES = {
    "tlcn.owner": "tlcn-nifi-open-meteo-mvp",
    "tlcn.contract": "three-bronze-objects-v1",
    "write.spark.accept-any-schema": "false",
    "write.merge.mode": "copy-on-write",
    "write.metadata.delete-after-commit.enabled": "false",
    "commit.retry.num-retries": "0",
}
HADOOP_FILE_IO = "org.apache.iceberg.hadoop.HadoopFileIO"


def require_apply_permissions():
    # Review flags never substitute for actual S3/Hive authorization.
    require(os.environ.get("NIFI_SILVER_APPLY_PERMISSIONS_REVIEWED") == "true",
            "Apply blocker: scoped Silver permissions require separate review")
    require(os.environ.get("MINIO_ACCESS_KEY") == "nifi-silver",
            "Apply blocker: only the reviewed nifi-silver account is allowed; never root")


def apply_key(source):
    require(source in APPLY_TARGETS, "Apply target source is not allowlisted")
    return ("source_file", "valid_date" if source == "river_discharge" else "valid_time_utc")


def apply_properties(source):
    apply_key(source)
    return APPLY_PROPERTIES | {"tlcn.source": source}


def approved_sql_schema(source):
    apply_key(source)
    hourly = source != "river_discharge"
    values = list(WEATHER.values()) if source == "weather" else ["rainfall_mm" if hourly else "discharge_m3s"]
    temporal = {"valid_time_utc": "timestamp", "valid_time_local": "string"} if hourly else {"valid_date": "date"}
    return SHARED_TYPES | temporal | {v: "double" for v in values}


def validate_sql_schema(source, dtypes, stage):
    """Exact accepted names/types/order; never accept free-form SQL identifiers."""
    expected = approved_sql_schema(source)
    actual = list(dtypes)
    accepted = list(expected.items())
    require(stage in {"DDL_CONSTRUCTION", "MERGE_CONSTRUCTION"}, "Invalid SQL validation stage")
    if actual != accepted:
        pair = next((p for i, p in enumerate(actual) if i >= len(accepted) or p != accepted[i]),
                    (accepted[len(actual)][0], None) if len(actual) < len(accepted) else (None, None))
        name, dtype = pair
        error = ValidationError("Invalid approved SQL column/type/order")
        # Only contract-defined names/type tokens may enter diagnostics.
        safe_name = name if isinstance(name, str) and name in expected else "<unapproved>"
        error.sql_validation = {
            "source": source, "target": APPLY_TARGETS[source], "stage": stage,
            "column": safe_name,
            "actual_type": dtype if isinstance(dtype, str) and dtype in {"string", "double", "int", "date", "timestamp"} else "<unsupported>",
            "expected_type": expected.get(safe_name),
        }
        raise error
    return actual


def create_target_ddl(source, frame):
    # The accepted validate_normalized() must succeed before this is called.
    # Identifiers/locations are constants, never command-line/config overrides.
    apply_key(source)
    types = {"string": "STRING", "double": "DOUBLE", "int": "INT", "date": "DATE", "timestamp": "TIMESTAMP"}
    dtypes = validate_sql_schema(source, frame.dtypes, "DDL_CONSTRUCTION")
    columns = ",\n  ".join(f"`{n}` {types[t]}" for n, t in dtypes)
    properties = {"format-version": "2"} | apply_properties(source)
    props = ",\n  ".join(f"'{k}'='{v}'" for k, v in properties.items())
    return (f"CREATE TABLE {APPLY_TARGETS[source]} (\n  {columns}\n) USING iceberg\n"
            f"LOCATION '{APPLY_LOCATIONS[source]}'\nTBLPROPERTIES (\n  {props}\n)")


def apply_catalog(spark):
    require(spark.conf.get("spark.sql.catalog.lakehouse", "") == "org.apache.iceberg.spark.SparkCatalog"
            and spark.conf.get("spark.sql.catalog.lakehouse.type", "") == "hive",
            "Apply blocker: expected Iceberg Hive SparkCatalog")
    require(spark.conf.get("spark.sql.catalog.lakehouse.warehouse", "").rstrip("/")
            == f"s3a://{BUCKET}/warehouse", "Apply blocker: warehouse differs from approved root")
    require(spark.conf.get("spark.sql.catalog.lakehouse.io-impl", HADOOP_FILE_IO) == HADOOP_FILE_IO,
            "Apply blocker: unreviewed FileIO implementation")
    catalog = spark._jsparkSession.sessionState().catalogManager().catalog("lakehouse")
    namespace = spark.sparkContext._gateway.new_array(spark._jvm.java.lang.String, 1)
    namespace[0] = "silver"
    require(catalog.namespaceExists(namespace), "Apply blocker: existing silver namespace is required")
    return catalog, namespace


def require_empty_location(spark, source):
    apply_key(source)
    path = spark._jvm.org.apache.hadoop.fs.Path(APPLY_LOCATIONS[source])
    fs = path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    # Permission errors propagate; never interpret an inaccessible path as empty.
    if fs.exists(path):
        require(fs.getFileStatus(path).isDirectory() and len(fs.listStatus(path)) == 0,
                "Apply blocker: unexpected nonempty/file storage path for " + source)


def isolated_child(uri, parent):
    from urllib.parse import unquote, urlsplit
    value = str(uri)
    parsed = urlsplit(value)
    # Generated unpartitioned Iceberg paths need no encoded/traversal segments.
    return (parsed.scheme == "s3a" and parsed.netloc == BUCKET
            and not parsed.query and not parsed.fragment and unquote(parsed.path) == parsed.path
            and all(p not in ("", ".", "..") for p in parsed.path.lstrip("/").split("/"))
            and value.startswith(parent + "/"))


def target_state(spark, catalog, namespace, source, frame):
    apply_key(source)
    ident = spark._jvm.org.apache.spark.sql.connector.catalog.Identifier.of(namespace, source + "_forecast")
    if not catalog.tableExists(ident):
        require_empty_location(spark, source)
        return {"exists": False, "uuid": None, "metadata": None, "snapshot_id": None, "snapshot_count": 0}
    loaded = catalog.loadTable(ident)
    require(loaded.getClass().getName() == "org.apache.iceberg.spark.source.SparkTable",
            "Apply blocker: existing destination is not an Iceberg Spark table")
    table = loaded.table()
    table.refresh()
    metadata = table.operations().current()
    location = APPLY_LOCATIONS[source]
    require(str(table.location()).rstrip("/") == location, "Apply blocker: conflicting table location")
    require(table.io().getClass().getName() == HADOOP_FILE_IO,
            "Apply blocker: actual table FileIO differs from reviewed HadoopFileIO")
    require(metadata.formatVersion() == 2, "Apply blocker: existing format-version must be 2")
    require(table.spec().isUnpartitioned(), "Apply blocker: existing table must be unpartitioned")
    for spec in table.specs().values():
        require(spec.isUnpartitioned(), "Apply blocker: unexpected partition history")
    props = table.properties()
    require(all(props.get(k) == v for k, v in apply_properties(source).items()),
            "Apply blocker: ownership/contract properties do not match")
    for prop, suffix in (("write.data.path", "/data"), ("write.metadata.path", "/metadata")):
        value = props.get(prop)
        require(value is None or str(value).rstrip("/") == location + suffix,
                "Apply blocker: redirected data/metadata path")
    require(props.get("write.location-provider.impl") is None
            and props.get("write.object-storage.enabled") in (None, "false"),
            "Apply blocker: custom location provider is not supported")
    actual = spark.table(APPLY_TARGETS[source])
    require(actual.dtypes == frame.dtypes, "Apply blocker: destination schema/order mismatch")
    fields = table.schema().columns().iterator()
    while fields.hasNext():
        require(fields.next().isOptional(), "Apply blocker: unexpected required-column constraint")
    metadata_file = str(metadata.metadataFileLocation())
    require(isolated_child(metadata_file, location + "/metadata"), "Apply blocker: metadata outside table location")
    snapshot, count = table.currentSnapshot(), 0
    snapshots = table.snapshots().iterator()
    while snapshots.hasNext():
        item = snapshots.next()
        require(isolated_child(item.manifestListLocation(), location + "/metadata"),
                "Apply blocker: snapshot manifests outside table location")
        count += 1
    # Verify current data/manifests cannot redirect reads/writes into Batch paths.
    if snapshot is not None:
        manifests = snapshot.allManifests(table.io()).iterator()
        while manifests.hasNext():
            require(isolated_child(manifests.next().path(), location + "/metadata"),
                    "Apply blocker: manifest outside table location")
        tasks = table.newScan().planFiles()
        try:
            iterator = tasks.iterator()
            while iterator.hasNext():
                task = iterator.next()
                require(isolated_child(task.file().location(), location + "/data") and task.deletes().isEmpty(),
                        "Apply blocker: data outside isolated path or unexpected delete files")
        finally:
            tasks.close()
    return {"exists": True, "uuid": str(metadata.uuid()), "metadata": metadata_file,
            "snapshot_id": None if snapshot is None else int(snapshot.snapshotId()), "snapshot_count": count}


def read_target_rows(spark, source, frame, exists, entry):
    if not exists:
        return spark.createDataFrame([], frame.schema), []
    live = spark.table(APPLY_TARGETS[source])
    rows = live.limit(EXPECTED_CONFIG["expected_rows"][source] + 1).collect()
    require(len(rows) <= EXPECTED_CONFIG["expected_rows"][source], "Apply blocker: unexpected extra destination rows")
    keys = apply_key(source)
    require(all(all(r[k] is not None for k in keys) and r["silver_processed_at"] is not None for r in rows),
            "Apply blocker: null existing key/processing timestamp")
    duplicate_groups = sum(n > 1 for n in Counter(tuple(r[k] for k in keys) for r in rows).values())
    entry["duplicate_technical_keys"] = duplicate_groups
    require(duplicate_groups == 0, "Apply blocker: duplicate existing technical keys")
    return spark.createDataFrame(rows, live.schema), rows


def classify_rows(frame, existing, source):
    from pyspark.sql import functions as F
    keys = apply_key(source)
    on = F.lit(True)
    for key in keys:
        on = on & (F.col(f"s.`{key}`") == F.col(f"t.`{key}`"))
    joined = frame.alias("s").join(existing.withColumn("_present", F.lit(True)).alias("t"), on, "left")
    equal = F.lit(True)
    for column in frame.columns:
        if column != "silver_processed_at":
            equal = equal & F.col(f"s.`{column}`").eqNullSafe(F.col(f"t.`{column}`"))
    present = F.col("t._present").isNotNull()
    result = joined.agg(
        F.sum(F.when(~present, 1).otherwise(0)).alias("INSERT"),
        F.sum(F.when(present & equal, 1).otherwise(0)).alias("NO_OP"),
        F.sum(F.when(present & ~equal, 1).otherwise(0)).alias("CONFLICT"),
    ).first()
    return {name: int(result[name] or 0) for name in ("INSERT", "NO_OP", "CONFLICT")}


def insert_only_merge_sql(source, columns):
    keys = apply_key(source)
    expected = approved_sql_schema(source)
    columns = [n for n, _ in validate_sql_schema(
        source, [(c, expected.get(c)) for c in columns], "MERGE_CONSTRUCTION")]
    on = " AND ".join(f"t.`{k}` = s.`{k}`" for k in keys)
    names = ", ".join(f"`{c}`" for c in columns)
    values = ", ".join(f"s.`{c}`" for c in columns)
    return (f"MERGE INTO {APPLY_TARGETS[source]} t USING nifi_apply_{source} s ON {on}\n"
            f"WHEN NOT MATCHED THEN INSERT ({names}) VALUES ({values})")


def new_apply_report():
    return {"mode": "apply", "status": "NOT_EXECUTED", "input_object_count": None,
            "expected_tables": APPLY_TARGETS.copy(), "explicit_locations": APPLY_LOCATIONS.copy(),
            "preflight_complete": False, "phase": "AUTHORIZATION", "active_table": None,
            "construction_stage": None,
            "cross_table_atomic": False, "automatic_retry_or_rollback": False,
            "tables": {s: {"table": APPLY_TARGETS[s], "location": APPLY_LOCATIONS[s],
                           "source_rows": None, "existing_rows": None, "table_created": False,
                           "classification": None, "committed_insert_rows": None, "final_rows": None,
                           "duplicate_technical_keys": None, "source_quality_counts": None,
                           "quality_counts": None, "forecast_snapshot_count": None,
                           "iceberg_snapshot_id_before": None, "iceberg_snapshot_id_after": None,
                           "iceberg_snapshot_count_before": None, "iceberg_snapshot_count_after": None,
                           "execution_status": "NOT_EXECUTED", "commit_outcome": "NOT_EXECUTED"}
                       for s in APPLY_TARGETS}}


def apply_frames(spark, frames, normalized_report, approved, report, *, execute_approved_apply=False):
    # Only main's authorized apply branch calls this helper. Defense in depth:
    require(execute_approved_apply is True, "Explicit apply execution authorization is required")
    require_apply_permissions()
    require(set(frames) == set(APPLY_TARGETS) and EXPECTED_CONFIG["proposed_targets_only"] == APPLY_TARGETS,
            "Apply blocker: exact target allowlist required")
    require(len(approved) == 3, "Apply blocker: three approved input objects required")
    require(normalized_report["status"] == "PASS", "Apply blocker: normalization must pass")
    report.update(input_object_count=len(approved), status="PREFLIGHT", phase="PREFLIGHT")
    for source in frames:
        report["tables"][source].update(
            source_rows=normalized_report["sources"][source]["rows"],
            source_quality_counts=normalized_report["sources"][source]["quality_counts"])
    catalog, namespace = apply_catalog(spark)
    states, previous_rows, source_rows = {}, {}, {}
    # Complete ALL target inspections and conflict classification before ANY DDL.
    for source, frame in frames.items():
        entry = report["tables"][source]
        report["active_table"] = APPLY_TARGETS[source]
        source_rows[source] = frame.collect()
        keys = apply_key(source)
        source_index = {tuple(r[k] for k in keys): r for r in source_rows[source]}
        require(len(source_index) == len(source_rows[source]) and all(all(k is not None for k in key) for key in source_index),
                "Apply blocker: invalid source technical keys")
        state = target_state(spark, catalog, namespace, source, frame)
        states[source] = state
        existing, old = read_target_rows(spark, source, frame, state["exists"], entry)
        previous_rows[source] = old
        classification = classify_rows(frame, existing, source)
        classification["CONFLICT"] += sum(tuple(r[k] for k in keys) not in source_index for r in old)
        entry.update(source_rows=len(source_rows[source]), existing_rows=len(old),
                     classification=classification, source_quality_counts=normalized_report["sources"][source]["quality_counts"],
                     iceberg_snapshot_id_before=state["snapshot_id"], iceberg_snapshot_count_before=state["snapshot_count"],
                     execution_status="PREFLIGHTED")
    require(all(e["classification"]["CONFLICT"] == 0 for e in report["tables"].values()),
            "CONFLICT: at least one target differs; no table creation or insertion permitted")
    # Construction checks include existing targets too. No SQL is submitted
    # until every DDL and insert-only MERGE has been validated in memory.
    prepared_sql = {}
    report["phase"] = "SQL_PREPARATION"
    for source, frame in frames.items():
        report["active_table"] = APPLY_TARGETS[source]
        report["construction_stage"] = "DDL_CONSTRUCTION"
        ddl = create_target_ddl(source, frame)
        report["construction_stage"] = "MERGE_CONSTRUCTION"
        merge = insert_only_merge_sql(source, frame.columns)
        prepared_sql[source] = {"ddl": ddl, "merge": merge}
    report.update(phase="PREFLIGHT", construction_stage=None)
    # Drift check across all targets/empty locations before entering mutation phase.
    for source, frame in frames.items():
        require(target_state(spark, catalog, namespace, source, frame) == states[source],
                "Apply blocker: destination changed after preflight")
    report["preflight_complete"] = True
    # Create missing tables only after all-target preflight; finish all DDL
    # before the first data commit. Existing tables are never adopted/replaced.
    for source, frame in frames.items():
        entry = report["tables"][source]
        report["active_table"] = APPLY_TARGETS[source]
        require(target_state(spark, catalog, namespace, source, frame) == states[source],
                "Apply blocker: destination changed before mutation")
        if not states[source]["exists"]:
            report["phase"] = "DDL"
            entry.update(execution_status="DDL_IN_PROGRESS", table_created=None)
            spark.sql(prepared_sql[source]["ddl"])
            entry.update(execution_status="CREATED", table_created=True)
            states[source] = target_state(spark, catalog, namespace, source, frame)
    for source, frame in frames.items():
        require(target_state(spark, catalog, namespace, source, frame) == states[source],
                "Apply blocker: destination changed after DDL phase")
    for source, frame in frames.items():
        entry = report["tables"][source]
        report["active_table"] = APPLY_TARGETS[source]
        require(target_state(spark, catalog, namespace, source, frame) == states[source],
                "Apply blocker: destination changed before data phase")
        planned = entry["classification"]
        if planned["INSERT"]:
            report["phase"] = "MERGE"
            require(target_state(spark, catalog, namespace, source, frame) == states[source],
                    "Apply blocker: destination changed before MERGE")
            # Submit ONLY absent keys, with explicit source/target column mapping.
            keys = list(apply_key(source))
            existing, _ = read_target_rows(spark, source, frame, True, entry)
            missing = frame.join(existing.select(*keys), keys, "left_anti")
            require(missing.count() == planned["INSERT"], "Apply blocker: missing-key count changed")
            missing.createOrReplaceTempView("nifi_apply_" + source)
            entry.update(execution_status="MERGE_IN_PROGRESS", commit_outcome="UNKNOWN")
            spark.sql(prepared_sql[source]["merge"])
            entry.update(execution_status="COMMITTED_UNVERIFIED", commit_outcome="COMMITTED_UNVERIFIED")
        else:
            entry.update(execution_status="MERGE_SKIPPED", commit_outcome="NO_OP")
        report["phase"] = "VERIFY"
        after = target_state(spark, catalog, namespace, source, frame)
        entry.update(iceberg_snapshot_id_after=after["snapshot_id"], iceberg_snapshot_count_after=after["snapshot_count"])
        final_frame, final = read_target_rows(spark, source, frame, True, entry)
        check = classify_rows(frame, final_frame, source)
        require(check == {"INSERT": 0, "NO_OP": len(source_rows[source]), "CONFLICT": 0}
                and len(final) == EXPECTED_CONFIG["expected_rows"][source], "Post-commit payload/count verification failed")
        keys = apply_key(source)
        old_index = {tuple(r[k] for k in keys): r for r in previous_rows[source]}
        new_index = {tuple(r[k] for k in keys): r for r in source_rows[source]}
        require(all(r["silver_processed_at"] == old_index.get(tuple(r[k] for k in keys),
                    new_index[tuple(r[k] for k in keys)])["silver_processed_at"] for r in final),
                "Post-commit processing timestamp preservation failed")
        if planned["INSERT"] == 0:
            require(after == states[source], "No-op rerun changed snapshot/metadata")
        else:
            require(after["snapshot_id"] is not None and after["snapshot_id"] != states[source]["snapshot_id"],
                    "Inserted rows have no new committed snapshot")
        entry.update(final_rows=len(final), committed_insert_rows=planned["INSERT"],
                     quality_counts={flag: sum(r["quality_flag"] == flag for r in final)
                                     for flag in ("VALID", "MISSING", "INVALID")},
                     forecast_snapshot_count=len({r["fetch_id"] for r in final}),
                     iceberg_snapshot_id_after=after["snapshot_id"], iceberg_snapshot_count_after=after["snapshot_count"],
                     execution_status="VERIFIED_INSERT" if planned["INSERT"] else "VERIFIED_NO_OP",
                     commit_outcome="VERIFIED")
    report.update(status="PASS", phase="COMPLETE", active_table=None)
    report["totals"] = {
        "source_rows": sum(e["source_rows"] for e in report["tables"].values()),
        "existing_rows": sum(e["existing_rows"] for e in report["tables"].values()),
        **{k: sum(e["classification"][k] for e in report["tables"].values()) for k in ("INSERT", "NO_OP", "CONFLICT")},
        "verified_committed_insert_rows": sum(e["committed_insert_rows"] for e in report["tables"].values()),
        "final_rows": sum(e["final_rows"] for e in report["tables"].values()),
    }
    return report


def sanitized_exception_diagnostics(exc, report=None):
    """Traceback metadata only: no locals, paths, messages or configuration."""
    function, line = None, None
    adapter_frames = []
    trace = exc.__traceback__
    while trace is not None:
        if trace.tb_frame.f_code.co_filename == __file__:
            function, line = trace.tb_frame.f_code.co_name, trace.tb_lineno
            adapter_frames.append((function, line))
        trace = trace.tb_next
    report = report or {}
    phase = report.get("phase")
    target = report.get("active_table")
    caller = next((f for f in reversed(adapter_frames[:-1]) if f[0] != "require"), (None, None))
    result = {
        "exception_type": type(exc).__name__,
        "adapter_function": function,
        "adapter_line": line,
        "apply_phase": phase if phase in {"AUTHORIZATION", "PREFLIGHT", "SQL_PREPARATION", "DDL", "MERGE", "VERIFY", "COMPLETE"} else None,
        "active_table": target if target in APPLY_TARGETS.values() else None,
        "adapter_caller_function": caller[0], "adapter_caller_line": caller[1],
        "validation_stage": report.get("construction_stage") if report.get("construction_stage") in {"DDL_CONSTRUCTION", "MERGE_CONSTRUCTION"} else None,
    }
    context = getattr(exc, "sql_validation", None)
    if isinstance(context, dict) and isinstance(context.get("source"), str) and context["source"] in APPLY_TARGETS:
        source = context["source"]
        expected = approved_sql_schema(source)
        name, dtype = context.get("column"), context.get("actual_type")
        name = name if isinstance(name, str) and name in expected else "<unapproved>"
        result["sql_validation"] = {
            "source": source, "target": APPLY_TARGETS[source],
            "stage": context.get("stage") if isinstance(context.get("stage"), str) and context["stage"] in {"DDL_CONSTRUCTION", "MERGE_CONSTRUCTION"} else None,
            "column": name,
            "actual_type": dtype if isinstance(dtype, str) and dtype in {"string", "double", "int", "date", "timestamp"} else "<unsupported>",
            "expected_type": expected.get(name),
        }
    return result


def apply_failure_report(report, exc):
    # A failed commit acknowledgement can be ambiguous. Never infer rollback or
    # retry, and never publish planned classification as verified committed rows.
    known = [e["table"] for e in report["tables"].values()
             if e["commit_outcome"] in {"COMMITTED_UNVERIFIED", "VERIFIED"} and e["classification"]["INSERT"]]
    uncertain = [e["table"] for e in report["tables"].values() if e["commit_outcome"] == "UNKNOWN"]
    created = [e["table"] for e in report["tables"].values() if e["table_created"] is True]
    report["status"] = "PARTIAL_OR_UNCERTAIN_COMMIT" if known or uncertain else ("PARTIAL_DDL" if created else "FAIL")
    report["failure"] = {
        "error_type": type(exc).__name__,
        "reason": str(exc) if isinstance(exc, ValidationError) else "Runtime failure; inspect secured local Spark logs",
        "diagnostics": sanitized_exception_diagnostics(exc, report),
        "known_data_commits": known, "uncertain_data_commits": uncertain, "created_tables": created,
        "ddl_outcome_unknown": [e["table"] for e in report["tables"].values() if e["table_created"] is None],
        "data_not_executed": [e["table"] for e in report["tables"].values() if e["commit_outcome"] == "NOT_EXECUTED"],
        "next_action": "Stop; preserve data; review before a separately approved recovery invocation",
    }
    report["totals"] = {
        "source_rows": (sum(e["source_rows"] for e in report["tables"].values())
                        if all(e["source_rows"] is not None for e in report["tables"].values()) else None),
        "existing_rows": (sum(e["existing_rows"] for e in report["tables"].values())
                          if all(e["existing_rows"] is not None for e in report["tables"].values()) else None),
        **{k: (sum(e["classification"][k] for e in report["tables"].values())
               if all(e["classification"] is not None for e in report["tables"].values()) else None)
           for k in ("INSERT", "NO_OP", "CONFLICT")},
        "final_rows": None,
        "verified_committed_insert_rows": sum(e["committed_insert_rows"] or 0 for e in report["tables"].values()),
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["dry-run", "apply"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--execute-approved-apply", action="store_true")
    args = parser.parse_args(argv)
    spark, stop = None, None
    apply_report = new_apply_report() if args.mode == "apply" else None
    try:
        require(args.execute_approved_apply == (args.mode == "apply"),
                "Apply requires --execute-approved-apply; dry-run must not include that switch")
        approved = load_config(args.config)
        require_runtime()
        if args.mode == "apply":
            require_apply_permissions()
        sys.path.insert(0, str(ROOT))
        from transformation.silver.common import create_spark_session, stop_spark
        stop = stop_spark
        spark = create_spark_session(app_name="nifi-open-meteo-silver-" + args.mode)
        # spark-submit controls memory/cores before JVM startup. Validate the
        # effective SparkContext settings, not an uninitialized Python SparkConf.
        submission = spark.sparkContext.getConf()
        required = {"spark.driver.memory": "1g", "spark.executor.memory": "1g",
                    "spark.executor.cores": "1", "spark.cores.max": "1", "spark.dynamicAllocation.enabled": "false"}
        require(all(submission.get(k, None) == v for k, v in required.items()),
                "Runtime blocker: submit with approved 1g/1-core settings and dynamic allocation disabled")
        require(submission.get("spark.master", "") == "spark://spark-master:7077",
                "Runtime blocker: use approved Spark Standalone master")
        spark.conf.set("spark.sql.session.timeZone", "UTC")
        spark.conf.set("spark.sql.shuffle.partitions", "2")
        raw = read_validated_objects(spark, approved)
        frames = normalize(spark, raw)
        normalized_report = validate_normalized(frames)
        if args.mode == "apply":
            result = apply_frames(spark, frames, normalized_report, approved, apply_report,
                                  execute_approved_apply=args.execute_approved_apply)
        else:
            result = normalized_report
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except ValidationError as exc:
        if apply_report is not None:
            print(json.dumps(apply_failure_report(apply_report, exc), ensure_ascii=False))
            return 1
        quality = "MISSING" if str(exc).startswith("MISSING:") else "INVALID"
        print(json.dumps({"mode": "dry-run", "status": "FAIL", "quality_flag": quality,
                          "reason": str(exc)}, ensure_ascii=False))
        return 1
    except Exception as exc:
        if apply_report is not None:
            print(json.dumps(apply_failure_report(apply_report, exc), ensure_ascii=False))
            return 1
        # Infrastructure exceptions may embed connection details; no raw message.
        print(json.dumps({"mode": "dry-run", "status": "FAIL", "error_type": type(exc).__name__,
                          "diagnostics": sanitized_exception_diagnostics(exc),
                          "reason": "Runtime/configuration failure; inspect secured local Spark logs"}))
        return 1
    finally:
        if spark is not None and stop is not None:
            stop(spark)


if __name__ == "__main__":
    raise SystemExit(main())
