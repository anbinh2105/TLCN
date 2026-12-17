"""Bounded Forecast Gold MVP: 99 Silver rows -> 24 hourly + 3 daily rows.

No API/Kafka/Bronze reader. Imports are stdlib only; Spark/common are loaded in
main AFTER explicit application-scoped credential checks. Dry-run is default
and never inspects/writes Gold destinations. Runtime requires separate approval.
Pure row functions intentionally handle this tiny, strictly bounded sample in
memory, keeping selection/classification testable without a SparkSession.

Current-snapshot reads are used only after exact UUID/snapshot/metadata checks;
sources are rechecked after reading, before mutation, and after processing.
SQL construction is not Spark parser/analyzer verification. Commits are per
table, not cross-table atomic. No application retry, rollback or cleanup.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config/nifi_open_meteo_gold.json"
SILVER_HASHES = {
    "transformation/silver/nifi_open_meteo_to_silver.py": "66becb4bb30888bd76cab73cceb129ccde14d366e0488071487e4e1c929dce3b",
    "config/nifi_open_meteo_silver.json": "a81a71fdae67572bec2301ae6608e809c890ba9a8c864b93b9dc94dfd89f785c",
}
BASELINES = {
    "weather": ("9f710319-8eb2-4011-b5cd-06c7f602159b", "3312097789679189811", "00001-86ab04b5-985c-4855-b3f0-552d78c2bc5b.metadata.json", 48),
    "rainfall": ("145feeb2-da9c-484b-aeff-bbe644713e9a", "7824325524451382331", "00001-7f62b68a-213e-498f-9ea1-ab959045c493.metadata.json", 48),
    "river_discharge": ("680dbee0-afac-408f-9c6e-be695b0aba1d", "4777431788486161751", "00001-08b545ea-f351-4044-a11c-54f1839d96c4.metadata.json", 3),
}
OUTPUTS = {
    "hourly": {"table": "lakehouse.gold.hourly_weather_forecast", "location": "s3a://flood-lakehouse/warehouse/gold/hourly_weather_forecast", "rows": 24},
    "daily": {"table": "lakehouse.gold.daily_river_discharge_forecast", "location": "s3a://flood-lakehouse/warehouse/gold/daily_river_discharge_forecast", "rows": 3},
}
COMMON = {
    "location_id": "string", "mapping_status": "string", "latitude": "double", "longitude": "double",
    "provider": "string", "data_type": "string", "source_timezone": "string", "utc_offset_seconds": "int",
    "source_granularity": "string", "fetch_id": "string", "source_file": "string",
    "fetched_at_utc": "timestamp", "forecast_issued_at_utc": "timestamp", "gold_processed_at": "timestamp",
}
EXTRA = {
    "hourly": {"valid_time_utc": "timestamp", "valid_time_local": "string", "temperature_c": "double",
               "humidity_pct": "double", "pressure_hpa": "double", "wind_speed": "double", "wind_direction": "double",
               "rainfall_mm": "double", "weather_quality_flag": "string", "rainfall_quality_flag": "string"},
    "daily": {"valid_date": "date", "discharge_m3s": "double", "discharge_quality_flag": "string"},
}
RULE = "equivalent-payload-lexicographic-v1"
OWNER = "tlcn-nifi-open-meteo-mvp"
VERSION = "gold-forecast-bounded-v1"
FILE_IO = "org.apache.iceberg.hadoop.HadoopFileIO"
UNKNOWN_TIMES = {"fetched_at_utc", "forecast_issued_at_utc"}
WEATHER_VALUES = ("temperature_c", "humidity_pct", "pressure_hpa", "wind_speed", "wind_direction")
SQL_TYPES = {"string": "STRING", "double": "DOUBLE", "int": "INT", "date": "DATE", "timestamp": "TIMESTAMP"}
ERRORS = {"CONFIG", "PROTECTED", "AUTH", "RUNTIME", "SCHEMA", "INPUT", "COUNT", "LINEAGE", "KEY", "TIME",
          "QUALITY", "NUMBER", "REVISION", "JOIN", "OUTPUT", "SQL", "TARGET", "LOCATION", "CONFLICT", "DRIFT", "VERIFY"}


class GoldError(ValueError):
    def __init__(self, code, field=None):
        self.code = code if code in ERRORS else "CONFIG"
        self.field = field
        super().__init__(self.code)


def check(condition, code, field=None):
    if not condition:
        raise GoldError(code, field)


def strict_json(text):
    def pairs(items):
        result = {}
        for k, v in items:
            check(k not in result, "CONFIG")
            result[k] = v
        return result
    def bad_constant(_):
        raise GoldError("CONFIG")
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=bad_constant)
    except (ValueError, TypeError, RecursionError):
        raise GoldError("CONFIG") from None


def protected_contract():
    """Read protected artifacts as data/AST; never import the Silver adapter."""
    for name, digest in SILVER_HASHES.items():
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, "PROTECTED")
    tree = ast.parse((ROOT / "transformation/silver/nifi_open_meteo_to_silver.py").read_text(encoding="utf-8"))
    assignments = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign)
                   and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    keys, shared = (ast.literal_eval(assignments[n]) for n in ("KEYS", "SHARED_TYPES"))
    check(tuple(ast.literal_eval(assignments["WEATHER"]).values()) == WEATHER_VALUES, "PROTECTED")
    old_config = strict_json((ROOT / "config/nifi_open_meteo_silver.json").read_text(encoding="utf-8"))
    check(old_config["input_objects"] == keys, "PROTECTED")
    schemas = {}
    for source in BASELINES:
        temporal = {"valid_date": "date"} if source == "river_discharge" else {"valid_time_utc": "timestamp", "valid_time_local": "string"}
        values = WEATHER_VALUES if source == "weather" else (("rainfall_mm",) if source == "rainfall" else ("discharge_m3s",))
        schemas[source] = shared | temporal | {v: "double" for v in values}
    pairs = {}
    for source in BASELINES:
        kind = "flood" if source == "river_discharge" else "forecast"
        pairs[source] = []
        for key in keys[kind]:
            fetch = key.rsplit("/", 1)[1][len(kind) + 1:-5]
            check(str(UUID(fetch)) == fetch, "PROTECTED")
            pairs[source].append({"source_file": "s3a://flood-lakehouse/" + key, "fetch_id": fetch})
    return schemas, pairs


def expected_config():
    _, pairs = protected_contract()
    inputs = {}
    for source, (uuid, snapshot, metadata, rows) in BASELINES.items():
        location = "s3a://flood-lakehouse/warehouse/silver/" + source + "_forecast"
        inputs[source] = {"table": "lakehouse.silver." + source + "_forecast", "uuid": uuid,
                          "snapshot_id": snapshot, "metadata_location": location + "/metadata/" + metadata,
                          "location": location, "rows": rows, "fetches": pairs[source]}
    return {
        "contract_version": VERSION, "schema_reference": "nifi_open_meteo_to_gold:exact-schemas-v1",
        "inputs": inputs, "outputs": {k: dict(v) for k, v in OUTPUTS.items()}, "selection_rule": RULE,
        "expected_selected_fetch_id": "1823f9d7-b1ae-4cef-95dd-9d00b9f8600d",
        "source_contract": {"provider": "open_meteo", "data_type": "FORECAST", "location_id": "CAN_THO_URBAN_CENTER",
            "mapping_status": "PENDING_VERIFICATION", "hourly_grid": [10.017574, 105.76182],
            "daily_grid": [10.025002, 105.775024], "hourly_timezone": "Asia/Ho_Chi_Minh", "hourly_offset": 25200,
            "daily_timezone": "GMT", "daily_offset": 0, "ingest_date": "2026-12-11",
            "local_hours": [f"2026-12-11T{h:02d}:00" for h in range(24)],
            "utc_start": "2026-12-10T17:00:00", "utc_end": "2026-12-11T16:00:00",
            "daily_values": {"2026-12-10": 5901.01, "2026-12-11": 5532.50, "2026-12-12": 5235.01},
            "rainfall_total_mm": 0.4, "absolute_tolerance": 1e-6},
    }


def load_config(path):
    check(Path(path).resolve() == CONFIG_PATH.resolve(), "CONFIG")
    config = strict_json(CONFIG_PATH.read_text(encoding="utf-8"))
    # Decimal snapshot IDs remain strings; reject ALL overrides and extra keys.
    check(json.dumps(config, sort_keys=True, allow_nan=False) == json.dumps(expected_config(), sort_keys=True), "CONFIG")
    return config


def schema(kind):
    check(kind in OUTPUTS, "SCHEMA")
    return COMMON | EXTRA[kind]


def key_fields(kind, business=False):
    check(kind in OUTPUTS, "KEY")
    temporal = "valid_time_utc" if kind == "hourly" else "valid_date"
    return ("location_id", "latitude", "longitude", temporal) if business else ("source_file", temporal)


def finite(value, field, low=None, high=None):
    check(type(value) in (int, float), "NUMBER", field)
    try:
        ok = math.isfinite(value)
    except OverflowError:
        ok = False
    check(ok and (low is None or value >= low) and (high is None or value <= high), "NUMBER", field)


def utc(value):
    check(isinstance(value, datetime), "TIME")
    check(value.tzinfo is None or value.utcoffset() == timedelta(0), "TIME")
    return value.replace(tzinfo=None)


def row_key(row, fields):
    check(all(row.get(f) is not None for f in fields), "KEY")
    return tuple(row[f] for f in fields)


def validate_source(source, rows, config, source_schema):
    spec, c = config["inputs"][source], config["source_contract"]
    check(len(rows) == spec["rows"], "COUNT")
    hourly = source != "river_discharge"
    time_field = "valid_time_utc" if hourly else "valid_date"
    expected_pairs = {(p["source_file"], p["fetch_id"]) for p in spec["fetches"]}
    groups, seen = {}, set()
    for r in rows:
        check(set(r) == set(source_schema), "SCHEMA")
        check(all(r[k] is not None for k in source_schema if k not in UNKNOWN_TIMES), "INPUT")
        check(all(r[k] is None for k in UNKNOWN_TIMES), "INPUT")
        pair = (r["source_file"], r["fetch_id"])
        check(pair in expected_pairs and r["source"] == source, "LINEAGE")
        check(r["ingest_date"] == date.fromisoformat(c["ingest_date"]), "LINEAGE")
        utc(r["silver_processed_at"])
        for field in ("provider", "data_type", "location_id", "mapping_status"):
            check(r[field] == c[field], "INPUT", field)
        grid = c["hourly_grid" if hourly else "daily_grid"]
        finite(r["latitude"], "latitude", -90, 90); finite(r["longitude"], "longitude", -180, 180)
        check([r["latitude"], r["longitude"]] == grid, "INPUT")
        check(r["source_timezone"] == c["hourly_timezone" if hourly else "daily_timezone"]
              and type(r["utc_offset_seconds"]) is int and r["utc_offset_seconds"] == c["hourly_offset" if hourly else "daily_offset"]
              and r["source_granularity"] == ("HOURLY" if hourly else "DAILY"), "TIME")
        check(r["quality_flag"] == "VALID", "QUALITY")
        t = utc(r[time_field]) if hourly else r[time_field]
        if hourly:
            check(r["valid_time_local"] == (t + timedelta(hours=7)).strftime("%Y-%m-%dT%H:%M"), "TIME")
        else:
            check(type(t) is date, "TIME")
        key = (r["source_file"], t)
        check(key not in seen, "KEY"); seen.add(key)
        groups.setdefault(pair, []).append(t)
        values = WEATHER_VALUES if source == "weather" else (("rainfall_mm",) if hourly else ("discharge_m3s",))
        for field in values:
            bounds = {"humidity_pct": (0, 100), "wind_speed": (0, None), "wind_direction": (0, 360),
                      "rainfall_mm": (0, None), "discharge_m3s": (0, None)}
            finite(r[field], field, *bounds.get(field, (None, None)))
        if not hourly:
            check(t.isoformat() in c["daily_values"] and abs(r["discharge_m3s"] - c["daily_values"][t.isoformat()]) <= c["absolute_tolerance"], "NUMBER", "discharge_m3s")
    expected_times = ([datetime.fromisoformat(c["utc_start"]) + timedelta(hours=i) for i in range(24)] if hourly
                      else [date.fromisoformat(d) for d in sorted(c["daily_values"])])
    check(set(groups) == expected_pairs and all(sorted(ts) == expected_times for ts in groups.values()), "TIME")


def build_gold(inputs, config, source_schemas, processed_at):
    """Pure keyed one-to-one join; no independent per-source fetch selection."""
    check(set(inputs) == set(BASELINES), "INPUT")
    for source in BASELINES:
        validate_source(source, inputs[source], config, source_schemas[source])
    processed_at = utc(processed_at)
    join_fields = ("source_file", "fetch_id", "location_id", "latitude", "longitude", "valid_time_utc")
    weather = {row_key(r, join_fields): r for r in inputs["weather"]}
    rain = {row_key(r, join_fields): r for r in inputs["rainfall"]}
    check(len(weather) == 48 and len(rain) == 48 and set(weather) == set(rain), "JOIN")
    candidates = {}
    for key, w in weather.items():
        r = rain[key]
        shared = set(source_schemas["weather"]) - set(WEATHER_VALUES) - {"source", "quality_flag", "silver_processed_at"}
        check(all(w[f] == r[f] for f in shared), "JOIN")
        row = {f: w[f] for f in COMMON if f != "gold_processed_at"}
        row.update(gold_processed_at=processed_at, valid_time_utc=utc(w["valid_time_utc"]), valid_time_local=w["valid_time_local"],
                   **{f: w[f] for f in WEATHER_VALUES}, rainfall_mm=r["rainfall_mm"],
                   weather_quality_flag=w["quality_flag"], rainfall_quality_flag=r["quality_flag"])
        candidates.setdefault((w["source_file"], w["fetch_id"]), []).append(row)
    pairs = sorted(candidates)
    check(len(pairs) == 2 and all(len(candidates[p]) == 24 for p in pairs), "JOIN")
    equivalent_fields = [f for f in schema("hourly") if f not in {"source_file", "fetch_id", "gold_processed_at"}]
    signatures = [tuple(tuple(r[f] for f in equivalent_fields) for r in sorted(candidates[p], key=lambda r: r["valid_time_utc"])) for p in pairs]
    check(signatures[0] == signatures[1], "REVISION")
    selected = min(pairs)
    check(config["selection_rule"] == RULE and selected[1] == config["expected_selected_fetch_id"], "LINEAGE")
    daily = []
    for r in inputs["river_discharge"]:
        row = {f: r[f] for f in COMMON if f != "gold_processed_at"}
        row.update(gold_processed_at=processed_at, valid_date=r["valid_date"], discharge_m3s=r["discharge_m3s"], discharge_quality_flag=r["quality_flag"])
        daily.append(row)
    outputs = {"hourly": sorted(candidates[selected], key=lambda r: r["valid_time_utc"]), "daily": sorted(daily, key=lambda r: r["valid_date"])}
    outputs = {k: [{f: r[f] for f in schema(k)} for r in rows] for k, rows in outputs.items()}
    summary = validate_outputs(outputs, config)
    summary.update(selection_rule=RULE, selected_forecast={"source_file": selected[0], "fetch_id": selected[1]},
                   candidate_fetches=[{"source_file": p[0], "fetch_id": p[1]} for p in pairs],
                   equivalent_payloads=True, complete_one_to_one_join=True)
    return outputs, summary


def validate_outputs(outputs, config):
    c, summary = config["source_contract"], {}
    for kind, rows in outputs.items():
        check(kind in OUTPUTS and len(rows) == OUTPUTS[kind]["rows"], "COUNT")
        for business in (False, True):
            keys = [row_key(r, key_fields(kind, business)) for r in rows]
            check(len(set(keys)) == len(keys), "KEY")
        pairs = {(r["source_file"], r["fetch_id"]) for r in rows}
        source = "weather" if kind == "hourly" else "river_discharge"
        allowed = {(p["source_file"], p["fetch_id"]) for p in config["inputs"][source]["fetches"]}
        check(len(pairs) == 1 and pairs <= allowed, "LINEAGE")
        if kind == "hourly":
            check(next(iter(pairs))[1] == config["expected_selected_fetch_id"], "LINEAGE")
        for r in rows:
            check(list(r) == list(schema(kind)) and all(r[f] is not None for f in schema(kind) if f not in UNKNOWN_TIMES), "SCHEMA")
            check(all(r[f] is None for f in UNKNOWN_TIMES), "INPUT")
            utc(r["gold_processed_at"])
            for f in ("provider", "data_type", "location_id", "mapping_status"):
                check(r[f] == c[f], "OUTPUT", f)
            hourly = kind == "hourly"
            check([r["latitude"], r["longitude"]] == c["hourly_grid" if hourly else "daily_grid"], "OUTPUT")
            finite(r["latitude"], "latitude", -90, 90); finite(r["longitude"], "longitude", -180, 180)
            check(r["source_timezone"] == c["hourly_timezone" if hourly else "daily_timezone"]
                  and type(r["utc_offset_seconds"]) is int and r["utc_offset_seconds"] == c["hourly_offset" if hourly else "daily_offset"]
                  and r["source_granularity"] == ("HOURLY" if hourly else "DAILY"), "TIME")
            for f in EXTRA[kind]:
                if f.endswith("quality_flag"):
                    check(r[f] == "VALID", "QUALITY", f)
                elif schema(kind)[f] == "double":
                    bounds = {"humidity_pct": (0, 100), "wind_speed": (0, None), "wind_direction": (0, 360), "rainfall_mm": (0, None), "discharge_m3s": (0, None)}
                    finite(r[f], f, *bounds.get(f, (None, None)))
            if hourly:
                check(r["valid_time_local"] == (utc(r["valid_time_utc"]) + timedelta(hours=7)).strftime("%Y-%m-%dT%H:%M"), "TIME")
            else:
                check(type(r["valid_date"]) is date and r["valid_date"].isoformat() in c["daily_values"], "TIME")
                check(abs(r["discharge_m3s"] - c["daily_values"][r["valid_date"].isoformat()]) <= c["absolute_tolerance"], "NUMBER")
        if kind == "hourly":
            times = sorted(utc(r["valid_time_utc"]) for r in rows)
            check(times == [datetime.fromisoformat(c["utc_start"]) + timedelta(hours=i) for i in range(24)]
                  and times[-1] == datetime.fromisoformat(c["utc_end"]), "TIME")
            total = math.fsum(r["rainfall_mm"] for r in rows)
            check(abs(total - c["rainfall_total_mm"]) <= c["absolute_tolerance"], "NUMBER", "rainfall_mm")
            coverage = {"utc_min": times[0].isoformat() + "Z", "utc_max": times[-1].isoformat() + "Z", "rainfall_total_mm": total}
        else:
            check(sorted(r["valid_date"].isoformat() for r in rows) == sorted(c["daily_values"]), "TIME")
            coverage = {"daily_values": {r["valid_date"].isoformat(): r["discharge_m3s"] for r in rows}}
        summary[kind] = {"rows": len(rows), "distinct_valid_times": len(rows), "fetch_count": 1,
                         "duplicate_technical_keys": 0, "duplicate_business_keys": 0,
                         "quality_counts": {"VALID": len(rows), "MISSING": 0, "INVALID": 0}, **coverage}
    check(set(outputs) == set(OUTPUTS), "OUTPUT")
    return summary


def classify(kind, incoming, existing):
    """Pure null-safe stable equality (None == None); never updates old rows."""
    fields, keys = schema(kind), key_fields(kind)
    check(len(existing) <= OUTPUTS[kind]["rows"], "TARGET")
    src, old = {}, {}
    for rows, index in ((incoming, src), (existing, old)):
        for r in rows:
            check(set(r) == set(fields), "SCHEMA")
            key = row_key(r, keys)
            check(key not in index, "KEY")
            utc(r["gold_processed_at"])
            index[key] = r
        check(len({row_key(r, key_fields(kind, True)) for r in rows}) == len(rows), "KEY")
    stable = [f for f in fields if f != "gold_processed_at"]
    missing, noop, conflicts = [], 0, len(set(old) - set(src))
    for key, row in src.items():
        if key not in old:
            missing.append(row)
        elif all(row[f] == old[key][f] for f in stable):
            noop += 1
        else:
            conflicts += 1
    return {"INSERT": len(missing), "NO_OP": noop, "CONFLICT": conflicts}, missing


def properties(kind):
    schema(kind)
    return {"tlcn.owner": OWNER, "tlcn.contract": VERSION,
            "tlcn.source": "weather_rainfall" if kind == "hourly" else "river_discharge",
            "tlcn.selection-rule": RULE if kind == "hourly" else "single-approved-fetch-v1",
            "write.spark.accept-any-schema": "false", "write.merge.mode": "copy-on-write",
            "write.metadata.delete-after-commit.enabled": "false", "commit.retry.num-retries": "0"}


def sql_statements(kind, dtypes):
    expected = list(schema(kind).items())
    check(list(dtypes) == expected, "SQL")
    columns = ", ".join(f"`{n}` {SQL_TYPES[t]}" for n, t in expected)
    props = ", ".join(f"'{k}'='{v}'" for k, v in ({"format-version": "2"} | properties(kind)).items())
    ddl = f"CREATE TABLE {OUTPUTS[kind]['table']} ({columns}) USING iceberg LOCATION '{OUTPUTS[kind]['location']}' TBLPROPERTIES ({props})"
    on = " AND ".join(f"t.`{k}` = s.`{k}`" for k in key_fields(kind))
    names = ", ".join(f"`{n}`" for n in schema(kind)); values = ", ".join(f"s.`{n}`" for n in schema(kind))
    merge = f"MERGE INTO {OUTPUTS[kind]['table']} t USING nifi_gold_{kind} s ON {on} WHEN NOT MATCHED THEN INSERT ({names}) VALUES ({values})"
    return {"ddl": ddl, "merge": merge}


def authorize(mode, execute, env):
    check(mode in {"dry-run", "apply"} and execute == (mode == "apply"), "AUTH")
    check(env.get("SPARK_MODE") == "docker" and env.get("NIFI_GOLD_READ_CREDENTIALS_REVIEWED") == "true", "AUTH")
    check(env.get("NIFI_GOLD_MINIO_ACCESS_KEY") == "nifi-gold" and bool(env.get("NIFI_GOLD_MINIO_SECRET_KEY", "").strip()), "AUTH")
    check(env.get("MINIO_ACCESS_KEY") in (None, "nifi-gold")
          and env.get("MINIO_SECRET_KEY") in (None, env["NIFI_GOLD_MINIO_SECRET_KEY"]), "AUTH")
    required = {"MINIO_BUCKET": "flood-lakehouse", "MINIO_ENDPOINT": "minio:9000",
                "MINIO_SECURE": "false",
                "HIVE_METASTORE_URI": "thrift://hive-metastore:9083", "ICEBERG_CATALOG": "lakehouse",
                "ICEBERG_WAREHOUSE": "s3a://flood-lakehouse/warehouse"}
    check(all(env.get(k) == v for k, v in required.items()), "AUTH")
    if mode == "apply":
        check(env.get("NIFI_GOLD_APPLY_PERMISSIONS_REVIEWED") == "true", "AUTH")
    return {"MINIO_ACCESS_KEY": env["NIFI_GOLD_MINIO_ACCESS_KEY"], "MINIO_SECRET_KEY": env["NIFI_GOLD_MINIO_SECRET_KEY"]}


def spark_frame(spark, kind, rows):
    from pyspark.sql import types as T
    types = {"string": T.StringType, "double": T.DoubleType, "int": T.IntegerType, "date": T.DateType, "timestamp": T.TimestampType}
    result = spark.createDataFrame(rows, T.StructType([T.StructField(n, types[t](), True) for n, t in schema(kind).items()]))
    check(result.dtypes == list(schema(kind).items()) and all(f.nullable for f in result.schema.fields), "SCHEMA")
    return result


def catalog_context(spark):
    check(spark.conf.get("spark.sql.catalog.lakehouse", "") == "org.apache.iceberg.spark.SparkCatalog"
          and spark.conf.get("spark.sql.catalog.lakehouse.type", "") == "hive"
          and spark.conf.get("spark.sql.catalog.lakehouse.uri", "") == "thrift://hive-metastore:9083"
          and spark.conf.get("spark.sql.catalog.lakehouse.warehouse", "").rstrip("/") == "s3a://flood-lakehouse/warehouse"
          and spark.conf.get("spark.sql.catalog.lakehouse.io-impl", FILE_IO) == FILE_IO, "RUNTIME")
    hadoop = spark.sparkContext._jsc.hadoopConfiguration()
    required = {"endpoint": "http://minio:9000", "path.style.access": "true", "connection.ssl.enabled": "false",
                "impl": "org.apache.hadoop.fs.s3a.S3AFileSystem", "access.key": "nifi-gold",
                "secret.key": os.environ["NIFI_GOLD_MINIO_SECRET_KEY"],
                "aws.credentials.provider": "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider"}
    for suffix, value in required.items():
        check(hadoop.get("fs.s3a." + suffix) == value, "RUNTIME")
        # Do not let a bucket/catalog override redirect the reviewed account or endpoint.
        check(hadoop.get("fs.s3a.bucket.flood-lakehouse." + suffix) is None, "RUNTIME")
        check(spark.conf.get("spark.sql.catalog.lakehouse.hadoop.fs.s3a." + suffix, "") == "", "RUNTIME")
    return spark._jsparkSession.sessionState().catalogManager().catalog("lakehouse")


def identifier(spark, namespace, name):
    parts = spark.sparkContext._gateway.new_array(spark._jvm.java.lang.String, 1)
    parts[0] = namespace
    return parts, spark._jvm.org.apache.spark.sql.connector.catalog.Identifier.of(parts, name)


def contained(uri, parent):
    value = str(uri); parsed = urlsplit(value)
    return (parsed.scheme == "s3a" and parsed.netloc == "flood-lakehouse" and not parsed.query and not parsed.fragment
            and unquote(parsed.path) == parsed.path and all(p not in ("", ".", "..") for p in parsed.path.lstrip("/").split("/"))
            and value.startswith(parent + "/"))


def inspect_table(spark, catalog, spec, fields, props):
    allowed = {"lakehouse.silver." + s + "_forecast" for s in BASELINES} | {s["table"] for s in OUTPUTS.values()}
    check(spec["table"] in allowed, "TARGET")
    _, namespace, name = spec["table"].split(".")
    parts, ident = identifier(spark, namespace, name)
    check(catalog.namespaceExists(parts), "TARGET")
    if not catalog.tableExists(ident):
        return None
    loaded = catalog.loadTable(ident)
    check(loaded.getClass().getName() == "org.apache.iceberg.spark.source.SparkTable", "TARGET")
    table = loaded.table(); table.refresh(); meta = table.operations().current(); location = spec["location"]
    check(str(table.location()).rstrip("/") == location and meta.formatVersion() == 2
          and table.io().getClass().getName() == FILE_IO and table.spec().isUnpartitioned(), "TARGET")
    for partition in table.specs().values():
        check(partition.isUnpartitioned(), "TARGET")
    actual_props = table.properties()
    check(all(actual_props.get(k) == v for k, v in props.items()), "TARGET")
    for prop, suffix in (("write.data.path", "/data"), ("write.metadata.path", "/metadata")):
        value = actual_props.get(prop)
        check(value is None or str(value).rstrip("/") == location + suffix, "LOCATION")
    check(actual_props.get("write.location-provider.impl") is None and actual_props.get("write.object-storage.enabled") in (None, "false"), "LOCATION")
    check(spark.table(spec["table"]).dtypes == list(fields.items()), "SCHEMA")
    columns = table.schema().columns().iterator()
    while columns.hasNext():
        check(columns.next().isOptional(), "SCHEMA")
    metadata = str(meta.metadataFileLocation()); check(contained(metadata, location + "/metadata"), "LOCATION")
    count, iterator = 0, table.snapshots().iterator()
    while iterator.hasNext():
        snap = iterator.next(); count += 1
        check(contained(snap.manifestListLocation(), location + "/metadata"), "LOCATION")
    snapshot = table.currentSnapshot()
    if snapshot is not None:
        manifests = snapshot.allManifests(table.io()).iterator()
        while manifests.hasNext():
            check(contained(manifests.next().path(), location + "/metadata"), "LOCATION")
        tasks = table.newScan().planFiles()
        try:
            it = tasks.iterator()
            while it.hasNext():
                task = it.next()
                check(contained(task.file().location(), location + "/data") and task.deletes().isEmpty(), "LOCATION")
        finally:
            tasks.close()
    state = {"uuid": str(meta.uuid()), "snapshot_id": None if snapshot is None else str(int(snapshot.snapshotId())),
             "metadata_location": metadata, "snapshot_count": count, "location": location}
    if "uuid" in spec:
        check(all(state[k] == spec[k] for k in ("uuid", "snapshot_id", "metadata_location", "location")) and count == 1, "DRIFT")
    return state


def source_states(spark, catalog, config, schemas, report=None):
    states = {}
    for source in BASELINES:
        if report is not None:
            report["active_table"] = config["inputs"][source]["table"]
        states[source] = inspect_table(spark, catalog, config["inputs"][source], schemas[source],
            {"tlcn.owner": OWNER, "tlcn.contract": "three-bronze-objects-v1", "tlcn.source": source})
        check(states[source] is not None, "INPUT")
    return states


def bounded_rows(spark, spec):
    frame = spark.table(spec["table"])
    rows = [r.asDict() for r in frame.limit(spec["rows"] + 1).collect()]
    check(len(rows) <= spec["rows"], "COUNT")
    return rows


def empty_location(spark, kind):
    path = spark._jvm.org.apache.hadoop.fs.Path(OUTPUTS[kind]["location"])
    fs = path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    if fs.exists(path):
        check(fs.getFileStatus(path).isDirectory() and len(fs.listStatus(path)) == 0, "LOCATION")


def new_report(mode):
    return {"mode": mode, "status": "NOT_EXECUTED", "application_id": None, "phase": "AUTHORIZATION", "active_table": None,
            "inputs": None, "outputs": None, "sql_prepared": False, "cross_table_atomic": False,
            "targets": {k: {"table": s["table"], "location": s["location"], "status": "NOT_EXECUTED",
                "created": False, "classification": None, "commit_outcome": "NOT_EXECUTED", "before": None, "after": None,
                "existing_rows": None, "final_rows": None, "verified_insert_rows": None,
                "processing_timestamps_preserved": None} for k, s in OUTPUTS.items()}}


def process_outputs(spark, catalog, rows, config, schemas, initial_sources, report, *, mode, execute=False):
    check(mode in {"dry-run", "apply"} and execute == (mode == "apply"), "AUTH")
    frames = {k: spark_frame(spark, k, rows[k]) for k in OUTPUTS}
    old_rows, states, plans = {}, {}, {}
    if mode == "apply":
        report["phase"] = "TARGET_PREFLIGHT"
        for kind in OUTPUTS:
            entry = report["targets"][kind]; report["active_table"] = entry["table"]
            states[kind] = inspect_table(spark, catalog, OUTPUTS[kind], schema(kind), properties(kind))
            if states[kind] is None:
                empty_location(spark, kind); old_rows[kind] = []
            else:
                old_rows[kind] = bounded_rows(spark, OUTPUTS[kind])
            plans[kind], _ = classify(kind, rows[kind], old_rows[kind])
            entry.update(before=states[kind], existing_rows=len(old_rows[kind]), classification=plans[kind], status="PREFLIGHTED")
        check(all(p["CONFLICT"] == 0 for p in plans.values()), "CONFLICT")
    report["phase"] = "SQL_PREPARATION"
    prepared = {}
    for kind in OUTPUTS:
        report["active_table"] = OUTPUTS[kind]["table"]
        prepared[kind] = sql_statements(kind, frames[kind].dtypes)
    report["sql_prepared"] = True
    report["phase"] = "SOURCE_DRIFT"
    check(source_states(spark, catalog, config, schemas, report) == initial_sources, "DRIFT")
    if mode == "dry-run":
        report.update(status="PASS", phase="COMPLETE", active_table=None)
        report["totals"] = {"validated_output_rows": sum(len(v) for v in rows.values()), "expected_output_rows": 27,
                            "INSERT": None, "NO_OP": None, "CONFLICT": None, "final_rows": None, "verified_insert_rows": None}
        return report
    for kind in OUTPUTS:
        check(inspect_table(spark, catalog, OUTPUTS[kind], schema(kind), properties(kind)) == states[kind], "DRIFT")
        if states[kind] is None:
            empty_location(spark, kind)
    # All four strings and all-source/target checks precede the first mutation.
    for kind in OUTPUTS:
        entry = report["targets"][kind]; report.update(phase="DDL", active_table=entry["table"])
        check(inspect_table(spark, catalog, OUTPUTS[kind], schema(kind), properties(kind)) == states[kind], "DRIFT")
        if states[kind] is None:
            empty_location(spark, kind)
            entry.update(status="DDL_IN_PROGRESS", created=None)
            spark.sql(prepared[kind]["ddl"])
            entry.update(status="CREATED", created=True)
            states[kind] = inspect_table(spark, catalog, OUTPUTS[kind], schema(kind), properties(kind))
            check(states[kind] is not None, "VERIFY")
    check(source_states(spark, catalog, config, schemas, report) == initial_sources, "DRIFT")
    for kind in OUTPUTS:
        entry = report["targets"][kind]; report.update(phase="MERGE", active_table=entry["table"])
        check(inspect_table(spark, catalog, OUTPUTS[kind], schema(kind), properties(kind)) == states[kind], "DRIFT")
        current = bounded_rows(spark, OUTPUTS[kind])
        plan, missing = classify(kind, rows[kind], current)
        keys = key_fields(kind)
        check(plan == plans[kind] and {row_key(r, keys): r for r in current}
              == {row_key(r, keys): r for r in old_rows[kind]}, "DRIFT")
        if plan["INSERT"]:
            spark_frame(spark, kind, missing).createOrReplaceTempView("nifi_gold_" + kind)
            entry.update(status="MERGE_IN_PROGRESS", commit_outcome="UNKNOWN")
            spark.sql(prepared[kind]["merge"])
            entry.update(status="COMMITTED_UNVERIFIED", commit_outcome="COMMITTED_UNVERIFIED")
        else:
            entry.update(status="MERGE_SKIPPED", commit_outcome="NO_OP")
        report["phase"] = "VERIFY"
        after = inspect_table(spark, catalog, OUTPUTS[kind], schema(kind), properties(kind)); entry["after"] = after
        final = bounded_rows(spark, OUTPUTS[kind])
        result, _ = classify(kind, rows[kind], final)
        check(result == {"INSERT": 0, "NO_OP": OUTPUTS[kind]["rows"], "CONFLICT": 0}
              and len(final) == OUTPUTS[kind]["rows"] and after["uuid"] == states[kind]["uuid"], "VERIFY")
        keys = key_fields(kind); old_index = {row_key(r, keys): r for r in old_rows[kind]}
        new_index = {row_key(r, keys): r for r in rows[kind]}
        check(all(r["gold_processed_at"] == old_index.get(row_key(r, keys), new_index[row_key(r, keys)])["gold_processed_at"] for r in final), "VERIFY")
        check(after == states[kind] if not plan["INSERT"] else
              after["snapshot_id"] is not None and after["snapshot_id"] != states[kind]["snapshot_id"]
              and after["snapshot_count"] == states[kind]["snapshot_count"] + 1, "VERIFY")
        entry.update(status="VERIFIED", commit_outcome="VERIFIED", final_rows=len(final), verified_insert_rows=plan["INSERT"],
                     duplicate_technical_keys=0, duplicate_business_keys=0, processing_timestamps_preserved=True)
    check(source_states(spark, catalog, config, schemas, report) == initial_sources, "DRIFT")
    report.update(status="PASS", phase="COMPLETE", active_table=None)
    report["totals"] = {**{k: sum(p[k] for p in plans.values()) for k in ("INSERT", "NO_OP", "CONFLICT")},
                        "final_rows": sum(e["final_rows"] for e in report["targets"].values()),
                        "verified_insert_rows": sum(e["verified_insert_rows"] for e in report["targets"].values())}
    return report


def failure_report(report, exc):
    frames, tb = [], exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == __file__:
            frames.append((tb.tb_frame.f_code.co_name, tb.tb_lineno))
        tb = tb.tb_next
    function, line = frames[-1] if frames else (None, None)
    caller = next((f for f in reversed(frames[:-1]) if f[0] != "check"), (None, None))
    known = [e["table"] for e in report["targets"].values() if e["commit_outcome"] in {"VERIFIED", "COMMITTED_UNVERIFIED"} and e["classification"] and e["classification"]["INSERT"]]
    uncertain = [e["table"] for e in report["targets"].values() if e["commit_outcome"] == "UNKNOWN"]
    created = [e["table"] for e in report["targets"].values() if e["created"] is True]
    report["status"] = "PARTIAL_OR_UNCERTAIN_COMMIT" if known or uncertain else ("PARTIAL_DDL" if created else "FAIL")
    safe_fields = set(COMMON) | set(EXTRA["hourly"]) | set(EXTRA["daily"])
    report["error"] = {"exception_type": type(exc).__name__, "reason_code": exc.code if isinstance(exc, GoldError) else "UNEXPECTED",
        "field": exc.field if isinstance(exc, GoldError) and isinstance(exc.field, str) and exc.field in safe_fields else None,
        "adapter_function": function, "adapter_line": line, "caller_function": caller[0], "caller_line": caller[1],
        "validation_stage": report["phase"], "active_table": report["active_table"] if report["active_table"] in {s["table"] for s in OUTPUTS.values()} | {"lakehouse.silver." + s + "_forecast" for s in BASELINES} else None,
        "known_data_commits": known, "uncertain_data_commits": uncertain, "created_tables": created,
        "ddl_outcome_unknown": [e["table"] for e in report["targets"].values() if e["created"] is None],
        "data_not_executed": [e["table"] for e in report["targets"].values() if e["commit_outcome"] == "NOT_EXECUTED"],
        "action": "STOP; preserve committed data; separate approval required before recovery"}
    entries = list(report["targets"].values())
    report["totals"] = {
        "expected_output_rows": 27,
        **{k: sum(e["classification"][k] for e in entries) if all(e["classification"] is not None for e in entries) else None
           for k in ("INSERT", "NO_OP", "CONFLICT")},
        "verified_insert_rows": sum(e["verified_insert_rows"] or 0 for e in entries),
        "final_rows": sum(e["final_rows"] for e in entries) if all(e["final_rows"] is not None for e in entries) else None,
        "unverified_targets": [e["table"] for e in entries if e["status"] != "VERIFIED"],
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dry-run", "apply"], default="dry-run")
    parser.add_argument("--config", required=True)
    parser.add_argument("--execute-approved-apply", action="store_true")
    args = parser.parse_args(argv); report = new_report(args.mode); spark = None
    try:
        credentials = authorize(args.mode, args.execute_approved_apply, os.environ)
        config = load_config(args.config); schemas, _ = protected_contract()
        # Explicit, reviewed, application-scoped values override no other account.
        os.environ.update(credentials); os.environ["TZ"] = "UTC"
        import time
        check(hasattr(time, "tzset"), "RUNTIME"); time.tzset()
        sys.path.insert(0, str(ROOT))
        from transformation.silver.common import create_spark_session
        spark = create_spark_session(app_name="nifi-open-meteo-gold-" + args.mode)
        settings = spark.sparkContext.getConf()
        required = {"spark.driver.memory": "1g", "spark.executor.memory": "1g", "spark.executor.cores": "1",
                    "spark.cores.max": "1", "spark.dynamicAllocation.enabled": "false", "spark.master": "spark://spark-master:7077"}
        check(all(settings.get(k, None) == v for k, v in required.items()), "RUNTIME")
        spark.conf.set("spark.sql.session.timeZone", "UTC"); spark.conf.set("spark.sql.shuffle.partitions", "2")
        report.update(application_id=spark.sparkContext.applicationId, phase="INPUT_BASELINE")
        catalog = catalog_context(spark); initial = source_states(spark, catalog, config, schemas, report)
        inputs = {}
        for source in BASELINES:
            report["active_table"] = config["inputs"][source]["table"]
            inputs[source] = bounded_rows(spark, config["inputs"][source])
        check(source_states(spark, catalog, config, schemas, report) == initial, "DRIFT")
        report["phase"] = "BUILD_VALIDATE"
        rows, summary = build_gold(inputs, config, schemas, datetime.now(timezone.utc).replace(tzinfo=None))
        report["inputs"] = {s: {**initial[s], "table": config["inputs"][s]["table"], "rows": len(inputs[s]),
                                "expected_rows": config["inputs"][s]["rows"], "fetch_count": len(config["inputs"][s]["fetches"]),
                                "quality_counts": {"VALID": len(inputs[s]), "MISSING": 0, "INVALID": 0},
                                "ordered_schema_validated": True, "row_contract_validated": True,
                                "fetches": config["inputs"][s]["fetches"]} for s in BASELINES}
        report["outputs"] = summary
        report = process_outputs(spark, catalog, rows, config, schemas, initial, report, mode=args.mode, execute=args.execute_approved_apply)
    except Exception as exc:
        report = failure_report(report, exc)
    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception as exc:
                report = failure_report(report, exc)
    print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
