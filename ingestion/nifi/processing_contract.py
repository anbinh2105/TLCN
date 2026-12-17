"""Bounded dynamic NiFi contract; stdlib-only import, no implicit I/O.

Future runtime: Linux, boto3 (declared by the accepted Spark test image),
Spark 4.1/HadoopFileIO. Airflow's Dockerfile does NOT yet declare boto3.
No migration/DDL/cleanup path. Local receipts require a reviewed persistent
volume, single writer and explicit reconciliation after interrupted commits.
Checksums detect corruption; authorization relies on trusted volume ownership
and reviewed credentials, not a checksum or boolean granting S3 permissions.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/nifi_open_meteo_dynamic.json"
STATE_ROOT = Path("/opt/airflow/nifi-state")
VERSION = "nifi-open-meteo-dynamic-v1"
OWNER = "tlcn-nifi-open-meteo-mvp"
CONTRACTS = {"silver": "nifi-open-meteo-dynamic-silver-v1",
             "gold": "nifi-open-meteo-dynamic-gold-versions-v1"}
FILE_IO = "org.apache.iceberg.hadoop.HadoopFileIO"
PREFIX = "bronze/nifi_mvp/open_meteo/"
HASHES = {
    "transformation/silver/nifi_open_meteo_to_silver.py": "66becb4bb30888bd76cab73cceb129ccde14d366e0488071487e4e1c929dce3b",
    "config/nifi_open_meteo_silver.json": "a81a71fdae67572bec2301ae6608e809c890ba9a8c864b93b9dc94dfd89f785c",
    "transformation/gold/nifi_open_meteo_to_gold.py": "f5d01b689f04e1bda6b861166a7efe72e977b5239ac5b48750d094132d2eec0f",
    "config/nifi_open_meteo_gold.json": "f318f7e14ba39f671d26b33487180eb485ce86e2bb16ca4fd92d8b2297ed2c56",
}
LEGACY_KEYS = [
    PREFIX + "forecast/ingest_date=2026-12-11/forecast_1823f9d7-b1ae-4cef-95dd-9d00b9f8600d.json",
    PREFIX + "forecast/ingest_date=2026-12-11/forecast_8b9dffed-c5e0-43af-9f29-9fb27da4b46f.json",
    PREFIX + "flood/ingest_date=2026-12-11/flood_654dd270-2189-4fab-bc93-eae163d3b92b.json",
]
LEGACY_SELECTED = "1823f9d7-b1ae-4cef-95dd-9d00b9f8600d"
SHARED = {"source_file": "string", "fetch_id": "string", "ingest_date": "date", "provider": "string",
          "source": "string", "data_type": "string", "location_id": "string", "mapping_status": "string",
          "latitude": "double", "longitude": "double", "source_timezone": "string", "utc_offset_seconds": "int",
          "source_granularity": "string", "quality_flag": "string", "silver_processed_at": "timestamp",
          "fetched_at_utc": "timestamp", "forecast_issued_at_utc": "timestamp"}
WEATHER = {"temperature_2m": "temperature_c", "relative_humidity_2m": "humidity_pct", "pressure_msl": "pressure_hpa",
           "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_direction"}
UNITS = {"forecast": {"time": "iso8601", "temperature_2m": "°C", "relative_humidity_2m": "%", "pressure_msl": "hPa",
                       "wind_speed_10m": "m/s", "wind_direction_10m": "°", "rain": "mm"},
         "flood": {"time": "iso8601", "river_discharge": "m³/s"}}
GOLD_COMMON = {"location_id": "string", "mapping_status": "string", "latitude": "double", "longitude": "double",
               "provider": "string", "data_type": "string", "source_timezone": "string", "utc_offset_seconds": "int",
               "source_granularity": "string", "fetch_id": "string", "source_file": "string", "fetched_at_utc": "timestamp",
               "forecast_issued_at_utc": "timestamp", "gold_processed_at": "timestamp"}
SCHEMAS = {
    "weather": SHARED | {"valid_time_utc": "timestamp", "valid_time_local": "string"} | {v: "double" for v in WEATHER.values()},
    "rainfall": SHARED | {"valid_time_utc": "timestamp", "valid_time_local": "string", "rainfall_mm": "double"},
    "river_discharge": SHARED | {"valid_date": "date", "discharge_m3s": "double"},
    "hourly": GOLD_COMMON | {"valid_time_utc": "timestamp", "valid_time_local": "string"} | {v: "double" for v in WEATHER.values()}
              | {"rainfall_mm": "double", "weather_quality_flag": "string", "rainfall_quality_flag": "string"},
    "daily": GOLD_COMMON | {"valid_date": "date", "discharge_m3s": "double", "discharge_quality_flag": "string"},
}
BASE = {
    "weather": ("silver.weather_forecast", "9f710319-8eb2-4011-b5cd-06c7f602159b", "3312097789679189811", "00001-86ab04b5-985c-4855-b3f0-552d78c2bc5b.metadata.json", 48, 5),
    "rainfall": ("silver.rainfall_forecast", "145feeb2-da9c-484b-aeff-bbe644713e9a", "7824325524451382331", "00001-7f62b68a-213e-498f-9ea1-ab959045c493.metadata.json", 48, 5),
    "river_discharge": ("silver.river_discharge_forecast", "680dbee0-afac-408f-9c6e-be695b0aba1d", "4777431788486161751", "00001-08b545ea-f351-4044-a11c-54f1839d96c4.metadata.json", 3, 5),
    "hourly": ("gold.hourly_weather_forecast", "f616caf1-1e75-4872-8a6c-eff99291cdca", "8836420729745346764", "00001-a4324a9c-fccd-41ea-8755-4d7334bdc390.metadata.json", 24, 6),
    "daily": ("gold.daily_river_discharge_forecast", "c287438b-5450-465f-84c5-24b417a76890", "3653738807407732183", "00001-5b7e2260-f5ad-44f4-99b3-50155527cab4.metadata.json", 3, 6),
}
TABLES = {k: {"table": "lakehouse." + v[0], "uuid": v[1],
              "location": "s3a://flood-lakehouse/warehouse/" + v[0].replace(".", "/")} for k, v in BASE.items()}
DEFAULT_LIMITS = {"listing_pages": 16, "scanned_objects": 200, "page_size": 50, "selected_objects": 4,
                  "object_bytes": 65536, "batch_bytes": 262144, "hourly_points": 72, "daily_points": 7,
                  "discovery_hours": 48, "snapshot_count": 64, "data_files": 128, "table_scan_bytes": 67108864,
                  "ledger_batches": 256}
DEFAULT_CONFIG = {"version": VERSION, "bucket": "flood-lakehouse", "prefixes": [PREFIX + k + "/" for k in UNITS],
                  "contracts": CONTRACTS, "targets": TABLES, "limits": DEFAULT_LIMITS,
                  "location_id": "CAN_THO_URBAN_CENTER", "mapping_status": "PENDING_VERIFICATION",
                  "grids": {"forecast": [10.017574, 105.76182], "flood": [10.025002, 105.775024]},
                  "legacy_keys": LEGACY_KEYS, "legacy_hashes": None,
                  "gold_selection": "per-fetch-version-v1", "absolute_tolerance": 1e-6,
                  "state_root": "/opt/airflow/nifi-state"}
PHASES = {"READY", "SILVER_IN_PROGRESS", "SILVER_VERIFIED", "GOLD_IN_PROGRESS", "GOLD_VERIFIED", "COMPLETED",
          "PARTIAL", "UNKNOWN", "BLOCKED", "EMPTY"}
NEXT = {"READY": "SILVER_IN_PROGRESS", "SILVER_IN_PROGRESS": "SILVER_VERIFIED", "SILVER_VERIFIED": "GOLD_IN_PROGRESS",
        "GOLD_IN_PROGRESS": "GOLD_VERIFIED", "GOLD_VERIFIED": "COMPLETED"}


class ContractError(ValueError):
    def __init__(self, code, field=None):
        self.code = code if code in {"BLOCKED", "DEFERRED", "CONFLICT", "UNKNOWN", "CONFIG", "IDENTITY", "MANIFEST",
            "RECEIPT", "STATE", "LIMIT", "JSON", "SCHEMA", "QUALITY", "TIME", "AUTH", "TARGET", "DRIFT", "VERIFY"} else "BLOCKED"
        self.field = field if field in {n for s in SCHEMAS.values() for n in s} else None
        super().__init__(self.code)


def require(ok, code="BLOCKED", field=None):
    if not ok:
        raise ContractError(code, field)


def canonical(value):
    def encode(v):
        if isinstance(v, (datetime, date)):
            return v.isoformat()
        raise TypeError("unsupported contract type")
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False, default=encode).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hex_id(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None, "IDENTITY")
    return value


def json_load(data):
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, "JSON"); result[k] = v
        return result
    try:
        if isinstance(data, bytes):
            data = data.decode("utf-8", errors="strict")
        return json.loads(data, object_pairs_hook=pairs, parse_constant=lambda _: require(False, "JSON"))
    except (ValueError, UnicodeError, TypeError, RecursionError):
        raise ContractError("JSON") from None


def verify_artifacts():
    for name, expected in HASHES.items():
        require(sha((ROOT / name).read_bytes()) == expected, "CONFIG")
    # Exact ordered schemas are compared to accepted source literals without importing it.
    t = ast.parse((ROOT / "transformation/silver/nifi_open_meteo_to_silver.py").read_text(encoding="utf-8"))
    fields = next(ast.literal_eval(n.value) for n in t.body if isinstance(n, ast.Assign)
                  and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "SHARED_TYPES")
    require(list(fields.items()) == list(SHARED.items()), "SCHEMA")
    literals = {n.targets[0].id: n.value for n in t.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    require(ast.literal_eval(literals["WEATHER"]) == WEATHER and ast.literal_eval(literals["HOURLY_UNITS"]) == UNITS["forecast"]
            and ast.literal_eval(literals["DAILY_UNITS"]) == UNITS["flood"], "SCHEMA")
    gold = ast.parse((ROOT / "transformation/gold/nifi_open_meteo_to_gold.py").read_text(encoding="utf-8"))
    literals = {n.targets[0].id: n.value for n in gold.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    common, extra = (ast.literal_eval(literals[k]) for k in ("COMMON", "EXTRA"))
    require(all(list(SCHEMAS[k].items()) == list((common | extra[k]).items()) for k in ("hourly", "daily")), "SCHEMA")


def validate_config(config):
    require(type(config) is dict and set(config) == set(DEFAULT_CONFIG), "CONFIG")
    require(canonical({k: v for k, v in config.items() if k != "limits"}) ==
            canonical({k: v for k, v in DEFAULT_CONFIG.items() if k != "limits"}), "CONFIG")
    limits = config["limits"]
    require(type(limits) is dict and set(limits) == set(DEFAULT_LIMITS), "CONFIG")
    require(all(type(v) is int and 1 <= v <= DEFAULT_LIMITS[k] for k, v in limits.items()), "CONFIG")
    return config


def load_config(path):
    require(Path(path).resolve() == CONFIG.resolve(), "CONFIG")
    verify_artifacts()
    return validate_config(json_load(CONFIG.read_bytes()))


def path_identity(key):
    require(type(key) is str, "IDENTITY")
    m = re.fullmatch(re.escape(PREFIX) + r"(forecast|flood)/ingest_date=(\d{4}-\d{2}-\d{2})/(forecast|flood)_([0-9a-f-]{36})\.json", key)
    require(m is not None and m[1] == m[3], "IDENTITY")
    try:
        require(date.fromisoformat(m[2]).isoformat() == m[2] and str(UUID(m[4])) == m[4], "IDENTITY")
    except ValueError:
        raise ContractError("IDENTITY") from None
    return {"kind": m[1], "ingest_date": m[2], "fetch_id": m[4], "source_file": "s3a://flood-lakehouse/" + key}


def number(v, name, low=None, high=None):
    require(type(v) in (int, float), "QUALITY", name)
    try:
        good = math.isfinite(v)
    except OverflowError:
        good = False
    require(good and (low is None or v >= low) and (high is None or v <= high), "QUALITY", name)


def validate_json(data, key, config):
    ident = path_identity(key); hourly = ident["kind"] == "forecast"
    require(type(data) is bytes and 0 < len(data) <= config["limits"]["object_bytes"], "LIMIT")
    obj = json_load(data); group = "hourly" if hourly else "daily"; units = UNITS[ident["kind"]]
    top = {"latitude", "longitude", "generationtime_ms", "utc_offset_seconds", "timezone", "timezone_abbreviation", "elevation", group, group + "_units"}
    require(type(obj) is dict and set(obj) == top, "JSON")
    for field in ("latitude", "longitude", "elevation", "generationtime_ms"):
        number(obj[field], field, 0 if field == "generationtime_ms" else None)
    require([obj["latitude"], obj["longitude"]] == config["grids"][ident["kind"]], "QUALITY")
    require(obj["timezone"] == ("Asia/Ho_Chi_Minh" if hourly else "GMT") and type(obj["utc_offset_seconds"]) is int
            and obj["utc_offset_seconds"] == (25200 if hourly else 0), "TIME")
    require(type(obj["timezone_abbreviation"]) is str and 0 < len(obj["timezone_abbreviation"]) <= 32, "JSON")
    require(obj[group + "_units"] == units and type(obj[group]) is dict and set(obj[group]) == set(units), "JSON")
    arrays = obj[group]; require(all(type(a) is list for a in arrays.values()), "JSON")
    count = len(arrays["time"])
    require(0 < count <= config["limits"]["hourly_points" if hourly else "daily_points"]
            and all(len(a) == count for a in arrays.values()), "LIMIT")
    try:
        times = [datetime.strptime(t, "%Y-%m-%dT%H:%M") if hourly else date.fromisoformat(t) for t in arrays["time"]]
        require(all(t.strftime("%Y-%m-%dT%H:%M") == text and t.minute == 0 if hourly else t.isoformat() == text
                    for t, text in zip(times, arrays["time"])), "TIME")
        step = timedelta(hours=1) if hourly else timedelta(days=1)
        require(times == [times[0] + i * step for i in range(count)], "TIME")
        day = date.fromisoformat(ident["ingest_date"])
        dates = [t.date() if hourly else t for t in times]
        require(day - timedelta(days=2) <= dates[0] <= dates[-1] <= day + timedelta(days=7), "TIME")
    except (ValueError, TypeError, OverflowError):
        raise ContractError("TIME") from None
    for name, values in arrays.items():
        if name != "time":
            bounds = {"relative_humidity_2m": (0, 100), "wind_speed_10m": (0, None), "wind_direction_10m": (0, 360),
                      "rain": (0, None), "river_discharge": (0, None)}
            for v in values:
                number(v, name, *bounds.get(name, (None, None)))
    return obj, {**ident, "count": count, "valid_times": arrays["time"],
                 "rainfall_total_mm": math.fsum(arrays["rain"]) if hourly else None}


def normalize(objects, config, processed_at):
    """Pure explicit-schema rows; UTC conversion once, fixed processing literal."""
    require(type(processed_at) is datetime and processed_at.tzinfo is None, "TIME")
    out = {k: [] for k in ("weather", "rainfall", "river_discharge")}
    for key, content in sorted(objects.items()):
        obj, ident = validate_json(content, key, config); hourly = ident["kind"] == "forecast"
        arrays = obj["hourly" if hourly else "daily"]
        for source in (("weather", "rainfall") if hourly else ("river_discharge",)):
            for i, t in enumerate(arrays["time"]):
                row = {"source_file": ident["source_file"], "fetch_id": ident["fetch_id"], "ingest_date": date.fromisoformat(ident["ingest_date"]),
                    "provider": "open_meteo", "source": source, "data_type": "FORECAST", "location_id": config["location_id"],
                    "mapping_status": config["mapping_status"], "latitude": float(obj["latitude"]), "longitude": float(obj["longitude"]),
                    "source_timezone": obj["timezone"], "utc_offset_seconds": obj["utc_offset_seconds"], "source_granularity": "HOURLY" if hourly else "DAILY",
                    "quality_flag": "VALID", "silver_processed_at": processed_at, "fetched_at_utc": None, "forecast_issued_at_utc": None}
                if hourly:
                    row.update(valid_time_utc=datetime.strptime(t, "%Y-%m-%dT%H:%M") - timedelta(seconds=obj["utc_offset_seconds"]), valid_time_local=t)
                else:
                    row["valid_date"] = date.fromisoformat(t)
                mapping = WEATHER if source == "weather" else ({"rain": "rainfall_mm"} if hourly else {"river_discharge": "discharge_m3s"})
                row.update({v: float(arrays[k][i]) for k, v in mapping.items()})
                out[source].append(row)
    return {k: rows for k, rows in out.items() if rows}


def technical_key(kind):
    require(kind in SCHEMAS, "TARGET")
    return ("source_file", "valid_date" if kind in ("river_discharge", "daily") else "valid_time_utc")


def keyed(row, fields):
    require(all(row.get(k) is not None for k in fields), "QUALITY")
    return tuple(row[k] for k in fields)


def validate_rows(kind, rows):
    fields = SCHEMAS[kind]; stamp = "silver_processed_at" if kind in SHARED_SOURCES else "gold_processed_at"
    seen, business = set(), set()
    for r in rows:
        require(list(r) == list(fields), "SCHEMA")
        require(all(r[f] is not None for f in fields if f not in {"fetched_at_utc", "forecast_issued_at_utc"}), "QUALITY")
        require(r["fetched_at_utc"] is None and r["forecast_issued_at_utc"] is None, "QUALITY")
        require(type(r[stamp]) is datetime and r[stamp].tzinfo is None, "TIME")
        key = keyed(r, technical_key(kind)); require(key not in seen, "CONFLICT"); seen.add(key)
        b = keyed(r, ("fetch_id", "location_id", "latitude", "longitude", technical_key(kind)[1]))
        require(b not in business, "CONFLICT"); business.add(b)
        ident = path_identity(r["source_file"].removeprefix("s3a://flood-lakehouse/"))
        hourly = kind not in ("river_discharge", "daily")
        require(ident["fetch_id"] == r["fetch_id"] and ident["kind"] == ("forecast" if hourly else "flood"), "IDENTITY")
        require(r["provider"] == "open_meteo" and r["data_type"] == "FORECAST" and r["location_id"] == DEFAULT_CONFIG["location_id"]
                and r["mapping_status"] == "PENDING_VERIFICATION", "QUALITY")
        require([r["latitude"], r["longitude"]] == DEFAULT_CONFIG["grids"][ident["kind"]]
                and r["source_timezone"] == ("Asia/Ho_Chi_Minh" if hourly else "GMT")
                and type(r["utc_offset_seconds"]) is int and r["utc_offset_seconds"] == (25200 if hourly else 0)
                and r["source_granularity"] == ("HOURLY" if hourly else "DAILY"), "QUALITY")
        if kind in SHARED_SOURCES:
            require(r["source"] == kind and r["ingest_date"] == date.fromisoformat(ident["ingest_date"]), "IDENTITY")
        if hourly:
            require(type(r["valid_time_utc"]) is datetime and r["valid_time_utc"].tzinfo is None
                    and r["valid_time_utc"].second == 0 and r["valid_time_utc"].microsecond == 0
                    and r["valid_time_local"] == (r["valid_time_utc"] + timedelta(hours=7)).strftime("%Y-%m-%dT%H:%M"), "TIME")
        else:
            require(type(r["valid_date"]) is date, "TIME")
        for f, t in fields.items():
            if t == "double":
                bounds = {"humidity_pct": (0, 100), "wind_speed": (0, None), "wind_direction": (0, 360), "rainfall_mm": (0, None), "discharge_m3s": (0, None)}
                number(r[f], f, *bounds.get(f, (None, None)))
            if f.endswith("quality_flag"):
                require(r[f] == "VALID", "QUALITY", f)
    return {"rows": len(rows), "duplicate_keys": 0, "VALID": len(rows), "MISSING": 0, "INVALID": 0}


SHARED_SOURCES = ("weather", "rainfall", "river_discharge")


def classify(kind, incoming, existing):
    """Unrelated historical objects are outside scope, not conflicts."""
    validate_rows(kind, incoming)
    files = {r["source_file"] for r in incoming}; affected = [r for r in existing if r["source_file"] in files]
    validate_rows(kind, affected)
    keys = technical_key(kind); src = {keyed(r, keys): r for r in incoming}; old = {keyed(r, keys): r for r in affected}
    stable = [f for f in SCHEMAS[kind] if f not in {"silver_processed_at", "gold_processed_at"}]
    missing, noop, conflict = [], 0, len(set(old) - set(src))
    for key, row in src.items():
        if key not in old:
            missing.append(row)
        elif all(row[f] == old[key][f] for f in stable):
            noop += 1
        else:
            conflict += 1
    return {"INSERT": len(missing), "NO_OP": noop, "CONFLICT": conflict}, missing


def row_fingerprint(rows):
    return digest(sorted(rows, key=lambda r: canonical(r)))


def stable_row_fingerprint(kind, rows):
    require(kind in SCHEMAS, "TARGET")
    return row_fingerprint([{k: v for k, v in r.items() if k not in {"silver_processed_at", "gold_processed_at"}} for r in rows])


def envelope(payload):
    return {"payload": payload, "sha256": digest(payload)}


def unwrap(value):
    require(type(value) is dict and set(value) == {"payload", "sha256"} and value["sha256"] == digest(value["payload"]), "IDENTITY")
    return value["payload"]


def make_manifest(entries, config, legacy):
    validate_config(config)
    validate_legacy(legacy)
    require(0 < len(entries) <= config["limits"]["selected_objects"], "LIMIT")
    entries = sorted(entries, key=lambda e: e["key"]); seen, fetches = set(), set()
    expected = {k: 0 for k in SCHEMAS}
    for e in entries:
        require(set(e) == {"bucket", "key", "sha256", "size", "version_id", "kind", "ingest_date", "fetch_id", "source_file", "count", "valid_times", "rainfall_total_mm"}, "MANIFEST")
        require(e["bucket"] == "flood-lakehouse" and e["key"] not in LEGACY_KEYS, "IDENTITY")
        ident = path_identity(e["key"]); require(all(e[k] == v for k, v in ident.items()), "IDENTITY")
        require(e["fetch_id"] not in {path_identity(k)["fetch_id"] for k in LEGACY_KEYS}, "CONFLICT")
        hex_id(e["sha256"]); require(type(e["size"]) is int and 0 < e["size"] <= config["limits"]["object_bytes"], "LIMIT")
        require(e["version_id"] is None or type(e["version_id"]) is str and 0 < len(e["version_id"]) <= 1024, "IDENTITY")
        require(e["key"] not in seen and e["fetch_id"] not in fetches, "CONFLICT"); seen.add(e["key"]); fetches.add(e["fetch_id"])
        require(type(e["count"]) is int and e["count"] == len(e["valid_times"]) and e["count"] > 0, "MANIFEST")
        hourly = e["kind"] == "forecast"
        require(e["count"] <= config["limits"]["hourly_points" if hourly else "daily_points"], "LIMIT")
        try:
            ts = [datetime.strptime(t, "%Y-%m-%dT%H:%M") if hourly else date.fromisoformat(t) for t in e["valid_times"]]
            step = timedelta(hours=1) if hourly else timedelta(days=1)
            require(ts == [ts[0] + i * step for i in range(len(ts))] and all(
                t.strftime("%Y-%m-%dT%H:%M") == text and t.minute == 0 if hourly else t.isoformat() == text
                for t, text in zip(ts, e["valid_times"])), "TIME")
        except (TypeError, ValueError, OverflowError):
            raise ContractError("TIME") from None
        if hourly:
            number(e["rainfall_total_mm"], "rainfall_mm", 0)
        else:
            require(e["rainfall_total_mm"] is None, "MANIFEST")
        for k in (("weather", "rainfall", "hourly") if e["kind"] == "forecast" else ("river_discharge", "daily")):
            expected[k] += e["count"]
    require(sum(e["size"] for e in entries) <= config["limits"]["batch_bytes"], "LIMIT")
    payload = {"manifest_version": 1, "contract": VERSION, "config_sha256": digest(config), "legacy_sha256": digest(legacy),
               "objects": json_load(canonical(entries)), "expected_rows": expected,
               "targets": json_load(canonical(TABLES)), "contracts": dict(CONTRACTS)}
    payload["batch_id"] = digest(payload)
    return payload


def validate_manifest(manifest, config, legacy):
    require(type(manifest) is dict and "objects" in manifest, "MANIFEST")
    require(canonical(manifest) == canonical(make_manifest(manifest["objects"], config, legacy)), "MANIFEST")
    return manifest


def verify_frozen(objects, manifest, config, legacy):
    validate_manifest(manifest, config, legacy)
    require(set(objects) == {e["key"] for e in manifest["objects"]}, "MANIFEST")
    for e in manifest["objects"]:
        content = objects[e["key"]]
        require(len(content) == e["size"] and sha(content) == e["sha256"], "CONFLICT")
        _, desc = validate_json(content, e["key"], config)
        require(all(e[k] == v for k, v in desc.items()), "MANIFEST")


def validate_legacy(legacy):
    require(type(legacy) is dict and set(legacy) == {"disposition", "objects", "tables", "review_id"}
            and legacy["disposition"] == "LEGACY_BASELINE_NOT_DYNAMIC_COMPLETION", "BLOCKED")
    require(type(legacy["review_id"]) is str and str(UUID(legacy["review_id"])) == legacy["review_id"], "BLOCKED")
    require(set(legacy["objects"]) == set(LEGACY_KEYS) and set(legacy["tables"]) == set(TABLES), "BLOCKED")
    for key, obj in legacy["objects"].items():
        require(set(obj) == {"sha256", "size", "version_id"}, "BLOCKED"); hex_id(obj["sha256"])
        require(type(obj["size"]) is int and 0 < obj["size"] <= 65536, "BLOCKED")
        require(obj["version_id"] is None or type(obj["version_id"]) is str and 0 < len(obj["version_id"]) <= 1024, "BLOCKED")
    for kind, t in legacy["tables"].items():
        require(set(t) == {"uuid", "snapshot_id", "metadata_location", "rows", "rows_sha256", "immutable_properties_sha256"}, "BLOCKED")
        base = BASE[kind]
        require(t["uuid"] == base[1] and t["snapshot_id"] == base[2] and type(t["snapshot_id"]) is str
                and t["metadata_location"] == TABLES[kind]["location"] + "/metadata/" + base[3] and t["rows"] == base[4], "BLOCKED")
        hex_id(t["rows_sha256"])
        hex_id(t["immutable_properties_sha256"])
    return legacy


def legacy_disposition(verified_objects, rows, origin_states, config, review_id):
    """Future independent cutover review only; no invented hashes or completion.

    verified_objects must be actual HEAD/GET-verified bytes from read_object;
    origin_states and rows come from independently inspected accepted snapshots.
    This pure constructor does not establish that a caller performed live I/O.
    """
    require(set(verified_objects) == set(LEGACY_KEYS), "BLOCKED")
    raw = {k: v[0] for k, v in verified_objects.items()}
    normalized = normalize(raw, config, datetime(2000, 1, 1))
    # Compare all stable legacy Silver payloads, not merely their object names.
    for kind in SHARED_SOURCES:
        plan, _ = classify(kind, normalized[kind], rows[kind])
        require(plan == {"INSERT": 0, "NO_OP": BASE[kind][4], "CONFLICT": 0}, "VERIFY")
    for kind in TABLES:
        require(len(rows[kind]) == BASE[kind][4], "VERIFY"); validate_rows(kind, rows[kind])
        expected_files = ({"s3a://flood-lakehouse/" + k for k in LEGACY_KEYS if "/forecast/" in k} if kind in ("weather", "rainfall") else
                          {"s3a://flood-lakehouse/" + k for k in LEGACY_KEYS if (LEGACY_SELECTED in k if kind == "hourly" else "/flood/" in k)})
        require({r["source_file"] for r in rows[kind]} == expected_files, "VERIFY")
    # Gold's legacy selection is preserved: do NOT backfill the other fetch.
    w = {keyed(r, technical_key("weather")): r for r in normalized["weather"] if r["fetch_id"] == LEGACY_SELECTED}
    rain = {keyed(r, technical_key("rainfall")): r for r in normalized["rainfall"] if r["fetch_id"] == LEGACY_SELECTED}
    river = {keyed(r, technical_key("river_discharge")): r for r in normalized["river_discharge"]}
    for kind in ("hourly", "daily"):
        for actual in rows[kind]:
            key = keyed(actual, technical_key(kind)); src = w[key] if kind == "hourly" else river[key]
            expected = {f: src[f] for f in GOLD_COMMON if f != "gold_processed_at"}
            if kind == "hourly":
                expected.update(valid_time_utc=src["valid_time_utc"], valid_time_local=src["valid_time_local"],
                    **{f: src[f] for f in WEATHER.values()}, rainfall_mm=rain[key]["rainfall_mm"], weather_quality_flag="VALID", rainfall_quality_flag="VALID")
            else:
                expected.update(valid_date=src["valid_date"], discharge_m3s=src["discharge_m3s"], discharge_quality_flag="VALID")
            require(all(actual[f] == v for f, v in expected.items()), "VERIFY")
    result = {"disposition": "LEGACY_BASELINE_NOT_DYNAMIC_COMPLETION", "review_id": review_id,
              "objects": {}, "tables": {}}
    for key, (content, meta) in verified_objects.items():
        require(meta["size"] == len(content), "IDENTITY")
        result["objects"][key] = {"sha256": sha(content), "size": len(content), "version_id": meta["version_id"]}
    for kind in TABLES:
        state = origin_states[kind]
        result["tables"][kind] = {k: state[k] for k in ("uuid", "snapshot_id", "metadata_location")}
        require_secret_free(state["properties"])
        result["tables"][kind].update(rows=len(rows[kind]), rows_sha256=row_fingerprint(rows[kind]),
            immutable_properties_sha256=immutable_properties_digest(kind, state["properties"]))
    return validate_legacy(result)


def cutover_requirements():
    """Declarative only: independently verify legacy payloads/timestamps first.

    Future authorized cutover must preserve UUID/location/schema/partitioning,
    legacy snapshot data and row fingerprints. Only the properties listed here
    may change. Interrupted mixed contracts must be reconciled before ANY job.
    Ordinary dynamic execution contains no ALTER/DDL/migration implementation.
    Historical launcher text hashes are deliberately not raw-object hashes.
    """
    return {k: {"table": dict(t), "from_contract": "three-bronze-objects-v1" if k in SHARED_SOURCES else "gold-forecast-bounded-v1",
                "properties": {"tlcn.contract": CONTRACTS["silver" if k in SHARED_SOURCES else "gold"],
                    **({"tlcn.selection-rule": "per-fetch-version-v1"} if k not in SHARED_SOURCES else {})}}
            for k, t in TABLES.items()}


def cutover_preflight(evidence, legacy, legacy_rows):
    """Pure plan for a separately approved cutover; NO ALTER implementation.

    Evidence must be independently collected from the live catalog/objects.
    A mixed bounded/dynamic set is rejected, not automatically repaired.
    Schemas, data snapshots and legacy row fingerprints must remain unchanged.
    """
    validate_legacy(legacy); require(set(evidence) == set(TABLES), "TARGET")
    modes = set()
    for kind, spec in TABLES.items():
        e = evidence[kind]; base = BASE[kind]
        require(e["uuid"] == spec["uuid"] and e["location"] == spec["location"] and e["format_version"] == 2
                and e["file_io"] == FILE_IO and list(map(tuple, e["schema"])) == list(SCHEMAS[kind].items())
                and e["all_nullable"] is True and 0 < len(e["unpartitioned_specs"]) <= 64
                and all(s is True for s in e["unpartitioned_specs"]) and e["snapshot_id"] == base[2], "TARGET")
        require(len(legacy_rows[kind]) == base[4] and row_fingerprint(legacy_rows[kind]) == legacy["tables"][kind]["rows_sha256"], "VERIFY")
        props = e["properties"]; bounded = cutover_requirements()[kind]["from_contract"]
        require(immutable_properties_digest(kind, props) == legacy["tables"][kind]["immutable_properties_sha256"], "TARGET")
        require(props.get("tlcn.contract") in {bounded, CONTRACTS["silver" if kind in SHARED_SOURCES else "gold"]}, "TARGET")
        mode = "BOUNDED" if props["tlcn.contract"] == bounded else "DYNAMIC"; modes.add(mode)
        expected_props = table_properties(kind)
        if mode == "BOUNDED":
            expected_props["tlcn.contract"] = bounded
            if kind not in SHARED_SOURCES:
                expected_props["tlcn.selection-rule"] = "equivalent-payload-lexicographic-v1" if kind == "hourly" else "single-approved-fetch-v1"
            require(e["metadata_location"] == legacy["tables"][kind]["metadata_location"] and e["object_count"] == base[5], "TARGET")
        else:
            require(contained(e["metadata_location"], spec["location"] + "/metadata"), "TARGET")
        require(all(props.get(k) == v for k, v in expected_props.items()), "TARGET")
        for p, suffix in (("write.data.path", "/data"), ("write.metadata.path", "/metadata")):
            require(props.get(p) is None or str(props[p]).rstrip("/") == spec["location"] + suffix, "TARGET")
        require(props.get("write.location-provider.impl") is None and props.get("write.object-storage.enabled") in (None, "false"), "TARGET")
    require(len(modes) == 1, "BLOCKED")
    return {"status": "READY_FOR_SEPARATE_CUTOVER_APPROVAL" if modes == {"BOUNDED"} else "ALREADY_DYNAMIC",
            "property_plan": cutover_requirements(), "mutations_executed": False}


class S3Objects:
    """Public boto3 S3 APIs only. Inject a client for tests; never constructed on import."""
    def __init__(self, client):
        self.client = client

    def list_page(self, prefix, token, size):
        match = re.fullmatch(re.escape(PREFIX) + r"(forecast|flood)/ingest_date=(\d{4}-\d{2}-\d{2})/", prefix)
        require(match is not None and date.fromisoformat(match[2]).isoformat() == match[2]
                and type(size) is int and 1 <= size <= DEFAULT_LIMITS["page_size"], "IDENTITY")
        args = {"Bucket": "flood-lakehouse", "Prefix": prefix, "MaxKeys": size}
        if token:
            args["ContinuationToken"] = token
        page = self.client.list_objects_v2(**args)
        items = page.get("Contents", [])
        require(len(items) <= size and (not page.get("IsTruncated") or page.get("NextContinuationToken")), "LIMIT")
        return items, page.get("NextContinuationToken") if page.get("IsTruncated") else None

    def head(self, key):
        path_identity(key)
        try:
            r = self.client.head_object(Bucket="flood-lakehouse", Key=key)
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            raise ContractError("DEFERRED" if code in {"NoSuchKey", "NotFound", "404"} else "BLOCKED") from None
        return {"size": r["ContentLength"], "etag": r.get("ETag"), "modified": r["LastModified"],
                "version_id": r.get("VersionId") if r.get("VersionId") not in (None, "null") else None}

    def get(self, key, version_id, maximum):
        path_identity(key); args = {"Bucket": "flood-lakehouse", "Key": key}
        if version_id:
            args["VersionId"] = version_id
        try:
            r = self.client.get_object(**args)
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            raise ContractError("DEFERRED" if code in {"NoSuchKey", "NoSuchVersion", "NotFound", "404"} else "BLOCKED") from None
        try:
            data = r["Body"].read(maximum + 1)
        finally:
            r["Body"].close()
        return data, {"size": r["ContentLength"], "etag": r.get("ETag"), "modified": r["LastModified"],
                      "version_id": r.get("VersionId") if r.get("VersionId") not in (None, "null") else None}


def read_object(store, key, config, expected=None):
    before = store.head(key)
    require(type(before["size"]) is int and 0 < before["size"] <= config["limits"]["object_bytes"], "LIMIT")
    data, got = store.get(key, before["version_id"], config["limits"]["object_bytes"])
    after = store.head(key)
    require(before == got == after and len(data) == before["size"], "CONFLICT")
    if expected is not None:
        require(sha(data) == expected["sha256"] and len(data) == expected["size"]
                and before["version_id"] == expected["version_id"], "CONFLICT")
    return data, before


def verify_legacy_objects(store, legacy, config):
    validate_legacy(legacy)
    for key, expected in legacy["objects"].items():
        read_object(store, key, config, expected)


def pending(receipts):
    return [r for r in receipts if r["state"] not in {"COMPLETED", "EMPTY"}]


def discovery_window(previous, start, end, config, legacy):
    """Keep a window OPEN until drained; deferred objects cannot age out.

    After downtime, advance in bounded adjacent windows, not straight to now.
    Window/attempt timestamps are operational state, not manifest identity or
    forecast issuance metadata. No processed-file claim follows from a window.
    """
    if previous is not None:
        require(previous["config_sha256"] == digest(config) and previous["legacy_sha256"] == digest(legacy)
                and previous["state"] in {"OPEN", "DRAINED"}, "STATE")
        if previous["state"] == "OPEN":
            return previous
        start = datetime.fromisoformat(previous["end"])
        end = min(end, start + timedelta(hours=config["limits"]["discovery_hours"]))
    require(start.tzinfo == timezone.utc and end.tzinfo == timezone.utc and start < end
            and end - start <= timedelta(hours=config["limits"]["discovery_hours"]), "TIME")
    return {"state": "OPEN", "start": start.isoformat(), "end": end.isoformat(),
            "config_sha256": digest(config), "legacy_sha256": digest(legacy), "last_batch": None, "deferred": []}


def discover(store, config, legacy, receipts, start, end):
    """Explicit UTC window; no network calls unless caller supplies live store."""
    validate_config(config); validate_legacy(legacy)
    require(not pending(receipts), "BLOCKED")
    require(start.tzinfo == timezone.utc and end.tzinfo == timezone.utc and start < end
            and end - start <= timedelta(hours=config["limits"]["discovery_hours"]), "TIME")
    verify_legacy_objects(store, legacy, config)
    known = {}
    for receipt in receipts:
        require(receipt["state"] in {"COMPLETED", "EMPTY"}, "STATE")
        for identity in receipt["objects"]:
            old = known.setdefault(identity["key"], identity)
            require(old == identity, "CONFLICT")
    entries, deferred, seen, pages, scanned = [], [], set(), 0, 0
    # One calendar-day margin covers local ingest_date versus UTC LastModified.
    days = (end.date() - start.date()).days + 3
    for kind in UNITS:
        for offset in range(days):
            day = start.date() - timedelta(days=1) + timedelta(days=offset)
            prefix = PREFIX + kind + "/ingest_date=" + day.isoformat() + "/"
            token, tokens = None, set()
            while True:
                pages += 1; require(pages <= config["limits"]["listing_pages"], "DEFERRED")
                items, next_token = store.list_page(prefix, token, config["limits"]["page_size"])
                require(len(items) <= config["limits"]["page_size"], "LIMIT")
                for item in items:
                    scanned += 1; require(scanned <= config["limits"]["scanned_objects"], "DEFERRED")
                    key = item["Key"]; require(key.startswith(prefix) and key not in seen, "IDENTITY"); seen.add(key)
                    ident = path_identity(key)
                    if key in LEGACY_KEYS:
                        continue  # bytes independently checked above, not key-only exclusion
                    if not start <= item["LastModified"] <= end:
                        continue
                    data, meta = read_object(store, key, config)
                    _, coverage = validate_json(data, key, config)
                    identity = {"key": key, "sha256": sha(data), "size": len(data), "version_id": meta["version_id"]}
                    if key in known:
                        require(known[key] == identity, "CONFLICT")
                        continue
                    require(not any(path_identity(k)["fetch_id"] == ident["fetch_id"] for k in known), "CONFLICT")
                    if len(entries) >= config["limits"]["selected_objects"] or sum(e["size"] for e in entries) + len(data) > config["limits"]["batch_bytes"]:
                        deferred.append({"key": key, "outcome": "DEFERRED", "reason": "BATCH_CAPACITY"})
                        continue  # never mark deferred objects processed; next discovery can drain backlog
                    entries.append({"bucket": "flood-lakehouse", **identity, **coverage})
                if not next_token:
                    break
                require(next_token not in tokens, "DEFERRED"); tokens.add(next_token); token = next_token
    return {"status": "READY" if entries else ("DEFERRED" if deferred else "EMPTY"),
            "manifest": make_manifest(entries, config, legacy) if entries else None,
            "pages": pages, "scanned_objects": scanned, "selected_objects": len(entries), "deferred": deferred}


def new_receipt(manifest, attempt_id):
    require(str(UUID(attempt_id)) == attempt_id, "STATE")
    return {"version": VERSION, "batch_id": manifest["batch_id"], "manifest_sha256": digest(manifest), "attempt_id": attempt_id,
            "state": "READY", "revision": 0, "objects": [{k: e[k] for k in ("key", "sha256", "size", "version_id")} for e in manifest["objects"]],
            "silver": None, "gold": None, "reconciliations": []}


def validate_receipt(receipt, manifest):
    require(set(receipt) == {"version", "batch_id", "manifest_sha256", "attempt_id", "state", "revision", "objects", "silver", "gold", "reconciliations"}, "RECEIPT")
    expected = new_receipt(manifest, receipt["attempt_id"])
    require(all(receipt[k] == expected[k] for k in ("version", "batch_id", "manifest_sha256", "objects"))
            and receipt["state"] in PHASES and type(receipt["revision"]) is int and receipt["revision"] >= 0
            and type(receipt["reconciliations"]) is list and len(receipt["reconciliations"]) <= 16, "RECEIPT")
    for stage in ("silver", "gold"):
        report = receipt[stage]
        if report is not None:
            require(report["stage"] == stage and report["batch_id"] == manifest["batch_id"]
                    and report["manifest_sha256"] == digest(manifest), "RECEIPT")
            if report["status"] == "VERIFIED":
                expected_kinds = {k for k in (SHARED_SOURCES if stage == "silver" else ("hourly", "daily")) if manifest["expected_rows"][k]}
                require(set(report["tables"]) == expected_kinds, "RECEIPT")
                for kind, table in report["tables"].items():
                    after = table["after"]
                    hex_id(table["stable_payload_sha256"])
                    require(table["table"] == TABLES[kind]["table"] and table["commit_outcome"] == "VERIFIED"
                        and table["affected_rows"] == manifest["expected_rows"][kind] and table["classification"]["CONFLICT"] == 0
                        and table["classification"]["INSERT"] + table["classification"]["NO_OP"] == manifest["expected_rows"][kind]
                        and table["processing_timestamps_preserved"] is True and after["uuid"] == TABLES[kind]["uuid"]
                        and type(after["snapshot_id"]) is str and after["snapshot_id"].isdecimal()
                        and contained(after["metadata_location"], TABLES[kind]["location"] + "/metadata"), "RECEIPT")
    if receipt["state"] in {"SILVER_VERIFIED", "GOLD_IN_PROGRESS", "GOLD_VERIFIED", "COMPLETED"}:
        require(receipt["silver"] is not None and receipt["silver"]["status"] == "VERIFIED", "RECEIPT")
    if receipt["state"] in {"GOLD_VERIFIED", "COMPLETED"}:
        require(receipt["gold"] is not None and receipt["gold"]["status"] == "VERIFIED", "RECEIPT")
    return receipt


def transition(receipt, manifest, state, report=None, recovery=False, attempt_id=None):
    validate_receipt(receipt, manifest); require(state in PHASES, "STATE")
    old = receipt["state"]; normal = NEXT.get(old) == state
    failed = old in {"SILVER_IN_PROGRESS", "GOLD_IN_PROGRESS"} and state in {"PARTIAL", "UNKNOWN", "BLOCKED"}
    recovering = recovery and old in {"PARTIAL", "UNKNOWN", "BLOCKED", "SILVER_IN_PROGRESS", "GOLD_IN_PROGRESS"}
    if recovering:
        require(report is not None and report.get("reconciled") is True and state in {"SILVER_IN_PROGRESS", "GOLD_IN_PROGRESS"}, "STATE")
        require(state != "GOLD_IN_PROGRESS" or receipt["silver"] is not None and receipt["silver"]["status"] == "VERIFIED", "STATE")
    require(normal or failed or recovering, "STATE")
    result = json_load(canonical(receipt)); result["state"] = state; result["revision"] += 1
    if attempt_id is not None:
        require(str(UUID(attempt_id)) == attempt_id and (attempt_id == receipt["attempt_id"] or recovery), "STATE")
        result["attempt_id"] = attempt_id
    if recovering:
        result["reconciliations"].append({"from": old, "attempt_id": result["attempt_id"], "evidence": report})
    elif report is not None:
        result[report["stage"]] = report
    return validate_receipt(result, manifest)


class StateStore:
    """Explicit Linux volume. Constructor never creates it; no /tmp fallback.

    Caller must hold ownership across discovery/publication or a Spark stage.
    flock releases on crash; the durable IN_PROGRESS receipt still blocks new
    batches. A different attempt may resume only after explicit reconciliation.
    """
    def __init__(self):
        self.root = STATE_ROOT
        require(os.name == "posix" and self.root.is_dir() and self.root.resolve() == self.root, "STATE")
        st = self.root.stat(); require(st.st_uid == os.geteuid() and st.st_mode & 0o022 == 0, "STATE")
        self.held = False

    def path(self, folder, batch):
        require(folder in {"manifests", "receipts"}, "STATE"); hex_id(batch)
        parent = self.root / folder
        require(parent.is_dir() and not parent.is_symlink() and parent.resolve() == parent, "STATE")
        path = parent / (batch + ".json"); require(not path.is_symlink(), "STATE")
        return path

    @contextmanager
    def ownership(self):
        import fcntl
        fd = os.open(self.root / "owner.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); self.held = True
            yield self
        finally:
            self.held = False; os.close(fd)

    def read(self, path):
        self.safe_path(path)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            data = stream.read(262145)
        require(len(data) <= 262144, "LIMIT")
        return unwrap(json_load(data))

    def publish(self, path, payload, immutable=False):
        require(self.held, "STATE"); self.safe_path(path)
        if immutable and path.exists():
            require(canonical(self.read(path)) == canonical(payload), "CONFLICT"); return
        require_secret_free(payload)
        data = canonical(envelope(payload)); require(len(data) <= 262144, "LIMIT")
        temp = path.parent / (".pending-" + str(uuid4()))
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data); stream.flush(); os.fsync(stream.fileno())
            if immutable:
                os.link(temp, path)  # atomic no-replace publication
            else:
                os.replace(temp, path)
            d = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(d)
            finally:
                os.close(d)
        finally:
            if temp.exists():
                temp.unlink()  # own temporary state file only, never data/table cleanup

    def legacy(self):
        return validate_legacy(self.read(self.root / "legacy-baseline.json"))

    def safe_path(self, path):
        require(path.parent in {self.root, self.root / "manifests", self.root / "receipts"}
                and path.parent.resolve() == path.parent and not path.is_symlink(), "STATE")
        if path.parent == self.root:
            require(path.name in {"legacy-baseline.json", "last-empty.json", "discovery-window.json"}, "STATE")
        else:
            require(path.suffix == ".json", "STATE"); hex_id(path.stem)

    def manifest(self, batch, config, legacy):
        value = self.read(self.path("manifests", batch))
        require(value["batch_id"] == batch, "MANIFEST")
        return validate_manifest(value, config, legacy)

    def receipt(self, manifest):
        return validate_receipt(self.read(self.path("receipts", manifest["batch_id"])), manifest)

    def receipts(self, config, legacy):
        result = []
        for p in (self.root / "receipts").iterdir():
            require(p.suffix == ".json" and not p.is_symlink(), "STATE")
            require(len(result) < config["limits"]["ledger_batches"], "LIMIT")
            m = self.manifest(p.stem, config, legacy); result.append(validate_receipt(self.read(p), m))
        return result

    def freeze(self, manifest, config, legacy, attempt_id):
        require(self.held and not pending(self.receipts(config, legacy)), "STATE")
        validate_manifest(manifest, config, legacy)
        self.publish(self.path("manifests", manifest["batch_id"]), manifest, immutable=True)
        self.publish(self.path("receipts", manifest["batch_id"]), new_receipt(manifest, attempt_id), immutable=True)

    def save(self, receipt, manifest, previous_revision):
        require(self.held, "STATE"); validate_receipt(receipt, manifest)
        require(canonical(self.read(self.path("manifests", manifest["batch_id"]))) == canonical(manifest), "MANIFEST")
        current = self.receipt(manifest)
        require(current["revision"] == previous_revision and receipt["revision"] == previous_revision + 1, "STATE")
        self.publish(self.path("receipts", manifest["batch_id"]), receipt)

    def record_empty(self, attempt_id, start, end):
        require(self.held and str(UUID(attempt_id)) == attempt_id, "STATE")
        self.publish(self.root / "last-empty.json", {"state": "EMPTY", "outcome": "NO_OP", "objects": [],
            "attempt_id": attempt_id, "window_start": start.isoformat(), "window_end": end.isoformat()})

    def discover_batch(self, objects, config, start, end, attempt_id):
        """Future DAG entry: caller holds ownership; no volume auto-creation.

        Selected manifest/receipt is frozen before returning. OPEN discovery
        state survives crashes and is not advanced while a batch is pending.
        """
        require(self.held, "STATE"); legacy = self.legacy()
        receipts = self.receipts(config, legacy); require(not pending(receipts), "BLOCKED")
        path = self.root / "discovery-window.json"
        window = discovery_window(self.read(path) if path.exists() else None, start, end, config, legacy)
        self.publish(path, window)
        start, end = datetime.fromisoformat(window["start"]), datetime.fromisoformat(window["end"])
        result = discover(objects, config, legacy, receipts, start, end)
        if result["status"] == "READY":
            self.freeze(result["manifest"], config, legacy, attempt_id)
            window = dict(window, last_batch=result["manifest"]["batch_id"], deferred=result["deferred"])
        elif result["status"] == "EMPTY":
            self.record_empty(attempt_id, start, end)
            window = dict(window, state="DRAINED", deferred=[])
        else:
            window = dict(window, deferred=result["deferred"])
        self.publish(path, window)
        return result


def authorize(stage, mode, execute, env, recovery=False):
    require(stage in {"silver", "gold"} and mode in {"dry-run", "apply"} and execute == (mode == "apply"), "AUTH")
    account = "nifi-" + stage; prefix = "NIFI_" + stage.upper()
    require(env.get("SPARK_MODE") == "docker" and env.get(prefix + "_READ_CREDENTIALS_REVIEWED") == "true"
            and env.get("NIFI_DYNAMIC_LEGACY_BASELINE_REVIEWED") == "true", "AUTH")
    key, secret = env.get(prefix + "_MINIO_ACCESS_KEY"), env.get(prefix + "_MINIO_SECRET_KEY")
    require(key == account and type(secret) is str and bool(secret.strip()), "AUTH")
    require(env.get("MINIO_ACCESS_KEY") in (None, account) and env.get("MINIO_SECRET_KEY") in (None, secret), "AUTH")
    fixed = {"MINIO_BUCKET": "flood-lakehouse", "MINIO_ENDPOINT": "minio:9000", "MINIO_SECURE": "false",
             "HIVE_METASTORE_URI": "thrift://hive-metastore:9083", "ICEBERG_CATALOG": "lakehouse",
             "ICEBERG_WAREHOUSE": "s3a://flood-lakehouse/warehouse"}
    require(all(env.get(k) == v for k, v in fixed.items()), "AUTH")
    if mode == "apply":
        require(env.get(prefix + "_APPLY_PERMISSIONS_REVIEWED") == "true", "AUTH")
    if recovery:
        require(mode == "apply" and env.get("NIFI_DYNAMIC_RECOVERY_REVIEWED") == "true", "AUTH")
    return {"MINIO_ACCESS_KEY": account, "MINIO_SECRET_KEY": secret}


def require_secret_free(payload):
    if isinstance(payload, dict):
        for key, value in payload.items():
            require(type(key) is str and re.search(r"secret|password|credential|access[._-]?key|token", key, re.I) is None, "STATE")
            require_secret_free(value)
    elif isinstance(payload, list):
        for value in payload:
            require_secret_free(value)


def s3_client(credentials):
    # Installed in docker/spark/requirements.weather-a2-test.txt. No default chain.
    import boto3
    from botocore.config import Config
    client = boto3.client("s3", endpoint_url="http://minio:9000", region_name="us-east-1",
        aws_access_key_id=credentials["MINIO_ACCESS_KEY"], aws_secret_access_key=credentials["MINIO_SECRET_KEY"],
        config=Config(signature_version="s3v4", retries={"total_max_attempts": 1}, connect_timeout=10, read_timeout=30,
                      s3={"addressing_style": "path"}))
    return S3Objects(client)


def start_spark(stage, credentials):
    # Must only be called AFTER authorize; common imports dotenv.
    require(sys.version_info[:2] == (3, 12), "AUTH")
    os.environ.update(credentials); os.environ["TZ"] = "UTC"
    import time
    require(hasattr(time, "tzset"), "AUTH"); time.tzset()
    sys.path.insert(0, str(ROOT))
    from transformation.silver.common import create_spark_session
    spark = create_spark_session(app_name="nifi-open-meteo-dynamic-" + stage)
    try:
        require(spark.version == "4.1.1", "AUTH")
        settings = spark.sparkContext.getConf()
        fixed = {"spark.master": "spark://spark-master:7077", "spark.driver.memory": "1g", "spark.executor.memory": "1g",
                 "spark.executor.cores": "1", "spark.cores.max": "1", "spark.dynamicAllocation.enabled": "false"}
        require(all(settings.get(k, None) == v for k, v in fixed.items()), "AUTH")
        spark.conf.set("spark.sql.session.timeZone", "UTC"); spark.conf.set("spark.sql.shuffle.partitions", "2")
        return spark
    except Exception:
        spark.stop()
        raise


def spark_catalog(spark, credentials):
    fixed = {"spark.sql.catalog.lakehouse": "org.apache.iceberg.spark.SparkCatalog",
             "spark.sql.catalog.lakehouse.type": "hive", "spark.sql.catalog.lakehouse.uri": "thrift://hive-metastore:9083",
             "spark.sql.catalog.lakehouse.warehouse": "s3a://flood-lakehouse/warehouse"}
    require(all(spark.conf.get(k, "") == v for k, v in fixed.items())
            and spark.conf.get("spark.sql.catalog.lakehouse.io-impl", FILE_IO) == FILE_IO, "AUTH")
    hadoop = spark.sparkContext._jsc.hadoopConfiguration()
    expected = {"endpoint": "http://minio:9000", "path.style.access": "true", "connection.ssl.enabled": "false",
                "impl": "org.apache.hadoop.fs.s3a.S3AFileSystem", "access.key": credentials["MINIO_ACCESS_KEY"],
                "secret.key": credentials["MINIO_SECRET_KEY"], "aws.credentials.provider": "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider"}
    for suffix, value in expected.items():
        require(hadoop.get("fs.s3a." + suffix) == value and hadoop.get("fs.s3a.bucket.flood-lakehouse." + suffix) is None
                and spark.conf.get("spark.sql.catalog.lakehouse.hadoop.fs.s3a." + suffix, "") == "", "AUTH")
    return spark._jsparkSession.sessionState().catalogManager().catalog("lakehouse")


def contained(uri, parent):
    value = str(uri)
    return value.startswith(parent + "/") and not any(c in value for c in ("%", "?", "#", "\\")) and all(
        p not in ("", ".", "..") for p in value.removeprefix("s3a://").split("/"))


def table_properties(kind):
    require(kind in TABLES, "TARGET"); silver = kind in SHARED_SOURCES
    return {"tlcn.owner": OWNER, "tlcn.contract": CONTRACTS["silver" if silver else "gold"],
            "tlcn.source": kind if silver else ("weather_rainfall" if kind == "hourly" else "river_discharge"),
            **({"tlcn.selection-rule": "per-fetch-version-v1"} if not silver else {}),
            "write.spark.accept-any-schema": "false", "write.merge.mode": "copy-on-write",
            "write.metadata.delete-after-commit.enabled": "false", "commit.retry.num-retries": "0"}


def immutable_properties_digest(kind, props):
    require(kind in TABLES, "TARGET")
    allowed = {"tlcn.contract"} | ({"tlcn.selection-rule"} if kind not in SHARED_SOURCES else set())
    return digest({k: v for k, v in props.items() if k not in allowed})


def table_state(spark, catalog, kind, config):
    """Bounded metadata/file planning; no Spark whole-table row collection.

    Unpartitioned scans can still touch all files: cap both file count and total
    planned bytes before affected-row reads. Growth beyond caps blocks, rather
    than silently creating an unbounded scan. This is a small academic MVP.
    """
    require(kind in TABLES, "TARGET"); spec = TABLES[kind]; location = spec["location"]; limits = config["limits"]
    namespace, name = spec["table"].split(".")[1:]
    parts = spark.sparkContext._gateway.new_array(spark._jvm.java.lang.String, 1); parts[0] = namespace
    ident = spark._jvm.org.apache.spark.sql.connector.catalog.Identifier.of(parts, name)
    require(catalog.namespaceExists(parts) and catalog.tableExists(ident), "TARGET")
    loaded = catalog.loadTable(ident)
    require(loaded.getClass().getName() == "org.apache.iceberg.spark.source.SparkTable", "TARGET")
    table = loaded.table(); table.refresh(); meta = table.operations().current()
    require(str(meta.uuid()) == spec["uuid"] and str(table.location()).rstrip("/") == location and meta.formatVersion() == 2
            and table.io().getClass().getName() == FILE_IO, "TARGET")
    require(table.spec().isUnpartitioned() and len(table.specs()) <= limits["snapshot_count"], "TARGET")
    for partition in table.specs().values():  # JavaMap.values() is Python-compatible, not .iterator()
        require(partition.isUnpartitioned(), "TARGET")
    props = table.properties(); validate_table_contract(kind, dict(props))
    for name, suffix in (("write.data.path", "/data"), ("write.metadata.path", "/metadata")):
        require(props.get(name) is None or str(props.get(name)).rstrip("/") == location + suffix, "TARGET")
    require(props.get("write.location-provider.impl") is None and props.get("write.object-storage.enabled") in (None, "false"), "TARGET")
    require(spark.table(spec["table"]).dtypes == list(SCHEMAS[kind].items()), "SCHEMA")
    columns = table.schema().columns().iterator(); n = 0
    while columns.hasNext():
        n += 1; require(n <= len(SCHEMAS[kind]) and columns.next().isOptional(), "SCHEMA")
    require(n == len(SCHEMAS[kind]), "SCHEMA")
    metadata = str(meta.metadataFileLocation()); require(contained(metadata, location + "/metadata"), "TARGET")
    iterator = table.snapshots().iterator(); count = 0
    while iterator.hasNext():
        snap = iterator.next(); count += 1
        require(count <= limits["snapshot_count"] and contained(snap.manifestListLocation(), location + "/metadata"), "LIMIT")
    snapshot = table.currentSnapshot(); require(snapshot is not None, "TARGET")
    manifests = snapshot.allManifests(table.io()).iterator(); n = 0
    while manifests.hasNext():
        n += 1; require(n <= limits["data_files"] and contained(manifests.next().path(), location + "/metadata"), "TARGET")
    tasks = table.newScan().planFiles(); n, size = 0, 0
    try:
        it = tasks.iterator()
        while it.hasNext():
            task = it.next(); n += 1; size += int(task.file().fileSizeInBytes())
            require(n <= limits["data_files"] and size <= limits["table_scan_bytes"], "LIMIT")
            require(contained(task.file().location(), location + "/data") and task.deletes().isEmpty(), "TARGET")
    finally:
        tasks.close()
    return {"uuid": str(meta.uuid()), "snapshot_id": str(int(snapshot.snapshotId())), "metadata_location": metadata,
            "snapshot_count": count, "location": location, "planned_files": n, "planned_bytes": size,
            "immutable_properties_sha256": immutable_properties_digest(kind, dict(props))}


def validate_table_contract(kind, props):
    require(kind in TABLES and all(props.get(k) == v for k, v in table_properties(kind).items()), "TARGET")


def all_states(spark, catalog, config):
    # A partially cut-over catalog fails here before ordinary data mutations.
    return {k: table_state(spark, catalog, k, config) for k in TABLES}


def frame(spark, kind, rows):
    from pyspark.sql import types as T
    types = {"string": T.StringType, "double": T.DoubleType, "int": T.IntegerType, "timestamp": T.TimestampType, "date": T.DateType}
    validate_rows(kind, rows)
    result = spark.createDataFrame(rows, T.StructType([T.StructField(n, types[t](), True) for n, t in SCHEMAS[kind].items()]))
    require(result.dtypes == list(SCHEMAS[kind].items()), "SCHEMA")
    return result


def affected_rows(spark, kind, source_files, maximum, snapshot=None):
    from pyspark.sql import functions as F
    require(kind in TABLES and source_files and len(source_files) <= 4 and maximum <= 4 * 72, "LIMIT")
    for source in source_files:
        require(source.startswith("s3a://flood-lakehouse/"), "IDENTITY")
        path_identity(source.removeprefix("s3a://flood-lakehouse/"))
    if snapshot is None:
        df = spark.table(TABLES[kind]["table"])
    else:
        require(type(snapshot) is str and snapshot.isdecimal(), "DRIFT")
        df = spark.read.format("iceberg").option("versionAsOf", snapshot).load(TABLES[kind]["table"])
    require(df.dtypes == list(SCHEMAS[kind].items()), "SCHEMA")
    rows = [r.asDict() for r in df.where(F.col("source_file").isin(sorted(source_files))).limit(maximum + 1).collect()]
    require(len(rows) <= maximum, "VERIFY"); validate_rows(kind, rows)
    return rows


def verify_legacy_rows(spark, legacy, kinds=tuple(TABLES)):
    for kind in kinds:
        require(kind in TABLES, "TARGET")
        keys = [k for k in LEGACY_KEYS if ("/forecast/" in k if kind in ("weather", "rainfall") else
                LEGACY_SELECTED in k if kind == "hourly" else "/flood/" in k)]
        rows = affected_rows(spark, kind, {"s3a://flood-lakehouse/" + k for k in keys}, BASE[kind][4])
        require(len(rows) == BASE[kind][4] and row_fingerprint(rows) == legacy["tables"][kind]["rows_sha256"], "VERIFY")


def merge_sql(kind, dtypes):
    require(kind in TABLES and list(dtypes) == list(SCHEMAS[kind].items()), "SCHEMA")
    names = ", ".join(f"`{n}`" for n in SCHEMAS[kind]); values = ", ".join(f"s.`{n}`" for n in SCHEMAS[kind])
    on = " AND ".join(f"t.`{k}` = s.`{k}`" for k in technical_key(kind))
    return f"MERGE INTO {TABLES[kind]['table']} t USING nifi_dynamic_{kind} s ON {on} WHEN NOT MATCHED THEN INSERT ({names}) VALUES ({values})"


def apply_rows(spark, catalog, rows, config, manifest, legacy, report, mode, source_guard=None, read_only_replay=False, before_mutation=None, *, execute_approved_apply=False):
    """Insert-only, all-applicable-target preflight and SQL preparation.

    Proven: affected payloads/keys/timestamps, bounded legacy row fingerprints,
    UUIDs/contracts and non-written table metadata. Unrelated dynamic rows are
    protected by insert-only SQL/single-writer guards, not a full-table hash.
    No cross-table transaction, retry, automatic reconciliation or cleanup.
    """
    require(mode in {"dry-run", "apply"} and execute_approved_apply == (mode == "apply"), "AUTH")
    require(rows, "STATE")
    expected_kinds = set(SHARED_SOURCES) if report["stage"] == "silver" else {"hourly", "daily"}
    require(set(rows) <= expected_kinds, "TARGET")
    legacy_kinds = SHARED_SOURCES if report["stage"] == "silver" else ("hourly", "daily")
    before = all_states(spark, catalog, config); verify_legacy_rows(spark, legacy, legacy_kinds)
    require(all(before[k]["immutable_properties_sha256"] == legacy["tables"][k]["immutable_properties_sha256"] for k in TABLES), "TARGET")
    prepared, plans, previous = {}, {}, {}
    report["phase"] = "PREFLIGHT"
    for kind, incoming in rows.items():
        report["phase"] = "PREFLIGHT"
        report["active_table"] = TABLES[kind]["table"]
        require(len(incoming) == manifest["expected_rows"][kind], "VERIFY")
        df = frame(spark, kind, incoming)
        previous[kind] = affected_rows(spark, kind, {r["source_file"] for r in incoming}, len(incoming))
        plans[kind], _ = classify(kind, incoming, previous[kind])
        report["tables"][kind] = {"table": TABLES[kind]["table"], "before": before[kind], "after": None,
            "classification": plans[kind], "commit_outcome": "NOT_EXECUTED", "verified_insert_rows": 0,
            "affected_rows": None, "processing_timestamps_preserved": None}
        report["phase"] = "SQL_PREPARATION"
        prepared[kind] = merge_sql(kind, df.dtypes)
    require(all(p["CONFLICT"] == 0 for p in plans.values()), "CONFLICT")
    if read_only_replay:
        require(all(p["INSERT"] == 0 for p in plans.values()), "VERIFY")
    require(all_states(spark, catalog, config) == before, "DRIFT")
    if source_guard:
        source_guard()
    report["sql_prepared"] = True
    if mode == "dry-run":
        report.update(status="DRY_RUN_PASS", phase="COMPLETE", data_mutations=0)
        return report
    if before_mutation is not None:
        before_mutation({"reconciled": True, "classification": plans, "states": before})
    states = dict(before)
    for kind, incoming in rows.items():
        report.update(phase="MERGE", active_table=TABLES[kind]["table"])
        require(all_states(spark, catalog, config) == states, "DRIFT")
        if source_guard:
            source_guard()
        entry = report["tables"][kind]; plan = plans[kind]
        if plan["INSERT"]:
            _, missing = classify(kind, incoming, previous[kind])
            frame(spark, kind, missing).createOrReplaceTempView("nifi_dynamic_" + kind)
            entry["commit_outcome"] = "UNKNOWN"
            spark.sql(prepared[kind])
            entry["commit_outcome"] = "COMMITTED_UNVERIFIED"
        else:
            entry["commit_outcome"] = "NO_OP"
        report["phase"] = "VERIFY"
        after = table_state(spark, catalog, kind, config)
        require(after["immutable_properties_sha256"] == before[kind]["immutable_properties_sha256"], "VERIFY")
        final = affected_rows(spark, kind, {r["source_file"] for r in incoming}, len(incoming))
        result, _ = classify(kind, incoming, final)
        require(result == {"INSERT": 0, "NO_OP": len(incoming), "CONFLICT": 0} and len(final) == len(incoming), "VERIFY")
        stamp = "silver_processed_at" if kind in SHARED_SOURCES else "gold_processed_at"; keys = technical_key(kind)
        old = {keyed(r, keys): r for r in previous[kind]}; new = {keyed(r, keys): r for r in incoming}
        require(all(r[stamp] == old.get(keyed(r, keys), new[keyed(r, keys)])[stamp] for r in final), "VERIFY")
        require(after == states[kind] if not plan["INSERT"] else after["snapshot_id"] != states[kind]["snapshot_id"]
                and after["snapshot_count"] == states[kind]["snapshot_count"] + 1, "VERIFY")
        states[kind] = after
        entry.update(after=after, commit_outcome="VERIFIED", verified_insert_rows=plan["INSERT"],
                     affected_rows=len(final), processing_timestamps_preserved=True, quality_counts={"VALID": len(final), "MISSING": 0, "INVALID": 0}, duplicate_keys=0)
        entry["stable_payload_sha256"] = stable_row_fingerprint(kind, final)
    require(all_states(spark, catalog, config) == states, "DRIFT"); verify_legacy_rows(spark, legacy, legacy_kinds)
    if source_guard:
        source_guard()
    report.update(status="VERIFIED", phase="COMPLETE", active_table=None, source_states=states if report["stage"] == "silver" else None,
                  totals={k: sum(p[k] for p in plans.values()) for k in ("INSERT", "NO_OP", "CONFLICT")},
                  legacy_row_tables_verified=list(legacy_kinds),
                  preservation="affected keys and write-stage legacy rows verified; non-written table metadata unchanged; no whole-table row fingerprint")
    return report


def failure(report, exc):
    frames = []; tb = exc.__traceback__
    while tb:
        if tb.tb_frame.f_code.co_filename in {str(Path(__file__).resolve()), str(ROOT / "transformation/silver/nifi_open_meteo_dynamic_to_silver.py"), str(ROOT / "transformation/gold/nifi_open_meteo_dynamic_to_gold.py")}:
            frames.append({"function": tb.tb_frame.f_code.co_name, "line": tb.tb_lineno})
        tb = tb.tb_next
    entries = list(report.get("tables", {}).values())
    report["status"] = "UNKNOWN" if any(e["commit_outcome"] == "UNKNOWN" for e in entries) else (
        "PARTIAL" if any(e["commit_outcome"] in {"VERIFIED", "COMMITTED_UNVERIFIED"}
                         and e.get("classification", {}).get("INSERT", 0) > 0 for e in entries) else "BLOCKED")
    report["error"] = {"exception_type": type(exc).__name__, "code": exc.code if isinstance(exc, ContractError) else "UNEXPECTED",
        "field": exc.field if isinstance(exc, ContractError) else None, "adapter_frames": frames[-3:], "phase": report.get("phase"),
        "active_table": report.get("active_table") if report.get("active_table") in {t["table"] for t in TABLES.values()} else None}
    report["verified_insert_rows"] = sum(e.get("verified_insert_rows", 0) for e in report.get("tables", {}).values())
    report["action"] = "STOP; preserve committed data; explicit recovery and reconciliation required"
    return report
