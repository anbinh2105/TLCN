"""Per-fetch Forecast versions, not latest selection or observed measurements.

Hourly combines Weather/Rainfall within one original object. Daily remains GMT
DATE. Dashboards MUST select a forecast version before aggregating rainfall.
No Bronze/API/Kafka reads, no schema/table/property mutations. Runtime approval
and a verified Silver receipt are required even for a read-only Gold dry-run.
"""
from __future__ import annotations

from datetime import datetime, timedelta, date
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ingestion.nifi import processing_contract as C
from transformation.silver.nifi_open_meteo_dynamic_to_silver import run_cli


def source_receipt(manifest, receipt, config, legacy):
    C.validate_manifest(manifest, config, legacy); C.validate_receipt(receipt, manifest)
    silver = receipt["silver"]
    C.require(silver is not None and silver["status"] == "VERIFIED" and silver["stage"] == "silver"
              and silver["manifest_sha256"] == C.digest(manifest), "RECEIPT")
    expected = {k for k in C.SHARED_SOURCES if manifest["expected_rows"][k]}
    C.require(set(silver["tables"]) == expected and set(silver["source_states"]) == set(C.TABLES), "RECEIPT")
    for kind in expected:
        table = silver["tables"][kind]; state = table["after"]
        C.require(table["commit_outcome"] == "VERIFIED" and table["affected_rows"] == manifest["expected_rows"][kind]
            and table["classification"]["CONFLICT"] == 0 and table["processing_timestamps_preserved"] is True
            and state == silver["source_states"][kind] and state["uuid"] == C.TABLES[kind]["uuid"]
            and type(state["snapshot_id"]) is str and state["snapshot_id"].isdecimal(), "RECEIPT")
    return silver


def validate_source_rows(kind, rows, manifest):
    C.validate_rows(kind, rows)
    objects = [e for e in manifest["objects"] if (e["kind"] == "forecast" if kind in ("weather", "rainfall") else e["kind"] == "flood")]
    C.require(len(rows) == manifest["expected_rows"][kind], "VERIFY")
    by_file = {}
    for r in rows:
        by_file.setdefault(r["source_file"], []).append(r)
    C.require(set(by_file) == {e["source_file"] for e in objects}, "VERIFY")
    for e in objects:
        group = by_file[e["source_file"]]
        C.require(all(r["fetch_id"] == e["fetch_id"] for r in group) and len(group) == e["count"], "IDENTITY")
        times = sorted(r["valid_time_local"] if kind != "river_discharge" else r["valid_date"].isoformat() for r in group)
        C.require(times == e["valid_times"], "TIME")


def build_gold(inputs, manifest, config, processed_at):
    expected = {k for k in C.SHARED_SOURCES if manifest["expected_rows"][k]}
    C.require(set(inputs) == expected and type(processed_at) is datetime and processed_at.tzinfo is None, "VERIFY")
    for kind, rows in inputs.items():
        validate_source_rows(kind, rows, manifest)
    outputs, summary = {}, {"selection_rule": "per-fetch-version-v1", "latest_selection": False, "fetches": []}
    if "weather" in inputs or "rainfall" in inputs:
        C.require("weather" in inputs and "rainfall" in inputs, "VERIFY")
        keys = ("source_file", "fetch_id", "location_id", "latitude", "longitude", "valid_time_utc")
        weather = {C.keyed(r, keys): r for r in inputs["weather"]}; rain = {C.keyed(r, keys): r for r in inputs["rainfall"]}
        C.require(len(weather) == len(inputs["weather"]) and len(rain) == len(inputs["rainfall"]) and set(weather) == set(rain), "VERIFY")
        hourly = []
        for key in sorted(weather):
            w, r = weather[key], rain[key]
            shared = set(C.SHARED) - {"source", "quality_flag", "silver_processed_at"}
            C.require(all(w[f] == r[f] for f in shared) and w["valid_time_local"] == r["valid_time_local"], "VERIFY")
            row = {f: w[f] for f in C.GOLD_COMMON if f != "gold_processed_at"}
            row.update(gold_processed_at=processed_at, valid_time_utc=w["valid_time_utc"], valid_time_local=w["valid_time_local"],
                **{f: w[f] for f in C.WEATHER.values()}, rainfall_mm=r["rainfall_mm"], weather_quality_flag=w["quality_flag"], rainfall_quality_flag=r["quality_flag"])
            hourly.append({f: row[f] for f in C.SCHEMAS["hourly"]})
        outputs["hourly"] = hourly
        for e in manifest["objects"]:
            if e["kind"] == "forecast":
                total = C.math.fsum(r["rainfall_mm"] for r in hourly if r["source_file"] == e["source_file"])
                C.require(abs(total - e["rainfall_total_mm"]) <= config["absolute_tolerance"], "VERIFY")
                summary["fetches"].append({"fetch_id": e["fetch_id"], "source_file": e["source_file"], "hours": e["count"], "rainfall_total_mm": total})
        summary["complete_one_to_one_join"] = True
    if "river_discharge" in inputs:
        daily = []
        for r in inputs["river_discharge"]:
            row = {f: r[f] for f in C.GOLD_COMMON if f != "gold_processed_at"}
            row.update(gold_processed_at=processed_at, valid_date=r["valid_date"], discharge_m3s=r["discharge_m3s"], discharge_quality_flag=r["quality_flag"])
            daily.append({f: row[f] for f in C.SCHEMAS["daily"]})
        outputs["daily"] = daily
    for kind, rows in outputs.items():
        C.require(len(rows) == manifest["expected_rows"][kind], "VERIFY")
        summary[kind] = C.validate_rows(kind, rows)
    return outputs, summary


def read_build(spark, catalog, manifest, receipt, config, legacy, processed_at):
    silver = source_receipt(manifest, receipt, config, legacy)
    expected = {k for k in C.SHARED_SOURCES if manifest["expected_rows"][k]}

    def guard():
        for kind in expected:
            C.require(C.table_state(spark, catalog, kind, config) == silver["tables"][kind]["after"], "DRIFT")

    guard(); inputs = {}
    for kind in expected:
        state = silver["tables"][kind]["after"]
        files = {e["source_file"] for e in manifest["objects"] if (e["kind"] == "forecast" if kind in ("weather", "rainfall") else e["kind"] == "flood")}
        inputs[kind] = C.affected_rows(spark, kind, files, manifest["expected_rows"][kind], snapshot=state["snapshot_id"])
        C.require(C.stable_row_fingerprint(kind, inputs[kind]) == silver["tables"][kind]["stable_payload_sha256"], "VERIFY")
    guard()
    rows, summary = build_gold(inputs, manifest, config, processed_at)
    summary["pinned_sources"] = {k: silver["tables"][k]["after"] for k in expected}
    return rows, guard, summary


def main(argv=None):
    return run_cli("gold", argv, build=read_build)


if __name__ == "__main__":
    raise SystemExit(main())
