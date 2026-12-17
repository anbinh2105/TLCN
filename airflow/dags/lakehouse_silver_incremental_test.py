"""TEST-only orchestration prechecks for Silver Incremental adapters.

This DAG deliberately stops at pure Manifest/object-path validation. It does
not submit Spark work, read Bronze objects, or perform Iceberg writes.
"""

from __future__ import annotations

import re
from datetime import datetime

from airflow.sdk import dag, task


BATCH_ID_PATTERN = re.compile(r"^\d{8}_\d{6}$")


def _validate_batch_id(batch_id: object) -> str:
    """Validate the Manifest V1 batch-id shape without external I/O."""
    if not isinstance(batch_id, str) or not BATCH_ID_PATTERN.fullmatch(batch_id):
        raise ValueError(
            "batch_id must match Manifest V1 format YYYYMMDD_HHMMSS; "
            "backfill ids are not supported."
        )
    return batch_id


def _source_counts(manifest: object) -> dict[str, int]:
    """Return compact source counts; never expose the Manifest through XCom."""
    if not isinstance(manifest, dict):
        raise ValueError("Batch Manifest must be a mapping.")

    counts = {
        "weather": len(manifest.get("weather", [])),
        "water_level": len(manifest.get("water_level", [])),
    }
    if not any(counts.values()):
        raise ValueError("Batch Manifest contains no Weather or Water Level objects.")
    return counts


def _require_pilot_sources(metadata: object) -> dict:
    """Require both pilot sources and return only compact metadata."""
    if not isinstance(metadata, dict):
        raise ValueError("Manifest metadata is missing.")

    counts = metadata.get("counts")
    if not isinstance(counts, dict):
        raise ValueError("Manifest metadata has no source counts.")

    missing = [
        source
        for source in ("weather", "water_level")
        if not isinstance(counts.get(source), int) or counts[source] < 1
    ]
    if missing:
        raise ValueError(
            "Silver Incremental TEST pilot requires SUCCESS objects for: "
            + ", ".join(missing)
        )

    return {
        "status": "SOURCES_VALIDATED",
        "batch_id": metadata["batch_id"],
        "counts": {
            "weather": counts["weather"],
            "water_level": counts["water_level"],
        },
    }


@dag(
    dag_id="lakehouse_silver_incremental_test",
    start_date=datetime(2026, 10, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "tlcn",
        "retries": 0,
    },
    is_paused_upon_creation=True,
    tags=["tlcn", "silver", "incremental", "test-only"],
    description="TEST-only Silver Incremental Manifest prechecks; no execution.",
)
def lakehouse_silver_incremental_test():

    @task
    def preflight():
        return {
            "status": "TEST_ONLY",
            "spark": False,
            "minio": False,
            "iceberg": False,
        }

    @task
    def validate_batch_manifest(**context):
        from airflow.sdk import get_current_context
        from ingestion.batch.batch_manifest import load_batch_manifest

        runtime_context = context or get_current_context()
        dag_run = runtime_context.get("dag_run")
        conf = (dag_run.conf if dag_run else {}) or {}
        batch_id = _validate_batch_id(conf.get("batch_id"))

        manifest = load_batch_manifest(batch_id)
        counts = _source_counts(manifest)

        return {
            "status": "MANIFEST_VALIDATED",
            "batch_id": batch_id,
            "counts": counts,
        }

    @task
    def validate_source_selection(manifest_metadata):
        return _require_pilot_sources(manifest_metadata)

    @task
    def weather_precheck(source_metadata):
        from ingestion.batch.batch_manifest import load_batch_manifest
        from transformation.silver.weather_incremental import (
            validate_weather_manifest_records,
        )

        batch_id = _validate_batch_id(source_metadata["batch_id"])
        manifest = load_batch_manifest(batch_id)
        object_paths = validate_weather_manifest_records(batch_id, manifest)

        return {
            "status": "WEATHER_PATHS_VALIDATED",
            "batch_id": batch_id,
            "object_count": len(object_paths),
        }

    @task
    def water_level_precheck(source_metadata):
        from ingestion.batch.batch_manifest import load_batch_manifest
        from transformation.silver.water_level_incremental import (
            validate_manifest_water_level_records,
        )

        batch_id = _validate_batch_id(source_metadata["batch_id"])
        manifest = load_batch_manifest(batch_id)
        object_paths = validate_manifest_water_level_records(batch_id, manifest)

        return {
            "status": "WATER_LEVEL_PATHS_VALIDATED",
            "batch_id": batch_id,
            "object_count": len(object_paths),
        }

    preflight_task = preflight()
    manifest_task = validate_batch_manifest()
    source_task = validate_source_selection(manifest_task)
    weather_task = weather_precheck(source_task)
    water_level_task = water_level_precheck(source_task)

    preflight_task >> manifest_task >> source_task >> [weather_task, water_level_task]


lakehouse_silver_incremental_test()
