
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import PurePosixPath
from zoneinfo import ZoneInfo

from pyspark.sql import functions as F

from ingestion.batch.batch_manifest import load_batch_manifest
from transformation.silver.common import (
    MINIO_BUCKET,
    create_spark_session,
    get_bronze_path,
    stop_spark,
)
from transformation.silver.weather_to_silver import (
    read_weather_bronze,
    transform_weather,
)
from transformation.silver.weather_environment import (
    TEST_BRONZE_ROOT,
    TEST_MANIFEST_PREFIX,
    TEST_TARGET,
    WeatherEnvironment,
    manifest_object_uri,
    resolve_environment,
    validate_manifest_schema,
    validate_target,
)


EXPECTED_LATITUDE = 10.0
EXPECTED_LONGITUDE = 105.75

STAGE_VIEW = "weather_incremental_stage"
TEST_BRONZE_PREFIX = TEST_BRONZE_ROOT
WEATHER_MANIFEST_PREFIX = "bronze/weather/"
BATCH_ID_PATTERN = re.compile(r"^\d{8}_\d{6}$")
BUSINESS_KEY_COLUMNS = ("timestamp", "latitude", "longitude")


def manifest_object_prefix_template(prefix: str) -> str:
    """Convert an approved concrete Weather prefix to the loader template."""

    if not isinstance(prefix, str) or not prefix:
        raise ValueError("Manifest object prefix must be a non-empty string.")
    if not prefix.endswith("weather/"):
        raise ValueError(
            "Manifest object prefix must end with the exact Weather suffix."
        )
    if any(char in prefix for char in ("*", "?", "[", "]")):
        raise ValueError("Manifest object prefix cannot contain wildcards.")
    if any(part in ("", ".", "..") for part in prefix[:-1].split("/")):
        raise ValueError("Manifest object prefix contains unsafe components.")
    if prefix not in (WEATHER_MANIFEST_PREFIX, TEST_MANIFEST_PREFIX):
        raise ValueError("Manifest object prefix is outside the Weather environments.")

    suffix = "weather/"
    return prefix[: -len(suffix)] + "{source}/"


def parse_utc(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))

    if result.tzinfo is None:
        raise ValueError("Batch timestamp must include timezone.")

    return result.astimezone(timezone.utc)


def validate_batch_window(start: datetime, end: datetime) -> None:
    if start >= end:
        raise ValueError(
            "batch-start must be earlier than batch-end."
        )


def validate_manifest_batch_id(batch_id: str) -> str:
    """Validate a Manifest V1 batch id; backfill ids are not accepted."""

    if not isinstance(batch_id, str) or not BATCH_ID_PATTERN.fullmatch(batch_id):
        raise ValueError(
            "Invalid batch_id format: expected YYYYMMDD_HHMMSS; "
            "backfill ids are not supported by Manifest V1."
        )
    return batch_id


def validate_weather_manifest_records(
    batch_id: str,
    manifest: dict,
    *,
    manifest_prefix: str = WEATHER_MANIFEST_PREFIX,
) -> list[str]:
    """Return every safe Weather CSV object in a validated batch manifest.

    This function deliberately does not infer an observation window from the
    object names or from record timestamps. Manifest membership is the input
    boundary, including late-arriving records.
    """

    validate_manifest_batch_id(batch_id)

    if not isinstance(manifest, dict):
        raise ValueError("Batch manifest must be a mapping.")

    records = manifest.get("weather", [])
    if not isinstance(records, list):
        raise ValueError("Manifest weather records must be a list.")
    if not records:
        raise ValueError(f"Batch {batch_id} contains no Weather objects.")

    object_paths: list[str] = []
    seen: set[str] = set()
    expected_batch_component = f"batch_id={batch_id}"

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Weather manifest record must be an object.")
        if record.get("batch_id") != batch_id:
            raise ValueError("Weather manifest record has the wrong batch id.")
        if record.get("source") != "weather":
            raise ValueError("Weather manifest record has the wrong source.")
        if record.get("status") != "SUCCESS":
            raise ValueError("Weather manifest contains a non-SUCCESS record.")

        object_path = record.get("object_path")
        if not isinstance(object_path, str) or not object_path:
            raise ValueError("Weather manifest object_path is missing.")
        if not object_path.startswith(manifest_prefix):
            raise ValueError("Weather object is outside the selected environment prefix.")
        parts = PurePosixPath(object_path).parts
        if any(part in ("", ".", "..") for part in object_path.split("/")):
            raise ValueError("Weather object path is unsafe.")
        if expected_batch_component not in parts:
            raise ValueError("Weather object is outside the requested batch.")
        if any(char in object_path for char in ("*", "?", "[", "]")):
            raise ValueError("Weather object path cannot contain wildcards.")
        if not object_path.lower().endswith(".csv"):
            raise ValueError("Weather Manifest objects must be CSV files.")
        if object_path in seen:
            raise ValueError(f"Duplicate Weather object: {object_path}")

        seen.add(object_path)
        object_paths.append(object_path)

    return sorted(object_paths)


def manifest_weather_s3a_paths(
    batch_id: str,
    manifest: dict,
    *,
    environment: WeatherEnvironment | None = None,
) -> list[str]:
    """Convert validated Manifest object names into concrete S3A paths."""

    if environment is None:
        object_paths = validate_weather_manifest_records(batch_id, manifest)
        bronze_prefix = get_bronze_path("weather")
        manifest_prefix = WEATHER_MANIFEST_PREFIX
        environment = WeatherEnvironment(
            name="production",
            manifest_path="",
            bronze_root=bronze_prefix,
            manifest_prefix=manifest_prefix,
            target_table="lakehouse.silver.weather",
        )
    else:
        object_paths = validate_weather_manifest_records(
            batch_id,
            manifest,
            manifest_prefix=environment.manifest_prefix,
        )
        bronze_prefix = environment.bronze_root
        manifest_prefix = environment.manifest_prefix

    if not bronze_prefix.endswith("/"):
        raise ValueError("Weather Bronze prefix must be a directory path.")

    result = []
    for object_path in object_paths:
        if not object_path.startswith(manifest_prefix):
            raise ValueError(
                "Weather Manifest object is outside the validated Bronze prefix."
            )

        relative_path = object_path[len(manifest_prefix):]
        if not relative_path:
            raise ValueError("Weather Manifest object path is empty.")

        result.append(manifest_object_uri(object_path, environment=environment))

    return result


def validate_manifest_timestamp_timezone(timestamp_timezone: str | None) -> str:
    """Require an explicit timezone contract before parsing naive CSV timestamps."""

    if not timestamp_timezone:
        raise ValueError(
            "Manifest mode requires --timestamp-timezone because Weather CSV "
            "timestamps are naive and the Regular Batch timezone is unconfirmed."
        )
    try:
        ZoneInfo(timestamp_timezone)
    except Exception as exc:
        raise ValueError(
            f"Unknown timestamp timezone: {timestamp_timezone}"
        ) from exc
    return timestamp_timezone


def read_weather_manifest_objects(spark, object_paths: list[str]):
    """Read all concrete Manifest objects without broad Bronze-prefix lookup."""

    frames = [read_weather_bronze(spark, bronze_path_override=path)
              for path in object_paths]
    result = frames[0]
    for frame in frames[1:]:
        result = result.unionByName(frame)
    return result


def _read_current_snapshot_id(spark, target_table: str) -> int:
    """Read exactly one current Iceberg snapshot id without changing state."""

    rows = spark.sql(
        f"""
        SELECT snapshot_id
        FROM {target_table}.refs
        WHERE name = 'main'
        """
    ).collect()
    if len(rows) != 1:
        raise RuntimeError(
            f"Could not resolve exactly one current snapshot for {target_table}."
        )

    snapshot_id = rows[0]["snapshot_id"]
    if isinstance(snapshot_id, bool) or not isinstance(snapshot_id, int):
        raise RuntimeError(
            f"Invalid Iceberg snapshot id for {target_table}: {snapshot_id!r}"
        )
    return snapshot_id


def _count_exact_key_collisions(target_df, stage_df) -> int:
    """Count target rows matching any staged business key exactly."""

    staged_keys = stage_df.select(*BUSINESS_KEY_COLUMNS).distinct()
    return target_df.join(
        staged_keys,
        on=list(BUSINESS_KEY_COLUMNS),
        how="inner",
    ).count()


def enforce_test_merge_guard(
    spark,
    *,
    target_table: str,
    target_df,
    stage_df,
    expected_snapshot_id: int,
    scenario: str = "insert",
) -> None:
    """Fail closed before TEST INSERT/UPDATE MERGE when safety checks fail.

    This is deliberately a TOCTOU guard, not a transaction lock. The Iceberg
    commit can still race after the final read; callers must retain exclusive
    writer coordination.
    """

    if target_table != TEST_TARGET:
        raise RuntimeError(
            "TEST merge guard refuses a non-TEST target."
        )
    if isinstance(expected_snapshot_id, bool) or not isinstance(expected_snapshot_id, int):
        raise RuntimeError("TEST merge guard requires an integer snapshot baseline.")

    if scenario not in ("insert", "update", "no_op"):
        raise RuntimeError("Unsupported TEST merge scenario.")

    stage_count = stage_df.count()
    distinct_keys = stage_df.select(*BUSINESS_KEY_COLUMNS).distinct().count()
    if stage_count != 1 or distinct_keys != 1:
        raise RuntimeError(
            f"TEST merge requires exactly one staged row: rows={stage_count}, keys={distinct_keys}"
        )

    expected_collisions = 0 if scenario == "insert" else 1

    snapshot_before = _read_current_snapshot_id(spark, target_table)
    if snapshot_before != expected_snapshot_id:
        raise RuntimeError(
            "TEST snapshot drift before MERGE: "
            f"expected={expected_snapshot_id}, actual={snapshot_before}"
        )

    collisions_before = _count_exact_key_collisions(target_df, stage_df)
    if collisions_before != expected_collisions:
        raise RuntimeError(
            "TEST exact business-key collision before MERGE: "
            f"count={collisions_before}"
        )

    snapshot_before_merge = _read_current_snapshot_id(spark, target_table)
    if snapshot_before_merge != expected_snapshot_id:
        raise RuntimeError(
            "TEST snapshot drift immediately before MERGE: "
            f"expected={expected_snapshot_id}, actual={snapshot_before_merge}"
        )

    collisions_before_merge = _count_exact_key_collisions(target_df, stage_df)
    if collisions_before_merge != expected_collisions:
        raise RuntimeError(
            "TEST exact business-key collision immediately before MERGE: "
            f"count={collisions_before_merge}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--batch-start")
    parser.add_argument(
        "--batch-end",
    )
    parser.add_argument("--batch-id", default=None)
    parser.add_argument(
        "--environment",
        choices=("production", "test"),
        default=None,
        help="Environment-bound Manifest, Bronze root, and Iceberg target.",
    )
    parser.add_argument("--target-table", default=None)
    parser.add_argument(
        "--test-manifest-path",
        default=None,
        help="TEST-only per-batch Manifest path under /opt/weather-a2-test-manifests/.",
    )
    parser.add_argument(
        "--timestamp-timezone",
        default=None,
        help="Explicit timezone contract for naive Weather CSV timestamps in Manifest mode.",
    )
    parser.add_argument(
        "--mode",
        choices=["dry-run", "stage-test", "merge-test"],
        default="dry-run",
    )
    parser.add_argument(
        "--expected-test-snapshot-id",
        type=int,
        default=None,
        help=(
            "TEST-only Iceberg snapshot baseline required by merge-test; "
            "never used for production routing."
        ),
    )

    parser.add_argument(
        "--test-merge-scenario",
        choices=("insert", "update", "no_op"),
        default="insert",
        help=(
            "TEST-only expected MERGE operation; no_op must have no changed "
            "measurement values."
        ),
    )

    parser.add_argument(
        "--bronze-path",
        default=None,
        help="Override Bronze source path for isolated testing.",
    )

    args = parser.parse_args()

    if args.batch_id is not None and args.bronze_path is not None:
        parser.error("--batch-id cannot be combined with --bronze-path.")

    if args.batch_id is None and (args.batch_start is None or args.batch_end is None):
        parser.error("--batch-start and --batch-end are required without --batch-id.")

    if args.batch_id is not None and (
        args.batch_start is not None or args.batch_end is not None
    ):
        parser.error("--batch-start/--batch-end are not used with --batch-id.")

    if args.batch_id is None and args.timestamp_timezone is not None:
        parser.error("--timestamp-timezone is only supported with --batch-id.")

    if args.mode == "merge-test" and args.bronze_path is None and args.batch_id is None:
        parser.error(
            "--mode merge-test requires an explicit "
            "--bronze-path inside the isolated Bronze TEST prefix."
        )

    try:
        environment = resolve_environment(
            args.environment,
            mode=args.mode,
            batch_id=args.batch_id,
            bronze_path=args.bronze_path,
            requested_test_manifest_path=args.test_manifest_path,
            requested_target=args.target_table,
        )
        target_table = validate_target(environment, environment.target_table)
    except ValueError as exc:
        parser.error(str(exc))

    test_merge_guard_active = (
        args.environment == "test"
        and args.mode == "merge-test"
        and environment.name == "test"
        and target_table == TEST_TARGET
    )
    if args.test_merge_scenario != "insert" and not test_merge_guard_active:
        parser.error("--test-merge-scenario update requires exact TEST merge-test target.")

    if test_merge_guard_active and args.expected_test_snapshot_id is None:
        parser.error(
            "TEST merge-test requires --expected-test-snapshot-id."
        )
    if args.expected_test_snapshot_id is not None and not test_merge_guard_active:
        parser.error(
            "--expected-test-snapshot-id is only allowed for the exact TEST merge-test target."
        )

    if args.bronze_path is not None:
        bronze_path = args.bronze_path.strip()

        if environment.name != "test" or not bronze_path.startswith(TEST_BRONZE_PREFIX):
            parser.error(
                "--bronze-path must be inside the isolated "
                "Bronze test prefix."
            )

        relative_path = bronze_path[len(TEST_BRONZE_PREFIX):]

        if (
            not relative_path
            or relative_path.endswith("/")
            or any(
                part in ("", ".", "..")
                for part in relative_path.split("/")
            )
        ):
            parser.error(
                "--bronze-path must be a valid single Bronze test object."
            )

        if any(char in bronze_path for char in ("*", "?", "[", "]")):
            parser.error(
                "--bronze-path cannot contain wildcard characters."
            )

        if not bronze_path.lower().endswith(".csv"):
            parser.error(
                "--bronze-path must reference a CSV file."
            )

        if args.mode != "merge-test":
            parser.error(
                "--bronze-path is only supported with merge-test."
            )

        args.bronze_path = bronze_path

    manifest_paths = None
    if args.batch_id is not None:
        validate_manifest_batch_id(args.batch_id)
        manifest = load_batch_manifest(
            args.batch_id,
            log_path=environment.manifest_path,
            object_prefix_template=manifest_object_prefix_template(
                environment.manifest_prefix
            ),
        )
        validate_manifest_schema(
            args.batch_id,
            manifest,
            environment=environment,
        )
        manifest_paths = manifest_weather_s3a_paths(
            args.batch_id,
            manifest,
            environment=environment,
        )
        timestamp_timezone = validate_manifest_timestamp_timezone(
            args.timestamp_timezone
        )
        batch_start = batch_end = None
    else:
        batch_start = parse_utc(args.batch_start)
        batch_end = parse_utc(args.batch_end)
        validate_batch_window(batch_start, batch_end)
        timestamp_timezone = "Asia/Ho_Chi_Minh"

    spark = None
    stage_df = None

    try:
        spark = create_spark_session(
            app_name=f"weather-silver-incremental-{args.mode}",
            weather_a2_test=(
                test_merge_guard_active
                and args.test_merge_scenario == "no_op"
            ),
            weather_a2_environment=args.environment,
            weather_a2_target=target_table,
            weather_a2_scenario=args.test_merge_scenario,
        )

        # Preserve the timezone used in the current tests.
        # Before historical backfill, verify Bronze timestamp semantics.
        spark.conf.set("spark.sql.session.timeZone", timestamp_timezone)

        # --------------------------------------------------
        # STEP 1: READ AND TRANSFORM BRONZE
        # --------------------------------------------------

        if manifest_paths is not None:
            bronze_df = read_weather_manifest_objects(spark, manifest_paths)
        else:
            bronze_df = read_weather_bronze(
                spark,
                bronze_path_override=args.bronze_path,
            )
        silver_df = transform_weather(bronze_df)

        invalid_timestamp_count = (
            silver_df
            .filter(F.col("timestamp").isNull())
            .count()
        )

        if invalid_timestamp_count:
            raise RuntimeError(
                "Weather Bronze contains "
                f"{invalid_timestamp_count} invalid timestamps."
            )

        # --------------------------------------------------
        # STEP 2: FILTER THE REQUESTED BATCH
        # --------------------------------------------------

        if manifest_paths is not None:
            # Manifest object membership is authoritative; retain late arrivals.
            batch_df = silver_df
        else:
            start_literal = batch_start.strftime("%Y-%m-%dT%H:%M:%SZ")
            end_literal = batch_end.strftime("%Y-%m-%dT%H:%M:%SZ")
            start_expr = F.to_timestamp(F.lit(start_literal), "yyyy-MM-dd'T'HH:mm:ssX")
            end_expr = F.to_timestamp(F.lit(end_literal), "yyyy-MM-dd'T'HH:mm:ssX")
            batch_df = silver_df.filter(
                (F.col("timestamp") >= start_expr)
                & (F.col("timestamp") < end_expr)
            )

        # --------------------------------------------------
        # STEP 3: VALIDATE BATCH
        # --------------------------------------------------

        invalid_count = batch_df.filter(
            F.col("timestamp").isNull()
            | F.col("latitude").isNull()
            | F.col("longitude").isNull()
            | (F.col("latitude") != EXPECTED_LATITUDE)
            | (F.col("longitude") != EXPECTED_LONGITUDE)
        ).count()

        if invalid_count:
            raise RuntimeError(
                f"Invalid Weather rows: {invalid_count}"
            )

        duplicate_keys = (
            batch_df
            .groupBy(
                "timestamp",
                "latitude",
                "longitude",
            )
            .count()
            .filter(F.col("count") > 1)
        )

        if duplicate_keys.limit(1).count():
            raise RuntimeError(
                "Duplicate Weather keys in batch."
            )

        batch_count = batch_df.count()

        if manifest_paths is not None:
            print("Manifest batch ID:", args.batch_id)
            print("Manifest objects:", len(manifest_paths))
        else:
            print("Batch start UTC:", batch_start.isoformat())
            print("Batch end UTC:", batch_end.isoformat())
        print("Batch rows:", batch_count)

        # --------------------------------------------------
        # MODE: DRY-RUN
        # --------------------------------------------------

        if args.mode == "dry-run":
            print(
                "DRY-RUN PASS: No Iceberg writes."
            )
            return

        # --------------------------------------------------
        # MODE: STAGE-TEST
        # --------------------------------------------------

        if args.mode == "stage-test":
            batch_df.createOrReplaceTempView(
                STAGE_VIEW
            )

            test_stage_df = spark.table(
                STAGE_VIEW
            )

            stage_count = test_stage_df.count()

            if stage_count != batch_count:
                raise RuntimeError(
                    "Staging row count mismatch: "
                    f"batch={batch_count}, "
                    f"stage={stage_count}"
                )

            print("Stage view:", STAGE_VIEW)
            print("Stage rows:", stage_count)
            print("Stage schema:")
            test_stage_df.printSchema()

            print(
                "STAGE-TEST PASS: No Iceberg writes."
            )
            return

        # --------------------------------------------------
        # MODE: MERGE-TEST
        # --------------------------------------------------

        if args.mode != "merge-test":
            raise RuntimeError(
                "Unsupported mode."
            )

        if batch_count == 0:
            raise RuntimeError(
                "Refusing MERGE with empty batch."
            )

        # Generate one stable processing timestamp.
        merge_df = batch_df.withColumn(
            "silver_processed_at",
            F.current_timestamp(),
        )

        # Materialize the source to remove nondeterministic
        # expressions from the MERGE logical plan.
        stage_df = merge_df.localCheckpoint(
            eager=True
        )

        stage_count = stage_df.count()

        if stage_count != batch_count:
            raise RuntimeError(
                "MERGE staging count mismatch: "
                f"{stage_count} != {batch_count}"
            )

        stage_df.createOrReplaceTempView(
            STAGE_VIEW
        )

        # --------------------------------------------------
        # STEP 4: VALIDATE TEST TARGET
        # --------------------------------------------------

        target_df = spark.table(
            target_table
        )

        expected_columns = set(
            merge_df.columns
        )

        if set(target_df.columns) != expected_columns:
            raise RuntimeError(
                "Test table schema mismatch: "
                f"target={target_df.columns}, "
                f"source={merge_df.columns}"
            )

        if test_merge_guard_active:
            enforce_test_merge_guard(
                spark,
                target_table=target_table,
                target_df=target_df,
                stage_df=stage_df,
                expected_snapshot_id=args.expected_test_snapshot_id,
                scenario=args.test_merge_scenario,
            )

        print("MERGE target:", target_table)
        print("MERGE source rows:", stage_count)
        print(
            "Spark timezone:",
            spark.conf.get(
                "spark.sql.session.timeZone"
            ),
        )

        # --------------------------------------------------
        # STEP 5: CHECK FOR NEW OR CHANGED ROWS
        # --------------------------------------------------

        changes_df = spark.sql(f"""
            SELECT
                source.timestamp
            FROM {STAGE_VIEW} AS source
            LEFT JOIN {target_table} AS target
                ON target.timestamp = source.timestamp
                AND target.latitude = source.latitude
                AND target.longitude = source.longitude
            WHERE
                target.timestamp IS NULL

                OR NOT (
                    target.temperature_c
                    <=> source.temperature_c
                )

                OR NOT (
                    target.humidity_pct
                    <=> source.humidity_pct
                )

                OR NOT (
                    target.pressure_hpa
                    <=> source.pressure_hpa
                )

                OR NOT (
                    target.wind_speed
                    <=> source.wind_speed
                )

                OR NOT (
                    target.wind_direction
                    <=> source.wind_direction
                )

                OR NOT (
                    target.quality_flag
                    <=> source.quality_flag
                )


        """)

        has_changes = (
            changes_df.limit(1).count() > 0
        )

        if args.test_merge_scenario == "no_op":
            if has_changes:
                raise RuntimeError(
                    "A2 NO_OP requires no changed measurement values; "
                    "refusing MERGE."
                )
            print(
                "A2 NO_OP PASS: No changes detected. MERGE skipped."
            )
            return

        # --------------------------------------------------
        # STEP 6: SKIP MERGE IF NOTHING CHANGED
        # --------------------------------------------------

        if not has_changes:
            print(
                "NO CHANGES: Skipping MERGE."
            )
            print(
                "MERGE-TEST PASS: "
                "No Iceberg write required."
            )
            return

        if test_merge_guard_active:
            # Re-check at the latest possible point before the write. This is
            # still a TOCTOU guard and does not provide a transaction lock.
            enforce_test_merge_guard(
                spark,
                target_table=target_table,
                target_df=target_df,
                stage_df=stage_df,
                expected_snapshot_id=args.expected_test_snapshot_id,
                scenario=args.test_merge_scenario,
            )

        # --------------------------------------------------
        # STEP 7: MERGE ONLY WHEN CHANGES EXIST
        # --------------------------------------------------

        print(
            "CHANGES DETECTED: Executing MERGE."
        )

        merge_insert_clause = ""
        if not (
            test_merge_guard_active
            and args.test_merge_scenario == "update"
        ):
            merge_insert_clause = """
            WHEN NOT MATCHED THEN INSERT (
                timestamp,
                temperature_c,
                humidity_pct,
                pressure_hpa,
                wind_speed,
                wind_direction,
                latitude,
                longitude,
                quality_flag,
                source,
                source_file,
                silver_processed_at
            )

            VALUES (
                source.timestamp,
                source.temperature_c,
                source.humidity_pct,
                source.pressure_hpa,
                source.wind_speed,
                source.wind_direction,
                source.latitude,
                source.longitude,
                source.quality_flag,
                source.source,
                source.source_file,
                source.silver_processed_at
            )
            """

        spark.sql(f"""
            MERGE INTO {target_table} AS target
            USING {STAGE_VIEW} AS source

            ON target.timestamp = source.timestamp
               AND target.latitude = source.latitude
               AND target.longitude = source.longitude

            WHEN MATCHED AND (
                NOT (
                    target.temperature_c
                    <=> source.temperature_c
                )

                OR NOT (
                    target.humidity_pct
                    <=> source.humidity_pct
                )

                OR NOT (
                    target.pressure_hpa
                    <=> source.pressure_hpa
                )

                OR NOT (
                    target.wind_speed
                    <=> source.wind_speed
                )

                OR NOT (
                    target.wind_direction
                    <=> source.wind_direction
                )

                OR NOT (
                    target.quality_flag
                    <=> source.quality_flag
                )



            ) THEN UPDATE SET
                temperature_c = source.temperature_c,
                humidity_pct = source.humidity_pct,
                pressure_hpa = source.pressure_hpa,
                wind_speed = source.wind_speed,
                wind_direction = source.wind_direction,
                quality_flag = source.quality_flag,
                source = source.source,
                source_file = source.source_file,
                silver_processed_at = source.silver_processed_at

            {merge_insert_clause}
        """)

        print(
            "MERGE-TEST PASS: "
            "Changes merged successfully."
        )

    finally:
        if stage_df is not None:
            stage_df.unpersist()

        if spark is not None:
            stop_spark(spark)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"WEATHER_INCREMENTAL_CLI_FAILED: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
