"""Silver Batch Runner V1 — read-only execution planner."""

import argparse
import json

from ingestion.batch.batch_manifest import (
    SOURCES,
    load_batch_manifest,
)

CLI_MODULES = {
    "weather": "transformation.silver.weather_incremental",
    "rainfall": "transformation.silver.rainfall_incremental_cli",
    "river_discharge": "transformation.silver.river_discharge_incremental_cli",
    "water_level": "transformation.silver.water_level_incremental",
    "tide": "transformation.silver.tide_incremental_cli",
}

REQUIRES_TEST_ADAPTER = {"weather", "water_level"}


def build_plan(batch_id):
    manifest = load_batch_manifest(batch_id)

    plan = {
        "batch_id": batch_id,
        "mode": "plan-only",
        "sources": {},
        "total_objects": 0,
    }

    for source in SOURCES:
        records = manifest[source]

        objects = [
            record["object_path"]
            for record in records
        ]

        plan["sources"][source] = {
            "cli_module": CLI_MODULES[source],
            "object_count": len(objects),
            "objects": objects,
            "requires_test_adapter": (
                source in REQUIRES_TEST_ADAPTER
            ),
        }

        plan["total_objects"] += len(objects)

    if plan["total_objects"] == 0:
        raise ValueError("Cannot plan an empty batch")

    return plan



def build_execution_plan(batch_id):
    """Build a read-only, fail-closed per-object execution plan."""
    plan = build_plan(batch_id)
    tasks = []

    for source in SOURCES:
        item = plan["sources"][source]

        for index, object_path in enumerate(item["objects"], start=1):
            if not object_path.startswith(f"bronze/{source}/"):
                raise ValueError(
                    f"Invalid Bronze source path: {object_path}"
                )

            input_path = f"s3a://flood-lakehouse/{object_path}"

            status = (
                "BLOCKED_TEST_PREFIX"
                if source in REQUIRES_TEST_ADAPTER
                else "PLAN_READY"
            )

            tasks.append({
                "source": source,
                "sequence": index,
                "object_path": object_path,
                "input_path": input_path,
                "cli_module": CLI_MODULES[source],
                "status": status,
            })

    if len(tasks) != plan["total_objects"]:
        raise RuntimeError("Execution plan object count mismatch")

    return {
        "batch_id": batch_id,
        "mode": "plan-only",
        "total_tasks": len(tasks),
        "tasks": tasks,
    }



def build_cli_command_plan(batch_id):
    """Build CLI commands without executing them."""
    execution_plan = build_execution_plan(batch_id)
    commands = []
    blocked = []

    supported_sources = {
        "rainfall",
        "river_discharge",
        "tide",
    }

    for task in execution_plan["tasks"]:
        source = task["source"]

        if task["status"] == "BLOCKED_TEST_PREFIX":
            blocked.append({
                "source": source,
                "object_path": task["object_path"],
                "reason": "BLOCKED_TEST_PREFIX",
            })
            continue

        if task["status"] != "PLAN_READY":
            raise RuntimeError(
                f"Unexpected task status: {task['status']}"
            )

        if source not in supported_sources:
            raise RuntimeError(
                f"Unsupported CLI source: {source}"
            )

        command = [
            "python",
            "-m",
            CLI_MODULES[source],
            "--input-path",
            task["input_path"],
        ]

        commands.append({
            "source": source,
            "object_path": task["object_path"],
            "command": command,
            "status": "COMMAND_PLAN_ONLY",
        })

    if len(commands) + len(blocked) != execution_plan["total_tasks"]:
        raise RuntimeError("CLI command count mismatch")

    return {
        "batch_id": batch_id,
        "mode": "plan-only",
        "total_tasks": execution_plan["total_tasks"],
        "command_count": len(commands),
        "blocked_count": len(blocked),
        "commands": commands,
        "blocked": blocked,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-id",
        required=True,
    )

    args = parser.parse_args()

    plan = build_plan(args.batch_id)

    print("SILVER_BATCH_EXECUTION_PLAN:")
    print(json.dumps(plan, indent=2))

    print("SILVER_BATCH_RUNNER_V1: PLAN_ONLY")
    print("NO SPARK EXECUTION")
    print("NO ICEBERG WRITES")


if __name__ == "__main__":
    main()
