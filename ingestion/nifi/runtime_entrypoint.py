"""Private-stdin production CLI bridge; executed once in each fresh process."""
from __future__ import annotations

import contextlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import shlex
import sys
import urllib.request

PREFIX = "NIFI_PIPELINE_RESULT="
ROOT = Path(__file__).resolve().parents[2]
REDACTION = "(?i)secret|password|token|access[._-]?key|credential|authorization"
SPARK_CONF = {"spark.driver.memory": "1g", "spark.executor.memory": "1g",
              "spark.executor.cores": "1", "spark.cores.max": "1", "spark.dynamicAllocation.enabled": "false",
              "spark.driver.host": "airflow-scheduler", "spark.driver.bindAddress": "0.0.0.0",
              "spark.driver.port": "0", "spark.blockManager.port": "0",
              "spark.pyspark.python": "/usr/local/bin/python3", "spark.pyspark.driver.python": "/usr/local/bin/python3",
              "spark.redaction.regex": REDACTION, "spark.ui.enabled": "false", "spark.eventLog.enabled": "false"}
RUNTIME_VERSIONS = {
    "apache-airflow": "3.1.5",
    "apache-airflow-providers-apache-spark": "5.4.0",
    "pyspark": "4.1.1",
    "boto3": "1.41.5",
    "botocore": "1.41.5",
}
CHILD_PYTHON = "/home/airflow/.local/bin/python"
CHILD_PYTHON_PREFIX = "/home/airflow/.local"
RUNTIME_ERROR_MARKERS = frozenset({
    "UID_OR_PYTHON",
    "RUNTIME_VERSION",
    "VM_OR_CGROUP_HEADROOM",
    "SPARK_RESOURCE_GATE",
    "MASTER_RESPONSE_LIMIT",
})


def safe_runtime_error_code(exc):
    if type(exc) is RuntimeError and len(exc.args) == 1:
        marker = exc.args[0]
        if type(marker) is str and marker in RUNTIME_ERROR_MARKERS:
            return marker
    return "RUNTIME_BLOCKED"


class Capture(io.StringIO):
    def write(self, value):
        if self.tell() + len(value) > 262144:
            raise RuntimeError("REPORT_LIMIT")
        return super().write(value)


class MissingPinnedDistribution(Exception):
    def __init__(self, distribution):
        self.distribution = distribution


def environment(payload):
    action = payload["action"]
    stage = "gold" if action == "gold" else "silver"
    credentials = payload.get("credentials")
    # Never inherit generic/admin credentials or a previous stage's scope.
    for key in list(os.environ):
        if key.startswith(("NIFI_SILVER_", "NIFI_GOLD_", "MINIO_", "AWS_")) or key in {"PYSPARK_SUBMIT_ARGS", "SPARK_SUBMIT_OPTS"}:
            os.environ.pop(key, None)
    os.environ.update(SPARK_MODE="docker", MINIO_BUCKET="flood-lakehouse", MINIO_ENDPOINT="minio:9000",
                      MINIO_SECURE="false", HIVE_METASTORE_URI="thrift://hive-metastore:9083",
                      ICEBERG_CATALOG="lakehouse", ICEBERG_WAREHOUSE="s3a://flood-lakehouse/warehouse",
                      TZ="UTC", PYTHON_DOTENV_DISABLED="1", PYSPARK_PYTHON="/usr/local/bin/python3",
                      PYSPARK_DRIVER_PYTHON="/usr/local/bin/python3")
    if action in {"select", "silver", "gold"}:
        if not (type(credentials) is dict and credentials.get("account") == "nifi-" + stage
                and type(credentials.get("secret")) is str and bool(credentials["secret"].strip())):
            raise ValueError("SCOPED_CREDENTIALS_REQUIRED")
        prefix = "NIFI_" + stage.upper()
        os.environ.update({prefix + "_READ_CREDENTIALS_REVIEWED": "true", prefix + "_APPLY_PERMISSIONS_REVIEWED": "true",
                           prefix + "_MINIO_ACCESS_KEY": credentials["account"], prefix + "_MINIO_SECRET_KEY": credentials["secret"],
                           "MINIO_ACCESS_KEY": credentials["account"], "MINIO_SECRET_KEY": credentials["secret"],
                           "NIFI_DYNAMIC_LEGACY_BASELINE_REVIEWED": "true"})
    args = ["--master", "spark://spark-master:7077"]
    for key, value in SPARK_CONF.items():
        args += ["--conf", key + "=" + value]
    os.environ["PYSPARK_SUBMIT_ARGS"] = shlex.join(args + ["pyspark-shell"])
    import time
    time.tzset()


def resource_gate():
    # Docker VM/container budget, never described as Windows host free RAM.
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    cgroup = Path("/sys/fs/cgroup")
    maximum = cgroup / "memory.max"
    if maximum.exists() and maximum.read_text().strip() != "max":
        available = min(available, int(maximum.read_text()) - int((cgroup / "memory.current").read_text()))
    if available < 2 * 1024 ** 3:
        raise RuntimeError("VM_OR_CGROUP_HEADROOM")
    with urllib.request.urlopen("http://spark-master:8080/json/", timeout=5) as response:
        raw = response.read(262145)
    if len(raw) > 262144:
        raise RuntimeError("MASTER_RESPONSE_LIMIT")
    master = json.loads(raw)
    if not (master.get("status") == "ALIVE" and master.get("activeapps") == [] and any(
            w.get("state") == "ALIVE" and w.get("memoryfree", 0) >= 1024 and w.get("coresfree", 0) >= 1
            for w in master.get("workers", []))):
        raise RuntimeError("SPARK_RESOURCE_GATE")


def preflight():
    import pwd
    if not (sys.version_info[:2] == (3, 12) and os.geteuid() == 50000 and os.getegid() == 0
            and pwd.getpwuid(50000).pw_uid == 50000):
        raise RuntimeError("UID_OR_PYTHON")
    for name, version in RUNTIME_VERSIONS.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            distribution = getattr(exc, "name", None)
            if type(distribution) is str and distribution in RUNTIME_VERSIONS:
                raise MissingPinnedDistribution(distribution) from None
            raise
        if actual != version:
            raise RuntimeError("RUNTIME_VERSION")
    resource_gate()


def dispatch(payload):
    from ingestion.nifi import orchestration as O
    from ingestion.nifi import processing_contract as C
    action = payload["action"]
    C.require(action in {"preflight", "select", "silver", "gold", "complete", "final"}, "STATE")
    preflight() if action == "preflight" else None
    store = C.StateStore()
    config = C.load_config(str(C.CONFIG))
    if action == "preflight":
        return {"outcome": "PREFLIGHT_PASS"}, 0
    if action == "select":
        resource_gate()
        credentials = C.authorize("silver", "apply", True, os.environ)
        return O.select_or_discover(store, config, C.s3_client(credentials)), 0
    if action == "complete":
        return O.complete(store, config, payload["selection"]), 0
    if action == "final":
        return O.final_status(store, config, payload["picked"], payload["upstream"]), 0
    selected = payload["selection"]
    eligible = O.stage_eligibility(store, config, selected, action)
    if eligible != "EXECUTE":
        return {"outcome": eligible, "selection": selected}, 0
    resource_gate()
    if action == "silver":
        from transformation.silver import nifi_open_meteo_dynamic_to_silver as module
    else:
        from transformation.gold import nifi_open_meteo_dynamic_to_gold as module
    args = ["--mode", "apply", "--config", str(C.CONFIG), "--batch-id", selected["batch_id"],
            "--attempt-id", selected["attempt_id"], "--execute-approved-apply"]
    capture = Capture()
    with contextlib.redirect_stdout(capture):
        code = module.main(args)  # Owns exactly one start_spark/finally-stop lifecycle.
    reports = []
    for line in capture.getvalue().splitlines():
        try:
            value = json.loads(line)
        except (ValueError, TypeError):
            continue
        if type(value) is dict and value.get("stage") == action:
            reports.append(value)
    C.require(len(reports) == 1, "VERIFY")
    report = reports[0]
    if code != 0 or report.get("status") != "VERIFIED":
        # Production error fields contain no exception messages or SparkConf.
        error = report.get("error", {})
        outcomes = {k: t.get("commit_outcome") for k, t in report.get("tables", {}).items() if k in C.TABLES}
        return {"outcome": "BLOCKED", "production_status": report.get("status"),
                "commit_outcome_unknown": report.get("status") == "UNKNOWN" or any(
                    v in {"UNKNOWN", "COMMITTED_UNVERIFIED"} for v in outcomes.values()),
                "commit_outcomes": outcomes,
                "error": {k: error.get(k) for k in ("code", "exception_type", "field", "phase", "adapter_frames")}}, code or 1
    return O.verify_stage(store, config, selected, action), 0


def main():
    payload = None
    stage = "INPUT"
    try:
        raw = sys.stdin.buffer.read(65537)
        if len(raw) > 65536:
            raise ValueError("STDIN_LIMIT")
        payload = json.loads(raw)
        if type(payload) is not dict:
            raise ValueError("STDIN_SHAPE")
        stage = "ENVIRONMENT"
        environment(payload)  # Before common.py or any production Spark imports.
        stage = "PREFLIGHT_DISPATCH" if payload.get("action") == "preflight" else "DISPATCH"
        with contextlib.redirect_stdout(Capture()), contextlib.redirect_stderr(Capture()):
            result, code = dispatch(payload)
    except Exception as exc:
        # No str(exc), response bodies, credentials, raw Java messages or locals.
        from ingestion.nifi import processing_contract as C
        if isinstance(exc, MissingPinnedDistribution):
            error = {"exception_type": "PackageNotFoundError", "code": "PACKAGE_NOT_FOUND",
                     "distribution": exc.distribution,
                     "python_executable_match": sys.executable == CHILD_PYTHON,
                     "python_prefix_match": sys.prefix == CHILD_PYTHON_PREFIX}
        else:
            error = {"exception_type": type(exc).__name__,
                     "code": exc.code if isinstance(exc, C.ContractError) else safe_runtime_error_code(exc)}
        result = {"outcome": "BLOCKED", "error": error,
                  "stage": stage,
                  "commit_outcome_unknown": type(payload) is dict and payload.get("action") in {"silver", "gold", "complete"},
                  "action": "STOP_NO_RETRY"}
        code = 1
    encoded = json.dumps(result, separators=(",", ":"))
    credentials = payload.get("credentials") if type(payload) is dict else None
    secret = credentials.get("secret") if type(credentials) is dict else None
    if secret and secret in encoded:
        encoded = '{"outcome":"BLOCKED","error":{"code":"REDACTION_BLOCKED"}}'
        code = 1
    print(PREFIX + encoded)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
