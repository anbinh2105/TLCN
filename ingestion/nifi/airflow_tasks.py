"""Task-time Airflow adapter. Imports neither Airflow nor secrets at DAG parse."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "NIFI_PIPELINE_RESULT="
POOL = "nifi_spark_serial"
CHILD_PYTHON = "/home/airflow/.local/bin/python"
CHILD_PYTHON_PREFIX = "/home/airflow/.local"


class RuntimeBlocked(RuntimeError):
    def __init__(self, code, report=None):
        super().__init__(code)
        self.report = report


_SAFE_LOG_ACTIONS = {"preflight", "select", "silver", "gold", "complete", "final"}
_SAFE_LOG_STAGES = {"INPUT", "ENVIRONMENT", "PREFLIGHT_DISPATCH", "DISPATCH", "silver", "gold"}
_SAFE_LOG_OUTCOMES = {"BLOCKED", "PREFLIGHT_PASS", "READY", "SILVER_VERIFIED", "GOLD_VERIFIED",
                      "EMPTY", "WAIT", "COMPLETED", "SKIPPED_VERIFIED", "SKIPPED_COMPLETED"}
_SAFE_LOG_CODES = {
    "UID_OR_PYTHON", "RUNTIME_VERSION", "VM_OR_CGROUP_HEADROOM", "SPARK_RESOURCE_GATE",
    "MASTER_RESPONSE_LIMIT", "PACKAGE_NOT_FOUND", "RUNTIME_BLOCKED", "BLOCKED", "DEFERRED", "CONFLICT", "UNKNOWN",
    "CONFIG", "IDENTITY", "MANIFEST", "RECEIPT", "STATE", "LIMIT", "JSON", "SCHEMA",
    "QUALITY", "TIME", "AUTH", "TARGET", "DRIFT", "VERIFY", "REDACTION_BLOCKED",
}
_SAFE_LOG_DISTRIBUTIONS = {
    "apache-airflow", "apache-airflow-providers-apache-spark", "pyspark", "boto3", "botocore",
}
_SAFE_LOG_TOKEN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")


def _blocked_child_diagnostic(action, report):
    report = report if type(report) is dict else {}
    error = report.get("error") if type(report.get("error")) is dict else {}
    phase = error.get("phase")
    stage = report.get("stage")
    outcome = report.get("outcome")
    safe_code = error.get("code")
    return {
        "action": action if type(action) is str and action in _SAFE_LOG_ACTIONS else "unknown",
        "stage": stage if type(stage) is str and stage in _SAFE_LOG_STAGES else "UNCLASSIFIED",
        "phase": phase if type(phase) is str and _SAFE_LOG_TOKEN.fullmatch(phase) else None,
        "native_exit": report.get("native_exit") if type(report.get("native_exit")) is int else None,
        "outcome": outcome if type(outcome) is str and outcome in _SAFE_LOG_OUTCOMES else "UNCLASSIFIED",
        "exception_type": error.get("exception_type") if type(error.get("exception_type")) is str
        and _SAFE_LOG_TOKEN.fullmatch(error["exception_type"]) else "UNCLASSIFIED",
        "safe_code": safe_code if type(safe_code) is str and safe_code in _SAFE_LOG_CODES else "UNCLASSIFIED",
        "distribution": error.get("distribution") if type(error.get("distribution")) is str
        and error["distribution"] in _SAFE_LOG_DISTRIBUTIONS else None,
        "parent_executable": "MATCH" if sys.executable == CHILD_PYTHON else "MISMATCH",
        "parent_prefix": "MATCH" if sys.prefix == CHILD_PYTHON_PREFIX else "MISMATCH",
        "child_executable": "MATCH" if error.get("python_executable_match") is True else "MISMATCH",
        "child_prefix": "MATCH" if error.get("python_prefix_match") is True else "MISMATCH",
    }


def credentials_for(action):
    if action not in {"select", "silver", "gold"}:
        return None
    from airflow.sdk import Connection
    stage = "gold" if action == "gold" else "silver"
    try:
        connection = Connection.get("nifi_" + stage)
    except Exception:
        raise RuntimeBlocked("CONNECTION_UNAVAILABLE") from None
    if connection.login != "nifi-" + stage or not connection.password:
        raise RuntimeBlocked("SCOPED_CONNECTION_REQUIRED")
    return {"account": connection.login, "secret": connection.password}


def isolated_environment():
    # An allowlist prevents leaking Airflow DB/JWT/Fernet and generic cloud secrets
    # into the driver or its JVM/executor descendants.
    allowed = {"PATH", "JAVA_HOME", "SPARK_HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH"}
    env = {k: v for k, v in os.environ.items() if k in allowed}
    env.update(HOME="/tmp", TMPDIR="/tmp", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(ROOT) + ":/opt/spark/python:/opt/spark/python/lib/py4j-0.10.9.9-src.zip",
               SPARK_LOCAL_DIRS="/tmp", JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=2")
    return env


def terminate_owned(process):
    # start_new_session gives this child its own process group. Never kill by
    # application-name matching, container name, or a pre-existing Spark app ID.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    if process.poll() is None:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def run_child(payload, timeout=1200, popen=subprocess.Popen):
    if os.name != "posix":
        raise RuntimeBlocked("LINUX_RUNTIME_REQUIRED")
    if not (os.path.isfile(CHILD_PYTHON) and os.access(CHILD_PYTHON, os.X_OK)):
        raise RuntimeBlocked("CHILD_PYTHON_UNAVAILABLE")
    wire = bytearray(json.dumps(payload, separators=(",", ":")).encode())
    if len(wire) > 65536:
        raise RuntimeBlocked("STDIN_LIMIT")
    stdout = bytearray()
    overflow = threading.Event()

    def drain(stream, keep):
        size = 0
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                size += len(chunk)
                if size > (262144 if keep else 1048576):
                    overflow.set()
                elif keep:
                    stdout.extend(chunk)
        except Exception:
            overflow.set()  # Never let a reader thread print a raw exception.

    process = None
    threads = []
    try:
        process = popen([CHILD_PYTHON, "-B", "-m", "ingestion.nifi.runtime_entrypoint"],
                        cwd=str(ROOT), env=isolated_environment(), stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        for stream, keep in ((process.stdout, True), (process.stderr, False)):
            thread = threading.Thread(target=drain, args=(stream, keep), daemon=True)
            thread.start()
            threads.append(thread)
        process.stdin.write(wire)
        process.stdin.close()
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            if overflow.is_set() or time.monotonic() >= deadline:
                raise RuntimeBlocked("TIMEOUT_OR_OUTPUT_LIMIT_STOP_REVIEW_DURABLE_STATE")
            time.sleep(0.1)
        for thread in threads:
            thread.join(timeout=5)
        if overflow.is_set() or any(t.is_alive() for t in threads):
            raise RuntimeBlocked("OUTPUT_LIMIT_OR_PIPE_NOT_CLOSED")
        lines = [line[len(PREFIX):] for line in stdout.decode("utf-8", errors="strict").splitlines()
                 if line.startswith(PREFIX)]
        if len(lines) != 1:
            raise RuntimeBlocked("RESULT_UNAVAILABLE_STOP_REVIEW_DURABLE_STATE")
        report = json.loads(lines[0])
        if type(report) is not dict:
            raise RuntimeBlocked("RESULT_SHAPE")
        secret = (payload.get("credentials") or {}).get("secret")
        if secret and secret in json.dumps(report):
            raise RuntimeBlocked("REDACTION_BLOCKED")
        report["native_exit"] = process.returncode
        if process.returncode != 0 or report.get("outcome") == "BLOCKED":
            diagnostic = _blocked_child_diagnostic(payload.get("action"), report)
            logging.getLogger("airflow.task").error(
                "NIFI_CHILD_RUNTIME_BLOCKED %s", json.dumps(diagnostic, separators=(",", ":")))
            raise RuntimeBlocked("PRODUCTION_RUNTIME_BLOCKED", report)
        expected = {"preflight": {"PREFLIGHT_PASS"}, "select": {"READY", "SILVER_VERIFIED", "GOLD_VERIFIED", "EMPTY", "WAIT"},
                    "silver": {"SILVER_VERIFIED", "SKIPPED_VERIFIED", "SKIPPED_COMPLETED"},
                    "gold": {"GOLD_VERIFIED", "SKIPPED_VERIFIED", "SKIPPED_COMPLETED"},
                    "complete": {"COMPLETED", "SKIPPED_COMPLETED"}, "final": {"COMPLETED", "EMPTY", "WAIT"}}
        if report.get("outcome") not in expected.get(payload["action"], set()):
            raise RuntimeBlocked("RESULT_OUTCOME")
        return report
    except RuntimeBlocked:
        raise
    except Exception:
        raise RuntimeBlocked("CHILD_IO_OR_REPORT_BLOCKED") from None
    finally:
        for i in range(len(wire)):
            wire[i] = 0
        if process is not None:
            try:
                terminate_owned(process)
            except Exception:
                raise RuntimeBlocked("OWNED_PROCESS_CLEANUP_UNVERIFIED") from None
            finally:
                for stream in (process.stdin, process.stdout, process.stderr):
                    if not stream.closed:
                        stream.close()
                for thread in threads:
                    thread.join(timeout=5)


def invoke(action, **fields):
    payload = {"action": action, **fields}
    credential = credentials_for(action)
    if credential is not None:
        payload["credentials"] = credential
    try:
        return run_child(payload, timeout=1200 if action in {"silver", "gold"} else 180)
    finally:
        if credential is not None:
            credential.clear()
        payload.clear()


def route(picked):
    return {"READY": "silver_apply", "SILVER_VERIFIED": "gold_apply",
            "GOLD_VERIFIED": "complete_batch", "EMPTY": "no_input", "WAIT": "no_input"}[picked["outcome"]]


def finish(picked):
    from airflow.sdk import get_current_context
    context = get_current_context()
    ids = ("preflight", "select_or_discover", "route_batch", "silver_apply", "gold_apply", "complete_batch", "no_input")
    # Airflow 3 task SDK obtains these through the execution API, not direct DB access.
    value = context["ti"].get_task_states(
        dag_id=context["dag"].dag_id, task_ids=list(ids), run_ids=[context["run_id"]])
    # A missing state must fail closed. SDK returns {run_id: {task_id: state}}.
    states = {task_id: value.get(context["run_id"], {}).get(task_id, "unknown") for task_id in ids}
    return invoke("final", picked=picked, upstream=states)
