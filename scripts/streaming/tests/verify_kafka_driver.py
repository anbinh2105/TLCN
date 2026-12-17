"""S3.6 Spark dependency verification helper; inert until an explicit mode runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DRIVER_MASTER = "local[1]"
DISTRIBUTED_MASTER = "spark://spark-master:7077"
EXPECTED_SPARK = "4.1.1"
EXPECTED_SCALA = "2.13.17"
EXPECTED_JAVA = "21.0.9"
EXPECTED_PYTHON = "3.12.15"
EXPECTED_PYTHON_EXECUTABLE = "/usr/local/bin/python3"
HELPER_FQCN = "tlcn.streaming.tests.KafkaExecutorProbe"
KAFKA_ARTIFACTS = {
    "spark-sql-kafka-0-10_2.13-4.1.1.jar": {"sha256": "9c1ce986f548e6b1dcb0e2dfe2f253a0bc58f2232a32a0c9c6c674dd25a8570c", "size": 491694},
    "spark-token-provider-kafka-0-10_2.13-4.1.1.jar": {"sha256": "e510adc37b03d01d0a190d0dab472b5538e05eaa77454f7e9477156d7a6820ae", "size": 66579},
    "kafka-clients-3.9.1.jar": {"sha256": "7568b998572d256f0b7bc0afdc1b7a2588b8b08415c62ce314c864a6851ae9d9", "size": 9215194},
    "commons-pool2-2.12.1.jar": {"sha256": "5273c8bc8c0dca2211175c0d27efbd7228efae99689aac001a8e1ef8e872e9ef", "size": 152289},
}
EXPECTED_CLASSES = [
    ("org.apache.spark.sql.kafka010.KafkaSourceProvider", "spark-sql-kafka-0-10_2.13-4.1.1.jar"),
    ("org.apache.kafka.clients.consumer.KafkaConsumer", "kafka-clients-3.9.1.jar"),
    ("org.apache.spark.kafka010.KafkaDelegationTokenProvider", "spark-token-provider-kafka-0-10_2.13-4.1.1.jar"),
    ("org.apache.commons.pool2.ObjectPool", "commons-pool2-2.12.1.jar"),
    ("org.apache.iceberg.spark.SparkCatalog", "org.apache.iceberg_iceberg-spark-runtime-4.1_2.13-1.12.0.jar"),
    ("org.apache.hadoop.fs.s3a.S3AFileSystem", "org.apache.hadoop_hadoop-aws-3.4.2.jar"),
    ("com.github.luben.zstd.Zstd", "zstd-jni-1.5.7-6.jar"),
    ("net.jpountz.lz4.LZ4Factory", "lz4-java-1.8.0.jar"),
    ("org.xerial.snappy.Snappy", "snappy-java-1.1.10.8.jar"),
    ("org.slf4j.LoggerFactory", "slf4j-api-2.0.17.jar"),
    ("org.apache.logging.log4j.LogManager", "log4j-api-2.24.3.jar"),
]


def emit(value: Dict[str, Any]) -> None:
    print(json.dumps(value, sort_keys=True, ensure_ascii=False))


def _diagnostic_code(exc: Exception) -> str:
    return "PYTHON_" + type(exc).__name__.upper().replace(" ", "_")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _origin(url: Any) -> Optional[Path]:
    if url is None:
        return None
    text = str(url)
    if text.startswith("jar:"):
        text = text[4:].split("!/", 1)[0]
    if text.startswith("file:"):
        from urllib.parse import unquote, urlparse
        parsed = urlparse(text)
        if parsed.netloc not in ("", "localhost") or not parsed.path:
            return None
        path = Path(unquote(parsed.path))
    elif os.path.isabs(text):
        path = Path(text)
    else:
        return None
    try:
        return path.resolve(strict=False)
    except OSError:
        return None


def _artifact_identity(path: Optional[Path], expected: str) -> Dict[str, Any]:
    pinned = expected in KAFKA_ARTIFACTS
    result = {"artifact_verification_scope": "KAFKA_PINNED" if pinned else "EXISTING_RUNTIME",
              "origin_status": "FAIL", "actual_artifact_filename": None,
              "size_status": "FAIL" if pinned else "NOT_APPLICABLE",
              "sha256_status": "FAIL" if pinned else "NOT_APPLICABLE"}
    if path is None or not path.is_file():
        return result
    result["actual_artifact_filename"] = path.name
    result["origin_status"] = "PASS" if path.name == expected else "FAIL"
    if expected in KAFKA_ARTIFACTS:
        spec = KAFKA_ARTIFACTS[expected]
        result["size_bytes"] = path.stat().st_size
        result["size_status"] = "PASS" if result["size_bytes"] == spec["size"] else "FAIL"
        result["sha256"] = _sha256(path)
        result["sha256_status"] = "PASS" if result["sha256"] == spec["sha256"] else "FAIL"
    return result


def _class_check(spark: Any, class_name: str, expected: str) -> Dict[str, Any]:
    scope = "KAFKA_PINNED" if expected in KAFKA_ARTIFACTS else "EXISTING_RUNTIME"
    result: Dict[str, Any] = {"class_name": class_name, "expected_artifact": expected, "artifact_verification_scope": scope, "loading_status": "FAIL", "origin_match_status": "UNKNOWN", "resource_urls": [], "raw_resource_count": 0, "unique_resource_count": 0, "distinct_origin_count": 0, "duplicate_resource_count": None, "duplicate_resource_status": "UNKNOWN", "resource_origin_matches_code_source": "UNKNOWN", "size_status": "FAIL" if scope == "KAFKA_PINNED" else "NOT_APPLICABLE", "sha256_status": "FAIL" if scope == "KAFKA_PINNED" else "NOT_APPLICABLE"}
    try:
        jvm = spark._jvm
        loader = jvm.java.lang.Thread.currentThread().getContextClassLoader()
        result["context_classloader"] = str(loader.getClass().getName())
        loaded = jvm.java.lang.Class.forName(class_name, False, loader)
        result["loading_status"] = "PASS"
        result["defining_classloader"] = str(loaded.getClassLoader())
        source = loaded.getProtectionDomain().getCodeSource() if loaded.getProtectionDomain() else None
        path = _origin(source.getLocation() if source else None)
        if path is None or not path.is_file():
            result["origin_match_status"] = "FAIL"
        else:
            result["code_source"] = str(path)
            identity = _artifact_identity(path, expected)
            result.update(identity)
            result["origin_match_status"] = identity["origin_status"]
        urls: List[str] = []
        origins: set[str] = set()
        enumeration = loader.getResources(class_name.replace(".", "/") + ".class")
        unresolved = 0
        try:
            while enumeration.hasMoreElements():
                value = str(enumeration.nextElement())
                urls.append(value)
                candidate = _origin(value)
                if candidate is not None and candidate.is_file():
                    origins.add(str(candidate))
                else:
                    unresolved += 1
        except Exception as exc:
            result["resource_enumeration_status"] = "FAIL"
            result["resource_enumeration_error_code"] = _diagnostic_code(exc)
            unresolved += 1
        result["resource_urls"] = sorted(set(urls))
        result["raw_resource_count"] = len(urls)
        result["unique_resource_count"] = len(set(urls))
        result["distinct_origin_count"] = len(origins)
        result["unresolved_resource_count"] = unresolved
        result["duplicate_resource_count"] = max(0, len(origins) - 1)
        result["duplicate_resource_status"] = "PASS" if len(origins) == 1 and unresolved == 0 else "FAIL"
        result["resource_origin_matches_code_source"] = "PASS" if path is not None and str(path) in origins else "FAIL"
        artifact_ok = expected not in KAFKA_ARTIFACTS or (result["size_status"] == "PASS" and result["sha256_status"] == "PASS")
        result["overall_class_status"] = "PASS" if result["loading_status"] == "PASS" and result["origin_match_status"] == "PASS" and result["duplicate_resource_status"] == "PASS" and result["resource_origin_matches_code_source"] == "PASS" and artifact_ok else "FAIL"
    except Exception as exc:
        result["exception_type"] = type(exc).__name__
        result["diagnostic_code"] = _diagnostic_code(exc)
        result["overall_class_status"] = "FAIL"
    return result


def _runtime_versions(spark: Any) -> Dict[str, Any]:
    jvm = spark._jvm
    try:
        scala = str(jvm.scala.util.Properties.versionNumberString())
    except Exception:
        scala = "UNKNOWN"
    return {"spark_version": str(spark.version), "scala_version": scala, "java_version": str(jvm.java.lang.System.getProperty("java.version")), "python_version": platform.python_version(), "python_executable": sys.executable, "spark_master": str(spark.sparkContext.master), "application_id": str(spark.sparkContext.applicationId), "driver_hostname": socket.gethostname(), "driver_pid": os.getpid()}


def _version_gate(runtime: Dict[str, Any]) -> Dict[str, Any]:
    java_version = runtime.get("java_version")
    checks = {"spark": runtime.get("spark_version") == EXPECTED_SPARK, "scala": runtime.get("scala_version") == EXPECTED_SCALA, "java": isinstance(java_version, str) and (java_version == EXPECTED_JAVA or java_version.startswith((EXPECTED_JAVA + "-", EXPECTED_JAVA + "+"))), "python": runtime.get("python_version") == EXPECTED_PYTHON, "python_executable": isinstance(runtime.get("python_executable"), str) and os.path.realpath(runtime["python_executable"]) == os.path.realpath(EXPECTED_PYTHON_EXECUTABLE)}
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}


def _provider_resolution(spark: Any, class_checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    try:
        jvm = spark._jvm
        provider = jvm.org.apache.spark.sql.execution.datasources.DataSource.lookupDataSource("kafka", spark._jsparkSession.sessionState().conf())
        resolved = str(provider.getName())
        expected = "org.apache.spark.sql.kafka010.KafkaSourceProvider"
        source = provider.getProtectionDomain().getCodeSource() if provider.getProtectionDomain() else None
        provider_path = _origin(source.getLocation() if source else None)
        identity = _artifact_identity(provider_path, "spark-sql-kafka-0-10_2.13-4.1.1.jar")
        class_check = next((item for item in class_checks if item["class_name"] == expected), None)
        same_origin = class_check is not None and provider_path is not None and provider_path == _origin(class_check.get("code_source"))
        passed = (resolved == expected and identity["origin_status"] == "PASS" and identity["size_status"] == "PASS" and identity["sha256_status"] == "PASS" and same_origin and class_check.get("overall_class_status") == "PASS")
        return {"test": "KAFKA_DATA_SOURCE_RESOLUTION", "status": "PASS" if passed else "FAIL", "resolved_provider": resolved, "expected_provider": expected, "provider_identity": identity, "provider_origin_matches_class_check": same_origin, "method": "DataSource.lookupDataSource", "api_note": "Spark internal API; version-sensitive"}
    except Exception as exc:
        return {"test": "KAFKA_DATA_SOURCE_RESOLUTION", "status": "NOT_TESTED", "method": "DataSource.lookupDataSource", "exception_type": type(exc).__name__, "diagnostic_code": _diagnostic_code(exc), "api_note": "Spark internal API; version-sensitive"}


def _common_checks(spark: Any, expected_master: str) -> Dict[str, Any]:
    runtime = _runtime_versions(spark)
    classes = [_class_check(spark, name, artifact) for name, artifact in EXPECTED_CLASSES]
    provider = _provider_resolution(spark, classes)
    version = _version_gate(runtime)
    master_ok = runtime["spark_master"] == expected_master
    classes_ok = all(item["overall_class_status"] == "PASS" for item in classes)
    return {"runtime": runtime, "runtime_version_gate": version, "class_checks": classes, "provider_resolution": provider, "master_check": "PASS" if master_ok else "FAIL", "mandatory_status": "PASS" if master_ok and version["status"] == "PASS" and classes_ok and provider["status"] == "PASS" else "FAIL"}


def _safe_master(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    if text in (DRIVER_MASTER, DISTRIBUTED_MASTER):
        return text
    return "UNEXPECTED_MASTER"


def _classic_environment_gate() -> Dict[str, Any]:
    env_remote_present = "SPARK_REMOTE" in os.environ
    env_connect_present = "SPARK_CONNECT_MODE_ENABLED" in os.environ
    env_api = os.environ.get("SPARK_API_MODE")
    rejected = (env_remote_present
                or env_connect_present
                or (env_api is not None and env_api.strip().lower() not in ("", "classic")))
    return {"status": "FAIL" if rejected else "PASS", "spark_connect_rejected": rejected}


def _classic_configuration_gate(verified_conf: Any) -> Dict[str, Any]:
    environment = _classic_environment_gate()
    api_mode = verified_conf.get("spark.api.mode", None)
    remote_present = verified_conf.contains("spark.remote")
    rejected = (environment["status"] != "PASS"
                or (api_mode is not None and str(api_mode).strip().lower() not in ("", "classic"))
                or remote_present)
    return {"status": "FAIL" if rejected else "PASS", "configuration_source": "JVM_BACKED_SPARKCONF", "spark_connect_rejected": rejected}


def _pre_context_gate(mode: str) -> Dict[str, Any]:
    from pyspark import SparkConf, SparkContext
    from pyspark.sql import SparkSession

    expected = DRIVER_MASTER if mode == "driver" else DISTRIBUTED_MASTER
    gate: Dict[str, Any] = {"mode": mode, "expected_master": expected, "configured_master": None,
                            "fresh_process_gate_status": "UNKNOWN", "launcher_gateway_port_present": False,
                            "launcher_gateway_port_valid": False, "launcher_gateway_secret_present": False,
                            "existing_gateway_connection_status": "NOT_STARTED", "gateway_process_spawned": None,
                            "jvm_handle_available": False, "jvm_backed_conf": False,
                            "spark_classic_gate_status": "NOT_STARTED", "active_spark_context_before_gate": False,
                            "active_spark_context_after_gateway_init": None, "configuration_source": "UNKNOWN",
                            "fail_closed": True, "status": "FAIL", "remote_only_status": "UNKNOWN"}

    active_context = SparkContext._active_spark_context is not None
    session = SparkSession._instantiatedSession
    existing_gateway = SparkContext._gateway is not None or SparkContext._jvm is not None
    gate["active_spark_context_before_gate"] = active_context
    gate["fresh_process_gate_status"] = "PASS" if not active_context and session is None and not existing_gateway else "FAIL"
    if gate["fresh_process_gate_status"] != "PASS":
        gate["diagnostic_code"] = "FRESH_PROCESS_STATE_UNSAFE"
        return gate

    port_value = os.environ.get("PYSPARK_GATEWAY_PORT")
    secret_present = isinstance(os.environ.get("PYSPARK_GATEWAY_SECRET"), str) and bool(os.environ.get("PYSPARK_GATEWAY_SECRET").strip())
    gate["launcher_gateway_port_present"] = isinstance(port_value, str) and bool(port_value.strip())
    gate["launcher_gateway_secret_present"] = secret_present
    try:
        port = int(port_value) if gate["launcher_gateway_port_present"] else 0
        gate["launcher_gateway_port_valid"] = 1 <= port <= 65535
    except (TypeError, ValueError):
        gate["launcher_gateway_port_valid"] = False
    if not gate["launcher_gateway_port_valid"] or not secret_present:
        gate["diagnostic_code"] = "LAUNCHER_GATEWAY_ENV_INVALID"
        return gate
    if _classic_environment_gate()["status"] != "PASS":
        gate["diagnostic_code"] = "SPARK_CONNECT_ENVIRONMENT_REJECTED"
        return gate
    try:
        from pyspark.sql.utils import is_remote_only
        remote_only = bool(is_remote_only())
        gate["remote_only_status"] = "FAIL" if remote_only else "PASS"
        if remote_only:
            gate["diagnostic_code"] = "SPARK_REMOTE_ONLY_REJECTED"
            return gate
    except Exception as exc:
        gate["diagnostic_code"] = "REMOTE_ONLY_CHECK_UNAVAILABLE"
        gate["remote_only_status"] = "UNKNOWN"
        return gate

    try:
        SparkContext._ensure_initialized()
    except Exception as exc:
        gate["existing_gateway_connection_status"] = "FAIL"
        gate["diagnostic_code"] = _diagnostic_code(exc)
        return gate

    gateway = SparkContext._gateway
    jvm = SparkContext._jvm
    proc = getattr(gateway, "proc", "UNKNOWN") if gateway is not None else "UNKNOWN"
    gate["gateway_process_spawned"] = proc is not None and proc != "UNKNOWN"
    gate["jvm_handle_available"] = jvm is not None
    gate["active_spark_context_after_gateway_init"] = SparkContext._active_spark_context is not None
    gate["existing_gateway_connection_status"] = "PASS" if gateway is not None and jvm is not None and proc is None else "FAIL"
    if gate["existing_gateway_connection_status"] != "PASS" or gate["active_spark_context_after_gateway_init"]:
        gate["diagnostic_code"] = "EXISTING_GATEWAY_SAFETY_FAILED"
        return gate

    try:
        verified_conf = SparkConf(loadDefaults=True, _jvm=jvm)
        gate["jvm_backed_conf"] = getattr(verified_conf, "_jconf", None) is not None
        gate["configuration_source"] = "EXISTING_LAUNCHER_JVM_SPARKCONF"
        if not gate["jvm_backed_conf"]:
            gate["diagnostic_code"] = "NON_JVM_BACKED_SPARKCONF"
            return gate
        configured = verified_conf.get("spark.master", None)
        gate["configured_master"] = _safe_master(configured)
        if configured != expected:
            gate["diagnostic_code"] = "EFFECTIVE_MASTER_MISMATCH"
            return gate
        classic = _classic_configuration_gate(verified_conf)
        gate["spark_classic_gate_status"] = classic["status"]
        if classic["status"] != "PASS":
            gate["diagnostic_code"] = "SPARK_CONNECT_CONFIGURATION_REJECTED"
            return gate
        gate["verified_conf"] = verified_conf
        gate["fail_closed"] = False
        gate["status"] = "PASS"
        return gate
    except Exception as exc:
        gate["diagnostic_code"] = _diagnostic_code(exc)
        return gate


def _build_spark(verified_conf: Any):
    from pyspark.sql import SparkSession
    return (SparkSession.builder.config(conf=verified_conf)
            .config("spark.api.mode", "classic")
            .appName("tlcn-s36-kafka-verification").getOrCreate())


def _session_classic_check(spark: Any) -> bool:
    try:
        api_mode = spark.conf.get("spark.api.mode", None)
        remote = spark.conf.get("spark.remote", None)
        actual_type = type(spark).__name__
        context = spark.sparkContext
        classic_lifecycle = context is not None and getattr(context, "_jsc", None) is not None
    except Exception:
        return False
    return (actual_type == "SparkSession"
            and api_mode is not None
            and str(api_mode).strip().lower() == "classic"
            and remote is None
            and classic_lifecycle)


def _public_gate_evidence(gate: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in gate.items() if key != "verified_conf"}


def _run_driver(spark: Any) -> Dict[str, Any]:
    common = _common_checks(spark, DRIVER_MASTER)
    return {"mode": "driver", "overall_status": common["mandatory_status"], **common, "EXECUTOR_CLASS_LOADING": "NOT_TESTED", "DISTRIBUTED_PYSPARK": "NOT_TESTED", "KAFKA_INTEGRATION": "NOT_TESTED", "NATIVE_COMPRESSION_FUNCTIONAL_TEST": "NOT_TESTED", "S3A_FUNCTIONAL_TEST": "NOT_TESTED", "ICEBERG_FUNCTIONAL_TEST": "NOT_TESTED"}


def _executor_python_probe(iterator: Iterable[int]):
    from pyspark import TaskContext
    context = TaskContext.get()
    values = list(iterator)
    squared = [value * value for value in values]
    yield {"python_version": platform.python_version(), "python_major_minor": list(sys.version_info[:2]), "python_executable": sys.executable, "resolved_python_executable": os.path.realpath(sys.executable), "expected_python_executable": os.path.realpath(EXPECTED_PYTHON_EXECUTABLE), "interpreter_match_status": "PASS" if os.path.realpath(sys.executable) == os.path.realpath(EXPECTED_PYTHON_EXECUTABLE) else "FAIL", "hostname": socket.gethostname(), "pid": os.getpid(), "partition_id": None if context is None else context.partitionId(), "task_attempt_id": None if context is None else context.taskAttemptId(), "task_context_present": context is not None, "input_count": len(values), "calculated_values": squared, "calculated_sum": sum(squared)}


def _validate_executor_class_checks(helper_checks: Any) -> bool:
    if not isinstance(helper_checks, list):
        return False
    expected_by_name = dict(EXPECTED_CLASSES)
    if len(helper_checks) != len(EXPECTED_CLASSES):
        return False
    seen: set[str] = set()
    for item in helper_checks:
        if not isinstance(item, dict):
            return False
        class_name = item.get("class_name")
        if class_name in seen or class_name not in expected_by_name:
            return False
        seen.add(class_name)
        expected_artifact = expected_by_name[class_name]
        expected_scope = "KAFKA_PINNED" if expected_artifact in KAFKA_ARTIFACTS else "EXISTING_RUNTIME"
        if item.get("actual_artifact") != expected_artifact or item.get("artifact_verification_scope") != expected_scope:
            return False
        if item.get("status") != "PASS" or item.get("origin_match_status") != "PASS" or item.get("duplicate_resource_status") != "PASS":
            return False
        if item.get("unresolved_resource_count") != 0 or item.get("distinct_origin_count") != 1:
            return False
        if expected_scope == "KAFKA_PINNED":
            spec = KAFKA_ARTIFACTS[expected_artifact]
            if (item.get("size_status") != "PASS" or item.get("sha256_status") != "PASS"
                    or item.get("size_bytes") != spec["size"] or item.get("sha256") != spec["sha256"]):
                return False
        elif item.get("size_status") != "NOT_APPLICABLE" or item.get("sha256_status") != "NOT_APPLICABLE":
            return False
    return seen == set(expected_by_name)


def _run_distributed(spark: Any) -> Dict[str, Any]:
    common = _common_checks(spark, DISTRIBUTED_MASTER)
    base = {"mode": "distributed", "runtime": common["runtime"], "driver_checks": common, "EXECUTOR_CLASS_LOADING": "NOT_TESTED", "DISTRIBUTED_PYSPARK": "NOT_TESTED"}
    if common["mandatory_status"] != "PASS":
        return {**base, "overall_status": "FAIL", "configuration_or_driver_gate": "FAIL"}
    try:
        spark.udf.registerJavaFunction("tlcn_executor_probe", HELPER_FQCN, "string")
        probe = json.loads(spark.range(1).selectExpr("tlcn_executor_probe(CAST(id AS INT)) AS probe").collect()[0]["probe"])
        rows = spark.sparkContext.parallelize([1, 2, 3, 4, 5], 1).mapPartitions(_executor_python_probe).collect()
        python = rows[0] if len(rows) == 1 else {}
        driver_major_minor = list(map(int, common["runtime"]["python_version"].split(".")[:2]))
        worker_version = python.get("python_version")
        worker_major_minor = python.get("python_major_minor")
        driver_hostname = common["runtime"].get("driver_hostname")
        java_hostname = probe.get("hostname")
        python_hostname = python.get("hostname")
        valid_driver_hostname = isinstance(driver_hostname, str) and bool(driver_hostname.strip()) and driver_hostname.strip().lower() != "unknown"
        valid_java_hostname = isinstance(java_hostname, str) and bool(java_hostname.strip()) and java_hostname.strip().lower() != "unknown"
        valid_python_hostname = isinstance(python_hostname, str) and bool(python_hostname.strip()) and python_hostname.strip().lower() != "unknown"
        driver_application_id = common["runtime"].get("application_id")
        java_application_id = probe.get("application_id")
        valid_driver_application_id = isinstance(driver_application_id, str) and bool(driver_application_id.strip()) and driver_application_id.strip().lower() != "unknown"
        valid_java_application_id = isinstance(java_application_id, str) and bool(java_application_id.strip()) and java_application_id.strip().lower() != "unknown"
        py_ok = (len(rows) == 1 and python.get("task_context_present") is True and python.get("partition_id") == 0 and isinstance(python.get("task_attempt_id"), int) and python["task_attempt_id"] >= 0 and python.get("calculated_values") == [1, 4, 9, 16, 25] and python.get("input_count") == 5 and python.get("calculated_sum") == 55 and worker_version == EXPECTED_PYTHON and worker_major_minor == driver_major_minor and python.get("interpreter_match_status") == "PASS" and python.get("resolved_python_executable") == python.get("expected_python_executable") and valid_python_hostname and valid_driver_hostname and python_hostname.strip().lower() != driver_hostname.strip().lower() and valid_java_hostname and java_hostname.strip().lower() == python_hostname.strip().lower() and isinstance(python.get("pid"), int) and python["pid"] > 0)
        helper_checks = probe.get("class_checks")
        helper_ok = False
        if isinstance(helper_checks, list):
            helper_ok = (probe.get("input") == 0 and probe.get("status") == "PASS" and probe.get("executor_evidence") is True
                         and probe.get("task_context_present") is True
                         and isinstance(probe.get("executor_id"), str) and probe["executor_id"].strip().lower() not in ("", "unknown", "driver")
                         and valid_java_hostname and valid_driver_hostname and java_hostname.strip().lower() != driver_hostname.strip().lower()
                         and isinstance(probe.get("pid"), str) and probe["pid"].isdigit() and int(probe["pid"]) > 0
                         and type(probe.get("partition_id")) is int and probe["partition_id"] >= 0 and isinstance(probe.get("task_attempt_id"), int) and probe["task_attempt_id"] >= 0
                         and valid_driver_application_id and valid_java_application_id and java_application_id == driver_application_id
                         and probe.get("runtime_version_status") == "PASS"
                         and probe.get("spark_version") == EXPECTED_SPARK
                         and probe.get("scala_version") == EXPECTED_SCALA
                         and isinstance(probe.get("java_version"), str)
                         and (probe["java_version"] == EXPECTED_JAVA or probe["java_version"].startswith((EXPECTED_JAVA + "-", EXPECTED_JAVA + "+")))
                         and _validate_executor_class_checks(helper_checks))
        return {**base, "overall_status": "PASS" if helper_ok and py_ok else "FAIL", "executor_java_probe": probe, "executor_python_probe": rows, "EXECUTOR_CLASS_LOADING": "PASS" if helper_ok else "FAIL", "DISTRIBUTED_PYSPARK": "PASS" if py_ok else "FAIL", "KAFKA_INTEGRATION": "NOT_TESTED"}
    except Exception as exc:
        return {**base, "overall_status": "FAIL", "exception_type": type(exc).__name__, "diagnostic_code": _diagnostic_code(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description="TLCN S3.6 Spark Kafka verification")
    parser.add_argument("--mode", choices=("driver", "distributed"), required=True)
    args = parser.parse_args()
    failure_stage = "PRE_CONTEXT_GATE"
    try:
        gate = _pre_context_gate(args.mode)
    except Exception as exc:
        expected = DRIVER_MASTER if args.mode == "driver" else DISTRIBUTED_MASTER
        emit({"mode": args.mode, "overall_status": "FAIL", "exit_code": 2, "diagnostic_code": _diagnostic_code(exc), "failure_stage": failure_stage, "pre_context_master_gate": {"mode": args.mode, "expected_master": expected, "status": "FAIL", "fail_closed": True, "diagnostic_code": _diagnostic_code(exc)}})
        return 2
    if gate["status"] != "PASS":
        emit({"mode": args.mode, "overall_status": "FAIL", "exit_code": 2, "failure_stage": failure_stage, "pre_context_master_gate": _public_gate_evidence(gate)})
        return 2
    spark = None
    gate_evidence = _public_gate_evidence(gate)
    result_value: Dict[str, Any] = {"mode": args.mode, "overall_status": "FAIL", "diagnostic_code": "UNINITIALIZED_RESULT", "failure_stage": None, "pre_context_master_gate": gate_evidence}
    exit_code = 1
    cleanup = "NOT_RUN"
    try:
        failure_stage = "SPARK_SESSION_CREATION"
        spark = _build_spark(gate["verified_conf"])
        failure_stage = "POST_SESSION_MASTER_CHECK"
        actual = str(spark.sparkContext.master)
        expected = DRIVER_MASTER if args.mode == "driver" else DISTRIBUTED_MASTER
        failure_stage = "POST_SESSION_CLASSIC_CHECK"
        classic_ok = _session_classic_check(spark)
        if actual != expected or not classic_ok:
            result_value = {"mode": args.mode, "overall_status": "FAIL", "configuration_error": "Post-session configuration mismatch", "actual_master": _safe_master(actual), "expected_master": expected, "spark_classic_status": "PASS" if classic_ok else "FAIL", "failure_stage": failure_stage, "pre_context_master_gate": gate_evidence}
            exit_code = 2
        else:
            failure_stage = "DRIVER_COMMON_CHECKS" if args.mode == "driver" else "DISTRIBUTED_CHECKS"
            result_value = _run_driver(spark) if args.mode == "driver" else _run_distributed(spark)
            result_value["failure_stage"] = failure_stage if result_value.get("overall_status") != "PASS" else None
            result_value["pre_context_master_gate"] = gate_evidence
            exit_code = 0 if result_value.get("overall_status") == "PASS" else 1
    except Exception as exc:
        result_value = {"mode": args.mode, "overall_status": "FAIL", "exception_type": type(exc).__name__, "diagnostic_code": _diagnostic_code(exc), "failure_stage": failure_stage, "pre_context_master_gate": gate_evidence}
        exit_code = 1
    finally:
        cleanup_failure = None
        if spark is not None:
            try:
                spark.stop()
                cleanup = "PASS"
            except Exception as exc:
                cleanup = "FAIL"
                cleanup_failure = "CLEANUP"
                result_value = {**result_value, "overall_status": "FAIL", "cleanup_status": cleanup, "cleanup_failure_stage": cleanup_failure, "cleanup_exception_type": type(exc).__name__, "cleanup_diagnostic_code": _diagnostic_code(exc)}
                exit_code = 1
    result_value["cleanup_status"] = cleanup
    result_value["failure_stage"] = failure_stage if result_value.get("failure_stage") is not None else ("CLEANUP" if cleanup == "FAIL" else None)
    emit(result_value)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
