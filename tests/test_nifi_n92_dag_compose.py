"""Static/effective YAML and explicitly mocked TaskFlow graph checks."""
import ast
import importlib.metadata
import importlib.util
from pathlib import Path
import socket
import sys
import types
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
DAG = ROOT / "airflow/dags/nifi_open_meteo_pipeline.py"


def installed_airflow():
    try:
        return importlib.metadata.version("apache-airflow") == "3.1.5"
    except importlib.metadata.PackageNotFoundError:
        return False


class StaticTests(unittest.TestCase):
    def test_effective_yaml_scheduler_has_all_common_mounts_and_original_external_state(self):
        config = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        common = config["x-airflow-common"]
        scheduler = config["services"]["airflow-scheduler"]
        self.assertTrue(set(common["volumes"]) <= set(scheduler["volumes"]))
        self.assertIn("airflow_processing_state:/opt/airflow/nifi-state", scheduler["volumes"])
        self.assertEqual(config["volumes"]["airflow_processing_state"], {"external": True, "name": "tlcn_airflow_processing_state"})
        self.assertEqual(scheduler["user"], "50000:0")
        for name in ("airflow-init", "airflow-apiserver", "airflow-scheduler", "airflow-dag-processor"):
            service = config["services"][name]
            self.assertEqual(service["environment"]["AIRFLOW__CORE__FERNET_KEY"], common["environment"]["AIRFLOW__CORE__FERNET_KEY"])
            self.assertIn("${AIRFLOW_FERNET_KEY:?", service["environment"]["AIRFLOW__CORE__FERNET_KEY"])
            self.assertFalse(any("docker.sock" in mount for mount in service["volumes"]))
        self.assertEqual(config["services"]["spark-master"]["image"], "tlcn-spark:4.1.1")
        self.assertEqual(config["services"]["spark-worker"]["image"], "tlcn-spark:4.1.1-py312-test")
        self.assertIn("default", scheduler["networks"])

    def test_build_contract_pins_dependencies_without_chown_or_duplicate_uid(self):
        source = (ROOT / "docker/airflow/Dockerfile").read_text(encoding="utf-8")
        for value in ("apache/airflow:3.1.5-python3.12", "apache-airflow==3.1.5",
                      "apache-airflow-providers-apache-spark==5.4.0", "pyspark==4.1.1",
                      "boto3==1.41.5", "botocore==1.41.5", "minio==7.2.20", "openpyxl==3.1.5",
                      "python -m pip check", "/home/airflow/dbt-venv/bin/python -m pip check",
                      "pwd.getpwuid(50000)", "USER 50000:0",
                      "iceberg-spark-runtime-4.1_2.13-1.12.0.jar", "hadoop-aws-3.4.2.jar"):
            self.assertIn(value, source)
        self.assertIn("COPY docker/airflow/constraints-n92.txt", source)
        self.assertIn("ln -s /home/airflow/dbt-venv/bin/dbt /usr/local/bin/dbt", source)
        self.assertNotIn("ENV PATH=\"/home/airflow/dbt-venv/bin", source)
        constraints = (ROOT / "docker/airflow/constraints-n92.txt").read_text(encoding="utf-8")
        for value in ("grpcio==1.65.5", "grpcio-status==1.62.3", "protobuf==4.25.8",
                      "pandas==2.1.4", "numpy==1.26.4", "opentelemetry-sdk==1.27.0",
                      "opentelemetry-exporter-prometheus==0.48b0", "py4j==0.10.9.9"):
            self.assertIn(value, constraints)
        self.assertNotIn("chown", source)
        self.assertNotIn("useradd", source)

    def test_dbt_uses_isolated_executable_without_changing_historical_child_environment(self):
        source = (ROOT / "airflow/dags/lakehouse_batch_orchestration.py").read_text(encoding="utf-8")
        self.assertIn('"dbt",', source)
        self.assertIn("env=env", source)
        self.assertIn("env = os.environ.copy()", source)
        self.assertIn('ln -s /home/airflow/dbt-venv/bin/dbt /usr/local/bin/dbt',
                      (ROOT / "docker/airflow/Dockerfile").read_text(encoding="utf-8"))

    def test_dynamic_and_historical_spark_sources_do_not_use_pandas_integrations(self):
        paths = [*(ROOT / "airflow/dags").glob("*.py"),
                 ROOT / "ingestion/nifi/processing_contract.py",
                 ROOT / "ingestion/nifi/runtime_entrypoint.py",
                 ROOT / "ingestion/nifi/orchestration.py",
                 ROOT / "ingestion/nifi/airflow_tasks.py",
                 ROOT / "transformation/silver/nifi_open_meteo_dynamic_to_silver.py",
                 ROOT / "transformation/gold/nifi_open_meteo_dynamic_to_gold.py"]
        for path in paths:
            source = path.read_text(encoding="utf-8").lower()
            for feature in ("pyspark.pandas", "pandas_udf", "topandas", "to_pandas", "spark connect"):
                self.assertNotIn(feature, source, f"{feature} in {path.relative_to(ROOT)}")

    def test_python_compilation_and_no_historical_batch_pins(self):
        paths = [DAG, *(ROOT / "ingestion/nifi").glob("*entrypoint.py"), ROOT / "ingestion/nifi/orchestration.py", ROOT / "ingestion/nifi/airflow_tasks.py"]
        for path in paths:
            source = path.read_bytes()
            compile(source, str(path), "exec")
            tree = ast.parse(source)
            # A runtime batch selection must never contain literal snapshot IDs or SHA256 test pins.
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertFalse(len(node.value) == 64 and all(c in "0123456789abcdef" for c in node.value))

    def test_mocked_taskflow_graph_no_io_at_parse_and_serial_branches(self):
        nodes = {}
        edges = set()
        options = {}

        class Node:
            def __init__(self, name, settings):
                self.name, self.settings = name, settings
                nodes[name] = self

            def __rshift__(self, other):
                for target in other if isinstance(other, list) else [other]:
                    edges.add((self.name, target.name))
                return other

            def __rrshift__(self, other):
                for source in other if isinstance(other, list) else [other]:
                    edges.add((source.name, self.name))
                return self

        def task(**settings):
            def decorate(fn):
                def call(*args):
                    node = Node(fn.__name__, settings)
                    for value in args:
                        if isinstance(value, Node):
                            edges.add((value.name, node.name))
                    return node
                return call
            return decorate

        task.branch = task
        def dag(**settings):
            options.update(settings)
            return lambda fn: fn

        class FakeCronTriggerTimetable:
            def __init__(self, cron, timezone):
                self.cron, self.timezone = cron, timezone

        sdk = types.ModuleType("airflow.sdk")
        sdk.dag, sdk.task = dag, task
        airflow = types.ModuleType("airflow")
        airflow.__path__ = []
        timetables = types.ModuleType("airflow.timetables")
        timetables.__path__ = []
        trigger = types.ModuleType("airflow.timetables.trigger")
        trigger.CronTriggerTimetable = FakeCronTriggerTimetable
        code = compile(DAG.read_bytes(), str(DAG), "exec")
        with patch.dict(sys.modules, {
            "airflow": airflow,
            "airflow.sdk": sdk,
            "airflow.timetables": timetables,
            "airflow.timetables.trigger": trigger,
        }), patch("builtins.open", side_effect=AssertionError("PARSE_IO")), patch.object(socket, "create_connection", side_effect=AssertionError("PARSE_NETWORK")):
            exec(code, {"__name__": "nifi_dag_graph_mock"})
        self.assertEqual(set(nodes), {"preflight", "select_or_discover", "route_batch", "silver_apply", "gold_apply", "complete_batch", "no_input", "final_status"})
        self.assertEqual(len(edges), 19)
        self.assertEqual({target for source, target in edges if source == "route_batch"},
                         {"silver_apply", "gold_apply", "complete_batch", "no_input", "final_status"})
        self.assertIn(("silver_apply", "gold_apply"), edges)
        self.assertIn(("gold_apply", "complete_batch"), edges)
        self.assertEqual(options["max_active_runs"], 1)
        self.assertIsInstance(options["schedule"], FakeCronTriggerTimetable)
        self.assertEqual(options["schedule"].cron, "*/15 * * * *")
        self.assertEqual(options["schedule"].timezone, "UTC")
        self.assertTrue(options["is_paused_upon_creation"])
        self.assertFalse(options["catchup"])
        self.assertEqual(options["default_args"]["retries"], 0)
        self.assertEqual(options["default_args"]["execution_timeout"].total_seconds(), 1500)
        for name in ("silver_apply", "gold_apply"):
            self.assertEqual(nodes[name].settings["pool"], "nifi_spark_serial")
        self.assertEqual(nodes["final_status"].settings["trigger_rule"], "all_done")
        # Cycle detection validates the dependency graph, not the Airflow scheduler.
        remaining = set(nodes)
        while remaining:
            ready = {n for n in remaining if not any(b == n and a in remaining for a, b in edges)}
            self.assertTrue(ready)
            remaining -= ready

    @unittest.skipUnless(installed_airflow(), "NOT_EXECUTED: Airflow 3.1.5 runtime is not installed")
    def test_actual_airflow_sdk_dag_import(self):
        spec = importlib.util.spec_from_file_location("nifi_actual_dag_import", DAG)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
