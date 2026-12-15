from __future__ import annotations

from datetime import datetime, timedelta, timezone
import ast
import base64
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from urllib.error import HTTPError, URLError
from unittest.mock import patch

from ml.orchestration_v1.result_store import (
    find_existing_success, idempotency_key, publish_failure, publish_success,
)
from ml.orchestration_v1.worker_client import (
    EXPECTED_CELLS, WorkerClient, WorkerError, resolve_origin,
)


ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "2021-02-27T11:00:00+07:00"
IDENTITIES = [
    {"task_id": "xgboost__core__1", "algorithm": "xgboost", "feature_set": "core",
     "horizon_hours": 1, "model_metadata_sha256": "1" * 64,
     "preprocessing_state_sha256": "a" * 64},
    {"task_id": "svr__core__3", "algorithm": "svr", "feature_set": "core",
     "horizon_hours": 3, "model_metadata_sha256": "2" * 64,
     "preprocessing_state_sha256": "b" * 64},
    {"task_id": "svr__core__6", "algorithm": "svr", "feature_set": "core",
     "horizon_hours": 6, "model_metadata_sha256": "3" * 64,
     "preprocessing_state_sha256": "c" * 64},
]


def worker_models():
    return {"training_run_id": "final_v1_train_001", "models": [
        {"horizon_hours": row["horizon_hours"], "algorithm": row["algorithm"],
         "feature_set": row["feature_set"], "status": "verified",
         "task_id": row["task_id"],
         "model_metadata_sha256": row["model_metadata_sha256"],
         "preprocessing_state_sha256": row["preprocessing_state_sha256"]}
        for row in IDENTITIES
    ]}


def worker_predictions():
    origin = datetime.fromisoformat(ORIGIN)
    rows = []
    for horizon, algorithm, _ in EXPECTED_CELLS:
        target = origin + timedelta(hours=horizon)
        rows.append({"location_id": "CAN_THO_URBAN_CENTER", "forecast_origin": ORIGIN,
            "horizon_hours": horizon, "target_time": target.isoformat(), "algorithm": algorithm,
            "prediction": float(horizon) / 10, "unit": "m", "source_type": "parquet"})
    return {"predictions": rows}


class FakeResponse:
    def __init__(self, value, status=200):
        self.status = status
        self.raw = json.dumps(value).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        return self.raw[:size]


class SequenceOpener:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, req, timeout):
        self.calls.append((req.method, req.full_url, timeout, dict(req.header_items())))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeResponse(item)


class WorkerAdapterTests(unittest.TestCase):
    def test_forecast_origin_defaults_accepts_replay_years_and_rejects_bad_scope(self):
        self.assertEqual(resolve_origin({})["forecast_origin"], ORIGIN)
        for year in range(2021, 2026):
            value = f"{year}-06-15T12:00:00+07:00"
            self.assertEqual(resolve_origin({"forecast_origin": value})["forecast_origin"], value)
        with self.assertRaises(WorkerError):
            resolve_origin({"forecast_origin": "2021-02-27T11:00:00"})
        with self.assertRaises(WorkerError):
            resolve_origin({"forecast_origin": "2021-02-27T11:30:00+07:00"})
        with self.assertRaises(WorkerError):
            resolve_origin({"forecast_origin": "2021-02-27T11:00:00+08:00"})
        for value in (
            "2020-12-31T23:00:00+07:00", "2026-01-01T00:00:00+07:00",
            "2025-12-31T18:00:00+07:00",
        ):
            with self.assertRaises(WorkerError):
                resolve_origin({"forecast_origin": value})

    def test_worker_url_requires_configuration_and_tls_for_remote_host(self):
        with self.assertRaises(WorkerError):
            WorkerClient("")
        with self.assertRaises(WorkerError):
            WorkerClient("http://worker.internal:8000")
        with patch.dict(os.environ, {"TLCN_ML_WORKER_TOKEN_FILE": ""}, clear=False):
            with self.assertRaisesRegex(WorkerError, "required for a remote ML worker"):
                WorkerClient("https://worker.internal", opener=SequenceOpener([]))

    def test_remote_worker_uses_file_token_and_verified_custom_ca(self):
        with tempfile.TemporaryDirectory() as tmp:
            token_path = Path(tmp) / "worker.token"
            ca_path = Path(tmp) / "worker-ca.pem"
            token_path.write_text("synthetic-token-value\n", encoding="utf-8")
            ca_path.write_text("synthetic-ca-placeholder", encoding="utf-8")
            opener = SequenceOpener([{
                "status": "ok", "source_type": "parquet", "source_available": True,
            }])
            with patch.dict(os.environ, {
                "TLCN_ML_WORKER_TOKEN_FILE": str(token_path),
                "TLCN_ML_WORKER_CA_FILE": str(ca_path),
            }, clear=False), patch(
                "ml.orchestration_v1.worker_client.ssl.create_default_context",
                return_value=object(),
            ) as tls_context:
                client = WorkerClient("https://worker.internal:8443", opener=opener)
                self.assertEqual(client.health()["status"], "ok")
            tls_context.assert_called_once_with(cafile=str(ca_path))
            headers = opener.calls[0][3]
            self.assertEqual(headers["Authorization"], "Bearer synthetic-token-value")

    def test_remote_worker_missing_or_unreadable_token_fails_closed(self):
        with patch.dict(os.environ, {"TLCN_ML_WORKER_TOKEN_FILE": ""}, clear=False):
            with self.assertRaisesRegex(WorkerError, "required for a remote ML worker"):
                WorkerClient("https://worker.internal", opener=SequenceOpener([]))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "TLCN_ML_WORKER_TOKEN_FILE": str(Path(tmp) / "missing.token"),
        }, clear=False):
            with self.assertRaisesRegex(WorkerError, "token file is unavailable"):
                WorkerClient("https://worker.internal", opener=SequenceOpener([]))

    def test_remote_worker_basic_auth_file_sends_basic_header_only_over_tls(self):
        with tempfile.TemporaryDirectory() as tmp:
            auth_path = Path(tmp) / "worker-basic-auth.json"
            ca_path = Path(tmp) / "worker-ca.pem"
            auth_path.write_text(json.dumps({"username": "tlcn-airflow", "password": "synthetic-pass"}),
                                 encoding="utf-8")
            ca_path.write_text("synthetic-ca-placeholder", encoding="utf-8")
            opener = SequenceOpener([{
                "status": "ok", "source_type": "parquet", "source_available": True,
            }])
            with patch.dict(os.environ, {
                "TLCN_ML_WORKER_BASIC_AUTH_FILE": str(auth_path),
                "TLCN_ML_WORKER_TOKEN_FILE": "",
                "TLCN_ML_WORKER_CA_FILE": str(ca_path),
            }, clear=False), patch(
                "ml.orchestration_v1.worker_client.ssl.create_default_context",
                return_value=object(),
            ):
                client = WorkerClient("https://worker.internal:8443", opener=opener)
                self.assertEqual(client.health()["status"], "ok")
                with self.assertRaisesRegex(WorkerError, "only be sent over HTTPS"):
                    WorkerClient("http://127.0.0.1:8000", opener=SequenceOpener([]))
            expected = "Basic " + base64.b64encode(b"tlcn-airflow:synthetic-pass").decode("ascii")
            self.assertEqual(opener.calls[0][3]["Authorization"], expected)
            self.assertNotIn("synthetic-pass", opener.calls[0][3]["Authorization"])

    def test_basic_auth_and_bearer_cannot_be_configured_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            auth_path = Path(tmp) / "auth.json"
            token_path = Path(tmp) / "token"
            auth_path.write_text(json.dumps({"username": "user", "password": "pass"}), encoding="utf-8")
            token_path.write_text("synthetic-token", encoding="utf-8")
            with patch.dict(os.environ, {
                "TLCN_ML_WORKER_BASIC_AUTH_FILE": str(auth_path),
                "TLCN_ML_WORKER_TOKEN_FILE": str(token_path),
            }, clear=False):
                with self.assertRaisesRegex(WorkerError, "either Basic Auth or Bearer token"):
                    WorkerClient("https://worker.internal", opener=SequenceOpener([]))

    def test_caddy_template_uses_scoped_bind_tls_auth_and_loopback_upstream(self):
        caddyfile = ROOT / "ml/inference_v1/caddy/worker.Caddyfile"
        source = caddyfile.read_text(encoding="utf-8")
        self.assertIn("https://host.docker.internal:8443", source)
        self.assertIn("bind {$TLCN_CADDY_BIND_IP}", source)
        self.assertNotRegex(source, r"(?m)^\s*bind\s+(0\.0\.0\.0|\*)")
        self.assertIn("skip_install_trust", source)
        self.assertIn("tls internal", source)
        self.assertIn("basic_auth", source)
        self.assertIn("import {$TLCN_CADDY_AUTH_FILE}", source)
        self.assertIn("reverse_proxy 127.0.0.1:8000", source)
        self.assertIn("header_up -Authorization", source)
        self.assertNotIn("$2a$", source)
        self.assertNotIn("$argon2id$", source)

        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("TLCN_ML_WORKER_BASIC_AUTH_FILE: /run/tlcn-ml-worker-secrets/worker-basic-auth.json", compose)
        self.assertIn("TLCN_ML_WORKER_CA_FILE: /run/tlcn-ml-worker-secrets/worker-ca.pem", compose)
        self.assertIn("ml_inference_results:/var/lib/tlcn-ml-inference", compose)
        self.assertIn("target: /run/tlcn-ml-worker-secrets/worker-basic-auth.json", compose)

    def test_health_models_and_three_predictions_validate_complete_contract(self):
        opener = SequenceOpener([
            {"status": "ok", "source_type": "parquet", "source_available": True},
            worker_models(), worker_models(), worker_predictions(), worker_models(),
        ])
        client = WorkerClient("http://127.0.0.1:8000", opener=opener)
        self.assertEqual(client.health()["status"], "ok")
        identities = client.models()
        result = client.predict_three(location_id="CAN_THO_URBAN_CENTER",
            forecast_origin=ORIGIN, expected_identities=identities)
        self.assertEqual([r["horizon_hours"] for r in result["predictions"]], [1, 3, 6])
        self.assertEqual(len(opener.calls), 5)
        self.assertEqual([call[0] for call in opener.calls], ["GET", "GET", "GET", "POST", "GET"])

    def test_incomplete_worker_response_and_identity_change_fail_closed(self):
        incomplete = worker_predictions()
        incomplete["predictions"].pop()
        opener = SequenceOpener([worker_models(), incomplete])
        client = WorkerClient("http://127.0.0.1:8000", opener=opener)
        with self.assertRaisesRegex(WorkerError, "exactly three"):
            client.predict_three(location_id="CAN_THO_URBAN_CENTER",
                forecast_origin=ORIGIN, expected_identities=IDENTITIES)

        changed = worker_models()
        changed["models"][0]["model_metadata_sha256"] = "f" * 64
        opener = SequenceOpener([worker_models(), worker_predictions(), changed])
        with self.assertRaisesRegex(WorkerError, "changed during"):
            WorkerClient("http://127.0.0.1:8000", opener=opener).predict_three(
                location_id="CAN_THO_URBAN_CENTER", forecast_origin=ORIGIN,
                expected_identities=IDENTITIES)

    def test_worker_http_error_connection_and_timeout_are_reported(self):
        for exc, expected in (
            (HTTPError("http://worker/health", 503, "unavailable", {}, None), "HTTP 503"),
            (URLError("connection refused"), "Could not connect"),
            (TimeoutError("timed out"), "timed out"),
        ):
            with self.subTest(expected=expected):
                client = WorkerClient("http://127.0.0.1:8000", opener=SequenceOpener([exc]))
                with self.assertRaisesRegex(WorkerError, expected):
                    client.health()


class ResultStorageTests(unittest.TestCase):
    def payload(self):
        predictions = []
        origin = datetime.fromisoformat(ORIGIN)
        for horizon, algorithm, feature_set in EXPECTED_CELLS:
            predictions.append({"horizon_hours": horizon, "algorithm": algorithm,
                "feature_set": feature_set,
                "target_time": (origin + timedelta(hours=horizon)).isoformat(),
                "prediction": horizon / 10, "unit": "m"})
        key = idempotency_key(location_id="CAN_THO_URBAN_CENTER",
            forecast_origin=ORIGIN, model_identities=IDENTITIES)
        return {"status": "SUCCESS", "location_id": "CAN_THO_URBAN_CENTER",
            "forecast_origin": ORIGIN, "predictions": predictions,
            "model_identities": IDENTITIES, "idempotency_key": key}

    def test_success_is_idempotent_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = publish_success(tmp, self.payload())
            original = Path(first["path"]).read_bytes()
            second_payload = self.payload()
            second_payload["airflow_run_id"] = "different-run"
            second = publish_success(tmp, second_payload)
            self.assertTrue(second["reused"])
            self.assertEqual(Path(first["path"]).read_bytes(), original)
            self.assertEqual(find_existing_success(tmp, first["payload"]["idempotency_key"])["sha256"],
                             first["sha256"])

    def test_missing_horizon_cannot_publish_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = self.payload()
            payload["predictions"].pop()
            with self.assertRaisesRegex(WorkerError, "exactly three"):
                publish_success(tmp, payload)
            self.assertEqual(list(Path(tmp).glob("*.json")), [])

    def test_failed_attempt_is_persisted_as_failed_and_blocks_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = self.payload()
            key = payload["idempotency_key"]
            failure = publish_failure(tmp, key=key, airflow_run_id="manual__one",
                error_type="WorkerError", message="synthetic worker timeout")
            self.assertIn('"status":"FAILED"', failure.read_text(encoding="utf-8"))
            with self.assertRaisesRegex(WorkerError, "failed attempt exists"):
                find_existing_success(tmp, key)
            with self.assertRaisesRegex(WorkerError, "failed attempt exists"):
                publish_success(tmp, payload)
            self.assertFalse((Path(tmp) / f"{key}.json").exists())


class DagImportTests(unittest.TestCase):
    def test_dag_imports_without_loading_ml_engine_or_requiring_airflow_package(self):
        captured = {}

        class FakeTask:
            def __init__(self, name):
                self.name = name

        def task(**options):
            def decorate(function):
                def invoke(*args, **kwargs):
                    return FakeTask(function.__name__)
                invoke.airflow_options = options
                return invoke
            return decorate

        def dag(**options):
            captured.update(options)
            def decorate(function):
                def instantiate():
                    return function()
                return instantiate
            return decorate

        airflow_module = types.ModuleType("airflow")
        airflow_module.__path__ = []
        sdk = types.ModuleType("airflow.sdk")
        sdk.dag = dag
        sdk.task = task
        sdk.get_current_context = lambda: {}
        dag_path = ROOT / "airflow/dags/ml_final_v1_gold_inference.py"
        spec = importlib.util.spec_from_file_location("ml_final_v1_gold_inference_static", dag_path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"airflow": airflow_module, "airflow.sdk": sdk}), \
             patch.dict(os.environ, {"TLCN_PROJECT_ROOT": str(ROOT)}):
            spec.loader.exec_module(module)
        self.assertEqual(captured["dag_id"], "ml_final_v1_gold_inference")
        self.assertIsNone(captured["schedule"])
        self.assertFalse(captured["catchup"])
        self.assertEqual(captured["max_active_runs"], 1)
        self.assertEqual(captured["max_active_tasks"], 1)
        self.assertEqual(captured["default_args"]["retries"], 0)
        source = ast.parse(dag_path.read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(source) if isinstance(node, ast.Import)
                    for alias in node.names}
        imported |= {node.module for node in ast.walk(source) if isinstance(node, ast.ImportFrom)}
        self.assertFalse(any(name and ("inference_v1.engine" in name or "final_training_runner" in name)
                             for name in imported))


if __name__ == "__main__":
    unittest.main()
