from __future__ import annotations

import unittest
import json
import tempfile
from unittest.mock import Mock
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from ml.inference_v1.app import create_app
from ml.inference_v1.app import _saved_test_metrics
from ml.final_v1.policy import digest


class FakeEngine:
    def __init__(self):
        self.calls = []
        self.source = FakeSource()

    def predict_all(self, *, location_id, forecast_origin):
        self.calls.append((location_id, forecast_origin))
        return [
            SimpleNamespace(location_id=location_id, forecast_origin="2021-02-26T11:00:00+07:00",
                horizon_hours=h, target_time=f"2021-02-26T{11+h:02d}:00:00+07:00",
                algorithm=a, prediction=v)
            for h, a, v in ((1, "xgboost", 0.52), (3, "svr", 0.55), (6, "svr", 0.61))
        ]


class FakeSource:
    def __init__(self):
        self.calls = []

    def read_observations(self, location_id, target_times):
        self.calls.append((location_id, target_times))
        values = {1: 0.4, 3: None, 6: -0.2}
        return {target.isoformat(): values[horizon]
                for horizon, target in zip((1, 3, 6), target_times)}


class BrokenEngine:
    def predict_all(self, **kwargs):
        raise RuntimeError("private path D:\\TLCN\\secret internal failure")


class FastApiTests(unittest.TestCase):
    def test_single_horizon_contract_and_strict_validation(self):
        engine = Mock()
        client = TestClient(create_app(engine_factory=lambda: engine))
        scope = dict(location_id="CAN_THO_URBAN_CENTER", forecast_origin="2025-06-15T12:00:00+07:00")
        from ml.inference_v1.engine import normalize_origin
        origin = normalize_origin(scope["forecast_origin"])
        for h, a in ((1, "xgboost"), (3, "svr"), (6, "svr")):
            engine.reset_mock()
            engine.prepare.return_value = SimpleNamespace(model_metadata_sha256="a"*64, preprocessing_sha256="b"*64)
            engine.predict.return_value = SimpleNamespace(**scope, horizon_hours=h, algorithm=a,
                feature_set="core", prediction=-.2, target_time=(origin+timedelta(hours=h)).isoformat(),
                feature_cutoff_time=(origin-timedelta(hours=1)).isoformat(),
                model_metadata_sha256="a"*64, preprocessing_state_sha256="b"*64)
            response = client.post("/predict/horizon", json=dict(scope, horizon_hours=h))
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["prediction"]["algorithm"], a)
            engine.prepare.assert_called_once_with(location_id=scope["location_id"], forecast_origin=origin, algorithm=a, horizon=h)
            engine.predict.assert_called_once_with(engine.prepare.return_value)
            engine.predict_all.assert_not_called()
        for changes in ({"horizon_hours": 2}, {"horizon_hours": True}, {"horizon_hours": "1"},
                        {"location_id": "wrong"}, {"algorithm": "svr"},
                        {"forecast_origin": "2026-01-01T00:00:00+07:00"},
                        {"forecast_origin": "2025-06-15T12:00:00+08:00"}):
            engine.reset_mock()
            self.assertEqual(client.post("/predict/horizon", json=dict(scope, horizon_hours=1) | changes).status_code, 422)
            engine.prepare.assert_not_called()
        engine.prepare.side_effect = RuntimeError("private-secret-path")
        response = client.post("/predict/horizon", json=dict(scope, horizon_hours=1))
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private-secret-path", response.text)

    def test_single_horizon_uses_same_lock_as_predict(self):
        engine = Mock()
        client = TestClient(create_app(engine_factory=lambda: engine))
        scope = dict(location_id="CAN_THO_URBAN_CENTER", forecast_origin="2025-06-15T12:00:00+07:00")
        def while_locked(**kwargs):
            self.assertEqual(client.post("/predict", json=scope).status_code, 429)
            self.assertEqual(client.post("/predict/horizon", json=dict(scope, horizon_hours=3)).status_code, 429)
            raise RuntimeError("stop synthetic request")
        engine.prepare.side_effect = while_locked
        self.assertEqual(client.post("/predict/horizon", json=dict(scope, horizon_hours=1)).status_code, 503)
        engine.predict.assert_not_called()

    def setUp(self):
        self.engine = FakeEngine()
        self.client = TestClient(create_app(
            engine_factory=lambda: self.engine,
            models_provider=lambda: {"models": [
                {"algorithm": "xgboost", "feature_set": "core", "horizon_hours": 1},
                {"algorithm": "svr", "feature_set": "core", "horizon_hours": 3},
                {"algorithm": "svr", "feature_set": "core", "horizon_hours": 6},
            ]},
            gold_path_provider=lambda: None,
        ))

    def test_startup_and_health_do_not_run_inference(self):
        self.assertEqual(self.engine.calls, [])
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["source_type"], "parquet")
        self.assertEqual(self.engine.calls, [])

    def test_models_returns_exact_three_frozen_cells(self):
        response = self.client.get("/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["models"]), 3)
        self.assertEqual(self.engine.calls, [])

    def test_predict_calls_engine_and_returns_three_horizon_schema(self):
        response = self.client.post("/predict", json={
            "location_id": "CAN_THO_URBAN_CENTER",
            "forecast_origin": "2021-02-26T11:00:00+07:00",
        })
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()["predictions"]
        self.assertEqual([row["horizon_hours"] for row in payload], [1, 3, 6])
        self.assertEqual([row["algorithm"] for row in payload], ["xgboost", "svr", "svr"])
        self.assertTrue(all(row["source_type"] == "parquet" and row["unit"] == "m" for row in payload))
        self.assertEqual(len(self.engine.calls), 1)

    def test_observations_are_quality_gated_and_not_model_inputs(self):
        origin = "2021-02-27T11:00:00+07:00"
        response = self.client.post("/observations", json={
            "location_id": "CAN_THO_URBAN_CENTER", "forecast_origin": origin})
        self.assertEqual(response.status_code, 200, response.text)
        rows = response.json()["observations"]
        self.assertEqual([row["horizon_hours"] for row in rows], [1, 3, 6])
        self.assertEqual([row["observed_water_level_m"] for row in rows], [0.4, None, -0.2])
        self.assertEqual(self.engine.calls, [])

    def test_observation_targets_outside_replay_are_rejected_before_source_read(self):
        response = self.client.post("/observations", json={
            "location_id": "CAN_THO_URBAN_CENTER",
            "forecast_origin": "2025-12-31T18:00:00+07:00"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.engine.source.calls, [])

    def test_observation_endpoint_accepts_validation_and_test_year_replay_targets(self):
        for year in (2024, 2025):
            response = self.client.post("/observations", json={
                "location_id": "CAN_THO_URBAN_CENTER",
                "forecast_origin": f"{year}-06-15T12:00:00+07:00"})
            self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(self.engine.source.calls), 2)

    def test_saved_test_metrics_endpoint_returns_only_existing_values(self):
        app = create_app(engine_factory=lambda: self.engine,
            models_provider=lambda: {"models": []}, gold_path_provider=lambda: None,
            test_metrics_provider=lambda: {"test_run_id": "final_v1_test_2025_002", "results": [
                {"horizon_hours": 1, "algorithm": "xgboost", "feature_set": "core",
                 "mae": .07, "rmse": .1, "r2": .97, "n_samples": 8506, "coverage": .97},
                {"horizon_hours": 3, "algorithm": "svr", "feature_set": "core",
                 "mae": .08, "rmse": .11, "r2": .96, "n_samples": 8506, "coverage": .97},
                {"horizon_hours": 6, "algorithm": "svr", "feature_set": "core",
                 "mae": .11, "rmse": .15, "r2": .94, "n_samples": 8506, "coverage": .97},
            ]})
        response = TestClient(app).get("/test-metrics")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([r["horizon_hours"] for r in response.json()["results"]], [1, 3, 6])
        self.assertEqual(response.json()["results"][0]["rmse"], .1)

    def test_saved_test_metrics_reader_verifies_envelopes_and_selects_three_cells(self):
        def envelope(payload):
            return {"payload": payload, "sha256": digest(payload)}

        def cell(task_id, algorithm, horizon, status="SUCCESS"):
            return {"task_id": task_id, "algorithm": algorithm, "feature_set": "core",
                "horizon": horizon, "status": status,
                "metrics": {"mae": .1, "rmse": .2, "r2": .9,
                            "n_samples": 8506, "coverage": .97}}

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "ml/models/final_test_runs/final_v1_test_2025_002/recovery_001"
            (base / "cells/svr__core__3/attempt_0001").mkdir(parents=True)
            (base / "cells/svr__core__6/attempt_0001").mkdir(parents=True)
            (base / "recovery_result.json").write_text(json.dumps(envelope({
                "test_run_id": "final_v1_test_2025_002",
                "cells": [cell("xgboost__core__1", "xgboost", 1),
                          cell("svr__core__3", "svr", 3, "FAILED")],
            })), encoding="utf-8")
            for horizon in (3, 6):
                task_id = f"svr__core__{horizon}"
                payload = {"test_run_id": "final_v1_test_2025_002",
                           "cell": cell(task_id, "svr", horizon)}
                (base / f"cells/{task_id}/attempt_0001/cell_result.json").write_text(
                    json.dumps(envelope(payload)), encoding="utf-8")
            result = _saved_test_metrics(Path(tmp))
            self.assertEqual([row["horizon_hours"] for row in result["results"]], [1, 3, 6])
            self.assertEqual([row["n_samples"] for row in result["results"]], [8506] * 3)
            recovery_path = base / "recovery_result.json"
            recovery = json.loads(recovery_path.read_text(encoding="utf-8"))
            recovery["sha256"] = "0" * 64
            recovery_path.write_text(json.dumps(recovery), encoding="utf-8")
            with self.assertRaises(Exception):
                _saved_test_metrics(Path(tmp))

    def test_invalid_location_or_non_hour_timestamp_is_rejected(self):
        wrong_location = self.client.post("/predict", json={
            "location_id": "OTHER", "forecast_origin": "2021-02-26T11:00:00+07:00"})
        wrong_time = self.client.post("/predict", json={
            "location_id": "CAN_THO_URBAN_CENTER", "forecast_origin": "2021-02-26T11:30:00+07:00"})
        wrong_timezone = self.client.post("/predict", json={
            "location_id": "CAN_THO_URBAN_CENTER", "forecast_origin": "2021-02-26T11:00:00+08:00"})
        self.assertEqual(wrong_location.status_code, 422)
        self.assertEqual(wrong_time.status_code, 422)
        self.assertEqual(wrong_timezone.status_code, 422)
        self.assertEqual(self.engine.calls, [])

    def test_extra_request_fields_are_rejected(self):
        response = self.client.post("/predict", json={
            "location_id": "CAN_THO_URBAN_CENTER", "forecast_origin": "2021-02-26T11:00:00+07:00",
            "algorithm": "mlp"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.engine.calls, [])

    def test_internal_error_is_sanitized_for_client(self):
        client = TestClient(create_app(engine_factory=BrokenEngine,
            models_provider=lambda: {"models": []}, gold_path_provider=lambda: None))
        response = client.post("/predict", json={
            "location_id": "CAN_THO_URBAN_CENTER", "forecast_origin": "2021-02-26T11:00:00+07:00"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("D:\\TLCN", response.text)
        self.assertNotIn("Traceback", response.text)


if __name__ == "__main__":
    unittest.main()
