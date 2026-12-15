from __future__ import annotations

from datetime import datetime
import unittest
from unittest.mock import Mock
from zoneinfo import ZoneInfo
import requests

from ml.inference_v1.streamlit_client import (
    ApiClientError, api_base_url, get_health, get_models, parse_predictions,
    post_predict, validate_replay_origin, parse_observations, parse_test_metrics,
)


class StreamlitApiClientTests(unittest.TestCase):
    def setUp(self):
        self.origin = datetime(2021, 2, 26, 11, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))
        self.session = Mock()
        self.response = Mock()
        self.response.status_code = 200
        self.response.json.return_value = {"predictions": [
            {"location_id": "CAN_THO_URBAN_CENTER", "forecast_origin": "2021-02-26T11:00:00+07:00",
             "horizon_hours": 1, "target_time": "2021-02-26T12:00:00+07:00", "algorithm": "xgboost",
             "prediction": -0.8722541332244873, "unit": "m", "source_type": "parquet"},
            {"location_id": "CAN_THO_URBAN_CENTER", "forecast_origin": "2021-02-26T11:00:00+07:00",
             "horizon_hours": 3, "target_time": "2021-02-26T14:00:00+07:00", "algorithm": "svr",
             "prediction": 0.13670019943716805, "unit": "m", "source_type": "parquet"},
            {"location_id": "CAN_THO_URBAN_CENTER", "forecast_origin": "2021-02-26T11:00:00+07:00",
             "horizon_hours": 6, "target_time": "2021-02-26T17:00:00+07:00", "algorithm": "svr",
             "prediction": 1.1102648263372668, "unit": "m", "source_type": "parquet"},
        ]}
        self.response.raise_for_status.return_value = None

    def test_default_api_url_and_health_models_get(self):
        self.assertEqual(api_base_url({}), "http://127.0.0.1:8000")
        self.assertEqual(api_base_url({"TLCN_API_URL": "http://localhost:9000/"}),
                         "http://localhost:9000")
        health_response = Mock(status_code=200)
        health_response.raise_for_status.return_value = None
        health_response.json.return_value = {"status": "ok", "source_type": "parquet"}
        self.session.get.side_effect = [health_response, self.response]
        self.assertEqual(get_health(session=self.session)["status"], "ok")
        self.session.get.assert_any_call("http://127.0.0.1:8000/health", timeout=1800.0)
        self.response.json.return_value = {"models": [
            {"horizon_hours": 1, "algorithm": "xgboost"},
            {"horizon_hours": 3, "algorithm": "svr"},
            {"horizon_hours": 6, "algorithm": "svr"},
        ]}
        self.assertEqual(len(get_models(session=self.session)), 3)

    def test_post_parses_three_rows_in_order_and_preserves_negative_value(self):
        self.session.post.return_value = self.response
        rows = post_predict("CAN_THO_URBAN_CENTER", self.origin, session=self.session)
        self.session.post.assert_called_once()
        self.assertEqual([r.horizon_hours for r in rows], [1, 3, 6])
        self.assertEqual([r.algorithm for r in rows], ["xgboost", "svr", "svr"])
        self.assertEqual([r.target_time[-14:-6] for r in rows], ["12:00:00", "14:00:00", "17:00:00"])
        self.assertEqual(rows[0].prediction, -0.8722541332244873)
        self.assertTrue(all(r.unit == "m" and r.source_type == "parquet" for r in rows))

    def test_parse_rejects_reordered_or_wrong_target_horizon(self):
        payload = self.response.json.return_value
        payload["predictions"][0], payload["predictions"][1] = payload["predictions"][1], payload["predictions"][0]
        with self.assertRaises(ApiClientError):
            parse_predictions(payload, location_id="CAN_THO_URBAN_CENTER", forecast_origin=self.origin)

    def test_replay_accepts_all_years_2021_through_2025(self):
        for year in range(2021, 2026):
            origin = datetime(year, 6, 1, 12, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))
            self.assertEqual(validate_replay_origin(origin).year, year)

    def test_replay_rejects_out_of_range_wrong_timezone_unaligned_and_target_overflow(self):
        invalid = (
            datetime(2020, 12, 31, 23, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh")),
            datetime(2026, 1, 1, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh")),
            datetime(2025, 12, 31, 18, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh")),
            datetime(2021, 2, 26, 11, 30, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh")),
            datetime.fromisoformat("2021-02-26T11:00:00+08:00"),
            datetime(2021, 2, 26, 11),
        )
        for value in invalid:
            with self.assertRaises(ApiClientError):
                validate_replay_origin(value)

    def test_timeout_and_api_errors_are_classified(self):
        self.session.post.side_effect = requests.Timeout()
        with self.assertRaises(ApiClientError) as timeout:
            post_predict("CAN_THO_URBAN_CENTER", self.origin, session=self.session)
        self.assertEqual(timeout.exception.category, "timeout")

        response = Mock(status_code=503)
        response.raise_for_status.side_effect = requests.HTTPError("503")
        response.json.return_value = {"detail": "insufficient history for feature window"}
        self.session.post.side_effect = None
        self.session.post.return_value = response
        with self.assertRaises(ApiClientError) as history:
            post_predict("CAN_THO_URBAN_CENTER", self.origin, session=self.session)
        self.assertEqual(history.exception.category, "insufficient_history")

    def test_observations_parse_exact_target_times_and_missing_values(self):
        origin = datetime(2021, 2, 27, 11, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))
        payload = {"observations": [
            {"location_id": "CAN_THO_URBAN_CENTER", "horizon_hours": 1,
             "target_time": "2021-02-27T12:00:00+07:00", "observed_water_level_m": .2},
            {"location_id": "CAN_THO_URBAN_CENTER", "horizon_hours": 3,
             "target_time": "2021-02-27T14:00:00+07:00", "observed_water_level_m": None},
            {"location_id": "CAN_THO_URBAN_CENTER", "horizon_hours": 6,
             "target_time": "2021-02-27T17:00:00+07:00", "observed_water_level_m": -.1},
        ]}
        parsed = parse_observations(payload, location_id="CAN_THO_URBAN_CENTER", forecast_origin=origin)
        self.assertEqual([r.horizon_hours for r in parsed], [1, 3, 6])
        self.assertIsNone(parsed[1].observed_water_level_m)
        self.assertEqual(parsed[2].observed_water_level_m, -.1)

    def test_test_metrics_are_parsed_in_frozen_order(self):
        payload = {"test_run_id": "final_v1_test_2025_002", "results": [
            {"horizon_hours": h, "algorithm": a, "feature_set": "core",
             "mae": .1, "rmse": .2, "r2": .9, "n_samples": 8506, "coverage": .97}
            for h, a in ((1, "xgboost"), (3, "svr"), (6, "svr"))
        ]}
        rows = parse_test_metrics(payload)
        self.assertEqual([r.horizon_hours for r in rows], [1, 3, 6])
        self.assertEqual(rows[0].n_samples, 8506)


if __name__ == "__main__":
    unittest.main()
