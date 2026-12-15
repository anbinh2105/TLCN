from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ml.inference_v1 import streamlit_client
from ml.inference_v1.streamlit_client import PredictionRow, ObservationRow, TestMetricRow


class StreamlitAppTests(unittest.TestCase):
    def test_page_open_does_not_infer_and_button_calls_api(self):
        health = {"status": "ok", "source_type": "parquet", "source_available": True}
        models = [
            {"horizon_hours": 1, "algorithm": "xgboost"},
            {"horizon_hours": 3, "algorithm": "svr"},
            {"horizon_hours": 6, "algorithm": "svr"},
        ]
        rows = [
            PredictionRow("CAN_THO_URBAN_CENTER", "2021-02-27T11:00:00+07:00", 1,
                "2021-02-27T12:00:00+07:00", "xgboost", -0.8722541332244873, "m", "parquet"),
            PredictionRow("CAN_THO_URBAN_CENTER", "2021-02-27T11:00:00+07:00", 3,
                "2021-02-27T14:00:00+07:00", "svr", 0.13670019943716805, "m", "parquet"),
            PredictionRow("CAN_THO_URBAN_CENTER", "2021-02-27T11:00:00+07:00", 6,
                "2021-02-27T17:00:00+07:00", "svr", 1.1102648263372668, "m", "parquet"),
        ]
        observations = [
            ObservationRow("CAN_THO_URBAN_CENTER", 1, "2021-02-27T12:00:00+07:00", .5, "VALID"),
            ObservationRow("CAN_THO_URBAN_CENTER", 3, "2021-02-27T14:00:00+07:00", None, "MISSING_OR_INVALID"),
            ObservationRow("CAN_THO_URBAN_CENTER", 6, "2021-02-27T17:00:00+07:00", .8, "VALID"),
        ]
        test_metrics = [
            TestMetricRow(1, "xgboost", "core", .072139, .101560, .975455, 8506, .971),
            TestMetricRow(3, "svr", "core", .081596, .115320, .968353, 8506, .971),
            TestMetricRow(6, "svr", "core", .111124, .155127, .942734, 8506, .971),
        ]
        with patch.object(streamlit_client, "get_health", return_value=health), \
             patch.object(streamlit_client, "get_models", return_value=models), \
             patch.object(streamlit_client, "get_test_metrics", return_value=test_metrics), \
             patch.object(streamlit_client, "post_predict", return_value=rows) as predict, \
             patch.object(streamlit_client, "post_observations", return_value=observations) as actuals:
            app = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py"))).run(timeout=30)
            self.assertEqual(len(app.exception), 0)
            predict.assert_not_called()
            actuals.assert_not_called()
            self.assertEqual(len(app.button), 1)
            app.button[0].click().run(timeout=30)
            predict.assert_called_once()
            actuals.assert_called_once()
            self.assertEqual(len(app.metric), 3)
            self.assertIn("-0.8723 m", [metric.value for metric in app.metric])
            dataframes = [element.value for element in app.dataframe]
            self.assertEqual(len(dataframes), 2)
            self.assertIn("Chưa có dữ liệu quan trắc", dataframes[1].iloc[1].to_list())
            self.assertIn("1.3723", dataframes[1].iloc[0].to_list())
            main_children = app._tree.children[0].children.values()
            self.assertTrue(any(type(element).__name__ == "UnknownElement" for element in main_children))


if __name__ == "__main__":
    unittest.main()
