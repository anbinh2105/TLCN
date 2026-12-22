"""Offline HTTP fixtures only; no listener, Docker or model access."""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
from datetime import datetime, timedelta

from ml.orchestration_v1.worker_client import WorkerClient, WorkerError, EXPECTED_CELLS

LOCATION = "CAN_THO_URBAN_CENTER"
ORIGIN = "2025-06-15T12:00:00+07:00"
IDENTITIES = [dict(task_id=f"{a}__core__{h}", algorithm=a, feature_set=f, horizon_hours=h,
    model_metadata_sha256=str(h)*64, preprocessing_state_sha256="a"*64) for h,a,f in EXPECTED_CELLS]

def row(h):
    identity = IDENTITIES[(1,3,6).index(h)]
    return dict(location_id=LOCATION, forecast_origin=ORIGIN, horizon_hours=h,
        target_time=(datetime.fromisoformat(ORIGIN)+timedelta(hours=h)).isoformat(),
        algorithm=identity["algorithm"], feature_set="core", prediction=-.2, unit="m", source_type="parquet",
        model_metadata_sha256=identity["model_metadata_sha256"], preprocessing_state_sha256="a"*64)

class WorkerClientTests(unittest.TestCase):
    def test_single_horizons_and_three_regression(self):
        client = WorkerClient("http://127.0.0.1")
        client.models = Mock(return_value=IDENTITIES)
        for h in (1,3,6):
            client._json = Mock(return_value={"prediction":row(h)})
            result = client.predict_horizon(location_id=LOCATION, forecast_origin=ORIGIN,
                horizon_hours=h, expected_identities=IDENTITIES)
            self.assertEqual(result["prediction"]["horizon_hours"],h)
            client._json.assert_called_once_with("POST","/predict/horizon",
                dict(location_id=LOCATION,forecast_origin=ORIGIN,horizon_hours=h))
        client._json = Mock(return_value={"predictions":[row(h) for h in (1,3,6)]})
        self.assertEqual(len(client.predict_three(location_id=LOCATION, forecast_origin=ORIGIN,
            expected_identities=IDENTITIES)["predictions"]),3)

    def test_invalid_responses_and_identity_fail_closed(self):
        client = WorkerClient("http://127.0.0.1")
        client.models = Mock(return_value=IDENTITIES)
        for field,value in (("algorithm","svr"),("feature_set","minimal"),("target_time",ORIGIN),
                            ("model_metadata_sha256","b"*64),("preprocessing_state_sha256","c"*64),
                            ("horizon_hours",3),("location_id","wrong"),("prediction",float("nan"))):
            client._json = Mock(return_value={"prediction":row(1)|{field:value}})
            with self.subTest(field=field), self.assertRaises(WorkerError):
                client.predict_horizon(location_id=LOCATION,forecast_origin=ORIGIN,horizon_hours=1,expected_identities=IDENTITIES)
        for response in ({},{"predictions":[row(1),row(3)]},{"prediction":[row(1)]}):
            client._json = Mock(return_value=response)
            with self.assertRaises(WorkerError):
                client.predict_horizon(location_id=LOCATION,forecast_origin=ORIGIN,horizon_hours=1,expected_identities=IDENTITIES)
        client.models = Mock(side_effect=[IDENTITIES,list(reversed(IDENTITIES))])
        client._json = Mock(return_value={"prediction":row(1)})
        with self.assertRaises(WorkerError):
            client.predict_horizon(location_id=LOCATION,forecast_origin=ORIGIN,horizon_hours=1,expected_identities=IDENTITIES)

    def test_transport_errors_no_retry(self):
        for failure in (HTTPError("https://example.invalid",code,None,None,io.BytesIO(b"secret")) for code in (401,403,422,429,503)):
            opener=Mock(side_effect=failure)
            client=WorkerClient("http://127.0.0.1",opener=opener)
            with self.assertRaises(WorkerError) as error: client._json("POST","/predict/horizon",{})
            self.assertNotIn("secret",str(error.exception))
            opener.assert_called_once()
        for failure in (TimeoutError(),URLError("offline")):
            opener=Mock(side_effect=failure)
            client=WorkerClient("http://127.0.0.1",opener=opener)
            with self.assertRaises(WorkerError): client._json("POST","/predict/horizon",{})
            opener.assert_called_once()

    def test_https_basic_auth_and_ca_existing_transport(self):
        with tempfile.TemporaryDirectory() as temporary:
            auth=Path(temporary)/"fixture.json"
            auth.write_text(json.dumps(dict(username="fixture",password="synthetic-only")))
            response=Mock(status=200)
            response.read.return_value=b'{}'
            response.__enter__=Mock(return_value=response)
            response.__exit__=Mock(return_value=False)
            with patch.dict(os.environ,{"TLCN_ML_WORKER_BASIC_AUTH_FILE":str(auth),
                    "TLCN_ML_WORKER_CA_FILE":"fixture-ca.pem","TLCN_ML_WORKER_TOKEN_FILE":""}), \
                 patch("ssl.create_default_context") as tls, \
                 patch("ml.orchestration_v1.worker_client.request.urlopen",return_value=response) as opener:
                client=WorkerClient("https://worker.example.invalid",opener=opener)
                client._json("POST","/predict/horizon",{})
                tls.assert_called_once_with(cafile="fixture-ca.pem")
                self.assertEqual(opener.call_args.kwargs["context"],tls.return_value)
                self.assertTrue(opener.call_args.args[0].get_header("Authorization").startswith("Basic "))
