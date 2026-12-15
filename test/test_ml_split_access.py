"""Test-access regression checks with mocks and temporary config files only.

Run: python -B -m unittest discover -s test -p test_ml_split_access.py
No Spark session, split dataset, model or prediction is created.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml/src"))
import common
import preprocessing


class SplitAccessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tlcn-split-access-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.lock = self.root / "lock.json"
        self.paths = [
            "ml/config/experiment.yaml",
            "ml/reports/feature_selection/selected_features.yaml",
            "ml/src/train_models.py",
            "ml/src/preprocessing.py",
        ]
        for name in self.paths:
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("fixture\n", encoding="utf-8")

    def write_lock(self, **changes):
        manifest = {
            "schema_version": 1,
            "status": "locked",
            "locked_at_utc": "2020-01-01T00:00:00Z",
            "files": {
                name: hashlib.sha256((self.root / name).read_bytes()).hexdigest()
                for name in self.paths
            },
        }
        manifest.update(changes)
        self.lock.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def require_test(self):
        common.require_split_access("test", purpose="evaluation",
                                    project_root=self.root, lock_manifest=self.lock)

    def test_train_validation_need_no_lock(self):
        for split in ("train", "validation"):
            common.require_split_access(split, purpose="preprocessing", project_root=self.root)
            common.require_split_access(split, purpose="evaluation", project_root=self.root)

    def test_missing_lock_denied(self):
        with self.assertRaisesRegex(PermissionError, "manifest is missing"):
            self.require_test()

    def test_boolean_allow_flag_is_not_a_lock(self):
        self.lock.write_text('{"allow_test": true}', encoding="utf-8")
        with self.assertRaises(PermissionError):
            self.require_test()

    def test_verified_lock_permits_final_evaluation_only(self):
        self.write_lock()
        self.require_test()
        with self.assertRaisesRegex(PermissionError, "preprocessing"):
            common.require_split_access("test", purpose="preprocessing",
                                        project_root=self.root, lock_manifest=self.lock)

    def test_changed_config_feature_order_or_training_code_invalidates_lock(self):
        for name in self.paths:
            with self.subTest(file=name):
                self.write_lock()
                p = self.root / name
                original = p.read_text(encoding="utf-8")
                p.write_text(original + "changed\n", encoding="utf-8")
                with self.assertRaisesRegex(PermissionError, "locked file changed"):
                    self.require_test()
                p.write_text(original, encoding="utf-8")

    def test_new_source_invalidates_lock(self):
        self.write_lock()
        (self.root / "ml/src/new_algorithm.py").write_text("fixture", encoding="utf-8")
        with self.assertRaises(PermissionError):
            self.require_test()

    def test_invalid_incomplete_and_future_locks_denied(self):
        for changes in [
            {"status": "draft"}, {"schema_version": True}, {"files": {}},
            {"locked_at_utc": "not-a-date"},
            {"locked_at_utc": "2020-01-01T00:00:00"},
            {"locked_at_utc": "2999-01-01T00:00:00Z"},
        ]:
            with self.subTest(changes=changes):
                self.write_lock(**changes)
                with self.assertRaises(PermissionError):
                    self.require_test()

    def test_lock_cannot_request_reading_test_artifacts(self):
        m = self.write_lock()
        m["files"]["ml/data/splits/test/data.parquet"] = "0" * 64
        self.lock.write_text(json.dumps(m), encoding="utf-8")
        with self.assertRaises(PermissionError):
            self.require_test()

    def test_unknown_split_rejected(self):
        with self.assertRaises(ValueError):
            common.require_split_access("all", purpose="evaluation")

    def test_preprocessing_test_denied_before_config_or_data(self):
        with patch.object(preprocessing, "load_experiment") as config:
            with self.assertRaises(PermissionError):
                preprocessing.run_checks(self.root, splits=("train", "test"))
        config.assert_not_called()
        spark = Mock()
        with self.assertRaises(PermissionError):
            preprocessing._split_pandas(spark, self.root, "primary", "test", 1, [])
        spark.read.parquet.assert_not_called()

    def test_default_preprocessing_checks_authorize_train_validation_only(self):
        with patch.object(preprocessing, "require_split_access", wraps=common.require_split_access) as guard, \
                patch.object(preprocessing, "load_experiment", side_effect=RuntimeError("stop before data")):
            with self.assertRaisesRegex(RuntimeError, "stop before data"):
                preprocessing.run_checks(self.root)
        self.assertEqual([c.args[0] for c in guard.call_args_list], ["train", "validation"])

    def test_train_only_fitting_and_transform_behavior(self):
        train = pd.DataFrame({"x": [1.0, np.nan, 3.0], "split": ["train"] * 3})
        prep = preprocessing.MedianScalerPreprocessor(["x"], scale=False).fit(train)
        held_out = pd.DataFrame({"x": [np.nan, 5.0], "split": ["validation"] * 2})
        np.testing.assert_allclose(prep.transform(held_out), [[2.0, 1.0], [5.0, 0.0]])
        scaled = preprocessing.MedianScalerPreprocessor(["x"], scale=True).fit(train)
        np.testing.assert_allclose(scaled.transform(held_out),
                                   [[0.0, 1.0],
                                    [3.0 / np.sqrt(2.0 / 3.0), 0.0]])
        for split in ("validation", "test"):
            frame = train.assign(split=split)
            with self.assertRaises(ValueError):
                preprocessing.MedianScalerPreprocessor(["x"], scale=True).fit(frame)
            with self.assertRaises(ValueError):
                preprocessing.XGBoostNativePreprocessor(["x"]).fit(frame)
            with self.assertRaises(ValueError):
                preprocessing.LSTMSequenceNormalizer(["x"]).fit(
                    np.ones((1, 24, 1)), splits=[split])


if __name__ == "__main__":
    unittest.main()
