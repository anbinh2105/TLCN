"""Synthetic checkpoint/resume tests for the Validation 2024 batch runner."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from ml.final_v1 import cohort
from ml.final_v1 import final_preprocessing_runner as prep
from ml.validation_v1 import two_stage_validation as two
from ml.validation_v1 import validation_batch as batch
from ml.validation_v1 import final_validation_runner as validation


def _fixture_plan():
    tasks = []
    states = {}
    for algorithm in ("random_forest", "xgboost", "svr", "mlp"):
        for feature_set in ("minimal", "core", "extended"):
            for horizon in (1, 3, 6):
                task_id = f"{algorithm}__{feature_set}__{horizon}"
                task = dict(id=task_id, algorithm=algorithm, feature_set=feature_set,
                            horizon=horizon, candidate_id="candidate")
                tasks.append(task)
                key = feature_set + "/" + str(horizon)
                states.setdefault(key, dict(sha256="a" * 64, context={
                    "cohort_content_sha256": "b" * 64,
                    "cohort_membership_sha256": "c" * 64,
                    "validation_membership_sha256": "d" * 64,
                }))
    return SimpleNamespace(sha256="e" * 64, body=dict(tasks=tasks, states=states))


def _synthetic_output(task, plan_sha, checkpoint_sha):
    h = task["horizon"]
    origins = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00"])
    frame = pd.DataFrame({
        "location_id": ["CAN_THO_URBAN_CENTER"] * 3,
        "forecast_origin": origins,
        "horizon_hours": [h] * 3,
        "feature_cutoff_time": origins - pd.Timedelta(hours=1),
        "target_time": origins + pd.Timedelta(hours=h),
        "target_water_level": [1.0, 3.0, 3.0],
        "target_usable": [True] * 3,
        "target_is_valid": [True] * 3,
        "experiment_id": [cohort.EXPERIMENT] * 3,
        "split": ["validation"] * 3,
    })
    frame = frame[prep.prep.SAMPLE_COLUMNS]
    frame["prediction"] = [1.0, 2.0, 4.0]
    metrics = validation.evaluation.regression_metrics(frame, horizon=h, n_eligible=3)
    prediction_rows = frame.copy()
    for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
        prediction_rows[name] = prediction_rows[name].map(lambda value: value.isoformat())
    return dict(training_run_id=validation.TRAINING_RUN_ID, task_id=task["id"],
        candidate_id=task["candidate_id"], algorithm=task["algorithm"],
        feature_set=task["feature_set"], horizon=h, split="validation_2024",
        plan_sha256=plan_sha, checkpoint_sha256=checkpoint_sha,
        frozen_selection_sha256=two.FROZEN_SELECTION_SHA256,
        predictions_written=False, train_or_validation_refit=False, test_accessed=False,
        row_count=3, metrics=metrics, prediction_rows=prediction_rows.to_dict(orient="records"),
        validation_membership_sha256="d" * 64,
        ordered_row_keys_sha256=two._ordered_key_digest(frame),
        validation_source_files=[{"path": "synthetic/validation.parquet", "sha256": "f" * 64}],
        model_metadata_sha256="1" * 64, preprocessing_sha256="a" * 64,
        docker_evidence={"memory.peak": "100", "memory.events": "oom 0\noom_kill 0"})


class ValidationBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "project"
        self.root.mkdir()
        self.output = self.root / "ml/models/validation_runs" / batch.RUN_ID
        self.checkpoint = self.root / "training.sqlite3"
        self.checkpoint.write_bytes(b"synthetic training checkpoint")
        self.plan = _fixture_plan()
        self.status = {"verified_artifacts": {
            t["id"]: {"metadata_sha256": "1" * 64, "inventory_sha256": "2" * 64}
            for t in self.plan.body["tasks"]}}
        self.checkpoint_sha = batch._sha_file(self.checkpoint)
        self.patches = [
            patch.object(batch.two, "ROOT", self.root),
            patch.object(batch.validation, "_checkpoint_plan",
                         return_value=(self.checkpoint, self.status, self.plan)),
            patch.object(batch, "_check_ram_and_docker", return_value=None),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def _runner(self, calls, fail=False):
        def run(**kwargs):
            task = next(t for t in self.plan.body["tasks"] if
                        (t["algorithm"], t["feature_set"], t["horizon"]) ==
                        (kwargs["algorithm"], kwargs["feature_set"], kwargs["horizon"]))
            calls.append(task["id"])
            if fail:
                raise RuntimeError("synthetic inference failure")
            return _synthetic_output(task, self.plan.sha256, self.checkpoint_sha)
        return run

    def test_one_cell_checkpoint_and_resume_skip_verified_success(self):
        calls = []
        state = batch.run_batch(root=self.root, output_dir=self.output, max_new_cells=1,
                                run_validation=True, cell_runner=self._runner(calls))
        self.assertEqual(len(calls), 1)
        self.assertEqual(sum(c["status"] == "SUCCESS" for c in state["cells"].values()), 1)
        self.assertEqual(sum(c["status"] == "PENDING" for c in state["cells"].values()), 35)
        first_success = next(k for k, c in state["cells"].items() if c["status"] == "SUCCESS")
        state = batch.run_batch(root=self.root, output_dir=self.output, max_new_cells=36,
                                run_validation=True, cell_runner=self._runner(calls))
        self.assertEqual(len(calls), 36)
        self.assertEqual(calls.count(first_success), 1)
        self.assertEqual(sum(c["status"] == "SUCCESS" for c in state["cells"].values()), 36)
        self.assertTrue((self.output / batch.CHECKPOINT_NAME).is_file())

    def test_failed_cell_is_terminal_and_not_retried(self):
        calls = []
        with self.assertRaisesRegex(RuntimeError, "synthetic inference failure"):
            batch.run_batch(root=self.root, output_dir=self.output, max_new_cells=1,
                            run_validation=True, cell_runner=self._runner(calls, fail=True))
        state = batch._load_checkpoint(self.output / batch.CHECKPOINT_NAME)
        failed = [k for k, c in state["cells"].items() if c["status"] == "FAILED"]
        self.assertEqual(len(failed), 1)
        with self.assertRaisesRegex(batch.ContractError, "explicit task-scoped retry"):
            batch.run_batch(root=self.root, output_dir=self.output, max_new_cells=1,
                            run_validation=True, cell_runner=self._runner(calls))
        self.assertEqual(len(calls), 1)

    def test_explicit_validation_opt_in_is_required(self):
        with self.assertRaisesRegex(batch.ContractError, "opt-in"):
            batch.run_batch(root=self.root, output_dir=self.output,
                            run_validation=False, cell_runner=lambda **kwargs: None)
        self.assertFalse(self.output.exists())

    def test_tampered_checkpoint_fails_closed(self):
        state = batch._initial_payload(self.plan, self.checkpoint_sha,
            self.status["verified_artifacts"])
        self.output.mkdir(parents=True)
        batch._write_new_atomic(self.output / batch.CHECKPOINT_NAME, state)
        path = self.output / batch.CHECKPOINT_NAME
        path.write_text(path.read_text(encoding="utf-8").replace("PENDING", "SUCCESS"), encoding="utf-8")
        with self.assertRaisesRegex(batch.ContractError, "checksum"):
            batch._load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
