"""Tests that the artifact smoke launcher is independent of split readers."""
import ast
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from ml.validation_v1 import model_smoke


class ModelSmokeCommandTests(unittest.TestCase):
    def test_command_mounts_only_checkpoint_code_config_and_model_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "root"
            projection = Path(temp) / "projection"
            root.mkdir(); projection.mkdir()
            for rel in ("ml/src", "ml/final_v1", "ml/validation_v1"):
                (root / rel).mkdir(parents=True)
            for rel in ("ml/config/tabular_protocol.yaml",
                        "ml/reports/feature_selection/selected_features.yaml"):
                path = root / rel; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"synthetic")
            checkpoint = root / f"ml/models/final_runs/{model_smoke.TRAIN_RUN}/checkpoint.sqlite3"
            checkpoint.parent.mkdir(parents=True, exist_ok=True); checkpoint.write_bytes(b"synthetic")
            tasks = []
            for algo in ("random_forest", "xgboost", "svr", "mlp"):
                for feature in ("minimal", "core", "extended"):
                    for horizon in (1, 3, 6):
                        task = {"algorithm": algo, "feature_set": feature, "horizon": horizon}
                        tasks.append(task)
                        model_path = model_smoke.final._model_path(checkpoint.parent, task)
                        model_path.mkdir(parents=True, exist_ok=True)
            plan = SimpleNamespace(body={"tasks": tasks})
            (projection / "ml/config").mkdir(parents=True)
            (projection / "ml/config/tabular_protocol.yaml").touch()
            (projection / "ml/reports/feature_selection").mkdir(parents=True)
            (projection / "ml/reports/feature_selection/selected_features.yaml").touch()
            base = projection / f"ml/models/final_runs/{model_smoke.TRAIN_RUN}"
            base.mkdir(parents=True)
            for task in tasks:
                rel = model_smoke.final._model_path(checkpoint.parent, task).relative_to(checkpoint.parent)
                (base / rel).mkdir(parents=True, exist_ok=True)
            (base / "checkpoint.sqlite3").touch()
            cmd = model_smoke.build_command(root, projection, checkpoint, plan)

        self.assertIn("--network=none", cmd)
        self.assertIn("--read-only", cmd)
        self.assertIn("--pull=never", cmd)
        self.assertIn("--cpus=2", cmd)
        self.assertIn("--memory=2g", cmd)
        self.assertIn("--memory-swap=2g", cmd)
        self.assertEqual(cmd[cmd.index("--tmpfs") + 1], "/tmp:rw,exec,nosuid,nodev,size=256m")
        self.assertIn("--container-worker", cmd)
        self.assertNotIn("worker_main", " ".join(cmd))
        mounts = [cmd[i + 1] for i, val in enumerate(cmd[:-1]) if val == "--mount"]
        self.assertTrue(all(m.endswith(",readonly") for m in mounts))
        self.assertFalse(any("/data/" in m or "/splits/" in m or "/test/" in m.lower()
                             or "/preprocessing/" in m or "/cohorts/" in m for m in mounts))
        self.assertFalse(any("/opt/project," in m for m in mounts))
        model_mounts = [m for m in mounts if "/models/" in m]
        self.assertEqual(len(model_mounts), 37)  # checkpoint plus 36 cell directories

    def test_smoke_worker_has_no_validation_or_split_reader_calls(self):
        source = Path(model_smoke.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden = {"prepare_handoff", "_read_validation", "_validate_handoff",
                     "worker_evaluate", "worker_main", "run_one", "read_parquet"}
        calls = {node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
                 for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and (isinstance(node.func, ast.Name) or isinstance(node.func, ast.Attribute))}
        self.assertFalse(forbidden & calls)
        self.assertIn("--container-worker", source)


if __name__ == "__main__":
    unittest.main()
