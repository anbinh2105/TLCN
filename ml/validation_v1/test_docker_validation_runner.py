"""Synthetic-only tests for the isolated Docker Validation launcher."""
from pathlib import Path
import importlib.metadata
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from ml.validation_v1 import docker_validation_runner as dvr


class DockerValidationLauncherTests(unittest.TestCase):
    def _fixture(self, root, projection, horizon=1):
        for relative in (
            "ml/src", "ml/final_v1", "ml/validation_v1",
            f"ml/models/final_runs/{dvr.TRAINING_RUN_ID}",
            f"ml/models/final_runs/{dvr.COHORT_RUN_ID}/preprocessing/minimal/horizon_{horizon}h",
            f"ml/data/splits/{dvr.EXPERIMENT}/validation/horizon_{horizon}h",
        ):
            (root / relative).mkdir(parents=True, exist_ok=True)
        state_dir = root / f"ml/models/final_runs/{dvr.COHORT_RUN_ID}/preprocessing/minimal/horizon_{horizon}h"
        (state_dir / "state.json").write_bytes(b"synthetic state")
        (state_dir / "state_manifest.json").write_bytes(b"synthetic state manifest")
        (projection / "ml/src").mkdir(parents=True, exist_ok=True)

    def test_mounts_are_exact_read_only_and_exclude_test_and_project_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            projection = Path(temp) / "projection"
            root.mkdir(); projection.mkdir()
            self._fixture(root, projection)
            mounts = dvr.build_mounts(root, projection, 1)
        targets = {target for _, target in mounts}
        self.assertIn("/opt/project/ml/models/final_runs/final_v1_train_001", targets)
        self.assertNotIn("/opt/project", targets)
        self.assertFalse(any("/test/" in target.lower() for target in targets))
        self.assertFalse(any("cv_runs" in target for target in targets))
        self.assertFalse(any("/cohorts/" in target for target in targets))
        self.assertFalse(any("/data/splits/" in target for target in targets))
        self.assertFalse(any("/preprocessing/" in target for target in targets))

    def test_docker_command_uses_pinned_image_network_none_and_read_only_mounts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            projection = Path(temp) / "projection"
            root.mkdir(); projection.mkdir()
            self._fixture(root, projection)
            args = dvr.docker_command(root, projection, algorithm="xgboost", feature_set="minimal", horizon=1)
        self.assertEqual(args[0:5], ["docker", "run", "-i", "--pull=never", "--rm"])
        self.assertIn("--network=none", args)
        self.assertIn("--pull=never", args)
        self.assertIn("--read-only", args)
        self.assertIn("--cpus=2", args)
        self.assertIn("--memory=2g", args)
        self.assertIn("--memory-swap=2g", args)
        self.assertIn(dvr.IMAGE_ID, args)
        tmpfs = args[args.index("--tmpfs") + 1]
        self.assertEqual(tmpfs, "/tmp:rw,exec,nosuid,nodev,size=256m")
        self.assertNotIn("noexec", tmpfs)
        self.assertIn("TLCN_VALIDATION_HOST_PROJECT_ROOT=" + str(root.resolve()), args)
        mount_values = [args[i + 1] for i, value in enumerate(args[:-1]) if value == "--mount"]
        self.assertTrue(mount_values)
        self.assertTrue(all(item.endswith(",readonly") for item in mount_values))
        self.assertFalse(any("/test/" in item.lower() for item in mount_values))
        self.assertTrue(any(item.endswith(
            "target=/opt/project/ml/models/final_runs/final_v1_train_001,readonly"
        ) for item in mount_values))
        self.assertFalse(any("/data/splits/" in item or "/preprocessing/" in item for item in mount_values))
        self.assertFalse(any("/cohorts/" in item for item in mount_values))
        self.assertFalse(any("D:\\TLCN,target=/opt/project," in item for item in mount_values))
        joined = " ".join(args)
        self.assertIn("/opt/ml-venv/bin/python", joined)
        self.assertIn("xgboost", joined)
        bootstrap = args[args.index("-c") + 1]
        self.assertIn("import pyspark,train_models", bootstrap)
        self.assertIn("train_models.library_versions('xgboost')", bootstrap)
        self.assertIn("from ml.validation_v1.two_stage_validation import worker_main", bootstrap)
        self.assertNotIn("final_validation_runner import main", bootstrap)
        self.assertNotIn("md.version('pyspark')", bootstrap)

    def test_inference_mounts_do_not_expose_frozen_preprocessing_states(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            projection = Path(temp) / "projection"
            root.mkdir(); projection.mkdir()
            self._fixture(root, projection, horizon=3)
            mounts = dvr.build_mounts(root, projection, 3, "core")
        self.assertFalse(any("/preprocessing/" in dest for _, dest in mounts))
        self.assertFalse(any("/data/splits/" in dest for _, dest in mounts))

    def test_missing_preprocessing_state_does_not_block_inference_projection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            projection = Path(temp) / "projection"
            root.mkdir(); projection.mkdir()
            self._fixture(root, projection, horizon=1)
            state_dir = root / f"ml/models/final_runs/{dvr.COHORT_RUN_ID}/preprocessing/minimal/horizon_1h"
            for leaf in state_dir.iterdir():
                leaf.unlink()
            state_dir.rmdir()
            args = dvr.docker_command(root, projection, algorithm="xgboost", feature_set="minimal", horizon=1)
        self.assertIn("worker_main", args[args.index("-c") + 1])

    def test_unexpected_files_in_unmounted_preprocessing_state_are_not_exposed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            projection = Path(temp) / "projection"
            root.mkdir(); projection.mkdir()
            self._fixture(root, projection, horizon=1)
            state_dir = root / f"ml/models/final_runs/{dvr.COHORT_RUN_ID}/preprocessing/minimal/horizon_1h"
            (state_dir / "unexpected.bin").write_bytes(b"unexpected")
            args = dvr.docker_command(root, projection, algorithm="xgboost", feature_set="minimal", horizon=1)
        mounts = [args[i + 1] for i, value in enumerate(args[:-1]) if value == "--mount"]
        self.assertFalse(any("/preprocessing/" in item for item in mounts))

    def test_library_versions_falls_back_to_imported_pyspark_version_without_metadata(self):
        sys.path.insert(0, str(dvr.ROOT / "ml/src"))
        import train_models
        pyspark_module = ModuleType("pyspark")
        pyspark_module.__version__ = "4.1.1"
        pinned = {
            "numpy": "2.5.4", "pandas": "3.1.0", "pyarrow": "18.1.0",
            "scikit-learn": "1.8.0", "joblib": "1.5.2", "xgboost-cpu": "3.4.1",
        }

        def version(name):
            if name in ("pyspark", "xgboost"):
                raise importlib.metadata.PackageNotFoundError(name)
            return pinned[name]

        with patch.object(train_models, "version", side_effect=version), \
             patch.object(train_models.platform, "python_version", return_value="3.12.12"), \
             patch.dict(sys.modules, {"pyspark": pyspark_module}):
            runtime = train_models.library_versions("xgboost")
        runtime["scipy"] = "1.16.3"
        self.assertEqual(runtime["pyspark"], "4.1.1")
        self.assertTrue(dvr.verify_pinned_runtime(runtime, python_executable="/opt/ml-venv/bin/python",
            python_version="3.12.12", image_id=dvr.IMAGE_ID, pyspark_version=pyspark_module.__version__))

    def test_missing_pyspark_module_fails_closed_when_distribution_metadata_is_missing(self):
        sys.path.insert(0, str(dvr.ROOT / "ml/src"))
        import train_models
        pinned = {
            "numpy": "2.5.4", "pandas": "3.1.0", "pyarrow": "18.1.0",
            "scikit-learn": "1.8.0", "joblib": "1.5.2", "xgboost-cpu": "3.4.1",
        }

        def version(name):
            if name in ("pyspark", "xgboost"):
                raise importlib.metadata.PackageNotFoundError(name)
            return pinned[name]

        with patch.object(train_models, "version", side_effect=version), \
             patch.dict(sys.modules, {"pyspark": None}):
            with self.assertRaises(ModuleNotFoundError):
                train_models.library_versions("xgboost")

    def test_wrong_imported_pyspark_version_is_rejected(self):
        runtime = {
            "python": "3.12.12", "numpy": "2.5.4", "pandas": "3.1.0",
            "pyarrow": "18.1.0", "scikit-learn": "1.8.0", "scipy": "1.16.3",
            "xgboost": "3.4.1", "xgboost_distribution": "xgboost-cpu",
            "joblib": "1.5.2", "pyspark": "3.5.0",
        }
        with self.assertRaises(dvr.ContractError):
            dvr.verify_pinned_runtime(runtime, python_executable="/opt/ml-venv/bin/python",
                python_version="3.12.12", image_id=dvr.IMAGE_ID, pyspark_version="3.5.0")

    def test_no_validation_horizon_is_mounted_in_inference_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            projection = Path(temp) / "projection"
            root.mkdir(); projection.mkdir()
            self._fixture(root, projection, horizon=3)
            mounts = dvr.build_mounts(root, projection, 3)
        targets = [target for _, target in mounts]
        self.assertFalse(any("/data/splits/" in target for target in targets))
        self.assertFalse(any("horizon_1h" in target or "horizon_3h" in target or "horizon_6h" in target
                             for target in targets))

    def test_invalid_horizon_and_algorithm_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            projection = Path(temp) / "projection"
            root.mkdir(); projection.mkdir()
            self._fixture(root, projection)
            with self.assertRaises(dvr.ContractError):
                dvr.build_mounts(root, projection, 2025)
            with self.assertRaises(dvr.ContractError):
                dvr.docker_command(root, projection, algorithm="unknown", feature_set="minimal", horizon=1)

    def test_projected_metadata_is_allowlisted_and_hash_checked(self):
        import hashlib
        import json
        import yaml
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            projection = Path(temp) / "view"
            files = {
                "ml/data/splits/_split_manifest.json": b'{"config_sha256":"CONFIG"}',
                "ml/reports/feature_selection/selected_features.yaml": b"provenance:\n  candidate_schema_sha256: CANDIDATE\n",
                "ml/config/tabular_protocol.yaml": b"protocol",
                "ml/config/experiment.yaml": b"experiment",
                f"ml/data/features/{dvr.EXPERIMENT}/train-validation/candidates/_candidate_schema.json": b"candidate",
            }
            dig = lambda value: hashlib.sha256(value).hexdigest()
            files["ml/data/splits/_split_manifest.json"] = json.dumps(
                {"config_sha256": dig(files["ml/config/experiment.yaml"])}
            ).encode()
            files["ml/reports/feature_selection/selected_features.yaml"] = yaml.safe_dump(
                {"provenance": {"candidate_schema_sha256": dig(files[
                    f"ml/data/features/{dvr.EXPERIMENT}/train-validation/candidates/_candidate_schema.json"])}}
            ).encode()
            historical = (
                ("split_manifest_sha256", dig(files["ml/data/splits/_split_manifest.json"])),
                ("feature_manifest_sha256", dig(files["ml/reports/feature_selection/selected_features.yaml"])),
                ("historical_protocol_sha256", dig(files["ml/config/tabular_protocol.yaml"])),
            )
            for relative, raw in files.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            with patch.object(dvr, "HISTORICAL_ITEMS", historical):
                dvr._copy_authenticated_metadata(root, projection)
            copied = projection / "ml"
            self.assertTrue((copied / "data/splits/_split_manifest.json").is_file())
            self.assertTrue((copied / f"data/features/{dvr.EXPERIMENT}/train-validation/candidates/_candidate_schema.json").is_file())
            self.assertFalse(any(p.name.lower() == "test" for p in copied.rglob("*")))
            self.assertFalse(any(p.suffix == ".parquet" for p in copied.rglob("*")))


if __name__ == "__main__":
    unittest.main()
