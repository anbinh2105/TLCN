"""Run one Final V1 Validation cell in the exact read-only ML Docker image.

The container receives a minimal project view and exactly one Validation
horizon. Test data is neither mounted nor available from the image layers.
This launcher never builds/pulls an image and never writes project artifacts.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

from ml.final_v1.policy import ContractError, HISTORICAL_ITEMS, EXPERIMENT

IMAGE_ID = "sha256:e58aa0a0ffe771fb8d6d0e030ec2bffc4a9033b1a82f2c54cc6b96a5aedacecc"
TRAINING_RUN_ID = "final_v1_train_001"
COHORT_RUN_ID = "final_v1_cohorts_002"
CPU_LIMIT = 2
MEMORY_BYTES = 2 * 1024**3
HOST_RESERVE_BYTES = 2 * 1024**3
WORKER_SECONDS = 1800
ROOT = Path(__file__).resolve().parents[2]
EXPECTED_VERSIONS = {
    "numpy": "2.5.4", "pandas": "3.1.0", "pyarrow": "18.1.0",
    "scikit-learn": "1.8.0", "scipy": "1.16.3", "xgboost-cpu": "3.4.1",
    "joblib": "1.5.2", "pyspark": "4.1.1",
}


def require(condition, message):
    if not condition:
        raise ContractError(message)


def verify_pinned_runtime(runtime, *, python_executable, python_version, image_id, pyspark_version):
    """Fail closed on the exact Training-image runtime and imported Spark module."""
    require(python_executable == "/opt/ml-venv/bin/python" and python_version == "3.12.12",
            "Pinned Python runtime mismatch")
    require(image_id == IMAGE_ID, "Pinned Docker image identity mismatch")
    require(runtime.get("python") == python_version, "Training runtime Python metadata mismatch")
    require(runtime.get("pyspark") == pyspark_version == EXPECTED_VERSIONS["pyspark"],
            "PySpark import/version mismatch")
    for package, expected in EXPECTED_VERSIONS.items():
        if package == "xgboost-cpu":
            observed = runtime.get("xgboost")
            require(runtime.get("xgboost_distribution") == "xgboost-cpu",
                    "Expected the pinned CPU XGBoost distribution")
        else:
            observed = runtime.get(package)
        require(observed == expected, f"Pinned runtime mismatch for {package}: {observed!r}")
    return True


def _reject_links(path, *, recursive=False):
    path = Path(path)
    require(not path.is_symlink() and not (hasattr(path, "is_junction") and path.is_junction()),
            f"Linked mount source is forbidden: {path}")
    if recursive and path.is_dir():
        for item in path.rglob("*"):
            require(not item.is_symlink() and not (hasattr(item, "is_junction") and item.is_junction()),
                    f"Nested link in read-only mount: {item}")


def _source(root, relative, *, directory):
    root = Path(root).resolve(strict=True)
    path = root / relative
    _reject_links(path, recursive=directory)
    require(path.is_dir() if directory else path.is_file(), f"Missing mount source: {relative}")
    resolved = path.resolve(strict=True)
    require(resolved.is_relative_to(root), f"Mount source escaped project root: {relative}")
    return path


def _copy_authenticated_metadata(root, projection):
    """Copy only pinned config/schema/manifest metadata into a temporary view."""
    historical = dict(HISTORICAL_ITEMS)
    split_path = root / "ml/data/splits/_split_manifest.json"
    feature_path = root / "ml/reports/feature_selection/selected_features.yaml"
    protocol_path = root / "ml/config/tabular_protocol.yaml"
    experiment_path = root / "ml/config/experiment.yaml"
    candidate_path = root / f"ml/data/features/{EXPERIMENT}/train-validation/candidates/_candidate_schema.json"
    for path in (split_path, feature_path, protocol_path, experiment_path, candidate_path):
        _reject_links(path)
        require(path.is_file() and path.resolve().is_relative_to(root.resolve()), f"Missing/unsafe metadata input: {path}")

    split_raw = split_path.read_bytes()
    feature_raw = feature_path.read_bytes()
    protocol_raw = protocol_path.read_bytes()
    experiment_raw = experiment_path.read_bytes()
    candidate_raw = candidate_path.read_bytes()
    sha = lambda raw: hashlib.sha256(raw).hexdigest()
    require(sha(split_raw) == historical["split_manifest_sha256"], "Split manifest identity mismatch")
    require(sha(feature_raw) == historical["feature_manifest_sha256"], "Feature manifest identity mismatch")
    require(sha(protocol_raw) == historical["historical_protocol_sha256"], "Protocol identity mismatch")
    split = json.loads(split_raw)
    selection = yaml.safe_load(feature_raw)
    require(sha(experiment_raw) == split.get("config_sha256"), "Experiment config differs from split contract")
    require(sha(candidate_raw) == selection["provenance"]["candidate_schema_sha256"],
            "Candidate schema differs from frozen feature manifest")

    ml = Path(projection) / "ml"
    files = {
        "config/experiment.yaml": experiment_raw,
        "config/tabular_protocol.yaml": protocol_raw,
        "reports/feature_selection/selected_features.yaml": feature_raw,
        f"data/features/{EXPERIMENT}/train-validation/candidates/_candidate_schema.json": candidate_raw,
        "data/splits/_split_manifest.json": split_raw,
    }
    for relative, raw in files.items():
        target = ml / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)

    # Empty mount points are part of the deny-by-absence project projection.
    for relative in ("src", "final_v1", "validation_v1", f"models/final_runs/{TRAINING_RUN_ID}"):
        (ml / relative).mkdir(parents=True, exist_ok=True)


def build_mounts(root, projection, horizon, feature_set="minimal"):
    require(type(horizon) is int and horizon in (1, 3, 6), "Only Validation horizons 1/3/6 are allowed")
    require(feature_set in ("minimal", "core", "extended"), "Unknown frozen feature set")
    from ml.validation_v1.two_stage_validation import _inference_mounts
    return _inference_mounts(root, projection)


def docker_command(root, projection, *, algorithm, feature_set, horizon):
    require(algorithm in ("random_forest", "xgboost", "svr", "mlp"), "Unknown frozen algorithm")
    require(feature_set in ("minimal", "core", "extended"), "Unknown frozen feature set")
    from ml.validation_v1.two_stage_validation import _docker_inference_command
    return _docker_inference_command(root, projection, algorithm=algorithm,
                                     feature_set=feature_set, horizon=horizon)


def _windows_available_memory():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    if os.name != "nt":
        raise ContractError("Docker launcher is intended for the Windows operator host")
    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Cannot inspect Windows available RAM")
    return int(status.ullAvailPhys)


def _docker_value(args, runner=subprocess.run):
    result = runner(args, capture_output=True, text=True, check=False)
    require(result.returncode == 0, "Read-only Docker query failed: " + result.stderr[-1000:])
    return result.stdout.strip()


def run_one(*, algorithm, feature_set, horizon, runner=subprocess.run):
    from ml.validation_v1.two_stage_validation import run_one as two_stage_run_one
    return two_stage_run_one(algorithm=algorithm, feature_set=feature_set,
                             horizon=horizon, runner=runner)


def main(argv=None):
    from ml.validation_v1.two_stage_validation import main as two_stage_main
    return two_stage_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
