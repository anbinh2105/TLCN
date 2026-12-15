"""Independent, read-only Docker smoke test for the 36 verified Final models.

The container receives source/config, the authenticated Final checkpoint, and
only model artifact directories. It does not mount or call Validation, Train,
split, or Test data readers. Synthetic predictors are created in memory.
"""
import argparse
import ctypes
import gc
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

import numpy as np

from ml.final_v1 import final_training_runner as final
from ml.final_v1.policy import ContractError
from ml.validation_v1 import docker_validation_runner as docker
from ml.validation_v1 import final_validation_runner as validation

TRAIN_RUN = "final_v1_train_001"
EXPECTED_CHECKPOINT_SHA = "9e3d2044bfdcb16592b4418016eea302bef6c8993c7da2864df094b57ab5e6c4"
EXPECTED_PLAN_SHA = "166dfd8806ca2838dc37a91751ebb4c41ad6aa849dc572456888259cf47f10d6"
ROOT = Path(__file__).resolve().parents[2]
MAX_SECONDS = 1800


def require(ok, message):
    if not ok:
        raise ContractError(message)


def _checked_plan(root):
    checkpoint, status, plan = validation._checkpoint_plan(root, TRAIN_RUN)
    require(status["counts"] == {"SUCCESS": 36}
            and len(status["verified_artifacts"]) == 36,
            "Smoke requires 36 checkpointed and verified model artifacts")
    require(plan.sha256 == EXPECTED_PLAN_SHA, "Frozen Training Plan SHA mismatch")
    require(final.prep.sha(checkpoint.read_bytes()) == EXPECTED_CHECKPOINT_SHA,
            "Frozen Training checkpoint SHA mismatch")
    require(len(plan.body["tasks"]) == 36, "Training Plan must contain 36 cells")
    return checkpoint, status, plan


def _cgroup_snapshot():
    result = {}
    for name in ("memory.current", "memory.peak", "memory.events", "cpu.stat"):
        try:
            result[name] = (Path("/sys/fs/cgroup") / name).read_text(encoding="ascii").strip()
        except OSError:
            result[name] = "NOT_AVAILABLE"
    return result


def run_container_smoke():
    """Run actual artifact verification/load/inference using synthetic X only."""
    require(os.name != "nt" and Path.cwd().resolve() == Path("/opt/project"),
            "Smoke worker must run inside the isolated Docker project projection")
    # Match the same pinned runtime contract used by the production Validation
    # worker. In particular, verify imported PySpark as well as package metadata.
    import pyspark
    sys.path.insert(0, "/opt/project/ml/src")
    import train_models
    runtime = train_models.library_versions("xgboost")
    runtime["scipy"] = importlib.metadata.version("scipy")
    docker.verify_pinned_runtime(
        runtime, python_executable=sys.executable,
        python_version=platform.python_version(),
        image_id=os.environ.get("TLCN_VALIDATION_IMAGE_ID"),
        pyspark_version=pyspark.__version__)
    root = Path("/opt/project")
    checkpoint, status, plan = _checked_plan(root)
    tasks = plan.body["tasks"]
    spark = None
    results = []
    try:
        for task in tasks:
            try:
                binding = plan.body["states"][task["feature_set"] + "/" + str(task["horizon"])]
                feature_order = binding["transformed_feature_order"]
                dimension = len(feature_order)
                require(dimension > 0 and len(set(feature_order)) == dimension,
                        "Invalid frozen transformed feature order")
                # Fixed synthetic matrix; no cohort or split values enter the smoke test.
                x = ((np.arange(5 * dimension, dtype=np.float64).reshape(5, dimension) % 23) - 11) / 11
                before = x.tobytes(order="C")
                if task["algorithm"] == "random_forest" and spark is None:
                    from pyspark.sql import SparkSession
                    spark = (SparkSession.builder.master("local[2]")
                             .appName("TLCN-Final-Model-Smoke")
                             .config("spark.sql.session.timeZone", "UTC")
                             .config("spark.ui.enabled", "false")
                             .getOrCreate())
                    spark.sparkContext.setLogLevel("ERROR")
                    jvm = spark.sparkContext._jvm
                    java_tmp = Path(jvm.java.lang.System.getProperty("java.io.tmpdir")).resolve()
                    require(java_tmp == Path("/tmp") and os.access(java_tmp, os.W_OK | os.X_OK),
                            "Spark java.io.tmpdir must be executable/writable /tmp")
                    mounts = Path("/proc/mounts").read_text(encoding="ascii")
                    tmp_mount = next((line for line in mounts.splitlines()
                                      if line.split()[1] == "/tmp"), "")
                    require(tmp_mount and "rw" in tmp_mount.split()[3].split(",")
                            and "noexec" not in tmp_mount.split()[3].split(","),
                            "Spark /tmp mount must be writable and executable")

                # _load_model performs verify_artifact() immediately before each
                # backend load and binds metadata/spec/state to this exact task.
                model, metadata = validation._load_model(root, checkpoint, status, plan, task, spark)
                require(task["id"] in status["verified_artifacts"],
                        "Model missing from canonical verified artifact inventory")
                if task["algorithm"] == "random_forest":
                    from pyspark.ml.linalg import Vectors
                    rows = [(i, Vectors.dense(row.tolist())) for i, row in enumerate(x)]
                    predicted = (model.transform(spark.createDataFrame(rows, ["_row", "features"]))
                                 .select("_row", "prediction").toPandas().sort_values("_row"))
                    require(predicted["_row"].tolist() == list(range(len(x))),
                            "RF synthetic prediction row order changed")
                    y = predicted["prediction"].to_numpy(dtype=np.float64)
                else:
                    y = np.asarray(model.predict(x), dtype=np.float64)
                require(y.shape == (len(x),) and np.isfinite(y).all(),
                        "Model produced wrong-shaped or nonfinite synthetic predictions")
                require(x.tobytes(order="C") == before, "Inference mutated synthetic predictors")
                results.append(dict(task_id=task["id"], algorithm=task["algorithm"],
                                    feature_set=task["feature_set"], horizon=task["horizon"],
                                    backend=metadata["serialization"], feature_count=dimension,
                                    synthetic_rows=len(x), output_shape=list(y.shape), finite=True))
                print("MODEL_SMOKE_PASS " + json.dumps(results[-1], sort_keys=True), flush=True)
                del model, x, y
                gc.collect()
            except Exception:
                print("MODEL_SMOKE_FAIL " + json.dumps(dict(task_id=task.get("id"),
                      completed=len(results), cgroup=_cgroup_snapshot()), sort_keys=True), flush=True)
                traceback.print_exc()
                raise
        require(len(results) == 36, "Smoke did not cover all frozen cells")
        snapshot = _cgroup_snapshot()
        events = snapshot.get("memory.events", "")
        require("oom 0" in events and "oom_kill 0" in events,
                "Docker cgroup reports an OOM event")
        print("MODEL_SMOKE_ALL_PASS " + json.dumps(dict(count=len(results), plan_sha256=plan.sha256,
              checkpoint_sha256=final.prep.sha(checkpoint.read_bytes()), cgroup=snapshot), sort_keys=True), flush=True)
        return results
    finally:
        if spark is not None:
            spark.stop()


def _mounts(root, projection, checkpoint, plan):
    """Exact RO mounts. No splits, datasets, preprocessing files, or parent project mount."""
    mounts = [(projection / "ml", "/opt/project/ml")]
    for relative, target in (
        ("ml/src", "/opt/project/ml/src"),
        ("ml/final_v1", "/opt/project/ml/final_v1"),
        ("ml/validation_v1", "/opt/project/ml/validation_v1"),
        ("ml/config/tabular_protocol.yaml", "/opt/project/ml/config/tabular_protocol.yaml"),
        ("ml/reports/feature_selection/selected_features.yaml",
         "/opt/project/ml/reports/feature_selection/selected_features.yaml"),
        (f"ml/models/final_runs/{TRAIN_RUN}/checkpoint.sqlite3",
         f"/opt/project/ml/models/final_runs/{TRAIN_RUN}/checkpoint.sqlite3"),
    ):
        mounts.append((docker._source(root, relative,
                                      directory=relative in {"ml/src", "ml/final_v1", "ml/validation_v1"}),
                       target))
    for task in plan.body["tasks"]:
        path = final._model_path(checkpoint.parent, task)
        relative = path.relative_to(root).as_posix()
        target = "/opt/project/" + relative
        mounts.append((docker._source(root, relative, directory=True), target))
    targets = [dest for _, dest in mounts]
    require(len(targets) == len(set(targets)), "Duplicate smoke mount target")
    require(not any("/data/" in target or "/splits/" in target or "/test/" in target.lower()
                    or "/preprocessing/" in target or "/cohorts/" in target
                    for target in targets), "Smoke mount set exposes data or preprocessing")
    return mounts


def build_command(root, projection, checkpoint, plan):
    mounts = _mounts(Path(root).resolve(strict=True), Path(projection).resolve(strict=True),
                     checkpoint, plan)
    args = ["docker", "run", "--pull=never", "--rm", "--network=none", "--read-only",
            "--cpus=2", "--memory=2g", "--memory-swap=2g", "--hostname=localhost",
            "--workdir=/opt/project", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=256m",
            "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "CUDA_VISIBLE_DEVICES=",
            "--env", "OMP_NUM_THREADS=2", "--env", "OPENBLAS_NUM_THREADS=2",
            "--env", "MKL_NUM_THREADS=2", "--env", "SPARK_LOCAL_HOSTNAME=localhost",
            "--env", "SPARK_LOCAL_DIRS=/tmp/spark",
            "--env", "TLCN_VALIDATION_IMAGE_ID=" + docker.IMAGE_ID,
            "--env", "TLCN_VALIDATION_HOST_PROJECT_ROOT=" + str(Path(root).resolve())]
    for source, target in mounts:
        args.extend(("--mount", f"type=bind,source={source.resolve()},target={target},readonly"))
    args.extend(("--entrypoint", "/usr/bin/timeout", docker.IMAGE_ID, "--signal=TERM",
                 "--kill-after=30s", str(MAX_SECONDS), "/opt/ml-venv/bin/python", "-B", "-u",
                 "-m", "ml.validation_v1.model_smoke", "--container-worker"))
    return args


def launch():
    require(os.name == "nt" and ROOT.resolve(strict=True) == ROOT,
            "Smoke launcher requires canonical Windows repository root")
    need = docker.MEMORY_BYTES + docker.HOST_RESERVE_BYTES
    available = docker._windows_available_memory()
    require(available >= need, f"BLOCKED_RAM: {available} bytes available; {need} required")
    require(not docker._docker_value(["docker", "ps", "-q"]),
            "Docker is busy with another running container; smoke was not started")
    daemon_memory = int(docker._docker_value(["docker", "info", "--format", "{{.MemTotal}}"]))
    require(daemon_memory >= docker.MEMORY_BYTES, "Docker daemon memory below 2 GiB")
    image = docker._docker_value(["docker", "image", "inspect", docker.IMAGE_ID, "--format", "{{.Id}}"])
    require(image == docker.IMAGE_ID, "Pinned Docker image absent/mismatched; no pull/build")
    checkpoint, status, plan = _checked_plan(ROOT)
    # Projection is only an empty mount skeleton. It contains no split manifest or data.
    with tempfile.TemporaryDirectory(prefix="tlcn-model-smoke-view-") as temp:
        projection = Path(temp) / "view"
        (projection / "ml/config").mkdir(parents=True)
        (projection / "ml/reports/feature_selection").mkdir(parents=True)
        (projection / "ml/config/tabular_protocol.yaml").touch()
        (projection / "ml/reports/feature_selection/selected_features.yaml").touch()
        for relative in ("src", "final_v1", "validation_v1"):
            (projection / "ml" / relative).mkdir(parents=True, exist_ok=True)
        model_root = projection / f"ml/models/final_runs/{TRAIN_RUN}"
        for task in plan.body["tasks"]:
            relative = final._model_path(checkpoint.parent, task).relative_to(checkpoint.parent)
            (model_root / relative).mkdir(parents=True, exist_ok=True)
        (model_root).mkdir(parents=True, exist_ok=True)
        # Empty target for the checkpoint file bind is prepared in the RO skeleton.
        (model_root / "checkpoint.sqlite3").touch()
        command = build_command(ROOT, projection, checkpoint, plan)
        # Enforce host reserve again immediately before container creation.
        available = docker._windows_available_memory()
        require(available >= need, f"BLOCKED_RAM: {available} bytes available; {need} required")
        proc = subprocess.run(command, capture_output=True, text=True, check=False,
                              timeout=MAX_SECONDS + 60)
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    require(proc.returncode == 0, f"Docker model smoke failed with exit code {proc.returncode}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic inference smoke with real verified Final model artifacts")
    parser.add_argument("--container-worker", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.container_worker:
            run_container_smoke()
            return 0
        return launch()
    except Exception as exc:
        print("BLOCKED: " + type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
