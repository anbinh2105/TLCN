"""Sequential ML V1 CV supervisor and single-task worker.

Import/help/plan never fit. SQLite lives on the host; workers receive no DB or
Docker socket. Only explicit run/worker opt-ins execute. Models and fold states
remain in worker memory. Checkpoints contain operational evidence, not models.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
IMAGE_ID = "sha256:e58aa0a0ffe771fb8d6d0e030ec2bffc4a9033b1a82f2c54cc6b96a5aedacecc"
EXPERIMENT = "ml_v1_tide_2021_2025"
WORKER_SECONDS = 3600  # Includes preflight/predict; estimator has its own 1800s deadline.
RESULT_PREFIX = "CV_TASK_RESULT "
TIMEOUT_PREFIX = "CV_FIT_TIMEOUT "
EXPECTED_VERSIONS = {"python": "3.12.12", "pyspark": "4.1.1", "scikit-learn": "1.8.0", "xgboost": "3.4.1"}


class CheckpointError(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def trainer():
    import train_models
    return train_models


def task_id(task):
    return "__".join(str(task[k]) for k in
                     ("experiment_id", "algorithm", "feature_set", "horizon", "candidate_id", "fold_id"))


def task_plan(protocol):
    t = trainer()
    t.validate_tabular_protocol(protocol)
    require_cv_resources(protocol)
    tasks = []
    for algorithm in t.ALGORITHMS:
        for feature_set in protocol["scope"]["feature_sets"]:
            for horizon in protocol["scope"]["horizons"]:
                for candidate in protocol["algorithms"][algorithm]["candidates"]:
                    spec = t.protocol_spec(protocol, algorithm, candidate["id"], feature_set, horizon)
                    for fold in protocol["folds"]:
                        task = dict(experiment_id=spec.experiment_id, algorithm=algorithm, feature_set=feature_set,
                                    horizon=horizon, candidate_id=candidate["id"], fold_id=fold["id"],
                                    hyperparameters=spec.hyperparameters, seed=spec.seed)
                        task["task_id"] = task_id(task)
                        tasks.append(json.loads(canonical(task)))
    if len(tasks) != protocol["budget"]["cv_estimator_fits"] or len({x["task_id"] for x in tasks}) != 144:
        raise ValueError("Expected exactly 144 unique CV tasks, not final training")
    return tasks


def require_cv_resources(protocol):
    resources = protocol["resources"]
    expected = dict(image_id=IMAGE_ID, concurrency=1, cpu_limit=2, memory_limit_mib=2048,
                    spark_master="local[2]", spark_driver_memory="1g", spark_session_timezone="UTC",
                    omp_threads=2, blas_threads=2, per_fit_wall_seconds=1800,
                    timeout_enforcement="isolated_process_gnu_timeout",
                    timeout_argv_prefix=["/usr/bin/timeout", "--signal=TERM", "--kill-after=30s", "1800", "/opt/ml-venv/bin/python"])
    if any(resources.get(k) != v for k, v in expected.items()):
        raise PermissionError("CV deployment limits/deadline differ from the approved protocol")


def checked_file(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise PermissionError("Non-project identity path")
    actual = root / path
    if actual.is_symlink() or actual.resolve() != actual or not actual.is_file():
        raise PermissionError("Missing/linked identity input")
    return actual


def build_identity(project_root=ROOT):
    """Metadata/SHA checks only; NEVER creates or serializes a scan receipt."""
    t = trainer()
    root = Path(project_root).resolve()
    protocol = t.load_tabular_protocol(root)
    require_cv_resources(protocol)
    if protocol["resources"]["image_id"] != IMAGE_ID:
        raise PermissionError("Unapproved CV image")
    _, contracts, _ = t.prep.prepare_row_preflight(root)
    contract = contracts[("train", 1)]
    manifest = contract.split_manifest
    files = {p.relative_to(root).as_posix(): file_sha(p) for p in sorted((root / "ml/src").glob("*.py"))}
    required = {"train_models.py", "model_factory.py", "tabular_protocol.py", "resource_monitor.py",
                "resource_gates.py", "temporal_cv.py", "model_artifacts.py", "cv_runner.py"}
    if not required <= {Path(p).name for p in files}:
        raise PermissionError("Incomplete CV implementation roster")
    for relative in ("ml/config/experiment.yaml", "ml/config/tabular_protocol.yaml",
                     "ml/reports/feature_selection/selected_features.yaml", "ml/data/splits/_split_manifest.json"):
        files[relative] = file_sha(checked_file(root, relative))
    candidate = root / "ml/data/features" / EXPERIMENT / "train-validation/candidates"
    expected_inputs = manifest["input_sha256"]
    if {p.relative_to(root).as_posix() for p in candidate.glob("*.parquet")} != set(expected_inputs):
        raise PermissionError("Candidate Parquet roster differs from pinned lineage")
    for relative, recorded in expected_inputs.items():
        if not relative.startswith(f"ml/data/features/{EXPERIMENT}/train-validation/candidates/"):
            raise PermissionError("No Gold/Test or arbitrary candidate paths")
        observed = file_sha(checked_file(root, relative))
        if observed != recorded:
            raise PermissionError("Candidate checksum differs from pinned lineage")
    for path in candidate.rglob("*"):
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            files[relative] = file_sha(checked_file(root, relative))
    for relative, recorded in manifest["output_sha256"].items():
        relative = "ml/data/splits/" + relative
        observed = file_sha(checked_file(root, relative))
        if observed != recorded:
            raise PermissionError("Split checksum changed")
        files[relative] = observed
    return dict(schema_version=1, experiment_id=EXPERIMENT, image_id=IMAGE_ID,
                protocol_id=protocol["protocol_id"], protocol_sha256=files["ml/config/tabular_protocol.yaml"],
                split_manifest_sha256=contract.split_manifest_sha256, files_sha256=files,
                implementation_sha256={Path(k).name: v for k, v in files.items() if k.startswith("ml/src/")},
                feature_sets=manifest["feature_sets"], resources=protocol["resources"],
                folds=protocol["folds"], preprocessing=protocol["preprocessing"],
                worker_wall_seconds=WORKER_SECONDS), protocol


def safe_run_path(root, run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError("Use a simple explicit run ID")
    root = Path(root).resolve()
    target = root / "ml/models/cv_runs" / EXPERIMENT / run_id
    current = target
    while current != root:
        if current.is_symlink() or current.is_junction():
            raise PermissionError("No linked checkpoint paths")
        current = current.parent
    if target.resolve() != target:
        raise PermissionError("Checkpoint escapes its private run directory")
    return target


class FileLock:
    """OS-released lock; stale files never grant ownership and are not deleted."""
    def __init__(self, path):
        self.path, self.fd = Path(path), None

    def __enter__(self):
        if self.path.is_symlink() or self.path.is_junction():
            raise CheckpointError("Linked lock file")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(self.fd); self.fd = None
            raise CheckpointError("Another supervisor owns this lock") from exc
        return self

    def __exit__(self, *args):
        if self.fd is not None:
            if os.name == "nt":
                import msvcrt
                os.lseek(self.fd, 0, os.SEEK_SET)
                msvcrt.locking(self.fd, msvcrt.LK_UNLCK, 1)
            os.close(self.fd); self.fd = None


DDL = {
    "meta": "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "tasks": "CREATE TABLE tasks (id TEXT PRIMARY KEY, ordinal INTEGER NOT NULL UNIQUE, body TEXT NOT NULL)",
    "attempts": ("CREATE TABLE attempts (id TEXT PRIMARY KEY, task_id TEXT NOT NULL UNIQUE REFERENCES tasks(id), "
                 "container TEXT NOT NULL UNIQUE, started TEXT NOT NULL, finished TEXT, status TEXT NOT NULL "
                 "CHECK(status IN ('running','success','failed')), payload TEXT, payload_sha TEXT)"),
    "events": ("CREATE TABLE events (seq INTEGER PRIMARY KEY, attempt_id TEXT NOT NULL REFERENCES attempts(id), "
               "body TEXT NOT NULL, previous_sha TEXT NOT NULL, sha TEXT NOT NULL)")}


class Checkpoint:
    def __init__(self, root, run_id, identity, plan, *, create=False):
        self.path = safe_run_path(root, run_id)
        self.run_id, self.identity, self.plan, self.create = run_id, identity, plan, create
        self.tasks = {x["task_id"]: x for x in plan}
        self.db = None

    def __enter__(self):
        if not self.create and not (self.path / "checkpoint.sqlite3").is_file():
            raise CheckpointError("Resume/status requires an existing checkpoint")
        self.lock = FileLock(self.path / "supervisor.lock")
        self.lock.__enter__()
        try:
            file = self.path / "checkpoint.sqlite3"
            if file.is_symlink() or file.is_junction():
                raise CheckpointError("Linked database")
            if self.create:
                fd = os.open(file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(fd)
            elif not file.is_file():
                raise CheckpointError("Resume requires an existing checkpoint")
            self.db = sqlite3.connect(file, timeout=0, isolation_level=None)
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA trusted_schema=OFF")
            self.db.execute("PRAGMA synchronous=FULL")
            if self.create:
                with self.transaction():
                    for sql in DDL.values():self.db.execute(sql)
                    meta = dict(schema_version="1", run_id=self.run_id, identity=canonical(self.identity),
                                identity_sha=digest(self.identity), plan_sha=digest(self.plan))
                    self.db.executemany("INSERT INTO meta VALUES (?,?)", meta.items())
                    self.db.executemany("INSERT INTO tasks VALUES (?,?,?)",
                        [(x["task_id"], i, canonical(x)) for i, x in enumerate(self.plan)])
            self.validate()
            return self
        except Exception:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, *args):
        if self.db is not None:self.db.close();self.db = None
        self.lock.__exit__(*args)

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def _event(self, attempt_id, body):
        row = self.db.execute("SELECT sha FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        previous = row[0] if row else "0" * 64
        encoded = canonical(body)
        self.db.execute("INSERT INTO events(attempt_id,body,previous_sha,sha) VALUES (?,?,?,?)",
                        (attempt_id, encoded, previous, digest([previous, body])))

    def validate(self):
        try:
            if self.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise CheckpointError("SQLite integrity check failed")
            objects = list(self.db.execute("SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
            if {r["name"]: r["sql"] for r in objects if r["type"] == "table"} != DDL or any(r["type"] != "table" for r in objects):
                raise CheckpointError("Unrecognized database schema/triggers/views")
            meta = dict(self.db.execute("SELECT key,value FROM meta"))
            expected = dict(schema_version="1", run_id=self.run_id, identity=canonical(self.identity),
                            identity_sha=digest(self.identity), plan_sha=digest(self.plan))
            if meta != expected:raise CheckpointError("Checkpoint source/config/image/plan identity mismatch")
            rows = list(self.db.execute("SELECT * FROM tasks ORDER BY ordinal"))
            if [(r["id"], r["ordinal"], r["body"]) for r in rows] != [(t["task_id"], i, canonical(t)) for i, t in enumerate(self.plan)]:
                raise CheckpointError("Checkpoint task plan changed")
            attempts = {r["id"]: dict(r) for r in self.db.execute("SELECT * FROM attempts")}
            transitions = {a: [] for a in attempts}
            previous = "0" * 64
            for seq, row in enumerate(self.db.execute("SELECT * FROM events ORDER BY seq"), 1):
                body = json.loads(row["body"])
                if (row["seq"] != seq or row["previous_sha"] != previous or row["sha"] != digest([previous, body])
                        or row["attempt_id"] not in attempts):
                    raise CheckpointError("Checkpoint event history corrupt")
                transitions[row["attempt_id"]].append(body)
                previous = row["sha"]
            successes = []
            for aid, row in attempts.items():
                if row["task_id"] not in self.tasks:raise CheckpointError("Unknown task attempt")
                events = transitions[aid]
                first = dict(state="running", task_id=row["task_id"], container=row["container"], at=row["started"])
                if not events or events[0] != first:raise CheckpointError("Attempt start evidence changed")
                if row["status"] == "running":
                    if len(events) != 1 or any(row[k] is not None for k in ("finished", "payload", "payload_sha")):
                        raise CheckpointError("Interrupted task cannot be success")
                else:
                    payload = json.loads(row["payload"])
                    if (len(events) != 2 or row["payload_sha"] != digest(payload)
                            or events[1] != dict(state=row["status"], at=row["finished"], payload_sha=row["payload_sha"])):
                        raise CheckpointError("Attempt completion evidence changed")
                    self._validate_payload(aid, row, payload)
                    if row["status"] == "success":successes.append(payload)
            self._same_cohorts(successes)
        except (sqlite3.DatabaseError, KeyError, TypeError, ValueError) as exc:
            raise CheckpointError("Corrupt/incompatible checkpoint; do not overwrite") from exc

    def _validate_payload(self, aid, row, payload):
        if (payload["attempt_id"] != aid or payload["run_id"] != self.run_id or payload["task_id"] != row["task_id"]
                or payload["identity_sha256"] != digest(self.identity) or payload["status"] != row["status"]):
            raise CheckpointError("Result identity mismatch")
        if row["status"] == "success":
            validate_success(payload, self.tasks[row["task_id"]], self.identity, execution=True)
            if payload["execution"]["container"] != row["container"]:
                raise CheckpointError("Container/attempt evidence mismatch")
        elif not payload.get("error", {}).get("classification") or not payload["error"].get("summary"):
            raise CheckpointError("Failure diagnostics required")

    def _same_cohorts(self, payloads):
        seen = {}
        for result in payloads:
            task = self.tasks[result["task_id"]]
            key = (task["horizon"], task["fold_id"])
            value = (result["metrics"]["cohort_digest"], result["metrics"]["n_evaluated"])
            if key in seen and seen[key] != value:raise CheckpointError("Cannot mix different keyed Tune cohorts")
            seen[key] = value

    def attempts(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM attempts ORDER BY rowid")]

    def state(self, tid):
        if tid not in self.tasks:raise ValueError("Unknown task")
        row = self.db.execute("SELECT status FROM attempts WHERE task_id=? ORDER BY rowid DESC LIMIT 1", (tid,)).fetchone()
        return row[0] if row else "pending"

    def claim(self, tid):
        self.validate()
        if self.state(tid) != "pending":raise CheckpointError("Only pending tasks may start; never silently retry/overwrite")
        if self.db.execute("SELECT 1 FROM attempts WHERE status='running'").fetchone():
            raise CheckpointError("A running/interrupted attempt requires explicit recovery")
        aid = uuid.uuid4().hex
        container = "tlcn-ml-cv-" + digest(self.run_id)[:8] + "-" + aid[:12]
        started = utc()
        with self.transaction():
            self.db.execute("INSERT INTO attempts VALUES (?,?,?,?,NULL,'running',NULL,NULL)", (aid, tid, container, started))
            self._event(aid, dict(state="running", task_id=tid, container=container, at=started))
        return dict(attempt_id=aid, task_id=tid, container=container)

    def finish(self, aid, payload):
        self.validate()
        row = self.db.execute("SELECT * FROM attempts WHERE id=?", (aid,)).fetchone()
        if row is None or row["status"] != "running":raise CheckpointError("Only a running attempt can finish once")
        if payload.get("status") not in ("success", "failed"):raise CheckpointError("Invalid terminal status")
        target = dict(row);target["status"] = payload["status"]
        self._validate_payload(aid, target, payload)
        if payload["status"] == "success":
            self._same_cohorts([json.loads(r["payload"]) for r in self.attempts() if r["status"] == "success"] + [payload])
        encoded, completed = canonical(payload), utc()
        with self.transaction():
            self.db.execute("UPDATE attempts SET status=?,finished=?,payload=?,payload_sha=? WHERE id=? AND status='running'",
                            (payload["status"], completed, encoded, digest(payload), aid))
            self._event(aid, dict(state=payload["status"], at=completed, payload_sha=digest(payload)))


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_success(payload, task, identity, *, execution=False):
    try:
        metrics, info, repro = payload["metrics"], payload["diagnostics"], payload["reproducibility"]
        if (payload["schema_version"] != 1 or payload["task"] != task or payload["image_id"] != IMAGE_ID
                or payload["implementation_sha256"] != identity["implementation_sha256"]
                or any(payload["versions"].get(k) != v for k, v in EXPECTED_VERSIONS.items())
                or payload["versions"].get("xgboost_distribution") != "xgboost-cpu"):
            raise ValueError("Worker identity/runtime mismatch")
        for key in ("mae", "rmse"):
            if type(metrics[key]) not in (float, int) or not math.isfinite(metrics[key]) or metrics[key] < 0:
                raise ValueError("Invalid selection metric")
        if (type(metrics["n_evaluated"]) is not int or metrics["n_evaluated"] <= 0
                or type(metrics["coverage"]) not in (float, int) or type(metrics["n_eligible"]) is not int
                or metrics["n_evaluated"] != metrics["n_eligible"] or metrics["coverage"] != 1.0
                or metrics["n_evaluated"] != info["tune_rows"] or not is_sha(metrics["cohort_digest"])
                or metrics.get("pilot", False) or metrics.get("resource_gate", False)):
            raise ValueError("Partial/unidentified/non-CV cohort")
        names = identity["feature_sets"][task["feature_set"]]
        indicators = info["indicator_features"]
        fold = next(f for f in identity["folds"] if f["id"] == task["fold_id"])
        if (info["predictor_order"] != names or len(indicators) != len(set(indicators))
                or any(n not in names for n in indicators)
                or indicators != [n for n in names if n in indicators]
                or info["transformed_dimension"] != len(names) + len(indicators)
                or type(info["fit_rows"]) is not int or info["fit_rows"] <= 0
                or info["scaler_fit_rows"] != info["fit_rows"]
                or info["numeric_scaled"] != (task["algorithm"] in ("svr", "mlp"))
                or info["alignment"] != "PASS" or info["preflight"] != "PASS"
                or repro["cohort_digest"] != metrics["cohort_digest"] or repro["fold"] != fold
                or repro["algorithm"] != task["algorithm"] or repro["feature_set"] != task["feature_set"]
                or repro["horizon_hours"] != task["horizon"] or repro["candidate_id"] != task["candidate_id"]
                or repro["experiment_id"] != task["experiment_id"] or repro["seed"] != task["seed"]
                or repro["hyperparameters"] != task["hyperparameters"]
                or repro["preprocessing_policy"] != identity["preprocessing"]
                or repro["pilot"] is not False or repro["selection_eligible"] is not True
                or repro["split_manifest_sha256"] != identity["split_manifest_sha256"]
                or repro["protocol_sha256"] != identity["protocol_sha256"]):
            raise ValueError("Fold/preprocessing/source evidence mismatch")
        for key in ("elapsed_seconds", "preflight_seconds", "preprocessing_seconds"):
            if type(info[key]) not in (int, float) or not math.isfinite(info[key]) or info[key] < 0:
                raise ValueError("Invalid elapsed time")
        required = {"train_models.py", "model_factory.py", "tabular_protocol.py", "resource_monitor.py",
                    "resource_gates.py", "temporal_cv.py", "model_artifacts.py", "common.py", "preprocessing.py", "evaluate_models.py"}
        if set(repro["implementation_sha256"]) != required or repro["implementation_provenance_version"] != 2:
            raise ValueError("Incomplete CV reproducibility implementation roster")
        for name, value in repro["implementation_sha256"].items():
            if identity["implementation_sha256"].get(name) != value:raise ValueError("CV implementation changed")
        if execution:
            evidence = payload["execution"]
            expected = dict(image_id=IMAGE_ID, exit_code=0, oom_killed=False, timed_out=False,
                            memory_bytes=2147483648, memory_swap_bytes=2147483648,
                            nano_cpus=2000000000, network="none", project_readonly=True)
            if any(evidence.get(k) != v for k, v in expected.items()):raise ValueError("Unsafe/incomplete Docker evidence")
            labels = evidence["labels"]
            if labels != dict(run_id=payload["run_id"], task_id=payload["task_id"], attempt_id=payload["attempt_id"]):
                raise ValueError("Execution labels mismatch")
            if payload.get("memory", {}).get("events", {}).get("oom", 0) or payload.get("memory", {}).get("events", {}).get("oom_kill", 0):
                raise ValueError("OOM is never a successful CV attempt")
        canonical(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointError("Incomplete/incompatible success evidence") from exc


def select_cell(store, protocol, algorithm, feature_set, horizon):
    store.validate()
    tasks = [t for t in store.plan if (t["algorithm"], t["feature_set"], t["horizon"]) == (algorithm, feature_set, horizon)]
    if len(tasks) != 4:raise ValueError("Selection cell must contain exactly four tasks")
    rows = []
    for task in tasks:
        matches = [a for a in store.attempts() if a["task_id"] == task["task_id"]]
        if not matches or matches[-1]["status"] == "running":return dict(status="incomplete")
        result = json.loads(matches[-1]["payload"])
        classification = result.get("error", {}).get("classification", "failed")
        status = "success" if result["status"] == "success" else classification if classification in ("nonconverged", "timeout", "oom") else "failed"
        spec = trainer().protocol_spec(protocol, algorithm, task["candidate_id"], feature_set, horizon)
        rows.append(dict(candidate_id=task["candidate_id"], fold_id=task["fold_id"], identity=spec.identity,
                         status=status, metrics=result.get("metrics")))
    try:
        selection = trainer().select_cv_candidate(protocol, algorithm, feature_set, horizon, rows)
    except ValueError as exc:
        return dict(status="blocked", reason=str(exc))
    return dict(status="selected", selection=selection)


def classify(exc):
    message = str(exc).lower()
    if isinstance(exc, MemoryError):return "oom"
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):return "timeout"
    if "nonconverg" in message or "did not converge" in message:return "nonconverged"
    return "failed"


def failure(task, run_id, aid, identity, classification, summary, **extra):
    return dict(schema_version=1, run_id=run_id, attempt_id=aid, task_id=task["task_id"], task=task,
                identity_sha256=digest(identity), status="failed",
                implementation_sha256=identity["implementation_sha256"], expected_image_id=identity["image_id"],
                versions=None,
                error=dict(classification=classification, summary=summary[:8000]), **extra)


WATCHDOG = """import os,signal,sys
parent=int(sys.argv[1]);task=sys.argv[2]
def expired(signum,frame):
 os.write(1,('CV_FIT_TIMEOUT '+task+'\\n').encode())
 os.kill(parent,signal.SIGKILL)
 raise SystemExit(124)
signal.signal(signal.SIGTERM,expired)
ready=int(sys.argv[3]);os.write(ready,b'ready');os.close(ready)
sys.stdin.buffer.read()  # EOF is cancellation, not a timeout signal.
"""


class FitDeadline:
    """GNU timeout guardian starts exactly at estimator fit, not at preflight."""
    def __init__(self, prefix, task):
        self.prefix, self.task, self.process = list(prefix), task, None

    def start(self):
        if self.process is not None:raise RuntimeError("Estimator deadline already started")
        read_fd, write_fd = os.pipe()
        try:
            self.process = subprocess.Popen(self.prefix + ["-B", "-c", WATCHDOG, str(os.getpid()), self.task, str(write_fd)],
                                            stdin=subprocess.PIPE, start_new_session=True, pass_fds=(write_fd,))
            os.close(write_fd);write_fd = None
            self._ready(read_fd)
        except BaseException:
            if self.process is not None:
                try:os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:pass
                self.process.wait();self.process = None
            raise
        finally:
            os.close(read_fd)
            if write_fd is not None:os.close(write_fd)

    def _ready(self, read_fd):
        if not select.select([read_fd], [], [], 5)[0] or os.read(read_fd, 5) != b"ready" or self.process.poll() is not None:
            raise RuntimeError("Estimator deadline not armed; refuse to fit")

    def cancel(self):
        if self.process is not None:
            self.process.stdin.close()
            try:
                code = self.process.wait(timeout=5)
                if code != 0:raise TimeoutError("Estimator guardian expired/failed")
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
                raise TimeoutError("Estimator guardian did not cancel safely")
            finally:self.process = None


def verify_worker_runtime():
    t = trainer()
    t.require_gate_resources(expected_memory_bytes=2147483648)  # Resource check only, NOT gate authorization.
    if (sys.platform != "linux" or os.environ.get("TLCN_CV_IMAGE_ID") != IMAGE_ID
            or os.environ.get("TLCN_GATE_OOM_RETRY_EVIDENCE")
            or any(os.environ.get(k) != "2" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
            or Path("/sys/fs/cgroup/memory.swap.max").read_text().strip() != "0"):
        raise PermissionError("CV requires isolated CPU-only 2-CPU/2-GiB worker, no swap or OOM retry")
    versions = t.library_versions("xgboost")
    import xgboost
    if (any(versions.get(k) != v for k, v in EXPECTED_VERSIONS.items())
            or versions.get("xgboost_distribution") != "xgboost-cpu" or xgboost.build_info()["USE_CUDA"]):
        raise PermissionError("Pinned CPU runtime mismatch")
    return versions


def spark_session(protocol):
    from pyspark.sql import SparkSession
    resources = protocol["resources"]
    return (SparkSession.builder.master(resources["spark_master"]).appName("TLCN-ML-V1-Single-CV-Task")
            .config("spark.driver.memory", resources["spark_driver_memory"])
            .config("spark.sql.session.timeZone", resources["spark_session_timezone"])
            .config("spark.sql.shuffle.partitions", "2").config("spark.ui.enabled", "false")
            .config("spark.ui.showConsoleProgress", "false")
            .config("spark.sql.warehouse.dir", str(Path(tempfile.gettempdir()) / "cv-warehouse")).getOrCreate())


def execute_worker(project_root, tid, expected_identity, run_id, aid, *, prepare=False):
    if not prepare:raise PermissionError("Explicit CV worker opt-in required before any source access")
    t = trainer()
    versions = verify_worker_runtime()
    identity, protocol = build_identity(project_root)
    if digest(identity) != expected_identity:raise PermissionError("Host/worker source identity mismatch")
    matches = [x for x in task_plan(protocol) if x["task_id"] == tid]
    if len(matches) != 1:raise ValueError("Unknown CV task")
    task = matches[0]
    spec = t.protocol_spec(protocol, task["algorithm"], task["candidate_id"], task["feature_set"], task["horizon"])
    deadline = FitDeadline(protocol["resources"]["timeout_argv_prefix"], tid)
    started = time.perf_counter();spark = None;fit_stages = []
    try:
        spark = spark_session(protocol);spark.sparkContext.setLogLevel("ERROR")
        preflight_started = time.perf_counter()
        receipt = t.prep.preflight_development_splits(project_root, spark=spark)
        source = t.authenticate_projected_cv_train(spark, project_root, task["feature_set"], task["horizon"], preflight=receipt)
        if (not isinstance(source, t.ProjectedCVTrainSource) or
                (source.contract.experiment_id, source.contract.feature_set, source.contract.horizon) !=
                (task["experiment_id"], task["feature_set"], task["horizon"])):
            raise PermissionError("Authenticated source/task identity mismatch")
        t.prep._require_row_preflight(source.contract, receipt)
        preflight_seconds = time.perf_counter() - preflight_started
        preprocessing_started = time.perf_counter()
        state = t.FoldPreprocessing(source, protocol, task["fold_id"], task["feature_set"])
        preprocessing_seconds = time.perf_counter() - preprocessing_started
        before = {part: t._frame_digest(state.fold[part][t.prep.SAMPLE_COLUMNS]) for part in ("fit", "tune")}
        def stage(name):
            if name == "before_estimator_fit":deadline.start();fit_stages.append(name)
            if name == "after_estimator_fit":deadline.cancel();fit_stages.append(name)
            t.memory_checkpoint(name, spark)
        model, metrics = t.fit_cv_candidate(state, spec, spark=spark, compute_metrics=True, roundtrip=False, on_stage=stage)
        del model
        if fit_stages != ["before_estimator_fit", "after_estimator_fit"]:
            raise ValueError("Missing estimator deadline evidence")
        if before != {part: t._frame_digest(state.fold[part][t.prep.SAMPLE_COLUMNS]) for part in before}:
            raise ValueError("CV changed keys/targets/timestamps")
        repro = t.cv_reproducibility(state, spec, Path(project_root) / "ml/config/tabular_protocol.yaml")
        result = dict(schema_version=1, status="success", run_id=run_id, attempt_id=aid, task_id=tid, task=task,
                      identity_sha256=digest(identity), image_id=IMAGE_ID, versions=versions,
                      implementation_sha256=identity["implementation_sha256"], metrics=metrics, reproducibility=repro,
                      diagnostics=dict(preflight="PASS", alignment="PASS", preflight_seconds=preflight_seconds,
                          preprocessing_seconds=preprocessing_seconds, elapsed_seconds=time.perf_counter()-started,
                          fit_rows=len(state.fold["fit"]), fit_before_purge=len(state.fold["fit"])+len(state.fold["purged"]),
                          purged_count=len(state.fold["purged"]), tune_rows=len(state.fold["tune"]),
                          predictor_order=state.names, indicator_features=state.engine.indicator_feature_names_,
                          transformed_dimension=len(state.engine.feature_order_), scaler_fit_rows=int(state.engine.scaler.n_samples_seen_),
                          numeric_scaled=task["algorithm"] in ("svr", "mlp")))
        validate_success(result, task, identity)
    except Exception as exc:
        result = failure(task, run_id, aid, identity, classify(exc), traceback.format_exc())
    finally:
        try:
            deadline.cancel()
            if spark is not None:spark.stop()
        except Exception:
            result = failure(task, run_id, aid, identity, "failed", traceback.format_exc())
    memory = t.gate_memory_observation()
    result["versions"] = versions
    result["memory"] = memory
    if memory["events"].get("oom") or memory["events"].get("oom_kill"):
        return failure(task, run_id, aid, identity, "oom", "CV worker recorded cgroup OOM; no retry", memory=memory)
    if build_identity(project_root)[0] != identity:
        return failure(task, run_id, aid, identity, "failed", "Source changed during CV task", memory=memory)
    return result


def available_memory():
    """Host preflight only; no service/resource modifications."""
    if os.name == "nt":
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "available", "total_page", "available_page", "total_virtual", "available_virtual", "extended")]
        value = Memory();value.length = ctypes.sizeof(value)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):raise OSError("Cannot inspect Windows RAM")
        host = value.available
        mem = subprocess.run(["wsl", "-d", "docker-desktop", "--", "cat", "/proc/meminfo"], capture_output=True, text=True, check=True, timeout=30).stdout
        pressure = subprocess.run(["wsl", "-d", "docker-desktop", "--", "cat", "/proc/pressure/memory"], capture_output=True, text=True, check=True, timeout=30).stdout
    else:
        mem = Path("/proc/meminfo").read_text();pressure = Path("/proc/pressure/memory").read_text()
        host = int(re.search(r"MemAvailable:\s+(\d+)", mem)[1]) * 1024
    guest = int(re.search(r"MemAvailable:\s+(\d+)", mem)[1]) * 1024
    full = float(re.search(r"full avg10=([\d.]+)", pressure)[1])
    if host < 1536 * 2**20 or guest < 3 * 2**30 or full > 0.1:
        raise PermissionError(f"Insufficient headroom: host={host} bytes (minimum {1536*2**20}), "
                              f"guest={guest} bytes (minimum {3*2**30}), memory.full.avg10={full}; do not stop services")
    return dict(host_available_bytes=host, guest_available_bytes=guest, memory_full_avg10=full)


class Docker:
    def call(self, *arguments, timeout=30, check=True):
        result = subprocess.run(["docker", *map(str, arguments)], capture_output=True, text=True, timeout=timeout)
        if check and result.returncode:raise RuntimeError("Docker command failed: " + result.stderr[-3000:])
        return result

    def inspect(self, name):
        return json.loads(self.call("inspect", name).stdout)[0]

    def preflight(self, protocol):
        observed = self.call("image", "inspect", protocol["resources"]["image"], "--format", "{{.Id}}").stdout.strip()
        if observed != IMAGE_ID:raise PermissionError("Docker alias differs from pinned image; no rebuild/pull")
        if self.call("ps", "--filter", "ancestor=" + IMAGE_ID, "-q").stdout.strip():
            raise PermissionError("Another shared-image ML job is running")
        names = self.call("ps", "--format", "{{.Names}}").stdout.splitlines()
        if any(n.startswith("tlcn-ml-") for n in names):raise PermissionError("Another ML container is running")
        return available_memory()

    def create_arguments(self, root, protocol, task, run_id, attempt, identity):
        require_cv_resources(protocol)
        return ["create", "--name", attempt["container"], "--cpus", "2", "--memory", "2g", "--memory-swap", "2g",
                "--network", "none", "--hostname", "localhost", "--workdir", "/opt/project",
                "--mount", "type=bind,source=" + str(Path(root).resolve()) + ",target=/opt/project,readonly",
                "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "OMP_NUM_THREADS=2", "--env", "OPENBLAS_NUM_THREADS=2",
                "--env", "MKL_NUM_THREADS=2", "--env", "SPARK_LOCAL_IP=127.0.0.1", "--env", "SPARK_LOCAL_DIRS=/tmp",
                "--env", "PYSPARK_PYTHON=/opt/ml-venv/bin/python", "--env", "PYSPARK_DRIVER_PYTHON=/opt/ml-venv/bin/python",
                "--env", "PYSPARK_SUBMIT_ARGS=--driver-memory 1g pyspark-shell", "--env", "TLCN_CV_IMAGE_ID=" + IMAGE_ID,
                "--label", "tlcn.cv.run=" + run_id, "--label", "tlcn.cv.task=" + task["task_id"],
                "--label", "tlcn.cv.attempt=" + attempt["attempt_id"], "--entrypoint", "/usr/bin/timeout", IMAGE_ID,
                "--signal=TERM", "--kill-after=30s", str(WORKER_SECONDS), "/opt/ml-venv/bin/python", "-B", "-u",
                "/opt/project/ml/src/cv_runner.py", "worker", "--prepare-cv-worker", "--task-id", task["task_id"],
                "--identity-sha256", digest(identity), "--run-id", run_id, "--attempt-id", attempt["attempt_id"]]

    def validate_container(self, inspected, root, task, run_id, attempt):
        host, config = inspected["HostConfig"], inspected["Config"]
        mounts = inspected["Mounts"]
        labels = config["Labels"]
        if (inspected["Image"] != IMAGE_ID or host["Memory"] != 2147483648 or host["MemorySwap"] != 2147483648
                or host["NanoCpus"] != 2000000000 or host["NetworkMode"] != "none" or host.get("DeviceRequests")
                or config["WorkingDir"] != "/opt/project" or config["Hostname"] != "localhost"
                or host["RestartPolicy"]["Name"] not in ("no", "") or len(mounts) != 1
                or mounts[0]["Destination"] != "/opt/project" or mounts[0]["RW"] is not False
                or os.path.normcase(mounts[0]["Source"]) != os.path.normcase(str(Path(root).resolve()))
                or labels.get("tlcn.cv.run") != run_id or labels.get("tlcn.cv.task") != task["task_id"]
                or labels.get("tlcn.cv.attempt") != attempt["attempt_id"]):
            raise PermissionError("Unsafe/mismatched container; do not start or accept results")

    def execute(self, root, protocol, task, run_id, attempt, identity):
        try:
            return self._execute(root, protocol, task, run_id, attempt, identity)
        except BaseException:
            try:
                inspected = self.inspect(attempt["container"])
                self.validate_container(inspected, root, task, run_id, attempt)
                if inspected["State"]["Running"]:self.call("kill", attempt["container"])
            except Exception:
                pass  # Preserve the primary error; running status/retained logs permit explicit recovery.
            raise

    def _execute(self, root, protocol, task, run_id, attempt, identity):
        execution_started = time.perf_counter()
        name = attempt["container"]
        self.call(*self.create_arguments(root, protocol, task, run_id, attempt, identity))
        self.validate_container(self.inspect(name), root, task, run_id, attempt)
        self.call("start", name)
        timed_out = False
        try:
            self.call("wait", name, timeout=WORKER_SECONDS + 45)
        except subprocess.TimeoutExpired:
            timed_out = True
            self.call("kill", name)  # Only this CV container; never retry/stop services.
        inspected = self.inspect(name)
        self.validate_container(inspected, root, task, run_id, attempt)
        logs = self.call("logs", name)
        # Docker returns stdout and stderr separately. Only the worker stdout
        # marker is data; tracebacks/warnings are retained in Docker's own logs.
        lines = logs.stdout.splitlines()
        state = inspected["State"]
        execution = dict(container=name, image_id=inspected["Image"], exit_code=state["ExitCode"],
                         oom_killed=state["OOMKilled"], timed_out=timed_out or state["ExitCode"] == 124,
                         memory_bytes=inspected["HostConfig"]["Memory"], memory_swap_bytes=inspected["HostConfig"]["MemorySwap"],
                         nano_cpus=inspected["HostConfig"]["NanoCpus"], network=inspected["HostConfig"]["NetworkMode"],
                         project_readonly=inspected["Mounts"][0]["RW"] is False,
                         elapsed_seconds=time.perf_counter()-execution_started,
                         started_at=state.get("StartedAt"), finished_at=state.get("FinishedAt"),
                         labels=dict(run_id=run_id, task_id=task["task_id"], attempt_id=attempt["attempt_id"]))
        markers = [line[len(RESULT_PREFIX):] for line in lines if line.startswith(RESULT_PREFIX)]
        fit_timeout = TIMEOUT_PREFIX + task["task_id"] in lines
        if execution["oom_killed"] or execution["timed_out"] or fit_timeout:
            result = failure(task, run_id, attempt["attempt_id"], identity,
                             "oom" if execution["oom_killed"] else "timeout", "Container OOM/timeout; no automatic retry")
        elif len(markers) != 1:
            result = failure(task, run_id, attempt["attempt_id"], identity, "failed", "Missing/duplicate worker result: " + logs.stderr[-4000:])
        else:
            try:
                result = json.loads(markers[0])
                if state["ExitCode"] != 0 or result.get("status") != "success":
                    observed_versions = result.get("versions")
                    result = failure(task, run_id, attempt["attempt_id"], identity,
                                     result.get("error", {}).get("classification", "failed"),
                                     result.get("error", {}).get("summary", logs.stderr[-4000:] or "Worker failed"))
                    result["versions"] = observed_versions
                else:
                    validate_success(result, task, identity)
            except (ValueError, CheckpointError, TypeError):
                result = failure(task, run_id, attempt["attempt_id"], identity, "failed", traceback.format_exc())
        result["execution"] = execution
        return result


def run_tasks(project_root, run_id, selected_ids, *, prepare=False, resume=False, max_tasks=None, docker=None):
    if not prepare:raise PermissionError("Explicit --prepare-cv required before Docker/checkpoint/data access")
    if type(max_tasks) is not int or not 1 <= max_tasks <= 144:raise ValueError("Explicit max-tasks 1..144 required")
    identity, protocol = build_identity(project_root)
    plan = task_plan(protocol);by_id = {t["task_id"]: t for t in plan}
    if not selected_ids or len(selected_ids) != len(set(selected_ids)) or not set(selected_ids) <= set(by_id):
        raise ValueError("Explicit unique task/cell/all-tasks scope required")
    ordered = [t for t in plan if t["task_id"] in selected_ids]
    docker = Docker() if docker is None else docker
    path = safe_run_path(project_root, run_id)
    with FileLock(path.parent / "global-supervisor.lock"):
        headroom = docker.preflight(protocol)
        with Checkpoint(project_root, run_id, identity, plan, create=not resume) as store:
            if any(a["status"] == "running" for a in store.attempts()):
                raise CheckpointError("Interrupted attempt requires recover; never infer success")
            if any(store.state(t["task_id"]) == "failed" for t in ordered):
                raise CheckpointError("Selected failure is not automatically skipped/retried; select pending tasks explicitly")
            finished = 0
            for task in ordered:
                if store.state(task["task_id"]) == "success":continue  # store.validate checked complete evidence.
                if finished >= max_tasks:break
                if build_identity(project_root)[0] != identity:raise CheckpointError("Source drift before task")
                headroom = docker.preflight(protocol)
                attempt = store.claim(task["task_id"])
                dispatched = time.perf_counter()
                try:
                    payload = docker.execute(project_root, protocol, task, run_id, attempt, identity)
                    if build_identity(project_root)[0] != identity:
                        payload = failure(task, run_id, attempt["attempt_id"], identity, "failed", "Source changed during execution")
                    payload["host_headroom"] = headroom
                    payload["supervisor_elapsed_seconds"] = time.perf_counter()-dispatched
                    store.finish(attempt["attempt_id"], payload)
                except Exception:
                    payload = failure(task, run_id, attempt["attempt_id"], identity, "failed", traceback.format_exc())
                    payload["supervisor_elapsed_seconds"] = time.perf_counter()-dispatched
                    store.finish(attempt["attempt_id"], payload)
                finished += 1
                print("CV_TASK_STATUS " + canonical(dict(task_id=task["task_id"], status=payload["status"],
                                                         attempt_id=attempt["attempt_id"])), flush=True)
                if payload["status"] != "success":raise CheckpointError("CV task failed; history retained; no retry or next task")
            return dict(run_id=run_id, executed=finished,
                        counts={state: sum(store.state(t["task_id"]) == state for t in plan)
                                for state in ("pending", "running", "success", "failed")})


def recover(project_root, run_id, aid, reason, *, prepare=False, docker=None):
    if not prepare or not reason.strip():raise PermissionError("Explicit recovery opt-in and reason required")
    identity, protocol = build_identity(project_root)
    path = safe_run_path(project_root, run_id)
    docker = Docker() if docker is None else docker
    with FileLock(path.parent / "global-supervisor.lock"), Checkpoint(project_root, run_id, identity, task_plan(protocol)) as store:
        matches = [a for a in store.attempts() if a["id"] == aid and a["status"] == "running"]
        if len(matches) != 1:raise CheckpointError("Recovery requires this run's interrupted attempt")
        row = matches[0]
        inspection = docker.call("inspect", row["container"], check=False)
        if inspection.returncode == 0:
            value = json.loads(inspection.stdout)[0]
            if value["State"]["Running"] or value["State"]["Restarting"]:raise CheckpointError("Cannot recover an active container")
        elif "no such" not in inspection.stderr.lower():
            raise CheckpointError("Cannot verify interrupted container state")
        task = store.tasks[row["task_id"]]
        store.finish(aid, failure(task, run_id, aid, identity, "interrupted", reason,
                                 recovery=dict(container=row["container"], inspected_at=utc(), automatic_retry=False)))
    return dict(status="failed", classification="interrupted", retry="not_authorized")


def checkpoint_status(project_root, run_id, identity, plan):
    """Consistent read-only snapshot, including while a supervisor holds its lock."""
    store = Checkpoint(project_root, run_id, identity, plan)
    file = store.path / "checkpoint.sqlite3"
    if not file.is_file() or file.is_symlink() or file.is_junction():raise CheckpointError("Missing/linked checkpoint")
    try:
        store.db = sqlite3.connect(file.as_uri() + "?mode=ro", uri=True, isolation_level=None)
        store.db.row_factory = sqlite3.Row
        store.db.execute("PRAGMA trusted_schema=OFF")
        store.db.execute("PRAGMA query_only=ON")
        store.db.execute("BEGIN")
        store.validate()
        return dict(run_id=run_id, counts={s: sum(store.state(t["task_id"]) == s for t in plan)
                    for s in ("pending", "running", "success", "failed")})
    finally:
        if store.db is not None:store.db.close()


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project-root", type=Path, default=ROOT)
    commands = cli.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Read-only task plan; never starts Docker or creates a checkpoint")
    plan.add_argument("--cell", nargs=3, metavar=("ALGORITHM", "FEATURE_SET", "HORIZON"))
    plan.add_argument("--list-tasks", action="store_true", help="Print deterministic task IDs; no metrics or files")
    status = commands.add_parser("status");status.add_argument("--run-id", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--prepare-cv", action="store_true")
    execute.add_argument("--run-id", required=True);execute.add_argument("--resume", action="store_true")
    scope = execute.add_mutually_exclusive_group(required=True)
    scope.add_argument("--task-id", action="append");scope.add_argument("--cell", nargs=3)
    scope.add_argument("--all-tasks", action="store_true")
    execute.add_argument("--max-tasks", required=True, type=int)
    worker = commands.add_parser("worker")
    worker.add_argument("--prepare-cv-worker", action="store_true")
    for field in ("task-id", "identity-sha256", "run-id", "attempt-id"):worker.add_argument("--" + field, required=True)
    recovery = commands.add_parser("recover")
    recovery.add_argument("--prepare-recovery", action="store_true")
    for field in ("run-id", "attempt-id", "reason"):recovery.add_argument("--" + field, required=True)
    return cli


def choose_tasks(plan, cell):
    algorithm, feature_set, horizon = cell
    matches = [t for t in plan if (t["algorithm"], t["feature_set"], t["horizon"]) == (algorithm, feature_set, int(horizon))]
    if len(matches) != 4:raise ValueError("Unknown cell; expected two candidates x two folds")
    return matches


def main(argv=None):
    cli = parser();args = cli.parse_args(argv)
    # Reject execution before importing scientific APIs or touching config/data.
    if args.command == "run" and not args.prepare_cv:cli.error("Explicit --prepare-cv required")
    if args.command == "worker" and not args.prepare_cv_worker:cli.error("Explicit --prepare-cv-worker required")
    if args.command == "recover" and not args.prepare_recovery:cli.error("Explicit --prepare-recovery required")
    if args.command == "worker":
        try:
            result = execute_worker(args.project_root, args.task_id, args.identity_sha256, args.run_id, args.attempt_id, prepare=True)
        except Exception:
            result = dict(status="failed", error=dict(classification="failed", summary=traceback.format_exc()[-8000:]))
        print(RESULT_PREFIX + canonical(result), flush=True)
        return 0 if result["status"] == "success" else 1
    if args.command == "recover":
        print(canonical(recover(args.project_root, args.run_id, args.attempt_id, args.reason, prepare=True)))
        return 0
    identity, protocol = build_identity(args.project_root)
    plan = task_plan(protocol)
    if args.command == "plan":
        selected = choose_tasks(plan, args.cell) if args.cell else plan
        print(canonical(dict(tasks=len(selected), total_cv_tasks=len(plan), final_train_fits=0,
                             algorithms=list(protocol["algorithms"]), feature_sets=protocol["scope"]["feature_sets"],
                             horizons=protocol["scope"]["horizons"], identity_sha256=digest(identity))))
        if args.cell or args.list_tasks:
            for task in selected:print(task["task_id"])
        return 0
    if args.command == "status":
        print(canonical(checkpoint_status(args.project_root, args.run_id, identity, plan)))
        return 0
    selected = args.task_id if args.task_id else [t["task_id"] for t in choose_tasks(plan, args.cell)] if args.cell else [t["task_id"] for t in plan]
    print(canonical(run_tasks(args.project_root, args.run_id, selected, prepare=True,
                             resume=args.resume, max_tasks=args.max_tasks)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
