"""9F.1: checkpoint/worker orchestration fixtures only; no real CV fits."""
import copy
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ml/src"), str(ROOT / "test")]
import cv_runner as r
import train_models as t


def identity_fixture():
    protocol = t.load_tabular_protocol(ROOT)
    implementation = {p.name: r.file_sha(p) for p in (ROOT / "ml/src").glob("*.py")}
    names = t.prep.load_feature_selection(ROOT)["feature_sets"]
    identity = dict(schema_version=1, experiment_id=r.EXPERIMENT, image_id=r.IMAGE_ID,
        protocol_id=protocol["protocol_id"], protocol_sha256=r.file_sha(ROOT / "ml/config/tabular_protocol.yaml"),
        split_manifest_sha256=protocol["split_manifest_sha256"], implementation_sha256=implementation,
        files_sha256={"fixture": "a" * 64}, feature_sets={k: v["columns"] for k, v in names.items()},
        resources=protocol["resources"], folds=protocol["folds"], preprocessing=protocol["preprocessing"],
        worker_wall_seconds=r.WORKER_SECONDS)
    return identity, protocol


def execution(attempt, run_id, task, **updates):
    return dict(container=attempt["container"], image_id=r.IMAGE_ID, exit_code=0, oom_killed=False,
                timed_out=False, memory_bytes=2147483648, memory_swap_bytes=2147483648,
                nano_cpus=2000000000, network="none", project_readonly=True,
                labels=dict(run_id=run_id, task_id=task["task_id"], attempt_id=attempt["attempt_id"]), **updates)


def success(task, identity, attempt, run_id="fixture", rmse=1.0, mae=0.5, cohort=None):
    names = identity["feature_sets"][task["feature_set"]]
    cohort = cohort or r.digest([task["horizon"], task["fold_id"]])
    required = {"train_models.py", "model_factory.py", "tabular_protocol.py", "resource_monitor.py",
                "resource_gates.py", "temporal_cv.py", "model_artifacts.py", "common.py", "preprocessing.py", "evaluate_models.py"}
    return dict(schema_version=1, status="success", run_id=run_id, attempt_id=attempt["attempt_id"],
        task_id=task["task_id"], task=task, identity_sha256=r.digest(identity), image_id=r.IMAGE_ID,
        versions={**r.EXPECTED_VERSIONS, "xgboost_distribution": "xgboost-cpu"},
        implementation_sha256=identity["implementation_sha256"],
        metrics=dict(rmse=rmse, mae=mae, r2=None, r2_undefined_reason="constant_target", coverage=1.0,
                     n_evaluated=4, n_eligible=4, cohort_digest=cohort),
        diagnostics=dict(predictor_order=names, indicator_features=[names[0]], transformed_dimension=len(names)+1,
                         fit_rows=8, tune_rows=4, scaler_fit_rows=8, preflight="PASS", alignment="PASS",
                         numeric_scaled=task["algorithm"] in ("svr", "mlp"), elapsed_seconds=.3,
                         preflight_seconds=.1, preprocessing_seconds=.1),
        reproducibility=dict(**t.protocol_spec(t.load_tabular_protocol(ROOT), task["algorithm"], task["candidate_id"],
                             task["feature_set"], task["horizon"]).identity,
            candidate_id=task["candidate_id"], hyperparameters=task["hyperparameters"], seed=task["seed"],
            fold=next(f for f in identity["folds"] if f["id"] == task["fold_id"]),
            preprocessing_policy=identity["preprocessing"], pilot=False, selection_eligible=True,
            cohort_digest=cohort, split_manifest_sha256=identity["split_manifest_sha256"],
            protocol_sha256=identity["protocol_sha256"], implementation_provenance_version=2,
            implementation_sha256={k: v for k, v in identity["implementation_sha256"].items() if k in required}),
        execution=execution(attempt, run_id, task), memory=dict(events=dict(oom=0, oom_kill=0)))


class FixtureCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tlcn-cv-runner-fixture-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.identity, self.protocol = identity_fixture()
        self.plan = r.task_plan(self.protocol)

    def store(self, *, create=True, identity=None):
        return r.Checkpoint(self.root, "fixture", identity or self.identity, self.plan, create=create)


class PlanTests(FixtureCase):
    def test_144_stable_unique_deterministic_tasks_and_first_cell(self):
        self.assertEqual(len(self.plan), 144)
        self.assertEqual(self.plan, r.task_plan(copy.deepcopy(self.protocol)))
        self.assertEqual(len({x["task_id"] for x in self.plan}), 144)
        first = r.choose_tasks(self.plan, ["random_forest", "minimal", "1"])
        self.assertEqual([(t["candidate_id"], t["fold_id"]) for t in first],
                         [("rf_small", "fold_1"), ("rf_small", "fold_2"), ("rf_medium", "fold_1"), ("rf_medium", "fold_2")])
        for algorithm in t.ALGORITHMS:
            self.assertEqual(sum(x["algorithm"] == algorithm for x in self.plan), 36)

    def test_candidates_hyperparameters_seeds_and_scope_are_yaml_owned(self):
        for task in self.plan:
            spec = t.protocol_spec(self.protocol, task["algorithm"], task["candidate_id"], task["feature_set"], task["horizon"])
            self.assertEqual(task["hyperparameters"], spec.hyperparameters)
            self.assertEqual(task["seed"], spec.seed)
            self.assertEqual(task["task_id"], r.task_id(task))
        bad = copy.deepcopy(self.protocol);bad["scope"]["horizons"].append(12)
        with self.assertRaises(ValueError):r.task_plan(bad)
        for cell in (["lstm", "minimal", "1"], ["svr", "core14", "1"], ["svr", "core", "12"]):
            with self.assertRaises(ValueError):r.choose_tasks(self.plan, cell)

    def test_changed_driver_threads_or_deadline_prefix_is_not_accepted(self):
        for key,value in (("spark_driver_memory","2g"),("omp_threads",8),
                          ("timeout_argv_prefix",["/bin/sh"]),("image_id","wrong")):
            protocol=copy.deepcopy(self.protocol);protocol["resources"][key]=value
            with self.assertRaises(PermissionError):r.require_cv_resources(protocol)

    def test_import_help_and_default_cli_cannot_start_docker_or_training(self):
        leaf = "import sys;sys.path.insert(0," + repr(str(ROOT / "ml/src")) + ");import cv_runner;assert not {'train_models','pyspark','sklearn','numpy'}.intersection(sys.modules)"
        subprocess.run([sys.executable, "-B", "-c", leaf], check=True, capture_output=True)
        for argv in ([], ["--help"], ["run", "--help"]):
            with patch.object(r, "build_identity") as context, patch.object(r.Docker, "execute") as execute, \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                r.main(argv)
            context.assert_not_called();execute.assert_not_called()
        args = ["run", "--run-id", "fixture", "--cell", "svr", "minimal", "1", "--max-tasks", "4"]
        with patch.object(r, "build_identity") as context, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):r.main(args)
        context.assert_not_called()

    def test_plan_is_read_only_status_missing_does_not_create_checkpoint(self):
        with patch.object(r, "build_identity", return_value=(self.identity, self.protocol)), \
             patch.object(r.Docker, "execute") as execute, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(r.main(["plan", "--cell", "random_forest", "minimal", "1"]), 0)
        self.assertIn('"tasks":4', output.getvalue());execute.assert_not_called()
        with self.assertRaises(r.CheckpointError):r.checkpoint_status(self.root, "fixture", self.identity, self.plan)
        self.assertFalse((self.root / "ml/models/cv_runs").exists())

    def test_published_identity_matches_host_and_includes_runner_without_value_reads(self):
        identity,protocol=r.build_identity(ROOT)
        self.assertEqual(r.digest(identity),os.environ["TLCN_CV_IDENTITY_SHA256"])
        self.assertEqual(identity["implementation_sha256"]["cv_runner.py"],r.file_sha(ROOT/"ml/src/cv_runner.py"))
        self.assertEqual(identity["split_manifest_sha256"],t.prep.STEP6B_SPLIT_MANIFEST_SHA256)
        self.assertEqual(len(r.task_plan(protocol)),144)


class CheckpointTests(FixtureCase):
    def test_transactional_success_reopen_and_never_overwrite(self):
        task = self.plan[0]
        with self.store() as store:
            attempt = store.claim(task["task_id"])
            store.finish(attempt["attempt_id"], success(task, self.identity, attempt))
            with self.assertRaises(r.CheckpointError):store.claim(task["task_id"])
            with self.assertRaises(r.CheckpointError):store.finish(attempt["attempt_id"], success(task, self.identity, attempt))
            self.assertEqual(len(store.attempts()), 1)
        with self.store(create=False) as store:self.assertEqual(store.state(task["task_id"]), "success")
        with self.assertRaises(FileExistsError):
            with self.store():pass

    def test_failure_and_interrupted_tasks_never_become_success_or_retry(self):
        with self.store() as store:
            a = store.claim(self.plan[0]["task_id"])
            store.finish(a["attempt_id"], r.failure(self.plan[0], "fixture", a["attempt_id"], self.identity, "oom", "fixture OOM"))
            with self.assertRaises(r.CheckpointError):store.claim(self.plan[0]["task_id"])
            b = store.claim(self.plan[1]["task_id"])
        with self.store(create=False) as store:
            self.assertEqual(store.state(self.plan[1]["task_id"]), "running")
            with self.assertRaises(r.CheckpointError):store.claim(self.plan[2]["task_id"])
            self.assertEqual(len(store.attempts()), 2)
        self.assertNotEqual(a["attempt_id"], b["attempt_id"])

    def test_atomic_finish_rolls_back_status_and_event_together(self):
        with self.store() as store:
            task = self.plan[0];attempt = store.claim(task["task_id"])
            with patch.object(store, "_event", side_effect=RuntimeError("fixture interrupted commit")), self.assertRaises(RuntimeError):
                store.finish(attempt["attempt_id"], success(task, self.identity, attempt))
            store.validate();self.assertEqual(store.state(task["task_id"]), "running")
            self.assertEqual(store.db.execute("SELECT count(*) FROM events").fetchone()[0], 1)

    def test_corrupt_payload_history_and_schema_are_rejected(self):
        for mode in ("payload", "event", "task", "schema"):
            run = "fixture_" + mode
            with r.Checkpoint(self.root, run, self.identity, self.plan, create=True) as store:
                task = self.plan[0];a = store.claim(task["task_id"])
                store.finish(a["attempt_id"], success(task, self.identity, a, run_id=run))
                if mode == "payload":store.db.execute("UPDATE attempts SET payload='{}'")
                if mode == "event":store.db.execute("UPDATE events SET previous_sha='tampered'")
                if mode == "task":store.db.execute("UPDATE tasks SET body='{}' WHERE ordinal=0")
                if mode == "schema":store.db.execute("CREATE TABLE unrecognized(x)")
                with self.assertRaises(r.CheckpointError):store.validate()

    def test_non_sqlite_file_and_mismatched_source_image_or_plan_fail_closed(self):
        with self.store():pass
        for key in ("image_id", "protocol_sha256", "split_manifest_sha256", "implementation_sha256"):
            wrong = copy.deepcopy(self.identity);wrong[key] = "wrong"
            with self.assertRaises(r.CheckpointError):
                with self.store(create=False, identity=wrong):pass
        file = r.safe_run_path(self.root, "bad") / "checkpoint.sqlite3"
        file.parent.mkdir(parents=True);file.write_bytes(b"this is not sqlite")
        with self.assertRaises((r.CheckpointError, sqlite3.DatabaseError)):
            with r.Checkpoint(self.root, "bad", self.identity, self.plan):pass

    def test_complete_success_evidence_required_before_commit(self):
        task = self.plan[0]
        with self.store() as store:
            a = store.claim(task["task_id"]);good = success(task, self.identity, a)
            mutations = []
            for field in ("execution", "versions", "implementation_sha256", "reproducibility"):
                bad = copy.deepcopy(good);bad.pop(field);mutations.append(bad)
            for update in (dict(network="host"), dict(memory_bytes=3*2**30), dict(exit_code=137), dict(oom_killed=True)):
                bad = copy.deepcopy(good);bad["execution"].update(update);mutations.append(bad)
            bad = copy.deepcopy(good);bad["implementation_sha256"].pop("cv_runner.py");mutations.append(bad)
            for field,value in (("coverage", .5), ("cohort_digest", "bad"), ("rmse", float("nan"))):
                bad = copy.deepcopy(good);bad["metrics"][field] = value;mutations.append(bad)
            for bad in mutations:
                with self.assertRaises(r.CheckpointError):store.finish(a["attempt_id"], bad)
                self.assertEqual(store.state(task["task_id"]), "running")

    def test_same_cohort_across_candidates_algorithms_and_feature_sets(self):
        with self.store() as store:
            task = self.plan[0];a = store.claim(task["task_id"]);store.finish(a["attempt_id"], success(task, self.identity, a))
            other = next(t for t in self.plan if t["algorithm"] == "mlp" and t["feature_set"] == "extended" and t["horizon"] == 1 and t["fold_id"] == "fold_1")
            b = store.claim(other["task_id"])
            with self.assertRaises(r.CheckpointError):store.finish(b["attempt_id"], success(other, self.identity, b, cohort="0"*64))

    def test_os_lock_prevents_two_supervisors_and_status_is_read_only(self):
        with self.store() as store:
            store.claim(self.plan[0]["task_id"])
            with self.assertRaises(r.CheckpointError):
                with self.store(create=False):pass
            value = r.checkpoint_status(self.root, "fixture", self.identity, self.plan)
            self.assertEqual(value["counts"]["running"], 1)
        for run_id in ("../escape", "test/2025", "", "x;y"):
            with self.assertRaises(ValueError):r.safe_run_path(self.root, run_id)

    def test_second_process_cannot_take_supervisor_lock(self):
        with self.store() as store:
            program=("import sys;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");import cv_runner as r\n"
                     "try:\n with r.FileLock("+repr(str(store.path/"supervisor.lock"))+"):raise RuntimeError('unsafe second owner')\n"
                     "except r.CheckpointError:print('blocked')\n")
            child=subprocess.run([sys.executable,"-B","-c",program],capture_output=True,text=True,timeout=10)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(child.stdout.strip(),"blocked")

    def test_abrupt_process_exit_rolls_back_uncommitted_sqlite_transition(self):
        with self.store() as store:
            attempt=store.claim(self.plan[0]["task_id"]);file=store.path/"checkpoint.sqlite3"
        program=("import os,sqlite3;db=sqlite3.connect("+repr(str(file))+");db.execute('BEGIN IMMEDIATE');"
                 "db.execute(\"UPDATE attempts SET status='success'\");os._exit(23)")
        child=subprocess.run([sys.executable,"-B","-c",program],capture_output=True,timeout=10)
        self.assertEqual(child.returncode,23)
        with self.store(create=False) as store:
            self.assertEqual(store.state(self.plan[0]["task_id"]),"running")
            self.assertEqual(len(store.attempts()),1)

    def test_selection_requires_four_terminal_tasks_and_reuses_existing_ranker(self):
        with self.store() as store:
            self.assertEqual(r.select_cell(store, self.protocol, "random_forest", "minimal", 1)["status"], "incomplete")
            for i, task in enumerate(self.plan[:4]):
                a = store.claim(task["task_id"])
                # Equal mean RMSE; lower mean MAE wins, independent of fold sample size.
                result = success(task, self.identity, a, rmse=1.0, mae=.8 if i < 2 else .5)
                store.finish(a["attempt_id"], result)
            with patch.object(t, "select_cv_candidate", wraps=t.select_cv_candidate) as ranker:
                selected = r.select_cell(store, self.protocol, "random_forest", "minimal", 1)
            ranker.assert_called_once();self.assertEqual(selected["selection"]["candidate_id"], "rf_medium")

    def test_all_failed_candidates_block_cell_without_parameter_changes(self):
        with self.store() as store:
            for task in self.plan[:4]:
                a = store.claim(task["task_id"])
                store.finish(a["attempt_id"], r.failure(task, "fixture", a["attempt_id"], self.identity, "nonconverged", "fixture"))
            self.assertEqual(r.select_cell(store, self.protocol, "random_forest", "minimal", 1)["status"], "blocked")


class FakeDocker:
    def __init__(self, failed=False):self.executed=[];self.failed=failed;self.preflights=0
    def preflight(self, protocol):self.preflights+=1;return dict(host_available_bytes=4*2**30, guest_available_bytes=4*2**30)
    def execute(self, root, protocol, task, run_id, attempt, identity):
        self.executed.append(task["task_id"])
        if self.failed:return r.failure(task, run_id, attempt["attempt_id"], identity, "oom", "fixture OOM")
        return success(task, identity, attempt, run_id)


class SupervisorTests(FixtureCase):
    def test_optin_precedes_source_docker_and_checkpoint(self):
        with patch.object(r, "build_identity") as context, self.assertRaises(PermissionError):
            r.run_tasks(self.root, "fixture", [], max_tasks=4)
        context.assert_not_called();self.assertFalse((self.root / "ml").exists())

    def test_bounded_four_fit_group_and_verified_resume_does_not_rerun_success(self):
        docker=FakeDocker();ids=[t["task_id"] for t in self.plan[:4]]
        with patch.object(r, "build_identity", return_value=(self.identity, self.protocol)), redirect_stdout(io.StringIO()):
            result=r.run_tasks(self.root, "fixture", ids, prepare=True, max_tasks=2, docker=docker)
            self.assertEqual(result["executed"],2)
            result=r.run_tasks(self.root, "fixture", ids, prepare=True, resume=True, max_tasks=4, docker=docker)
            self.assertEqual(result["executed"],2)
            result=r.run_tasks(self.root, "fixture", ids, prepare=True, resume=True, max_tasks=4, docker=docker)
            self.assertEqual(result["executed"],0)
        self.assertEqual(docker.executed,ids)

    def test_failure_stops_batch_and_no_3g_retry(self):
        docker=FakeDocker(failed=True);ids=[t["task_id"] for t in self.plan[:4]]
        with patch.object(r, "build_identity", return_value=(self.identity, self.protocol)), redirect_stdout(io.StringIO()):
            with self.assertRaises(r.CheckpointError):r.run_tasks(self.root, "fixture", ids, prepare=True, max_tasks=4, docker=docker)
            with self.assertRaises(r.CheckpointError):r.run_tasks(self.root, "fixture", ids, prepare=True, resume=True, max_tasks=4, docker=docker)
        self.assertEqual(len(docker.executed),1)
        with self.store(create=False) as store:self.assertEqual(store.state(ids[0]),"failed")

    def test_interruption_recovery_requires_inactive_container_and_keeps_failure(self):
        with self.store() as store:a=store.claim(self.plan[0]["task_id"])
        docker=MagicMock();docker.call.return_value=types.SimpleNamespace(returncode=0,stdout=json.dumps([{"State":{"Running":True,"Restarting":False}}]))
        with patch.object(r,"build_identity",return_value=(self.identity,self.protocol)):
            with self.assertRaises(r.CheckpointError):r.recover(self.root,"fixture",a["attempt_id"],"acknowledged",prepare=True,docker=docker)
            docker.call.return_value=types.SimpleNamespace(returncode=0,stdout=json.dumps([{"State":{"Running":False,"Restarting":False}}]))
            value=r.recover(self.root,"fixture",a["attempt_id"],"host interrupted",prepare=True,docker=docker)
        self.assertEqual(value["retry"],"not_authorized")
        with self.store(create=False) as store:
            self.assertEqual(store.state(self.plan[0]["task_id"]),"failed")
            with self.assertRaises(r.CheckpointError):store.claim(self.plan[0]["task_id"])

    def test_global_lock_blocks_other_run_supervisor(self):
        path=r.safe_run_path(self.root,"other")
        with r.FileLock(path.parent/"global-supervisor.lock"),patch.object(r,"build_identity",return_value=(self.identity,self.protocol)):
            with self.assertRaises(r.CheckpointError):
                r.run_tasks(self.root,"fixture",[self.plan[0]["task_id"]],prepare=True,max_tasks=1,docker=FakeDocker())


def inspected(root, task, attempt, run_id="fixture"):
    return dict(Image=r.IMAGE_ID,HostConfig=dict(Memory=2147483648,MemorySwap=2147483648,NanoCpus=2000000000,
        NetworkMode="none",DeviceRequests=None,RestartPolicy=dict(Name="no")),
        Config=dict(WorkingDir="/opt/project",Hostname="localhost",Labels={"tlcn.cv.run":run_id,"tlcn.cv.task":task["task_id"],"tlcn.cv.attempt":attempt["attempt_id"]}),
        Mounts=[dict(Source=str(root.resolve()),Destination="/opt/project",RW=False)],
        State=dict(Running=False,Restarting=False,ExitCode=0,OOMKilled=False))


class DockerTests(FixtureCase):
    def attempt(self):return dict(attempt_id="a"*32,container="tlcn-ml-cv-fixture",task_id=self.plan[0]["task_id"])

    def test_arguments_pin_image_resource_limits_readonly_project_no_db_socket_or_gpu(self):
        args=r.Docker().create_arguments(self.root,self.protocol,self.plan[0],"fixture",self.attempt(),self.identity)
        for flag,value in (("--cpus","2"),("--memory","2g"),("--memory-swap","2g"),("--network","none")):
            self.assertEqual(args[args.index(flag)+1],value)
        self.assertEqual(args.count("--mount"),1);self.assertIn("readonly",args[args.index("--mount")+1])
        self.assertNotIn("--gpus",args);self.assertFalse(any("docker.sock" in str(x) or "checkpoint.sqlite3" in str(x) for x in args))
        self.assertIn(r.IMAGE_ID,args);self.assertIn(str(r.WORKER_SECONDS),args)
        self.assertIn("--prepare-cv-worker",args);self.assertNotIn("--prepare-full-fold-resource-gate",args)

    def test_container_mutations_are_rejected(self):
        task=self.plan[0];a=self.attempt();good=inspected(self.root,task,a)
        r.Docker().validate_container(good,self.root,task,"fixture",a)
        variants=[]
        for key,value in (("Memory",3*2**30),("MemorySwap",3*2**30),("NanoCpus",4000000000),("NetworkMode","bridge")):
            wrong=copy.deepcopy(good);wrong["HostConfig"][key]=value;variants.append(wrong)
        wrong=copy.deepcopy(good);wrong["Mounts"][0]["RW"]=True;variants.append(wrong)
        wrong=copy.deepcopy(good);wrong["Image"]="other";variants.append(wrong)
        for value in variants:
            with self.assertRaises(PermissionError):r.Docker().validate_container(value,self.root,task,"fixture",a)

    def outcome(self, *, exit_code=0, oom=False, stdout=None, wait_timeout=False):
        task=self.plan[0];a=self.attempt();docker=r.Docker();state=inspected(self.root,task,a)
        state["State"].update(ExitCode=exit_code,OOMKilled=oom)
        calls=[]
        def call(*args,**kwargs):
            calls.append(args)
            if args[0]=="wait" and wait_timeout:raise subprocess.TimeoutExpired("fixture",r.WORKER_SECONDS)
            return types.SimpleNamespace(stdout=stdout or "",stderr="fixture stderr",returncode=0)
        with patch.object(docker,"call",side_effect=call),patch.object(docker,"inspect",return_value=state):
            value=docker.execute(self.root,self.protocol,task,"fixture",a,self.identity)
        return value,calls

    def test_success_requires_unique_worker_marker_and_authenticated_metadata(self):
        task=self.plan[0];a=self.attempt();payload=success(task,self.identity,a)
        line=r.RESULT_PREFIX+r.canonical(payload)
        value,_=self.outcome(stdout=line);self.assertEqual(value["status"],"success")
        for output in ("",line+"\n"+line,r.RESULT_PREFIX+"not-json"):
            value,_=self.outcome(stdout=output);self.assertEqual(value["status"],"failed")

    def test_timeout_oom_and_nonconvergence_are_distinct_without_retry(self):
        for kwargs,classification in ((dict(exit_code=137,oom=True),"oom"),
                (dict(exit_code=124),"timeout"),(dict(wait_timeout=True),"timeout"),
                (dict(exit_code=137,stdout=r.TIMEOUT_PREFIX+self.plan[0]["task_id"]),"timeout")):
            result,calls=self.outcome(**kwargs)
            self.assertEqual(result["error"]["classification"],classification)
            self.assertEqual(sum(c[0]=="create" for c in calls),1)
            if kwargs.get("wait_timeout"):self.assertTrue(any(c[0]=="kill" for c in calls))
        payload=r.failure(self.plan[0],"fixture",self.attempt()["attempt_id"],self.identity,"nonconverged","optimizer stopped")
        value,_=self.outcome(exit_code=1,stdout=r.RESULT_PREFIX+r.canonical(payload))
        self.assertEqual(value["error"]["classification"],"nonconverged")


class WorkerTests(FixtureCase):
    @contextmanager
    def worker_fixture(self, position=0):
        from test_ml_preprocessing import scaffold
        from test_ml_temporal_protocol import TemporalProtocolTests
        if not (self.root/"ml/data/splits/_split_manifest.json").exists():scaffold(self.root)
        (self.root/"ml/config/tabular_protocol.yaml").write_bytes((ROOT/"ml/config/tabular_protocol.yaml").read_bytes())
        helper=TemporalProtocolTests();helper.root=self.root;helper.protocol=self.protocol
        task=self.plan[position]
        with helper.projected_source_fixture(task["feature_set"]) as (source,_,fake_spark):
            self.identity = copy.deepcopy(self.identity)
            self.identity["split_manifest_sha256"] = source.contract.split_manifest_sha256
            with self._mock_worker(source, fake_spark) as mocks:
                yield task,source,fake_spark,*mocks

    @contextmanager
    def _mock_worker(self, source, fake_spark):
        with \
             patch.object(r,"verify_worker_runtime",return_value={**r.EXPECTED_VERSIONS,"xgboost_distribution":"xgboost-cpu"}), \
             patch.object(r,"build_identity",return_value=(self.identity,self.protocol)), \
             patch.object(r,"spark_session",return_value=fake_spark), \
             patch.object(t.prep,"preflight_development_splits",return_value="fixture receipt") as preflight, \
             patch.object(t,"authenticate_projected_cv_train",return_value=source) as authenticate, \
             patch.object(r.FitDeadline,"start") as start,patch.object(r.FitDeadline,"cancel") as cancel, \
             patch.object(t,"gate_memory_observation",return_value=dict(events=dict(oom=0,oom_kill=0))), \
             patch.object(t,"memory_checkpoint"), \
             patch.object(t.prep.FittedTabularState,"load",side_effect=AssertionError("official state")):
            yield preflight,authenticate,start,cancel

    def test_worker_optin_before_any_runtime_or_source_access(self):
        with patch.object(r,"verify_worker_runtime") as runtime,self.assertRaises(PermissionError):
            r.execute_worker(ROOT,"unused","unused","fixture","aid")
        runtime.assert_not_called()

    def test_each_candidate_uses_full_preflight_projected_fold_only_and_no_saved_models(self):
        # Candidate A and B have a CV path independent of Candidate-A-only resource gates.
        for position in (0,1,2,3):
            with self.worker_fixture(position) as (task,source,spark,preflight,authenticate,start,cancel):
                def fit(state,spec,**kwargs):
                    preflight.assert_called_once();authenticate.assert_called_once()
                    self.assertEqual(set(state.fold["fit"].target_time.dt.year),{2021} if task["fold_id"]=="fold_1" else {2021,2022})
                    self.assertEqual(set(state.fold["tune"].target_time.dt.year),{2022} if task["fold_id"]=="fold_1" else {2023})
                    self.assertFalse(kwargs["roundtrip"]);self.assertTrue(kwargs["compute_metrics"])
                    kwargs["on_stage"]("before_estimator_fit");kwargs["on_stage"]("after_estimator_fit")
                    import evaluate_models as evaluation
                    metrics=evaluation.temporal_cv_metrics(state.fold["tune"],state.fold["tune"].target_water_level,
                        contract=state.contract,protocol=state.protocol,fold_id=state.fold["id"])
                    metrics.update(estimator_fit_seconds=.001,prediction_seconds=.001,pilot=False)
                    return object(),metrics
                with patch.object(t,"fit_cv_candidate",side_effect=fit), \
                     patch.object(t,"resource_gate_spec",side_effect=AssertionError("not a resource gate")), \
                     patch.object(t,"save_model",side_effect=AssertionError("no CV models")):
                    value=r.execute_worker(self.root,task["task_id"],r.digest(self.identity),"fixture","aid",prepare=True)
                self.assertEqual(value["status"],"success",value)
                start.assert_called_once();self.assertGreaterEqual(cancel.call_count,1)
                spark.stop.assert_called_once()
                self.assertNotIn("model",value)

    def test_failed_preflight_or_identity_mismatch_prevents_preprocessing_and_fit(self):
        with self.worker_fixture() as (task,_,_,preflight,authenticate,_,_):
            preflight.side_effect=ValueError("fixture bad source")
            with patch.object(t,"FoldPreprocessing") as prep,patch.object(t,"fit_cv_candidate") as fit:
                value=r.execute_worker(self.root,task["task_id"],r.digest(self.identity),"fixture","aid",prepare=True)
            self.assertEqual(value["status"],"failed");authenticate.assert_not_called();prep.assert_not_called();fit.assert_not_called()
        with self.worker_fixture() as (task,_,_,preflight,_,_,_):
            with self.assertRaises(PermissionError):r.execute_worker(self.root,task["task_id"],"0"*64,"fixture","aid",prepare=True)
            preflight.assert_not_called()

    def test_runtime_cannot_accept_3g_or_gate_retry_evidence(self):
        with patch.object(t,"require_gate_resources",side_effect=PermissionError("wrong cgroup")),self.assertRaises(PermissionError):
            r.verify_worker_runtime()

    def test_actual_pinned_cpu_runtime_and_cgroup_are_accepted_without_spark(self):
        versions=r.verify_worker_runtime()
        for key,value in r.EXPECTED_VERSIONS.items():self.assertEqual(versions[key],value)
        self.assertEqual(versions["xgboost_distribution"],"xgboost-cpu")


class DeadlineTests(unittest.TestCase):
    def test_protocol_timeout_prefix_and_no_deadline_before_fit(self):
        protocol=t.load_tabular_protocol(ROOT)
        deadline=r.FitDeadline(protocol["resources"]["timeout_argv_prefix"],"task")
        with patch.object(r.subprocess,"Popen") as process,patch.object(r.FitDeadline,"_ready") as ready:
            process.return_value.wait.return_value=0
            deadline.cancel();process.assert_not_called()
            deadline.start()
            ready.assert_called_once()
            self.assertEqual(process.call_args.args[0][:len(deadline.prefix)],protocol["resources"]["timeout_argv_prefix"])
            deadline.cancel();process.return_value.stdin.close.assert_called_once()

    def test_guardian_startup_failure_prevents_fit(self):
        # Broken guard exits without a readiness proof. The disposable process
        # contains no estimator; the suite's parent still forbids non-Python jobs.
        program=("import sys;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");import cv_runner as r;"
                 "r.WATCHDOG='raise SystemExit(7)';"
                 "d=r.FitDeadline(['/usr/bin/timeout','--signal=TERM','--kill-after=1s','2s',sys.executable],'synthetic')\n"
                 "try:\n d.start();raise AssertionError('unarmed fit allowed')\n"
                 "except RuntimeError as exc:\n assert 'not armed' in str(exc);assert d.process is None;print('blocked')\n")
        child=subprocess.run([sys.executable,"-B","-c",program],capture_output=True,text=True,timeout=10)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(child.stdout.strip(),"blocked")

    def test_gnu_watchdog_kills_only_isolated_synthetic_process_and_cancel_is_safe(self):
        # No estimator or source data: a disposable process sleeps past its deadline.
        program=("import sys,time;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");import cv_runner as r;"
                 "d=r.FitDeadline(['/usr/bin/timeout','--signal=TERM','--kill-after=1s','0.3s',sys.executable],'synthetic');"
                 "d.start();time.sleep(3)")
        result=subprocess.run([sys.executable,"-B","-c",program],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,-signal.SIGKILL)
        self.assertIn(r.TIMEOUT_PREFIX+"synthetic",result.stdout)
        program=("import sys,time;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");import cv_runner as r;"
                 "d=r.FitDeadline(['/usr/bin/timeout','--signal=TERM','--kill-after=1s','2s',sys.executable],'synthetic');"
                 "d.start();time.sleep(.1);d.cancel();print('safe')")
        result=subprocess.run([sys.executable,"-B","-c",program],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(result.stdout.strip(),"safe")


if __name__ == "__main__":unittest.main()
