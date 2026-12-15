"""9E.2c: stdlib diagnostics fixtures; no Spark, Docker or model execution."""
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))
import resource_monitor as monitor

EVENTS = dict(low=0, high=1, max=2, oom=0, oom_kill=0, oom_group_kill=0)
FILES = {
    "/proc/self/status": "Name: python\nVmRSS: 123 kB\n",
    "/sys/fs/cgroup/memory.current": "2048\n",
    "/sys/fs/cgroup/memory.peak": "4096\n",
    "/sys/fs/cgroup/memory.max": "2147483648\n",
    "/sys/fs/cgroup/memory.events": "".join(f"{key} {value}\n" for key, value in EVENTS.items()),
    "/proc/42/status": "Name: java\nVmRSS: 321 kB\n",
}


def paths(updates=None, *, empty=False):
    values = {} if empty else dict(FILES)
    values.update(updates or {})
    calls = []
    def factory(path):
        def read():
            calls.append(str(path))
            value = values.get(str(path), FileNotFoundError(str(path)))
            if isinstance(value, BaseException):
                raise value
            return value
        return types.SimpleNamespace(read_text=read)
    return factory, calls


def expected(stage):
    return dict(stage=stage, python_rss_bytes=123*1024, jvm_rss_bytes=None,
                current_bytes=2048, peak_bytes=4096, limit_bytes=2147483648,
                events=dict(EVENTS))


def fake_spark(pid=42):
    return types.SimpleNamespace(sparkContext=types.SimpleNamespace(
        _gateway=types.SimpleNamespace(proc=types.SimpleNamespace(pid=pid))))


class ResourceMonitorTests(unittest.TestCase):
    def test_module_is_stdlib_only_and_import_time_inert(self):
        source=(ROOT/"ml/src/resource_monitor.py").read_text()
        tree=ast.parse(source)
        self.assertEqual([n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))],
                         ["gate_memory_observation","memory_checkpoint"])
        self.assertEqual([ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))],
                         ["import builtins","import json","from pathlib import Path as _Path"])
        forbidden={"fit","getOrCreate","Popen","run","write_text","write_bytes","stop","restart"}
        self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                             and n.func.attr in forbidden for n in ast.walk(tree)))
        with patch.object(Path,"read_text",side_effect=AssertionError("import-time I/O")) as read:
            namespace={};exec(compile(source,"resource_monitor.py","exec"),namespace)
        read.assert_not_called()

    def test_full_checkpoint_schema_read_order_and_exact_json(self):
        reader,calls=paths();output=io.StringIO()
        with redirect_stdout(output):
            value=monitor.memory_checkpoint("before_estimator_fit",path_factory=reader)
        self.assertEqual(value,expected("before_estimator_fit"))
        self.assertEqual(output.getvalue(),"MEMORY_CHECKPOINT "+json.dumps(value,sort_keys=True,allow_nan=False)+"\n")
        self.assertEqual(calls,list(FILES)[:-1])

    def test_stage_names_are_forwarded_without_translation(self):
        stages=["container_startup","after_full_preflight","after_fold_selection","after_preprocessing_fit",
                "after_transformation","before_estimator_construction","before_estimator_fit","after_estimator_fit"]
        for stage in stages:
            reader,_=paths()
            with redirect_stdout(io.StringIO()):
                self.assertEqual(monitor.memory_checkpoint(stage,path_factory=reader),expected(stage))

    def test_jvm_gateway_fixture_reads_only_existing_pid(self):
        reader,calls=paths()
        with redirect_stdout(io.StringIO()):
            value=monitor.memory_checkpoint("after_estimator_fit",fake_spark(),path_factory=reader)
        wanted=expected("after_estimator_fit");wanted.update(jvm_pid=42,jvm_rss_bytes=321*1024)
        self.assertEqual(value,wanted);self.assertEqual(calls[-1],"/proc/42/status")

    def test_invalid_pid_or_missing_process_does_not_invent_rss(self):
        gateways=[types.SimpleNamespace(proc=types.SimpleNamespace(pid=pid))
                  for pid in (None,True,False,-1,0,42.0,"42")]
        gateways += [None,types.SimpleNamespace(),types.SimpleNamespace(proc=None)]
        for gateway in gateways:
            spark=types.SimpleNamespace(sparkContext=types.SimpleNamespace(_gateway=gateway))
            reader,calls=paths()
            with redirect_stdout(io.StringIO()):
                value=monitor.memory_checkpoint("pid",spark,path_factory=reader)
            self.assertEqual(value,expected("pid"));self.assertNotIn("/proc/42/status",calls)

    def test_unavailable_jvm_and_missing_jvm_status_preserve_old_handling(self):
        class BrokenSpark:
            @property
            def sparkContext(self):raise ConnectionError("fixture JVM gone")
        reader,_=paths();output=io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(monitor.memory_checkpoint("jvm",BrokenSpark(),path_factory=reader),
                             {"stage":"jvm","diagnostic_status":"unavailable"})
        self.assertEqual(output.getvalue(),"")
        reader,_=paths({"/proc/42/status":FileNotFoundError("gone")})
        with redirect_stdout(io.StringIO()):
            value=monitor.memory_checkpoint("jvm",fake_spark(),path_factory=reader)
        wanted=expected("jvm");wanted["jvm_pid"]=42
        self.assertEqual(value,wanted)

    def test_missing_files_yield_none_but_strict_reader_raises(self):
        reader,_=paths(empty=True)
        with redirect_stdout(io.StringIO()):
            value=monitor.memory_checkpoint("missing",path_factory=reader)
        self.assertEqual(value,dict(stage="missing",python_rss_bytes=None,jvm_rss_bytes=None,
                                    current_bytes=None,peak_bytes=None,limit_bytes=None,events=None))
        with self.assertRaises(FileNotFoundError):monitor.gate_memory_observation(path_factory=reader)

    def test_non_numeric_cgroup_values_are_not_replaced_by_zero(self):
        reader,_=paths({"/sys/fs/cgroup/memory.current":"bad",
                        "/sys/fs/cgroup/memory.peak":"-4","/sys/fs/cgroup/memory.max":"max",
                        "/sys/fs/cgroup/memory.events":"","/proc/self/status":"Name: no RSS"})
        with redirect_stdout(io.StringIO()):
            value=monitor.memory_checkpoint("non-numeric",path_factory=reader)
        self.assertTrue(all(value[key] is None for key in
                            ("python_rss_bytes","current_bytes","peak_bytes","limit_bytes","events")))

    def test_malformed_rss_or_events_returns_unavailable_without_partial_log(self):
        for update in ({"/proc/self/status":"VmRSS: bad kB"},
                       {"/proc/self/status":"VmRSS:"},
                       {"/sys/fs/cgroup/memory.events":"oom bad"},
                       {"/sys/fs/cgroup/memory.events":"oom 1 extra"}):
            reader,_=paths(update);output=io.StringIO()
            with redirect_stdout(output):
                value=monitor.memory_checkpoint("malformed",path_factory=reader)
            self.assertEqual(value,{"stage":"malformed","diagnostic_status":"unavailable"})
            self.assertEqual(output.getvalue(),"")
        reader,_=paths({"/proc/self/status":ValueError("fixture decode failure")})
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(monitor.memory_checkpoint("read",path_factory=reader)["python_rss_bytes"])

    def test_serializer_and_stdout_failures_remain_best_effort(self):
        for kwargs in ({"serializer":MagicMock(side_effect=ValueError("cannot serialize"))},
                       {"printer":MagicMock(side_effect=BrokenPipeError("closed log"))}):
            reader,_=paths()
            with redirect_stdout(io.StringIO()):
                value=monitor.memory_checkpoint("closed",path_factory=reader,**kwargs)
            self.assertEqual(value,{"stage":"closed","diagnostic_status":"unavailable"})

    def test_strict_gate_schema_limits_and_read_order(self):
        for limit in (2147483648,3221225472):
            reader,calls=paths()
            value=monitor.gate_memory_observation(limit_bytes=limit,path_factory=reader)
            self.assertEqual(value,dict(peak_bytes=4096,limit_bytes=limit,
                                       source="cgroup_v2_including_JVM_and_cache",events=EVENTS))
            self.assertEqual(calls,["/sys/fs/cgroup/memory.events","/sys/fs/cgroup/memory.peak"])

    def test_strict_reader_never_swallows_malformed_or_permission_errors(self):
        for update,error in (({"/sys/fs/cgroup/memory.events":"oom wrong"},ValueError),
                             ({"/sys/fs/cgroup/memory.events":"bad line extra"},ValueError),
                             ({"/sys/fs/cgroup/memory.peak":"max"},ValueError),
                             ({"/sys/fs/cgroup/memory.events":PermissionError("denied")},PermissionError)):
            reader,_=paths(update)
            with self.assertRaises(error):monitor.gate_memory_observation(path_factory=reader)
        reader,_=paths({"/sys/fs/cgroup/memory.events":""})
        self.assertEqual(monitor.gate_memory_observation(path_factory=reader)["events"],{})

    def test_default_dependencies_keep_same_json_format(self):
        reader,_=paths();output=io.StringIO()
        with patch.object(monitor,"_Path",reader),redirect_stdout(output):
            value=monitor.memory_checkpoint("defaults")
        self.assertEqual(output.getvalue(),"MEMORY_CHECKPOINT "+json.dumps(expected("defaults"),sort_keys=True,allow_nan=False)+"\n")
        self.assertEqual(value,expected("defaults"))

    def test_fresh_import_does_not_load_trainer_spark_or_backends(self):
        script=("import sys;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");import resource_monitor;"+
                "assert not {'train_models','preprocessing','common','pyspark','sklearn','xgboost','numpy'}.intersection(sys.modules)")
        subprocess.run([sys.executable,"-B","-c",script],check=True,capture_output=True,text=True)


class TrainerMonitorCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import train_models
        cls.trainer=train_models

    def test_public_signatures_and_dynamic_implementation_delegation(self):
        import inspect,builtins
        t=self.trainer
        self.assertEqual(str(inspect.signature(t.memory_checkpoint)),"(stage, spark=None)")
        self.assertEqual(str(inspect.signature(t.gate_memory_observation)),"(*, limit_bytes=2147483648)")
        spark=object()
        with patch.object(monitor,"memory_checkpoint",return_value={"fixture":1}) as implementation:
            self.assertEqual(t.memory_checkpoint("stage",spark),{"fixture":1})
        implementation.assert_called_once_with("stage",spark,path_factory=t.Path,serializer=t._json,printer=builtins.print)
        with patch.object(monitor,"gate_memory_observation",return_value={"fixture":2}) as implementation:
            self.assertEqual(t.gate_memory_observation(limit_bytes=3221225472),{"fixture":2})
        implementation.assert_called_once_with(limit_bytes=3221225472,path_factory=t.Path)

    def test_trainer_path_serializer_and_print_patch_points(self):
        t=self.trainer;reader,_=paths()
        with patch.object(t,"Path",reader),patch.object(t,"_json",return_value="fixture-json") as serializer, \
             patch.object(t,"print",create=True) as printer:
            value=t.memory_checkpoint("legacy")
        self.assertEqual(value,expected("legacy"));serializer.assert_called_once_with(value)
        printer.assert_called_once_with("MEMORY_CHECKPOINT fixture-json",flush=True)
        with patch.object(t.Path,"read_text",side_effect=["oom 1\noom_kill 1\n","1234"]):
            self.assertEqual(t.gate_memory_observation()["events"],{"oom":1,"oom_kill":1})
        with patch.object(t.Path,"read_text",side_effect=OSError("unsupported")),redirect_stdout(io.StringIO()):
            self.assertIsNone(t.memory_checkpoint("missing")["current_bytes"])

    def test_facade_and_module_return_and_terminal_output_match(self):
        t=self.trainer
        for update,spark in (({},None),({},fake_spark()),
                             ({"/sys/fs/cgroup/memory.events":"bad"},None),
                             ({"/sys/fs/cgroup/memory.max":"max"},None)):
            reader,_=paths(update);direct=io.StringIO();facade=io.StringIO()
            with redirect_stdout(direct):
                first=monitor.memory_checkpoint("same",spark,path_factory=reader)
            reader,_=paths(update)
            with patch.object(t,"Path",reader),redirect_stdout(facade):
                second=t.memory_checkpoint("same",spark)
            self.assertEqual(first,second);self.assertEqual(direct.getvalue(),facade.getvalue())

    def test_public_checkpoint_patch_remains_visible_to_gate_cli(self):
        t=self.trainer
        with patch.object(t,"memory_checkpoint",side_effect=RuntimeError("checkpoint patch")), \
             patch.object(t,"require_gate_resources") as limits,self.assertRaisesRegex(RuntimeError,"checkpoint patch"):
            t.resource_gate_main(["--prepare-full-fold-resource-gate","--algorithm","mlp","--fold","fold_2"])
        limits.assert_not_called()

    def test_enforcement_stays_in_trainer_and_strict_errors_propagate(self):
        t=self.trainer
        tree=ast.parse((ROOT/"ml/src/resource_monitor.py").read_text())
        self.assertNotIn("require_gate_resources",[n.name for n in tree.body if isinstance(n,ast.FunctionDef)])
        for name in ("require_gate_resources","gate_execution_memory","resource_gate_spec",
                     "resource_gate_main","run_full_fold_gate","run_controlled_pilot"):
            self.assertEqual(getattr(t,name).__module__,"train_models")
        with patch.object(t.Path,"is_file",return_value=False),self.assertRaises(PermissionError):
            t.require_gate_resources()
        reader,_=paths(empty=True)
        with patch.object(t,"Path",reader),self.assertRaises(FileNotFoundError):t.gate_memory_observation()


if __name__ == "__main__":
    unittest.main()
