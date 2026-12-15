"""Temp-only Final scheduler tests plus genuine frozen-estimator smoke fits.

RF/XGBoost smoke runs use the existing pinned Linux image, 2 CPUs/2 GiB, network
none. No dependency installation, production values, Validation or Test access.
"""
from contextlib import contextmanager
from dataclasses import replace
import json
import shutil
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace,ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

from ml.final_v1 import final_training_runner as final
from ml.final_v1.policy import ContractError,canonical_json,digest
from ml.final_v1.test_final_preprocessing_runner import fixture
from ml.final_v1.test_final_run_contract import selection_fixture,manifest_fixture


def zero_target(table,split,h):
    return table.set_column(table.column_names.index('target_water_level'),'target_water_level',pa.array([0.0]*len(table)))


@contextmanager
def training_fixture():
    with fixture(zero_target) as (r,files):
        for f,h in final.prep.COMBINATIONS:r.fit(f,h)
        try:yield final.SyntheticTrainingRun(r,selection_fixture()),r,files
        finally:
            r.owner._owned()
            parent=r.root/'ml/models/final_runs'
            for p in parent.iterdir():
                if p.name.startswith('final_v1_'):
                    assert p.resolve()==p and p.is_relative_to(r.root) and not p.is_relative_to(final.ROOT)
                    full=final.filesystem_path(p)
                    assert all(not q.is_symlink() and not q.is_junction() for q in full.rglob('*'))
                    shutil.rmtree(full) # Only this fixture's synthetic model runs.


class StubBackend:
    """Scheduler test double, explicitly NOT a trained production model."""
    def __init__(self,fail=False):self.calls=[];self.fail=fail
    def idle(self,attempt):return True
    def run(self,job,task):
        self.calls.append(task['id'])
        if self.fail:raise RuntimeError('synthetic backend failure')
        packet=json.loads((job/'task.json').read_bytes());out=job/'bundle';out.mkdir()
        final.write(out/'test-double.bin',canonical_json(task).encode())
        m=dict(schema='tlcn.final_model',version=1,task=task,input_sha256=packet['input_sha256'],
            fit_rows=packet['shape'][0],feature_order=packet['feature_order'],
            preprocessing_ref=packet['preprocessing_ref'],roundtrip='PASS',model_files_sha256=final.inventory(out),
            resource=dict(test_double=True),diagnostics=dict(test_double_not_estimator=True),runtime=dict(backend='TEST_ONLY'),
            final_implementation=packet['final_implementation'],fixture_only=True,probe_split='train',validation_evaluated=False,test_accessed=False)
        m['metadata_sha256']=digest(m);final.write(out/'metadata.json',canonical_json(m).encode())


class PlanCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context=training_fixture();cls.training,cls.prep,cls.files=cls.context.__enter__()
        cls.sequence=0
    @classmethod
    def tearDownClass(cls):cls.context.__exit__(None,None,None)
    def identifier(self):
        type(self).sequence+=1;return 'final_v1_synthetic_train_'+str(type(self).sequence)
    def path(self,name):return final._training_path(self.training.root,self.training.plan.body['final_run_id'],name)

    def test_36_frozen_cells_map_to_nine_states(self):
        b=self.training.plan.validate();self.assertEqual(len(b['tasks']),36);self.assertEqual(len(b['states']),9)
        for t in b['tasks']:
            s=b['states'][t['feature_set']+'/'+str(t['horizon'])]
            self.assertEqual(s['sha256'],t['preprocessing_sha256'])
            spec=final.trainer.protocol_spec(final.protocol(),t['algorithm'],t['candidate_id'],t['feature_set'],t['horizon'])
            self.assertEqual(t['spec'],json.loads(canonical_json(spec.__dict__)))

    def test_changed_horizon_features_and_hyperparameters_rejected(self):
        for field,value in (('horizon',2),('feature_set','bad'),('preprocessing_sha256','0'*64)):
            body=self.training.plan.body;body['tasks'][0][field]=value
            with self.assertRaises((ContractError,ValueError,KeyError)):final.TrainingPlan(canonical_json(body).encode()).validate()
        body=self.training.plan.body;body['tasks'][0]['spec']['hyperparameters']['numTrees']=1
        with self.assertRaises(ContractError):final.TrainingPlan(canonical_json(body).encode()).validate()

    def test_36_scheduler_results_persist_and_resume_does_not_refit(self):
        name=self.identifier();backend=StubBackend()
        with patch.object(final.prep.prep.MedianScalerPreprocessor,'fit',side_effect=AssertionError('Refit preprocessing')):
            result=self.training.run(name,backend=backend)
        self.assertEqual(result['counts'],{'SUCCESS':36});self.assertEqual(len(set(backend.calls)),36)
        before=(self.path(name)/'checkpoint.sqlite3').read_bytes()
        result=self.training.run(name,backend=backend,resume=True)
        self.assertEqual(result['counts'],{'SUCCESS':36});self.assertEqual(len(backend.calls),36)
        status=final.checkpoint_status(self.path(name)/'checkpoint.sqlite3')
        self.assertEqual(status['counts'],{'SUCCESS':36})
        self.assertEqual(before,(self.path(name)/'checkpoint.sqlite3').read_bytes())

    def test_failure_is_terminal_and_explicit_resume_runs_next_pending(self):
        name=self.identifier();bad=StubBackend(fail=True)
        with self.assertRaises(RuntimeError):self.training.run(name,backend=bad)
        status=final.checkpoint_status(self.path(name)/'checkpoint.sqlite3')
        self.assertEqual(status['counts'],{'FAILED':1,'PENDING':35})
        first=bad.calls[0];backend=StubBackend()
        result=self.training.run(name,backend=backend,resume=True,max_tasks=1)
        self.assertNotIn(first,backend.calls);self.assertEqual(result['counts'],{'FAILED':1,'SUCCESS':1,'PENDING':34})

    def test_keyboard_interruption_is_not_failed_or_retried(self):
        name=self.identifier()
        def inject(point,path):
            if point=='before_fit':raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):self.training.run(name,backend=StubBackend(),inject=inject)
        self.assertEqual(final.checkpoint_status(self.path(name)/'checkpoint.sqlite3')['counts'],{'INTERRUPTED':1,'PENDING':35})

    def test_crash_after_publish_preserves_orphan_and_never_overwrites(self):
        name=self.identifier();backend=StubBackend()
        def inject(point,path):
            if point=='after_publish_before_commit':raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):self.training.run(name,backend=backend,inject=inject)
        status=final.checkpoint_status(self.path(name)/'checkpoint.sqlite3')
        self.assertEqual(status['counts'],{'INTERRUPTED':1,'PENDING':35})
        p=json.loads(status['records'][0]['payload']);self.assertTrue(p['details']['orphan_output'])
        first=self.training.plan.body['tasks'][0];dest=final._model_path(self.path(name),first)
        before=final.verify_artifact(dest,first)
        with self.assertRaises(ContractError):self.training.run(name,backend=backend,resume=True,max_tasks=1)
        self.training.run(name,backend=backend,resume=True,max_tasks=1,ack_interrupted=True)
        self.assertEqual(before,final.verify_artifact(dest,first));self.assertEqual(len(backend.calls),2)

    def test_uncommitted_running_attempt_requires_verified_worker_stop(self):
        name=self.identifier();base=self.path(name)
        with final.directories(self.training.root,base):
            with final.FinalCheckpoint(base/'checkpoint.sqlite3',self.training.plan,create=True) as cp:
                aid=cp.begin(self.training.plan.body['tasks'][0])
        class Active(StubBackend):
            def idle(self,attempt):return False
        with self.assertRaises(ContractError):self.training.run(name,backend=Active(),resume=True,ack_interrupted=True,max_tasks=1)
        with self.assertRaises(ContractError):self.training.run(name,backend=StubBackend(),resume=True,max_tasks=1)
        out=self.training.run(name,backend=StubBackend(),resume=True,ack_interrupted=True,max_tasks=1)
        self.assertEqual(out['counts'],{'INTERRUPTED':1,'SUCCESS':1,'PENDING':34})

    def test_pending_and_existing_namespace_are_not_overwritten(self):
        name=self.identifier();self.training.run(name,backend=StubBackend(),max_tasks=1)
        with self.assertRaises(ContractError):self.training.run(name,backend=StubBackend(),max_tasks=1)

    def test_rehearsal_exact_one_cannot_turn_into_full_run_on_resume(self):
        name=self.identifier();task=self.training.plan.body['tasks'][3]
        out=self.training.run(name,backend=StubBackend(),only=task['id'],max_tasks=1)
        self.assertEqual(out['counts'],{'PENDING':35,'SUCCESS':1})
        with self.assertRaises(ContractError):self.training.run(name,backend=StubBackend(),resume=True)

    def test_checkpoint_tampering_fail_closed(self):
        name=self.identifier();self.training.run(name,backend=StubBackend(),max_tasks=1)
        p=self.path(name)/'checkpoint.sqlite3'
        with sqlite3.connect(p) as db:db.execute("UPDATE records SET payload_sha='bad' WHERE status='SUCCESS'")
        with self.assertRaises(ContractError):final.checkpoint_status(p)

    def test_status_rejects_changed_successful_model_payload(self):
        name=self.identifier();self.training.run(name,backend=StubBackend(),max_tasks=1)
        task=self.training.plan.body['tasks'][0];p=final._model_path(self.path(name),task)/'test-double.bin'
        p.write_bytes(b'changed synthetic artifact')
        with self.assertRaises(ContractError):final.checkpoint_status(self.path(name)/'checkpoint.sqlite3')

    def test_input_scope_no_validation_test_or_preprocessing_fit(self):
        before=dict(self.files.data);t=next(t for t in self.training.plan.body['tasks'] if t['algorithm']=='svr')
        with patch.object(final.prep.prep.MedianScalerPreprocessor,'fit',side_effect=AssertionError('Refit')):
            x,y,names=final.prepared_input(self.training.root,self.training.plan,t,owner=self.prep.owner)
        self.assertEqual(len(y),11);self.assertEqual(len(names),x.shape[1]);self.assertEqual(before,self.files.data)
        bad=dict(t,horizon=2)
        with self.assertRaises(ContractError):final.prepared_input(self.training.root,self.training.plan,bad,owner=self.prep.owner)

    def test_public_production_guard_denies_before_values_and_outputs(self):
        with patch.object(final,'prepared_input',side_effect=AssertionError('Production values read')):
            with self.assertRaisesRegex(ContractError,'FINAL_TRAINING_NOT_AUTHORIZED'):
                final.execute_production(self.training.plan,'final_v1_train_001')
        self.assertFalse((final.ROOT/'ml/models/final_runs/final_v1_train_001').exists())

    def test_rehearsal_requests_only_one_exact_model_scope(self):
        t=next(t for t in self.training.plan.body['tasks'] if (t['algorithm'],t['feature_set'],t['horizon'])==('mlp','extended',1))
        m=manifest_fixture();r=final.contracts.build_request(m,request_id='synthetic-exact-model',operation='FINAL_MODEL_FIT',horizon=1,feature_set='extended',algorithm='mlp')
        with patch.object(final.approval,'verify_production',side_effect=ContractError('Exact requested rehearsal guard reached')) as verify:
            with self.assertRaisesRegex(ContractError,'Exact requested rehearsal guard reached'):
                final.execute_production(self.training.plan,m.final_run_id,only=t['id'],max_tasks=1,requests={(t['id'],'FINAL_MODEL_FIT'):r},run_manifest=m)
            verify.assert_called_once()

    def test_ctrl_c_stops_only_owned_docker_worker_and_keeps_evidence(self):
        job=self.training.root/self.identifier()
        with final.directories(self.training.root,job):pass
        class FakeDocker:
            def __init__(self):self.running=True;self.calls=[]
            def preflight(self,p):pass
            def call(self,*args,**kwargs):
                self.calls.append(args)
                if args[0]=='start':raise KeyboardInterrupt()
                if args[0]=='stop':self.running=False
                return SimpleNamespace(stdout='synthetic log',stderr='',returncode=0)
            def inspect(self,name):return dict(State=dict(Running=self.running,ExitCode=137,OOMKilled=False))
        docker=FakeDocker()
        with patch.object(final.cv,'Docker',return_value=docker):
            with self.assertRaises(KeyboardInterrupt):final.DockerBackend().run(job,self.training.plan.body['tasks'][0])
        self.assertFalse(docker.running)
        self.assertIn(('stop','--time','30','tlcn-final-'+job.name),docker.calls)
        self.assertFalse(any(c[0]=='rm' for c in docker.calls))
        self.assertTrue((job/'container.json').is_file())

    def test_import_does_not_start_or_import_ml_backends(self):
        code="import sys;from ml.final_v1 import final_training_runner;assert not any(n in sys.modules for n in ('cv_runner','train_models','pyspark','sklearn','xgboost'))"
        p=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,timeout=30)
        self.assertEqual(p.returncode,0,p.stderr)

    def test_runtime_backend_never_changes_frozen_specs(self):
        for a in final.trainer.ALGORITHMS:
            task=next(t for t in self.training.plan.body['tasks'] if t['algorithm']==a)
            spec=final.trainer.protocol_spec(final.protocol(),a,task['candidate_id'],task['feature_set'],task['horizon'])
            with patch.object(final.trainer._model_factory,'make_estimator',return_value=object()) as factory:
                final.trainer.make_estimator(spec);factory.assert_called_once_with(spec)


class NativeEstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.context=training_fixture();cls.training,cls.prep,cls.files=cls.context.__enter__()
    @classmethod
    def tearDownClass(cls):cls.context.__exit__(None,None,None)

    def fit_one(self,algorithm,feature='minimal',h=1,backend=None):
        task=next(t for t in self.training.plan.body['tasks'] if (t['algorithm'],t['feature_set'],t['horizon'])==(algorithm,feature,h))
        name='final_v1_rehearsal_synthetic_'+algorithm+'_'+feature+'_'+str(h)
        out=self.training.run(name,only=task['id'],max_tasks=1,backend=backend)
        self.assertEqual(out['counts'],{'PENDING':35,'SUCCESS':1})
        path=final._model_path(final._training_path(self.training.root,'unused',name),task)
        m=json.loads((path/'metadata.json').read_bytes())
        self.assertEqual(m['task']['spec'],task['spec']);self.assertEqual(m['fit_split'],'train')
        self.assertEqual(m['roundtrip'],'PASS');self.assertFalse(m['validation_evaluated']);self.assertFalse(m['test_accessed'])
        return m

    def test_actual_svr_native_fit_save_load(self):
        m=self.fit_one('svr');self.assertEqual(m['diagnostics']['fit_status'],0)

    def test_actual_mlp_small_native_fit_save_load(self):
        m=self.fit_one('mlp');self.assertLess(m['diagnostics']['n_iter'],2000)

    def test_actual_mlp_regularized_native_fit_save_load(self):
        m=self.fit_one('mlp','extended',6);self.assertEqual(m['task']['spec']['hyperparameters']['hidden_layer_sizes'],[64,32])


class DockerEstimatorTests(NativeEstimatorTests):
    # Reuse the real specimen assertions, not a mocked XGBoost/Spark factory.
    test_actual_svr_native_fit_save_load=None
    test_actual_mlp_small_native_fit_save_load=None
    test_actual_mlp_regularized_native_fit_save_load=None

    def run_docker(self,algorithm):
        try:return self.fit_one(algorithm,backend=final.DockerBackend())
        finally:
            # Only owned synthetic container names recorded as our attempt IDs.
            for p in self.training.root.glob('ml/models/final_runs/final_v1_rehearsal_synthetic_*/evidence/*'):
                final.cv.Docker().call('rm','-f','tlcn-final-'+p.name,check=False)

    def test_actual_xgboost_pinned_image(self):
        m=self.run_docker('xgboost');self.assertEqual(m['serialization'],'xgboost_ubj')

    def test_actual_rf_pinned_image(self):
        m=self.run_docker('random_forest');self.assertEqual(m['serialization'],'spark_ml')


class ResourceTelemetryTests(unittest.TestCase):
    """Endpoint fixtures and mock engines only: no container, Spark or real fit."""
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='tlcn_resource_telemetry_')
        self.root=Path(self.temp.name).absolute();self.assertFalse(self.root.is_relative_to(final.ROOT))
        self.cg=self.root/'cgroup';self.cg.mkdir()
        for k,v in {'memory.current':'100','memory.peak':'200','memory.max':'2147483648',
                    'memory.stat':'anon 70\nfile 30\n','memory.events':'max 1\noom 0\noom_kill 0\n',
                    'cpu.stat':'usage_usec 1000\nuser_usec 700\nsystem_usec 300\n','cpu.max':'200000 100000'}.items():
            (self.cg/k).write_text(v,encoding='ascii')
    def tearDown(self):self.temp.cleanup()

    def telemetry(self,name='resource_worker.jsonl'):
        return final.PhaseTelemetry(self.root,name,role='synthetic_fixture',cgroup_root=self.cg)

    def test_all_cgroup_fields_and_cpu_event_deltas(self):
        t=self.telemetry()
        with t.phase('model_fit'):
            (self.cg/'cpu.stat').write_text('usage_usec 6000\nuser_usec 4000\nsystem_usec 2000\n')
            (self.cg/'memory.events').write_text('max 4\noom 0\noom_kill 0\n')
        t.close();rows=[json.loads(x) for x in (self.root/'resource_worker.jsonl').read_bytes().splitlines()]
        self.assertEqual([r['event'] for r in rows],['start','end'])
        s=rows[0]['snapshot'];self.assertEqual(s['cgroup']['memory.current'],100)
        self.assertEqual(s['cgroup']['memory.stat'],{'anon':70,'file':30});self.assertEqual(s['unavailable'],{})
        self.assertEqual(s['memory_peak_scope'],'this_cgroup_lifetime_to_snapshot')
        self.assertEqual(s['jvm_heap_used_bytes'],'NOT_MEASURED');self.assertEqual(s['jvm_cpu_seconds'],'NOT_MEASURED')
        self.assertEqual(rows[1]['counter_deltas']['cpu.stat']['usage_usec'],5000)
        self.assertEqual(rows[1]['counter_deltas']['memory.events']['max'],3)
        self.assertGreaterEqual(rows[1]['elapsed_seconds'],0)

    def test_missing_or_unreadable_metrics_do_not_abort(self):
        t=self.telemetry()
        with patch.object(Path,'open',side_effect=PermissionError('optional cgroup unavailable')):
            with t.phase('model_fit'):pass
        t.close();rows=[json.loads(x) for x in (self.root/'resource_worker.jsonl').read_bytes().splitlines()]
        self.assertTrue(all(v is None for v in rows[-1]['snapshot']['cgroup'].values()))
        self.assertEqual(len(rows[-1]['snapshot']['unavailable']),7)
        self.assertIsNone(rows[-1]['counter_deltas']['cpu.stat'])

    def test_malformed_or_oversized_optional_counter_is_unavailable(self):
        (self.cg/'memory.current').write_text('invalid')
        (self.cg/'memory.stat').write_bytes(b'x'*65537)
        t=self.telemetry();s=t.snapshot();t.close()
        self.assertIsNone(s['cgroup']['memory.current']);self.assertIsNone(s['cgroup']['memory.stat'])
        self.assertEqual(s['cgroup']['memory.peak'],200)

    def test_collision_and_failed_sink_never_overwrite_or_abort(self):
        path=self.root/'resource_worker.jsonl';path.write_bytes(b'preserve existing evidence')
        t=self.telemetry()
        with t.phase('model_fit'):pass
        t.close();self.assertEqual(path.read_bytes(),b'preserve existing evidence')
        t=final.PhaseTelemetry(self.root/'missing','resource_worker.jsonl',role='synthetic_fixture',cgroup_root=self.cg)
        with t.phase('model_fit'):pass
        t.close()

    def test_interrupted_phase_retains_end_and_original_exception(self):
        t=self.telemetry()
        with self.assertRaises(KeyboardInterrupt):
            with t.phase('model_fit'):raise KeyboardInterrupt()
        t.close();rows=[json.loads(x) for x in (self.root/'resource_worker.jsonl').read_bytes().splitlines()]
        self.assertEqual(rows[-1]['status'],'FAILED_OR_INTERRUPTED')

    def test_sidecar_checksums_and_missing_records_are_optional(self):
        t=self.telemetry()
        with t.phase('model_save'):pass
        t.close();r=final.telemetry_evidence(self.root)
        self.assertEqual(r['resource_worker.jsonl']['status'],'RECORDED')
        self.assertEqual(r['resource_worker.jsonl']['sha256'],final.prep.sha((self.root/'resource_worker.jsonl').read_bytes()))
        self.assertEqual(r['resource_host.jsonl']['status'],'UNAVAILABLE_OR_PARTIAL')
        self.assertEqual(r['container_lifecycle'],'NOT_MEASURED')

    def test_docker_hostname_matches_cv_and_limits_do_not_change(self):
        class FakeDocker:
            def __init__(self):self.args=[]
            def preflight(self,p):pass
            def call(self,*args,**kwargs):
                self.args.append(args)
                if args[0]=='create':raise RuntimeError('stop before container creation')
                return SimpleNamespace(stdout='',stderr='',returncode=0)
        d=FakeDocker()
        with patch.object(final.cv,'Docker',return_value=d):
            with self.assertRaisesRegex(RuntimeError,'stop before'):final.DockerBackend().run(self.root,{})
        argv=d.args[0]
        for key,value in (('--hostname','localhost'),('--network','none'),('--cpus','2'),('--memory','2g'),('--memory-swap','2g')):
            self.assertEqual(argv[argv.index(key)+1],value)
        self.assertIn(final.protocol()['resources']['image_id'],argv)
        self.assertEqual(argv[argv.index('--kill-after=30s')+1],'3600')
        self.assertIn("deadline=True",argv[-1])
        self.assertEqual(final.protocol()['resources']['timeout_argv_prefix'][3],'1800')

    def test_worker_all_rf_phases_with_mock_engine_no_values_logged(self):
        import pandas as pd
        task=dict(id='random_forest__extended__1',algorithm='random_forest',feature_set='extended',horizon=1,candidate_id='rf_medium')
        spec=final.trainer.protocol_spec(final.protocol(),task['algorithm'],task['candidate_id'],'extended',1)
        task['spec']=json.loads(canonical_json(spec.__dict__))
        names=['synthetic_feature'];secret=123456789.125
        with (self.root/'train.npz').open('xb') as f:np.savez(f,x=np.array([[secret],[secret]]),y=np.zeros(2))
        packet=dict(task=task,shape=[2,1],feature_order=names,input_sha256=final.prep.sha((self.root/'train.npz').read_bytes()),
                    preprocessing_ref=dict(context=dict(fit_rows=2),transformed_feature_order=names),
                    final_implementation=final.local.local.implementation(),fixture_only=True)
        final.write(self.root/'task.json',canonical_json(packet).encode())
        calls=[]
        class FakeFrame:
            def select(self,*args):return self
            def toPandas(self):return pd.DataFrame(dict(_row=[0,1],prediction=[0.,0.]))
        class FakeModel:
            def fit(self,*args):calls.append('fit_test_double');return self
            def transform(self,*args):return FakeFrame()
            def write(self):return self
            def save(self,path):Path(path).mkdir();(Path(path)/'synthetic.bin').write_bytes(b'test-double-only')
        model=FakeModel()
        class Builder:
            def master(self,*args):return self
            def appName(self,*args):return self
            def config(self,*args):return self
            def getOrCreate(self):calls.append('spark_test_double');return SimpleNamespace(sparkContext=SimpleNamespace(setLogLevel=lambda x:None),stop=lambda:calls.append('stop_test_double'))
        sql=ModuleType('pyspark.sql');sql.SparkSession=SimpleNamespace(builder=Builder())
        regression=ModuleType('pyspark.ml.regression');regression.RandomForestRegressionModel=SimpleNamespace(load=lambda p:model)
        with patch.dict(sys.modules,{'pyspark.sql':sql,'pyspark.ml.regression':regression}), \
             patch.object(final.trainer,'prepare_rf_inputs',return_value=(object(),FakeFrame())), \
             patch.object(final.trainer,'make_estimator',return_value=model), \
             patch.object(final.trainer,'library_versions',return_value={'engine':'TEST_DOUBLE_ONLY'}), \
             patch.object(final,'_diagnostics',return_value={'test_double':True}):
            final.native_worker(self.root)
        raw=(self.root/'resource_worker.jsonl').read_bytes();rows=[json.loads(x) for x in raw.splitlines()]
        self.assertEqual(calls,['spark_test_double','fit_test_double','stop_test_double'])
        phases=[x['phase'] for x in rows if x['event']=='end']
        self.assertEqual(phases,['data_load_capsule','spark_initialization','spark_input_preparation','model_fit','model_save','model_read_back','spark_shutdown'])
        self.assertEqual(rows[0]['event'],'worker_entry_observed')
        self.assertNotIn(str(secret).encode(),raw);self.assertNotIn(b'synthetic_feature',raw)
        self.assertEqual(final.telemetry_evidence(self.root)['resource_worker.jsonl']['records'],15)
        self.assertEqual(final.verify_artifact(self.root/'bundle',task)['directory'],str(self.root/'bundle'))


if __name__=='__main__':unittest.main()
