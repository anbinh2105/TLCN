"""Owned Temp-only operator integration; never confirm a production console."""
from contextlib import contextmanager,closing
from concurrent.futures import ThreadPoolExecutor
import json
import inspect
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from ml.final_v1 import local_training_execution as local
from ml.final_v1 import final_training_runner as runner
from ml.final_v1.policy import ContractError,canonical_json,digest
from ml.final_v1.test_final_training_runner import training_fixture,StubBackend

ANSWERS=('APPROVE REHEARSAL '+local.REHEARSAL_RUN,'FIT 1 FROZEN RF EXTENDED 1H ONLY')


@contextmanager
def approved():
    with training_fixture() as (training,prep,files):
        session=local._confirm_fixture(training,ANSWERS)
        yield training,session,prep,files


def execute(training,session,**kwargs):
    return session.execute(training.root,training.plan,local.REHEARSAL_RUN,only=local.REHEARSAL_CELL,
                           backend=kwargs.pop('backend',StubBackend()),**kwargs)


def cp_path(training):
    return training.root/f'ml/models/final_runs/{local.REHEARSAL_RUN}/checkpoint.sqlite3'


def cold_probe():
    import importlib,runpy
    name='ml.final_v1.local_training_execution';captured={}
    class StopBeforeMain(BaseException):pass
    def trace(frame,event,arg):
        if event=='call' and frame.f_code.co_name=='main' and frame.f_code.co_filename.endswith('local_training_execution.py'):
            captured.update(frame.f_globals);raise StopBeforeMain()
        return trace
    cold=name not in sys.modules;sys.argv=[name,'--help']
    try:
        sys.settrace(trace);runpy._run_module_as_main(name,alter_argv=True)
    except StopBeforeMain:pass
    finally:sys.settrace(None)
    module=importlib.import_module(name)
    result=dict(cold=cold,canonical=captured['__name__']==name,
        class_identity=captured['LocalTrainingSession'] is module.LocalTrainingSession,
        token_identity=captured['_TOKEN'] is module._TOKEN,production_main_entered=False)
    with training_fixture() as (training,prep,files):
        session=captured['_confirm_fixture'](training,ANSWERS)
        result.update(session_identity=type(session) is module.LocalTrainingSession,pid=session._pid==os.getpid())
        execute(training,session)
        status=runner.checkpoint_status(cp_path(training))
        result.update(counts=status['counts'],confirmations=len(status['local_confirmations']))
    result['cleaned']=not training.root.exists()
    print(json.dumps(result))


class LocalTrainingTests(unittest.TestCase):
    def test_new_official_run_id_is_exact_36_fit_scope_only(self):
        with training_fixture() as (t,_,files):
            claim=local._availability(t.root,t.plan,local.OFFICIAL_TRAIN_RUN,only=None)
            self.assertEqual(claim['training_run_id'],'final_v1_train_001')
            self.assertEqual(claim['purpose'],'FINAL_TRAINING')
            self.assertTrue(claim['counts_as_official_final_fit'])
            self.assertEqual(claim['max_tasks'],36)
            self.assertEqual(len(claim['claims']),36)
            self.assertTrue(all('/final_v1_train_001/' in c['model_destination'] for c in claim['claims']))
            self.assertTrue(all('/final_v1_train_001/' in c['checkpoint_destination'] for c in claim['claims']))
            self.assertFalse((t.root/'ml/models/final_runs/final_v1_train_001').exists())
            with self.assertRaises(ContractError):
                local.scope(t.root,t.plan,'final_v1_train_002',only=None)

    def test_second_rehearsal_has_separate_plan_and_preflight_namespace(self):
        run_id='final_v1_rehearsal_002'
        with training_fixture() as (t,_,files):
            claim=local._availability(t.root,t.plan,run_id,only=local.REHEARSAL_CELL)
            self.assertEqual(claim['training_run_id'],run_id)
            self.assertFalse(claim['counts_as_official_final_fit'])
            self.assertEqual(claim['max_tasks'],1)
            self.assertEqual(len(claim['claims']),1)
            self.assertEqual(claim['claims'][0]['task']['id'],'random_forest__extended__1')
            self.assertIn('/final_v1_rehearsal_002/',claim['claims'][0]['model_destination'])
            self.assertIn('/final_v1_rehearsal_002/',claim['claims'][0]['checkpoint_destination'])
            self.assertFalse((t.root/'ml/models/final_runs/final_v1_rehearsal_001').exists())
            self.assertFalse((t.root/'ml/models/final_runs/final_v1_rehearsal_002').exists())
            self.assertFalse((t.root/'ml/models/final_training_approvals/final_v1_rehearsal_002').exists())
            self.assertEqual(claim['resources'],runner.protocol()['resources'])

    def test_only_explicit_rehearsal_run_ids_are_accepted(self):
        with training_fixture() as (t,_,files):
            for run_id in ('final_v1_rehearsal_003','final_v1_cohorts_002','../final_v1_rehearsal_002'):
                with self.subTest(run_id=run_id),self.assertRaises(ContractError):
                    local.scope(t.root,t.plan,run_id,only=local.REHEARSAL_CELL)

    def test_exact_scope_and_checkpoint_evidence(self):
        with approved() as (t,s,_,files):
            before=dict(files.data);result=execute(t,s)
            self.assertEqual(result['counts'],{'PENDING':35,'SUCCESS':1})
            status=runner.checkpoint_status(cp_path(t));history=status['local_confirmations']
            self.assertEqual(len(history),1);e=history[0]['evidence'];claim=e['scope']
            self.assertEqual(claim['operations'],list(local.OPERATIONS));self.assertFalse(claim['counts_as_official_final_fit'])
            self.assertEqual(len(claim['claims']),1);c=claim['claims'][0]
            self.assertEqual(c['task']['id'],local.REHEARSAL_CELL)
            self.assertEqual(c['preprocessing']['sha256'],c['task']['preprocessing_sha256'])
            self.assertEqual(c['preprocessing']['context']['cohort_content_sha256'],c['task']['cohort_sha256'])
            terminal=next(r for r in status['records'] if r['status']=='SUCCESS')
            self.assertEqual(json.loads(terminal['payload'])['local_confirmation_sha256'],history[0]['sha256'])
            self.assertEqual(before,files.data)
            self.assertFalse((t.root/'ml/models/final_training_approvals').exists())

    def test_wrong_or_missing_confirmations_create_nothing(self):
        with training_fixture() as (t,_,files):
            for replies in ((),('APPROVE REHEARSAL wrong',ANSWERS[1]),(ANSWERS[0],'FIT 36 FROZEN FINAL MODELS ONLY')):
                with self.assertRaises((ContractError,StopIteration)):local._confirm_fixture(t,replies)
            self.assertFalse(cp_path(t).parent.exists())

    def test_console_required_before_any_production_plan(self):
        with patch.object(runner,'production_plan',side_effect=AssertionError('Production metadata read')):
            p=subprocess.run([sys.executable,'-B','-m','ml.final_v1.local_training_execution','rehearsal'],
                             input='\n'.join(ANSWERS)+'\n',capture_output=True,text=True,timeout=30)
            self.assertEqual(p.returncode,1);self.assertIn('interactive Windows Terminal',p.stderr)
            with self.assertRaises(ContractError):runner.local.local._interactive_console()

    def test_cold_m_canonical_class_token_and_synthetic_execution(self):
        code="import sys,json,os;from types import SimpleNamespace;from ml.final_v1 import final_training_runner as runner;from ml.final_v1.test_final_training_runner import training_fixture,StubBackend\n"
        code+="local=SimpleNamespace(REHEARSAL_RUN='final_v1_rehearsal_001',REHEARSAL_CELL='random_forest__extended__1')\nANSWERS="+repr(ANSWERS)+"\n"
        code+='\n'.join(inspect.getsource(f) for f in (execute,cp_path,cold_probe))+'\ncold_probe()'
        p=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,timeout=90)
        self.assertEqual(p.returncode,0,p.stderr);b=json.loads(p.stdout)
        for key in ('cold','canonical','class_identity','token_identity','session_identity','pid','cleaned'):self.assertTrue(b[key],key)
        self.assertFalse(b['production_main_entered']);self.assertEqual(b['counts'],{'PENDING':35,'SUCCESS':1})

    def test_caller_dictionary_wrong_type_and_synthetic_production_denied(self):
        with approved() as (t,s,_,files),patch.object(runner,'prepared_input',side_effect=AssertionError('Value I/O')):
            for session in ({'approval':True},object(),s):
                with self.assertRaises(ContractError):runner.execute_production(t.plan,local.REHEARSAL_RUN,operator_session=session)
            with self.assertRaises(ContractError):local.LocalTrainingSession()
            self.assertFalse(cp_path(t).exists())

    def test_wrong_token_pid_and_subclass_denied(self):
        with approved() as (t,s,_,files):
            claim=json.loads(s._raw);dest=claim['claims'][0]['checkpoint_destination']
            for field,bad in (('_token',object()),('_pid',os.getpid()+1),('_closed',True)):
                old=getattr(s,field);setattr(s,field,bad)
                with self.assertRaises(ContractError):s.authorize(t.root,t.plan,local.REHEARSAL_RUN,local.OPERATIONS[1],dest,only=local.REHEARSAL_CELL)
                setattr(s,field,old)
            class Forged(local.LocalTrainingSession):pass
            forged=object.__new__(Forged);forged.__dict__.update(s.__dict__)
            with self.assertRaises(ContractError):execute(t,forged)

    def test_wrong_operation_destination_horizon_and_plan_denied(self):
        with approved() as (t,s,_,files):
            c=json.loads(s._raw)['claims'][0];task=c['task']
            for op in ('TEST_READ','VALIDATION_EVALUATION','FINAL_PREPROCESSING_FIT','MODEL_FIT','approval=true'):
                with self.assertRaises(ContractError):s.authorize(t.root,t.plan,local.REHEARSAL_RUN,op,c['model_destination'],task=task,only=local.REHEARSAL_CELL)
            for dest in ('ml/data/splits/test/2025','../escape',c['model_destination']+'wrong'):
                with self.assertRaises(ContractError):s.authorize(t.root,t.plan,local.REHEARSAL_RUN,local.OPERATIONS[0],dest,task=task,only=local.REHEARSAL_CELL)
            changed=dict(task,horizon=6)
            with self.assertRaises(ContractError):s.authorize(t.root,t.plan,local.REHEARSAL_RUN,local.OPERATIONS[0],c['model_destination'],task=changed,only=local.REHEARSAL_CELL)
            for field in ('cohort_sha256','preprocessing_sha256'):
                b=t.plan.body;b['tasks'][0][field]='0'*64
                with self.assertRaises(ContractError):s.authorize(t.root,runner.TrainingPlan(canonical_json(b).encode()),local.REHEARSAL_RUN,local.OPERATIONS[0],c['model_destination'],task=task,only=local.REHEARSAL_CELL)

    def test_cannot_expand_one_cell_run_or_change_run_id(self):
        with approved() as (t,s,_,files):
            for kwargs in (dict(only=None),dict(only='random_forest__extended__6'),dict(only=local.REHEARSAL_CELL,max_tasks=36)):
                with self.assertRaises(ContractError):s.execute(t.root,t.plan,local.REHEARSAL_RUN,backend=StubBackend(),**kwargs)
            with self.assertRaises(ContractError):s.execute(t.root,t.plan,'wrong',only=local.REHEARSAL_CELL,backend=StubBackend())
            self.assertFalse(cp_path(t).exists())

    def test_guard_denies_before_value_io_and_checkpoint_creation(self):
        with approved() as (t,s,_,files):
            s._token=object()
            with patch.object(runner,'prepared_input',side_effect=AssertionError('Values read')):
                with self.assertRaises(ContractError):execute(t,s)
            self.assertFalse(cp_path(t).exists())

    def test_session_and_durable_checkpoint_prevent_replay(self):
        with approved() as (t,s,_,files):
            execute(t,s);before=cp_path(t).read_bytes()
            with self.assertRaises(ContractError):execute(t,s)
            with self.assertRaises(ContractError):local._confirm_fixture(t,ANSWERS)
            with self.assertRaises(ContractError):local._confirm_fixture(t,ANSWERS,resume=True)
            self.assertEqual(before,cp_path(t).read_bytes())
            code="from ml.final_v1.final_training_runner import checkpoint_status;from pathlib import Path;import json;print(json.dumps(checkpoint_status(Path("+repr(str(cp_path(t)))+"))['counts']))"
            p=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,timeout=30)
            self.assertEqual(p.returncode,0,p.stderr);self.assertEqual(json.loads(p.stdout),{'PENDING':35,'SUCCESS':1})

    def test_failed_is_terminal_and_preserves_evidence(self):
        with approved() as (t,s,_,files):
            with self.assertRaises(RuntimeError):execute(t,s,backend=StubBackend(fail=True))
            status=runner.checkpoint_status(cp_path(t));self.assertEqual(status['counts'],{'PENDING':35,'FAILED':1})
            r=next(r for r in status['records'] if r['status']=='FAILED');self.assertTrue((cp_path(t).parent/'evidence'/r['attempt']/'task.json').is_file())
            with self.assertRaises(ContractError):local._confirm_fixture(t,ANSWERS,resume=True)

    def test_crash_before_fit_is_interrupted_without_retry(self):
        with approved() as (t,s,_,files):
            def crash(point,path):
                if point=='before_fit':raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):execute(t,s,inject=crash)
            status=runner.checkpoint_status(cp_path(t));self.assertEqual(status['counts'],{'PENDING':35,'INTERRUPTED':1})
            self.assertTrue(s._closed)

    def test_crash_after_publication_preserves_orphan(self):
        with approved() as (t,s,_,files):
            def crash(point,path):
                if point=='after_publish_before_commit':raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):execute(t,s,inject=crash)
            status=runner.checkpoint_status(cp_path(t));r=next(r for r in status['records'] if r['status']=='INTERRUPTED')
            p=json.loads(r['payload']);self.assertTrue(p['details']['orphan_output'])
            dest=runner._model_path(cp_path(t).parent,json.loads(r['task']));before=runner.verify_artifact(dest,json.loads(r['task']))
            with self.assertRaises(ContractError):local._confirm_fixture(t,ANSWERS)
            self.assertEqual(before,runner.verify_artifact(dest,json.loads(r['task'])))

    def test_confirmation_checksum_and_rehashed_scope_tampering_denied(self):
        with approved() as (t,s,_,files):
            execute(t,s)
            with closing(sqlite3.connect(cp_path(t))) as db:
                raw=db.execute("SELECT value FROM meta WHERE key='local_confirmations'").fetchone()[0]
                history=json.loads(raw);history[0]['evidence']['scope']['operations'].append('TEST_READ')
                e=history[0];e['evidence']['scope_sha256']=digest(e['evidence']['scope'])
                e['sha256']=digest(dict(previous_sha256=e['previous_sha256'],evidence=e['evidence']))
                db.execute("UPDATE meta SET value=? WHERE key='local_confirmations'",(canonical_json(history),))
                db.commit()
            with self.assertRaises(ContractError):runner.checkpoint_status(cp_path(t))

    def test_concurrent_sessions_only_one_fits(self):
        with approved() as (t,s,_,files):
            other=local._confirm_fixture(t,ANSWERS);started=threading.Event();release=threading.Event()
            class Blocking(StubBackend):
                def run(self,job,task):
                    started.set();require_released=release.wait(30)
                    if not require_released:raise RuntimeError('Synthetic concurrency timeout')
                    super().run(job,task)
            first=Blocking();second=StubBackend()
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(execute,t,s,backend=first)
                try:
                    self.assertTrue(started.wait(30))
                    with self.assertRaises((ContractError,runner.cv.CheckpointError)):execute(t,other,backend=second)
                finally:release.set()
                self.assertEqual(future.result(timeout=30)['counts'],{'PENDING':35,'SUCCESS':1})
            self.assertEqual(len(first.calls),1);self.assertEqual(second.calls,[])

    def test_plan_does_not_prompt_write_or_transition_to_execute(self):
        with training_fixture() as (t,_,files):
            claim=local._availability(t.root,t.plan,local.REHEARSAL_RUN,only=local.REHEARSAL_CELL)
            self.assertFalse(cp_path(t).parent.exists());self.assertEqual(claim['max_tasks'],1)
            self.assertEqual(claim['resources'],runner.protocol()['resources'])
        p=subprocess.run([sys.executable,'-B','-m','ml.final_v1.local_training_execution','rehearsal','--yes'],capture_output=True,text=True,timeout=30)
        self.assertEqual(p.returncode,2);self.assertIn('unrecognized arguments',p.stderr)

    def test_full_scope_checkpoint_resume_continues_pending_without_retry(self):
        with training_fixture() as (t,_,files):
            answers=('APPROVE FINAL TRAINING '+runner.RUN,'FIT 36 FROZEN FINAL MODELS ONLY')
            session=local._confirm_fixture(t,answers,only=None,training_id=runner.RUN)
            self.assertEqual(len(json.loads(session._raw)['claims']),36)
            bad=StubBackend(fail=True)
            with self.assertRaises(RuntimeError):session.execute(t.root,t.plan,runner.RUN,backend=bad)
            second=local._confirm_fixture(t,('APPROVE FINAL TRAINING '+runner.RUN,'FIT NEXT 35 PENDING FROZEN FINAL MODELS ONLY'),
                                          only=None,training_id=runner.RUN,resume=True)
            backend=StubBackend();result=second.execute(t.root,t.plan,runner.RUN,backend=backend,resume=True)
            self.assertEqual(result['counts'],{'FAILED':1,'SUCCESS':35})
            self.assertNotIn(bad.calls[0],backend.calls)
            status=runner.checkpoint_status(t.root/f'ml/models/final_runs/{runner.RUN}/checkpoint.sqlite3')
            self.assertEqual(len(status['local_confirmations']),2)

    def test_official_one_fit_then_resume_one_pending_keeps_shared_36_cell_checkpoint(self):
        with training_fixture() as (t,_,files):
            run_id=local.OFFICIAL_TRAIN_RUN
            first_answers=('APPROVE FINAL TRAINING '+run_id,'FIT 1 FROZEN FINAL MODELS ONLY')
            first=local._confirm_fixture(t,first_answers,only=None,training_id=run_id,max_new_fits=1)
            first_backend=StubBackend()
            first_result=first.execute(t.root,t.plan,run_id,only=None,max_tasks=1,backend=first_backend)
            path=t.root/f'ml/models/final_runs/{run_id}/checkpoint.sqlite3'
            status=runner.checkpoint_status(path)
            self.assertEqual(status['counts'],{'PENDING':35,'SUCCESS':1})
            self.assertEqual(len(status['records']),36)
            success=next(r for r in status['records'] if r['status']=='SUCCESS')
            first_id=success['id']
            second=local._confirm_fixture(t,('APPROVE FINAL TRAINING '+run_id,
                'FIT NEXT 1 PENDING FROZEN FINAL MODELS ONLY'),only=None,training_id=run_id,resume=True,max_new_fits=1)
            next_backend=StubBackend()
            second.execute(t.root,t.plan,run_id,only=None,resume=True,max_tasks=1,backend=next_backend)
            after=runner.checkpoint_status(path)
            self.assertEqual(after['counts'],{'PENDING':34,'SUCCESS':2})
            self.assertNotIn(first_id,next_backend.calls)
            self.assertEqual(len(after['local_confirmations']),2)


class FrozenRFLocalTests(unittest.TestCase):
    def test_actual_synthetic_rf_operator_path_save_load_resources(self):
        with approved() as (t,s,_,files):
            try:
                result=execute(t,s,backend=runner.DockerBackend())
                self.assertEqual(result['counts'],{'PENDING':35,'SUCCESS':1})
                status=runner.checkpoint_status(cp_path(t));row=next(r for r in status['records'] if r['status']=='SUCCESS')
                task=json.loads(row['task']);path=runner._model_path(cp_path(t).parent,task)
                m=json.loads((path/'metadata.json').read_bytes());self.assertEqual(m['roundtrip'],'PASS')
                self.assertEqual(m['task']['spec'],task['spec']);self.assertTrue(m['fixture_only'])
                info=json.loads((cp_path(t).parent/'evidence'/row['attempt']/'container.json').read_bytes())
                self.assertEqual(info['HostConfig']['Memory'],2*1024**3)
                self.assertEqual(info['HostConfig']['MemorySwap'],2*1024**3)
                self.assertEqual(info['HostConfig']['NanoCpus'],2*10**9)
                self.assertEqual(info['HostConfig']['NetworkMode'],'none')
            finally:
                if cp_path(t).exists():
                    for job in (cp_path(t).parent/'evidence').iterdir():
                        runner.cv.Docker().call('rm','-f','tlcn-final-'+job.name,check=False)


if __name__=='__main__':unittest.main()
