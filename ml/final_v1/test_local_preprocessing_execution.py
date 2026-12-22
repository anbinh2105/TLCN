"""Owned synthetic Parquet/SQLite only; real CLI execute is never confirmed."""
from contextlib import contextmanager, closing
from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import sqlite3
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

import numpy as np

from ml.final_v1 import final_preprocessing_runner as runner
from ml.final_v1.policy import ContractError, canonical_json, digest
from ml.final_v1.test_final_preprocessing_runner import fixture, artifacts, rehash_bundle, RUN

CANONICAL='ml.final_v1.local_preprocessing_execution'
ANSWERS=('APPROVE PREPROCESSING '+RUN,'FIT 9 FINAL STATES ONLY')


def local():
    return importlib.import_module(CANONICAL)


@contextmanager
def approved():
    with fixture() as (r,files):
        s=local()._confirm_fixture(r,ANSWERS)
        yield r,files,s


def fit(r,s,f='minimal',h=1,**kwargs):
    return runner.execute_local_preprocessing(r.root,feature_set=f,horizon=h,operator_session=s,**kwargs)


def read_audit(path):
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,isolation_level=None)) as db:
        db.row_factory=sqlite3.Row;db.execute('PRAGMA query_only=ON');db.execute('BEGIN')
        return dict(metadata=json.loads(db.execute('SELECT body FROM metadata').fetchone()[0]),
                    operations=[dict(r) for r in db.execute('SELECT * FROM operations ORDER BY feature_set,horizon')],
                    events=[dict(r) for r in db.execute('SELECT * FROM events ORDER BY seq')],
                    integrity=db.execute('PRAGMA integrity_check').fetchone()[0])


def cold_probe():
    """Actual CPython -m loader; trace stops before ANY production main body."""
    import runpy, json, os, sys
    from importlib import import_module
    from ml.final_v1.test_final_preprocessing_runner import fixture as fixture_factory, RUN as fixture_run
    from ml.final_v1.final_preprocessing_runner import execute_local_preprocessing
    module_name=CANONICAL
    answers=('APPROVE PREPROCESSING '+fixture_run,'FIT 9 FINAL STATES ONLY')
    captured={}
    class StopBeforeMain(BaseException):pass
    def trace(frame,event,arg):
        if event=='call' and frame.f_code.co_name=='main' and frame.f_code.co_filename.endswith('local_preprocessing_execution.py'):
            captured.update(frame.f_globals);raise StopBeforeMain()
        return trace
    cold=module_name not in sys.modules
    sys.argv=[module_name,'--help']
    try:
        sys.settrace(trace);runpy._run_module_as_main(module_name,alter_argv=True)
        raise AssertionError('No CLI main selected')
    except StopBeforeMain:pass
    finally:sys.settrace(None)
    l=import_module(module_name)
    result=dict(cold=cold,module=captured['__name__'],class_identity=captured['LocalPreprocessingSession'] is l.LocalPreprocessingSession,
                token_identity=captured['_TOKEN'] is l._TOKEN,production_main_entered=False)
    with fixture_factory() as (r,_):
        s=captured['_confirm_fixture'](r,answers)
        result.update(session_identity=type(s) is l.LocalPreprocessingSession,token=s._token is l._TOKEN,pid=s._pid==os.getpid())
        receipt=execute_local_preprocessing(r.root,feature_set='minimal',horizon=1,operator_session=s)
        result.update(status=receipt.status,fixture_only=receipt.fixture_only,consumed=s.status()[('minimal',1)]['state'])
    result['cleaned']=not r.root.exists()
    print(json.dumps(result))


class LocalPreprocessingTests(unittest.TestCase):
    def test_nine_exact_fits_readback_and_both_algorithm_views(self):
        with approved() as (r,files,s):
            source_before=dict(files.data)
            cohorts_before={h:artifacts(r,h) for h in (1,3,6)}
            calls=[];original=runner.prep.MedianScalerPreprocessor.fit
            def capture(engine,frame):
                calls.append((engine.feature_names,len(frame),set(frame.split)))
                return original(engine,frame)
            with patch.object(runner.prep.MedianScalerPreprocessor,'fit',capture):
                for f,h in runner.COMBINATIONS:
                    receipt=fit(r,s,f,h);path=Path(receipt.destination)
                    meta=json.loads((path/runner.META_NAME).read_bytes());raw=(path/runner.STATE_NAME).read_bytes()
                    context=runner.FitContext(canonical_json(meta['context']).encode())
                    state=runner.load_state_bytes(raw,context=context,expected_sha256=meta['state_sha256'])
                    table,_=r.prepare(f,h)
                    x=state.transform(table,r.config,model='xgboost').frame
                    rf=state.transform(table,r.config,model='random_forest').frame
                    self.assertTrue(x.equals(rf))
                    svr=state.transform(table,r.config,model='svr').frame
                    mlp=state.transform(table,r.config,model='mlp').frame
                    self.assertTrue(svr.equals(mlp))
                    self.assertTrue(x[runner.prep.SAMPLE_COLUMNS].equals(svr[runner.prep.SAMPLE_COLUMNS]))
                    self.assertEqual(meta['fit_rows'],12-h)
                    self.assertFalse(meta['approved_for_final_training'])
                    self.assertEqual(receipt.status,'PUBLISHED_UNCOMMITTED');self.assertTrue(receipt.fixture_only)
            self.assertEqual(len(calls),9)
            self.assertTrue(all(split=={'train'} for _,_,split in calls))
            self.assertEqual({r['state'] for r in s.status().values()},{'CONSUMED'})
            audit=read_audit(s._path);self.assertEqual(audit['integrity'],'ok');self.assertEqual(len(audit['events']),27)
            self.assertEqual(source_before,files.data)
            self.assertEqual(cohorts_before,{h:artifacts(r,h) for h in (1,3,6)})
            self.assertFalse((r.root/f'ml/models/final_runs/{RUN}/checkpoint.sqlite3').exists())

    def test_preflight_projects_metadata_only_and_creates_nothing(self):
        with fixture() as (r,_):
            before={p.relative_to(r.root) for p in r.root.rglob('*')};seen=[]
            original=runner.pq.ParquetFile.read
            def projection(obj,*args,**kwargs):
                columns=kwargs.get('columns');self.assertEqual(columns,list(runner.io.metadata.METADATA_COLUMNS))
                seen.append(tuple(columns));return original(obj,*args,**kwargs)
            with patch.object(runner.pq.ParquetFile,'read',projection),patch.object(runner,'_fit',side_effect=AssertionError('Preflight fit')):
                a=local()._preflight(r.root,RUN,r.config,owner=r.owner)
                b=local()._preflight(r.root,RUN,r.config,owner=r.owner)
            self.assertEqual(a.scope_raw,b.scope_raw);self.assertEqual(len(a.scope['claims']),9)
            self.assertTrue(seen)
            self.assertEqual(before,{p.relative_to(r.root) for p in r.root.rglob('*')})

    def test_scope_binds_nine_states_sources_config_destinations(self):
        with approved() as (r,_,s):
            audit=read_audit(s._path);scope=audit['metadata']['scope']
            self.assertEqual(scope['operation'],'FINAL_PREPROCESSING_FIT')
            self.assertEqual(scope['implementation'],local().local.implementation())
            self.assertEqual(scope['historical'],dict(local().HISTORICAL_ITEMS))
            self.assertEqual(scope['config_sha256'],r.config.sha256)
            self.assertEqual(audit['metadata']['confirmations'],list(ANSWERS))
            self.assertEqual(len(audit['operations']),9);self.assertEqual(len(audit['events']),9)
            for f,h in runner.COMBINATIONS:
                c=s.claim(f,h)
                self.assertEqual(c['destination'],local().destination(RUN,f,h))
                self.assertEqual(c['ordered_features'],list(r.config.names(f,h)))
                self.assertEqual(c['artifact_names'],[runner.STATE_NAME,runner.META_NAME])
                self.assertIsNone(c['artifact_sha256'])

    def test_missing_or_wrong_confirmations_write_no_ledger(self):
        with fixture() as (r,_):
            for answers in ((),('yes',),(ANSWERS[0],),(ANSWERS[0],'yes'),('APPROVE PREPROCESSING wrong',ANSWERS[1])):
                with self.subTest(answers=answers),self.assertRaises(ContractError):local()._confirm_fixture(r,answers)
            self.assertFalse((r.root/f'ml/models/final_preprocessing_approvals/{RUN}').exists())

    def test_public_constructor_and_wrong_classes_never_authorize(self):
        with self.assertRaises(ContractError):local().LocalPreprocessingSession(approved=True)
        for value in (None,True,{'approval':True},object()):
            with patch.object(runner,'_read_bundle',side_effect=AssertionError('Values I/O')):
                with self.assertRaisesRegex(ContractError,'Interactive local preprocessing session'):
                    runner.execute_local_preprocessing(runner.ROOT,feature_set='minimal',horizon=1,operator_session=value)

    def test_forged_token_foreign_pid_and_wrong_run_fail_before_values(self):
        with approved() as (r,_,s):
            for attr,bad in (('_token',object()),('_pid',-1),('final_run_id','other_run')):
                old=getattr(s,attr);setattr(s,attr,bad)
                try:
                    with patch.object(runner,'_read_bundle',side_effect=AssertionError('Values I/O')):
                        with self.assertRaises(ContractError):fit(r,s)
                finally:setattr(s,attr,old)
            self.assertEqual({r['state'] for r in s.status().values()},{'RESERVED'})

    def test_production_factory_requires_console_before_context(self):
        with fixture() as (r,_):
            report=local()._preflight(r.root,RUN,r.config,owner=r.owner)
            with patch.object(local(),'production_preflight',side_effect=AssertionError('Production context entered')):
                with self.assertRaises(ContractError):local().LocalPreprocessingSession._create(r.root,report,r.config)

    def test_wrong_feature_or_horizon_fail_before_values(self):
        with approved() as (r,_,s):
            for f,h in (('unknown',1),('minimal',2),('minimal',True),('extended',0)):
                with patch.object(runner,'_read_bundle',side_effect=AssertionError('Values I/O')):
                    with self.assertRaises(ContractError):fit(r,s,f,h)

    def test_wrong_operation_or_destination_never_escalates(self):
        with approved() as (r,_,s):
            s.begin(r.root,'minimal',1)
            dest=local().destination(RUN,'minimal',1)
            for op in ('FINAL_MODEL_FIT','VALIDATION_EVALUATION','FINAL_CHECKPOINT_MUTATION','TEST_READ','FINAL_COHORT_MATERIALIZE','RECOVERY','unknown'):
                with self.subTest(operation=op),self.assertRaises(ContractError):s.authorize(r.root,op,'minimal',1,dest)
            for dest in ('ml/models/cv_runs','ml/data/splits/test',local().destination(RUN,'core',1)):
                with self.assertRaises(ContractError):s.authorize(r.root,local().OPERATION,'minimal',1,dest)

    def test_wrong_source_content_checksum_before_fit(self):
        with approved() as (r,_,s):
            path=r.root/f'ml/models/final_runs/{RUN}/cohorts/horizon_1h/content.parquet'
            path.write_bytes(path.read_bytes()+b'tampered synthetic')
            with patch.object(runner,'_fit',side_effect=AssertionError('Unauthenticated fit')):
                with self.assertRaises(ContractError):fit(r,s)
            self.assertEqual({r['state'] for r in s.status().values()},{'RECOVERY_REQUIRED'})

    def test_rehashed_wrong_membership_blocked_before_fit(self):
        with approved() as (r,_,s):
            path=r.root/f'ml/models/final_runs/{RUN}/cohorts/horizon_1h/{runner.io.MANIFEST_NAME}'
            m=json.loads(path.read_bytes());m['retained_membership_sha256']='0'*64;m.pop('manifest_sha256');m['manifest_sha256']=digest(m)
            path.write_bytes(canonical_json(m).encode())
            with patch.object(runner,'_fit',side_effect=AssertionError('Wrong membership fit')):
                with self.assertRaises(ContractError):fit(r,s)

    def test_rehashed_boundary_tamper_blocked_before_fit(self):
        with approved() as (r,_,s):
            a=artifacts(r);b=json.loads(a['boundary_evidence.json']);b['cutoff']='2024-01-01T00:00:00'
            a['boundary_evidence.json']=canonical_json(b).encode();rehash_bundle(a)
            parent=r.root/f'ml/models/final_runs/{RUN}/cohorts/horizon_1h'
            for n,raw in a.items():(parent/n).write_bytes(raw)
            with patch.object(runner,'_fit',side_effect=AssertionError('Boundary bypass')):
                with self.assertRaises(ContractError):fit(r,s)

    def test_wrong_protocol_and_scope_cannot_be_rehashed_into_approval(self):
        with fixture() as (r,_):
            report=local()._preflight(r.root,RUN,r.config,owner=r.owner)
            for field in ('config_sha256','policy_sha256','feature_manifest_sha256'):
                body=report.scope;body[field]='0'*64
                bad=local().PreprocessingPreflight(canonical_json(body).encode())
                with self.assertRaises(ContractError):local().LocalPreprocessingSession._create(r.root,bad,r.config,owner=r.owner)
            with self.assertRaises(ContractError):local()._preflight(r.root,RUN,replace(r.config,protocol_sha256='0'*64),owner=r.owner)

    def test_config_substitution_after_approval_denied_before_values(self):
        with approved() as (r,_,s):
            old=s._config;s._config=replace(old,features=tuple((f,tuple(reversed(v))) for f,v in old.features))
            try:
                with patch.object(runner,'_read_bundle',side_effect=AssertionError('Values I/O')):
                    with self.assertRaises(ContractError):fit(r,s)
            finally:s._config=old

    def test_consumed_approval_survives_restart_and_replay_is_denied(self):
        with approved() as (r,_,s):
            fit(r,s);before=s._path.read_bytes()
            code="import sqlite3,sys,json; d=sqlite3.connect(sys.argv[1]+'?mode=ro',uri=True); d.execute('PRAGMA query_only=ON'); print(json.dumps(d.execute(\"SELECT state FROM operations WHERE feature_set='minimal' AND horizon=1\").fetchone())); d.close()"
            child=subprocess.run([sys.executable,'-B','-c',code,s._path.as_uri()],capture_output=True,text=True,timeout=30)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(json.loads(child.stdout),['CONSUMED'])
            with patch.object(runner,'_fit',side_effect=AssertionError('Replay fit')):
                with self.assertRaises(ContractError):fit(r,s)
            with self.assertRaises(ContractError):local()._confirm_fixture(r,ANSWERS)
            self.assertEqual(s._path.read_bytes(),before)

    def test_duplicate_concurrent_requests_only_one_fit(self):
        with approved() as (r,_,s):
            def attempt():
                try:return fit(r,s).status
                except (ContractError,sqlite3.OperationalError):return 'REJECTED'
            with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(lambda _:attempt(),range(2)))
            self.assertEqual(sorted(results),['PUBLISHED_UNCOMMITTED','REJECTED'])
            self.assertEqual(s.status()[('minimal',1)]['state'],'CONSUMED')
            self.assertEqual(len(read_audit(s._path)['events']),11)

    def test_sqlite_process_contention_never_retries_or_resets(self):
        with approved() as (r,_,s):
            code="import sqlite3,sys; d=sqlite3.connect(sys.argv[1]+'?mode=rw',uri=True,isolation_level=None); d.execute('BEGIN IMMEDIATE'); print('LOCKED',flush=True); sys.stdin.readline(); d.execute('ROLLBACK'); d.close()"
            child=subprocess.Popen([sys.executable,'-B','-c',code,s._path.as_uri()],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(),'LOCKED')
                with patch.object(runner,'_read_bundle',side_effect=AssertionError('Values read despite ledger lock')):
                    with self.assertRaises(sqlite3.OperationalError):fit(r,s)
            finally:
                out,err=child.communicate('\n',timeout=30)
                self.assertEqual(child.returncode,0,err)
            self.assertEqual({row['state'] for row in s.status().values()},{'RESERVED'})

    def test_failures_before_after_fit_and_publication_preserve_evidence(self):
        for phase in ('before_values_io','before_fit','after_fit_before_publish','after_stage','before_publish','after_publish_before_checkpoint'):
            with self.subTest(phase=phase),approved() as (r,_,s):
                def inject(point,path):
                    if point==phase:raise RuntimeError('Synthetic interruption: '+phase)
                with self.assertRaises((RuntimeError,runner.io.publication.PublicationFailure)):fit(r,s,inject=inject)
                self.assertEqual({row['state'] for row in s.status().values()},{'RECOVERY_REQUIRED'})
                self.assertTrue(s._path.is_file())
                dest=r.root/local().destination(RUN,'minimal',1)
                self.assertEqual(dest.exists(),phase=='after_publish_before_checkpoint')
                if phase=='after_publish_before_checkpoint':self.assertTrue((dest/runner.STATE_NAME).exists())
                with self.assertRaises(ContractError):fit(r,s)
                with self.assertRaises(ContractError):local()._confirm_fixture(r,ANSWERS)

    def test_existing_artifact_is_not_refit_or_overwritten(self):
        with approved() as (r,_,s):
            _,receipt=r.fit('minimal',1)  # Synthetic competing publisher, never production.
            p=Path(receipt.destination);before={x.name:x.read_bytes() for x in p.iterdir()}
            with patch.object(runner,'_fit',side_effect=AssertionError('Overwrite refit')):
                with self.assertRaises(ContractError):fit(r,s)
            self.assertEqual(before,{x.name:x.read_bytes() for x in p.iterdir()})

    def test_hard_process_crash_preserves_reservation_and_orphan(self):
        for phase in ('before_fit','after_fit_before_publish','after_publish_before_checkpoint'):
            with self.subTest(phase=phase):
                code=("import os,json; from ml.final_v1.test_local_preprocessing_execution import approved,fit\n"
                    "with approved() as (r,files,s):\n"
                    " print(json.dumps(dict(root=str(r.root),audit=str(s._path))),flush=True)\n"
                    f" fit(r,s,inject=lambda point,path: os._exit(73) if point=={phase!r} else None)\n")
                child=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,timeout=90)
                self.assertEqual(child.returncode,73,child.stdout+'\n'+child.stderr)
                owned=json.loads(child.stdout);root=Path(owned['root']);path=Path(owned['audit'])
                # This exact child-created Temp fixture only. Never infer cleanup
                # ownership from an arbitrary path or a production run name.
                self.assertEqual(root.parent,Path(tempfile.gettempdir()).absolute())
                self.assertTrue(root.name.startswith('tlcn_cohort_publication_synthetic_'))
                self.assertEqual(root.resolve(strict=True),root)
                self.assertFalse(root.is_relative_to(runner.ROOT))
                self.assertTrue(path.is_relative_to(root))
                self.assertEqual(json.loads((root/'synthetic-owner.json').read_bytes())['scope'],runner.io.publication.SYNTHETIC)
                try:
                    before=path.read_bytes();audit=read_audit(path)
                    self.assertEqual(audit['integrity'],'ok')
                    self.assertEqual([e['state'] for e in audit['operations']].count('ACTIVE'),1)
                    self.assertEqual([e['state'] for e in audit['operations']].count('RESERVED'),8)
                    self.assertFalse(any(e['state']=='CONSUMED' for e in audit['operations']))
                    dest=root/local().destination(RUN,'minimal',1)
                    self.assertEqual(dest.exists(),phase=='after_publish_before_checkpoint')
                    with self.assertRaises(ContractError):local()._vacant(root,RUN)
                    self.assertEqual(before,path.read_bytes())
                finally:
                    # Validate the resolved deletion target and every descendant
                    # before recursive cleanup; preserve suspicious evidence.
                    self.assertEqual(root.resolve(strict=True),root)
                    self.assertTrue(all(not p.is_symlink() and not p.is_junction()
                        and p.resolve(strict=True).is_relative_to(root) for p in root.rglob('*')))
                    shutil.rmtree(root)
                    self.assertFalse(root.exists())

    def test_audit_tampering_is_fail_closed_before_values(self):
        with approved() as (r,_,s):
            with closing(sqlite3.connect(s._path)) as db:
                db.execute("UPDATE operations SET state='CONSUMED' WHERE feature_set='minimal' AND horizon=1");db.commit()
            with patch.object(runner,'_read_bundle',side_effect=AssertionError('Tampered audit values read')):
                with self.assertRaises(ContractError):fit(r,s)

    def test_preflight_cli_cannot_implicitly_create_session(self):
        with fixture() as (r,_):
            report=local()._preflight(r.root,RUN,r.config,owner=r.owner)
            with patch.object(local(),'production_preflight',return_value=(report,r.config)), \
                 patch.object(local().LocalPreprocessingSession,'_create',side_effect=AssertionError('Implicit approval')), \
                 patch('builtins.print'):
                self.assertEqual(local().main(['preflight','--final-run-id',local().RUN_ID]),0)

    def test_yes_flag_is_not_supported(self):
        with self.assertRaises(SystemExit) as e:local().main(['execute','--final-run-id',local().RUN_ID,'--yes'])
        self.assertEqual(e.exception.code,2)


class CanonicalCLIIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        child=subprocess.run([sys.executable,'-B','-m','ml.final_v1.test_local_preprocessing_execution','--probe'],capture_output=True,text=True,timeout=180)
        if child.returncode:raise AssertionError(child.stdout+'\n'+child.stderr)
        cls.result=json.loads(child.stdout)

    def test_cold_m_uses_canonical_class_and_token(self):
        p=self.result;self.assertTrue(p['cold']);self.assertEqual(p['module'],CANONICAL)
        self.assertTrue(p['class_identity']);self.assertTrue(p['token_identity']);self.assertFalse(p['production_main_entered'])

    def test_canonical_session_reaches_guard_and_synthetic_publication(self):
        p=self.result
        for key in ('session_identity','token','pid','fixture_only','cleaned'):self.assertTrue(p[key])
        self.assertEqual(p['status'],'PUBLISHED_UNCOMMITTED');self.assertEqual(p['consumed'],'CONSUMED')

    def test_actual_m_help_and_redirected_execute_never_reach_production(self):
        child=subprocess.run([sys.executable,'-B','-m',CANONICAL,'--help'],capture_output=True,text=True,timeout=30)
        self.assertEqual(child.returncode,0,child.stderr);self.assertIn('--final-run-id',child.stdout)
        child=subprocess.run([sys.executable,'-B','-m',CANONICAL,'execute','--final-run-id',local().RUN_ID],
                             input='\n'.join(('APPROVE PREPROCESSING '+local().RUN_ID,'FIT 9 FINAL STATES ONLY')),capture_output=True,text=True,timeout=30)
        self.assertEqual(child.returncode,1);self.assertIn('Actual interactive Windows Terminal required',child.stderr)


if __name__=='__main__':
    if sys.argv[1:]==['--probe']:cold_probe()
    else:unittest.main()
