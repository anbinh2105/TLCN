"""Sequential Final fits using frozen selections and existing estimator engines.

Plan/preflight/status never fit or create a run. Execution authorization uses
the existing verifier or exact live local-console session. Owned Temp
fixtures exercise the same scheduler, checkpoint, backend and publication code.
No Validation loader, preprocessing fit, tuning, model substitution or retry.
"""
import argparse
from contextlib import contextmanager,ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
import warnings

import numpy as np

from . import final_preprocessing_runner as prep
from . import final_run_contract as contracts
from . import local_preprocessing_execution as local
from . import approval_provisioning as approval
from .policy import ContractError, HISTORICAL_ITEMS, EXPERIMENT, canonical_json, digest

class _LazyModule:
    """Keep planning module import inert; engines load only at explicit use."""
    def __init__(self,name):self.name=name
    def __getattr__(self,name):return getattr(importlib.import_module(self.name),name)


trainer=_LazyModule('train_models')
cv=_LazyModule('cv_runner')

ROOT=prep.ROOT
RUN='final_v1_cohorts_002'
G5_LEDGER_SHA='f59065bc5aee8ed9750ce835597286cc41acf6543d7a02bd0bdbfaae56656815'
SELECTION_MAP_SHA='032068e3bccbc52279f6f44e1617df915ff3bad68c9581230ed85c860472d737'
STATE_SHAS={
 ('minimal',1):'a8e7e073cb6445c06c099590d22ed441d779156c601c78f2bc92a4d9fc11b6a8',
 ('minimal',3):'c6ca2ea9c5b28592e742d751c7d8b9bed99df92162016cab2f8f48badfbbe448',
 ('minimal',6):'b5c63bb3d4265c59f86a58043b244d83e36dcd98b92dde4e3d7ec0f7dc5df460',
 ('core',1):'79dba3eb482a2539a873894555110bb81e6b8a43088c8ac6a3c7dc8c16e738d1',
 ('core',3):'394b4924621f30021cf4179c564458f668c4ab165356303753a1dcfc171b2b44',
 ('core',6):'50a0de14c832e16bc1fdf50dca55fd016672a7ea11f2e5fc99c5a51bb7a4c4f6',
 ('extended',1):'aee0d428ff322433f07005761faec1f52c20f4ad4ce04c6ab9eaeb21b6819946',
 ('extended',3):'50fb4a4e287827b645ce6fef737b0c0c35691d548349891c8a6f6bfa208ad31a',
 ('extended',6):'f4a48c974ff284342bcd4dd5f28854f5150a5a79d37b9e65c3d0a45ec8c39e86',
}


def require(value,message):
    if not value:raise ContractError(message)


def utc():return datetime.now(timezone.utc).isoformat()


def read(path):
    with prep.io.metadata._readonly_file(Path(path).absolute(),lambda:None) as f:return f.read()


def write(path,raw):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_BINARY',0),0o600)
    with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())


def protocol():
    p=trainer.load_tabular_protocol(ROOT)
    require(prep.sha(read(ROOT/'ml/config/tabular_protocol.yaml'))==prep.PROTOCOL_SHA,'Frozen protocol changed')
    return p


def config():
    return prep.FrozenPreprocessing.from_bytes(read(ROOT/'ml/reports/feature_selection/selected_features.yaml'),
                                              read(ROOT/'ml/config/tabular_protocol.yaml'))


@dataclass(frozen=True)
class TrainingPlan:
    raw: bytes

    @property
    def body(self):return contracts.decode(self.raw)
    @property
    def sha256(self):return prep.sha(self.raw)

    def validate(self):
        b=self.body;p=protocol();cfg=config()
        require(b['schema']=='tlcn.final_training_plan' and b['version']==1 and b['experiment_id']==EXPERIMENT,'Wrong training plan schema')
        require(b['historical']==dict(HISTORICAL_ITEMS) and b['resources']==p['resources'],'Historical/resource contract changed')
        require(b['implementation']==local.local.implementation(),'Final implementation changed')
        tasks=b['tasks'];expected={(a,f,h) for a in trainer.ALGORITHMS for f,h in prep.COMBINATIONS}
        require(len(tasks)==36 and {(t['algorithm'],t['feature_set'],t['horizon']) for t in tasks}==expected,'Exactly 36 distinct frozen cells required')
        require(len({t['id'] for t in tasks})==36,'Duplicate final task')
        for f,h in prep.COMBINATIONS:
            s=b['states'][f+'/'+str(h)];c=s['context']
            require(c['feature_set']==f and c['horizon']==h and c['feature_names']==list(cfg.names(f,h))
                    and c['config_sha256']==cfg.sha256 and c['fit_split']=='train','Wrong state mapping/config')
        for t in tasks:
            spec=trainer.protocol_spec(p,t['algorithm'],t['candidate_id'],t['feature_set'],t['horizon'])
            require(t['spec']==json.loads(canonical_json(spec.__dict__)),'Frozen candidate hyperparameters/seed changed')
            require(t['id']==t['algorithm']+'__'+t['feature_set']+'__'+str(t['horizon']),'Wrong cell identity')
            s=b['states'][t['feature_set']+'/'+str(t['horizon'])]
            require(t['preprocessing_sha256']==s['sha256'] and t['cohort_sha256']==s['context']['cohort_content_sha256'],'Wrong preprocessing mapping')
        if b['fixture_only']:
            require(b['final_run_id'].startswith('synthetic_') and b['selection_reference']!=dict(HISTORICAL_ITEMS)['frozen_selection_sha256'],'Synthetic plan cannot impersonate production')
        else:
            require(b['final_run_id']==RUN and b['selection_reference']==dict(HISTORICAL_ITEMS)['frozen_selection_sha256'],'Wrong Final run/frozen selections')
            require(digest(sorted([[t['algorithm'],t['feature_set'],t['horizon'],t['candidate_id']] for t in tasks]))==SELECTION_MAP_SHA,
                    'Selections differ from authenticated frozen cell roster')
            require(b['preprocessing_audit_sha256']==G5_LEDGER_SHA,'G5 audit binding mismatch')
            require(all(b['states'][f+'/'+str(h)]['sha256']==sha for (f,h),sha in STATE_SHAS.items()),'Audited state identity changed')
        require(set(b['states'])=={f+'/'+str(h) for f,h in prep.COMBINATIONS},'Exactly nine preprocessing states required')
        return b


def _build_plan(root,run_id,selections,*,owner=None,selection_reference=None):
    cfg=config();states={};p=protocol()
    for f,h in prep.COMBINATIONS:
        directory=root/f'ml/models/final_runs/{run_id}/preprocessing/{f}/horizon_{h}h'
        raw=read(directory/prep.STATE_NAME);meta_raw=read(directory/prep.META_NAME);m=contracts.decode(meta_raw)
        body=m.copy();checksum=body.pop('manifest_sha256')
        require(checksum==digest(body) and m['state_sha256']==prep.sha(raw) and m['readback']=='PASS','Invalid saved preprocessing manifest/state')
        context=prep.FitContext(canonical_json(m['context']).encode())
        state=prep.load_state_bytes(raw,context=context,expected_sha256=m['state_sha256']);state.validate()
        c=context.payload
        require(c['final_run_id']==run_id and c['feature_set']==f and c['horizon']==h
                and c['feature_names']==list(cfg.names(f,h)) and c['config_sha256']==cfg.sha256,'Wrong state/config identity')
        require(m['fixture_only'] is (owner is not None) and c['fit_split']=='train','Wrong state scope')
        if owner is None:
            require(m['state_sha256']==STATE_SHAS[(f,h)] and c['cohort_content_sha256']==prep.G4_CONTENT[h],'G4/G5 reference mismatch')
        else:owner._owned()
        states[f+'/'+str(h)]=dict(sha256=m['state_sha256'],manifest_file_sha256=prep.sha(meta_raw),context=c,
                                   transformed_feature_order=state.validate()['transformed_feature_order'])
    require(len(selections)==36,'Missing frozen selection evidence')
    tasks=[]
    for a,f,h,candidate,evidence in selections:
        spec=trainer.protocol_spec(p,a,candidate,f,h)
        s=states[f+'/'+str(h)]
        tasks.append(dict(id=a+'__'+f+'__'+str(h),algorithm=a,feature_set=f,horizon=h,candidate_id=candidate,
            spec=spec.__dict__,selection_evidence=evidence,preprocessing_sha256=s['sha256'],cohort_sha256=s['context']['cohort_content_sha256']))
    plan=TrainingPlan(canonical_json(dict(schema='tlcn.final_training_plan',version=1,experiment_id=EXPERIMENT,
        final_run_id=run_id,fixture_only=owner is not None,selection_reference=selection_reference,
        preprocessing_audit_sha256=G5_LEDGER_SHA if owner is None else None,historical=dict(HISTORICAL_ITEMS),
        implementation=local.local.implementation(),resources=p['resources'],states=states,tasks=tasks)).encode())
    plan.validate();return plan


def production_plan():
    """Authenticated immutable CV checkpoint, existing selections; metadata only."""
    sys.path.insert(0,str(ROOT/'ml/src/cv_comparison'))
    from compare_cv_models import open_checkpoint
    selected=[]
    with open_checkpoint('tabular_cv_v1') as (s,p):
        require(cv.file_sha(s.path/'checkpoint.sqlite3')==dict(HISTORICAL_ITEMS)['cv_checkpoint_sha256'],'CV checkpoint changed')
        attempts={r['task_id']:r for r in s.attempts()}
        for f,h in prep.COMBINATIONS:
            for a in trainer.ALGORITHMS:
                selection=cv.select_cell(s,p,a,f,h)
                require(selection['status']=='selected','Frozen selection ineligible')
                candidate=selection['selection']['candidate_id']
                folds=[attempts[f'{EXPERIMENT}__{a}__{f}__{h}__{candidate}__{fold}'] for fold in ('fold_1','fold_2')]
                selected.append((a,f,h,candidate,[dict(task_id=r['task_id'],attempt_id=r['id'],payload_sha256=r['payload_sha']) for r in folds]))
    require(prep.sha(read(ROOT/f'ml/models/final_preprocessing_approvals/{RUN}/operator_audit.sqlite3'))==G5_LEDGER_SHA,'G5 approval audit changed')
    cfg=config()
    for h in (1,3,6):local._inspect_cohort(ROOT,RUN,h,cfg,None) # projected metadata only
    return _build_plan(ROOT,RUN,selected,selection_reference=dict(HISTORICAL_ITEMS)['frozen_selection_sha256'])


def prepared_input(root,plan,task,*,owner=None):
    """Called only after execution guard; no preprocessing fit or Validation I/O."""
    b=plan.validate();cfg=config();f,h=task['feature_set'],task['horizon']
    require(task in b['tasks'],'Task not in frozen plan')
    if owner is not None:
        owner._owned();require(root==owner.root and b['fixture_only'] is True,'Fixture cannot read production values')
    else:require(root==ROOT and b['fixture_only'] is False,'Production input scope mismatch')
    artifacts=prep._read_bundle(root,b['final_run_id'],h,lambda:None)
    table,context=prep._authenticate(artifacts,cfg,f,h,fixture_owner=owner)
    binding=b['states'][f+'/'+str(h)]
    require(context.payload==binding['context'],'Cohort/preprocessing context changed')
    d=root/f"ml/models/final_runs/{b['final_run_id']}/preprocessing/{f}/horizon_{h}h"
    require(prep.sha(read(d/prep.META_NAME))==binding['manifest_file_sha256'],'State manifest changed')
    state=prep.load_state_bytes(read(d/prep.STATE_NAME),context=context,expected_sha256=binding['sha256'])
    batch=state.transform(table,cfg,model=task['algorithm'],split='train')
    x=batch.frame[list(batch.predictor_order)].to_numpy(dtype=np.float64,copy=True)
    y=batch.frame.target_water_level.to_numpy(dtype=np.float64,copy=True)
    require(np.isfinite(x).all() and np.isfinite(y).all() and len(y)==context.payload['fit_rows'],'Invalid Train arrays')
    return x,y,list(batch.predictor_order)


DDL={
 'meta':'CREATE TABLE meta (key TEXT PRIMARY KEY,value TEXT NOT NULL)',
 'records':"CREATE TABLE records (id TEXT PRIMARY KEY,ordinal INTEGER NOT NULL UNIQUE,task TEXT NOT NULL,status TEXT NOT NULL CHECK(status IN ('PENDING','RUNNING','SUCCESS','FAILED','INTERRUPTED')),attempt TEXT UNIQUE,started TEXT,finished TEXT,payload TEXT,payload_sha TEXT)",
}


class FinalCheckpoint:
    """Only 36 fits. One attempt/cell; explicit resume skips all terminal rows."""
    def __init__(self,path,plan,*,create=False,only=None,guard=lambda:None):
        self.path=Path(path);self.plan=plan;self.create=create;self.only=only;self.db=None;self.guard=guard

    def __enter__(self):
        self.plan.validate();self.guard()
        require(not self.path.is_symlink() and not self.path.is_junction(),'Linked checkpoint')
        if self.create:
            fd=os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.close(fd)
        require(self.path.is_file(),'Missing Final checkpoint; never create on resume')
        self.db=sqlite3.connect(self.path.as_uri()+'?mode=rw',uri=True,isolation_level=None,timeout=.25)
        self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA trusted_schema=OFF');self.db.execute('PRAGMA synchronous=FULL')
        if self.create:
            with self.transaction():
                for sql in DDL.values():self.db.execute(sql)
                self.db.executemany('INSERT INTO meta VALUES (?,?)',[('schema','1'),('plan',self.plan.raw.decode()),('plan_sha',self.plan.sha256),('only',canonical_json(self.only))])
                self.db.executemany("INSERT INTO records VALUES (?,?,?,'PENDING',NULL,NULL,NULL,NULL,NULL)",
                    [(t['id'],i,canonical_json(t)) for i,t in enumerate(self.plan.body['tasks'])])
        try:self.validate();return self
        except BaseException:self.__exit__();raise

    def __exit__(self,*exc):
        if self.db is not None:self.db.close();self.db=None

    @contextmanager
    def transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:yield;self.db.execute('COMMIT')
        except BaseException:self.db.execute('ROLLBACK');raise

    def validate(self):
        require(self.db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','Final checkpoint corruption')
        objects=self.db.execute("SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
        require({r['name']:r['sql'] for r in objects if r['type']=='table'}==DDL and all(r['type']=='table' for r in objects),'Unexpected Final checkpoint schema')
        meta=dict(self.db.execute('SELECT key,value FROM meta'))
        confirmations=meta.pop('local_confirmations',None)
        require(meta==dict(schema='1',plan=self.plan.raw.decode(),plan_sha=self.plan.sha256,only=canonical_json(self.only)),'Checkpoint plan/source/config/rehearsal scope changed')
        if confirmations is not None:
            from .local_training_execution import validate_confirmation_history
            confirmation_history=validate_confirmation_history(confirmations,self.plan,self.path,self.only)
        rows=self.rows();require(len(rows)==36,'Checkpoint must retain all 36 cells')
        for i,(r,t) in enumerate(zip(rows,self.plan.body['tasks'])):
            require(r['id']==t['id'] and r['ordinal']==i and r['task']==canonical_json(t),'Task identity changed')
            if r['status']=='PENDING':require(all(r[k] is None for k in ('attempt','started','finished','payload','payload_sha')),'Unexpected pending attempt')
            else:
                require(r['attempt'] is not None and r['started'] is not None,'Missing attempt/start')
                if r['status']=='RUNNING':require(r['finished'] is None and r['payload'] is None and r['payload_sha'] is None,'Invalid running record')
                else:
                    require(r['finished'] is not None and r['payload_sha']==digest(json.loads(r['payload'])),'Terminal record checksum mismatch')
                    p=json.loads(r['payload']);require(p['task']==t and p['status']==r['status'] and p['attempt']==r['attempt'],'Terminal binding mismatch')
                    if confirmations is not None:
                        require(any(e['sha256']==p.get('local_confirmation_sha256') and any(c['task']==t for c in e['evidence']['scope']['claims'])
                            for e in confirmation_history),'Terminal fit missing exact operator confirmation binding')

    def rows(self):return [dict(r) for r in self.db.execute('SELECT * FROM records ORDER BY ordinal')]

    def confirm_local(self,evidence):
        """Keep operator evidence in this Final checkpoint, never a new ledger."""
        self.guard()
        with self.transaction():
            self.validate()
            raw=self.db.execute("SELECT value FROM meta WHERE key='local_confirmations'").fetchone()
            history=json.loads(raw[0]) if raw else []
            previous=history[-1]['sha256'] if history else '0'*64
            require(not any(x['evidence']['session_nonce']==evidence['session_nonce'] for x in history),'Replayed operator confirmation')
            entry=dict(previous_sha256=previous,evidence=evidence);entry['sha256']=digest(entry)
            history.append(entry)
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('local_confirmations',?)",(canonical_json(history),))
            self.validate()

    def begin(self,task):
        self.guard()
        with self.transaction():
            self.validate();row=next(r for r in self.rows() if r['id']==task['id'])
            require(row['status']=='PENDING' and not any(r['status']=='RUNNING' for r in self.rows()),'No duplicate/retry/concurrent fit')
            aid=uuid.uuid4().hex;started=utc()
            self.db.execute("UPDATE records SET status='RUNNING',attempt=?,started=? WHERE id=?",(aid,started,task['id']))
        return aid

    def finish(self,task,aid,status,details):
        self.guard()
        require(status in ('SUCCESS','FAILED','INTERRUPTED'),'Invalid terminal status')
        with self.transaction():
            self.validate();row=next(r for r in self.rows() if r['id']==task['id'])
            require(row['status']=='RUNNING' and row['attempt']==aid,'No repeated finish or attempt replacement')
            p=dict(task=task,attempt=aid,status=status,started=row['started'],finished=utc(),details=details)
            local_record=self.db.execute("SELECT value FROM meta WHERE key='local_confirmations'").fetchone()
            if local_record:p['local_confirmation_sha256']=json.loads(local_record[0])[-1]['sha256']
            self.db.execute('UPDATE records SET status=?,finished=?,payload=?,payload_sha=? WHERE id=?',
                (status,p['finished'],canonical_json(p),digest(p),task['id']))
            self.validate()


def filesystem_path(path):
    # Spark native models contain long Hadoop CRC leaf names. Keep native files
    # intact; use Windows' extended-length spelling for enumeration/checksums.
    path=Path(path).absolute()
    if os.name=='nt' and not str(path).startswith('\\\\?\\'):
        return Path('\\\\?\\'+str(path))
    return path


def inventory(path):return trainer._model_artifacts._inventory(filesystem_path(path),api=trainer)


def verify_artifact(path,task,expected_sha=None):
    raw=read(path/'metadata.json');m=contracts.decode(raw);body=m.copy();checksum=body.pop('metadata_sha256')
    require(checksum==digest(body) and (expected_sha is None or prep.sha(raw)==expected_sha),'Model metadata checksum mismatch')
    require(m['task']==task and m['roundtrip']=='PASS' and m['model_files_sha256']==inventory(path),'Model identity/inventory/readback mismatch')
    return dict(directory=str(path),metadata_sha256=prep.sha(raw),model_inventory_sha256=digest(m['model_files_sha256']))


class PhaseTelemetry:
    """Bounded, best-effort cgroup snapshots; never model/feature values.

    memory.peak and CPU counters are cumulative. Endpoint deltas describe all
    container processes, not JVM-only use or a sampled peak within each phase.
    Windows supervisor observations explicitly have no container cgroup scope.
    """
    def __init__(self,job,filename,*,role,cgroup_root=Path('/sys/fs/cgroup')):
        self.role=role;self.root=Path(cgroup_root);self.stream=None
        try:
            fd=os.open(Path(job)/filename,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_BINARY',0),0o600)
            self.stream=os.fdopen(fd,'wb')
        except Exception:pass # Optional telemetry must not abort a fit.

    def snapshot(self):
        values={};missing={}
        for name in ('memory.current','memory.peak','memory.max','memory.stat','memory.events','cpu.stat','cpu.max'):
            try:
                with (self.root/name).open('rb') as f:raw=f.read(65537)
                if len(raw)>65536:raise ValueError('Oversized optional cgroup metric')
                value=raw.decode('ascii').strip()
                if name in ('memory.stat','memory.events','cpu.stat'):
                    value=dict((k,int(v)) for k,v in (line.split() for line in value.splitlines()))
                    if any(v<0 for v in value.values()):raise ValueError('Negative cgroup counter')
                elif name!='cpu.max' and value!='max':
                    value=int(value)
                    if value<0:raise ValueError('Negative cgroup counter')
                values[name]=value
            except Exception as exc:values[name]=None;missing[name]=type(exc).__name__
        return dict(cgroup=values,unavailable=missing,memory_peak_scope='this_cgroup_lifetime_to_snapshot',cpu_scope='this_cgroup_all_processes',
            jvm_heap_used_bytes='NOT_MEASURED',jvm_native_bytes='NOT_MEASURED',jvm_cpu_seconds='NOT_MEASURED')

    def emit(self,phase,event,*,snapshot=None,**fields):
        sample=self.snapshot() if snapshot is None else snapshot
        try:
            if self.stream is not None:
                record=dict(schema='tlcn.final_resource_phase',version=1,role=self.role,phase=phase,event=event,
                            at_utc=utc(),monotonic_seconds=time.perf_counter(),snapshot=sample,**fields)
                self.stream.write((canonical_json(record)+'\n').encode());self.stream.flush()
        except Exception:pass
        return sample

    @contextmanager
    def phase(self,name):
        started=time.perf_counter();before=self.emit(name,'start');status='COMPLETE'
        try:yield
        except BaseException:
            status='FAILED_OR_INTERRUPTED';raise
        finally:
            elapsed=time.perf_counter()-started;after=self.snapshot();deltas={}
            for counter in ('cpu.stat','memory.events'):
                a=before['cgroup'][counter];b=after['cgroup'][counter]
                deltas[counter]={k:b[k]-a[k] for k in a.keys() & b.keys() if b[k]>=a[k]} if type(a) is type(b) is dict else None
            self.emit(name,'end',snapshot=after,elapsed_seconds=elapsed,status=status,counter_deltas=deltas)

    def close(self):
        try:
            if self.stream is not None:self.stream.close()
        except Exception:pass
        self.stream=None


def telemetry_evidence(job):
    """Hash optional sidecars only after worker shutdown, outside model bundle."""
    result={}
    for name in ('resource_host.jsonl','resource_worker.jsonl'):
        try:
            with (job/name).open('rb') as f:raw=f.read(524289)
            if len(raw)>524288:raise ValueError('Oversized optional phase evidence')
            records=[json.loads(line) for line in raw.splitlines()]
            if not records:raise ValueError('Empty optional phase evidence')
            result[name]=dict(status='RECORDED',sha256=prep.sha(raw),bytes=len(raw),records=len(records))
        except Exception as exc:result[name]=dict(status='UNAVAILABLE_OR_PARTIAL',reason=type(exc).__name__)
    try:
        info=json.loads(read(job/'container.json'))
        result['container_lifecycle']={k:info['State'].get(k) for k in ('StartedAt','FinishedAt','ExitCode','OOMKilled')}
    except Exception:result['container_lifecycle']='NOT_MEASURED'
    return result


class ResourceSample:
    def __enter__(self):
        try:
            import psutil
            self.process=psutil.Process()
        except ImportError:self.process=None
        self.peak=0;self.cpu=0.;self.done=threading.Event()
        self.thread=threading.Thread(target=self._sample,daemon=True);self.thread.start();self.start=time.perf_counter();return self
    def _sample(self):
        while not self.done.is_set():
            try:
                if self.process is None:
                    lines=Path('/proc/self/status').read_text().splitlines()
                    self.peak=max(self.peak,next(int(l.split()[1])*1024 for l in lines if l.startswith('VmRSS:')))
                    self.cpu=max(self.cpu,time.process_time());self.done.wait(.05);continue
                procs=[self.process,*self.process.children(recursive=True)]
                rss=cpu=0
                for p in procs:
                    try:rss+=p.memory_info().rss;c=p.cpu_times();cpu+=c.user+c.system
                    except Exception:pass
                self.peak=max(self.peak,rss);self.cpu=max(self.cpu,cpu)
            except Exception:pass
            self.done.wait(.05)
    def __exit__(self,*exc):self.done.set();self.thread.join();self.seconds=time.perf_counter()-self.start
    def payload(self):return dict(sampled_peak_rss_bytes=self.peak,cpu_seconds=self.cpu,wall_seconds=self.seconds,peak_is_sampled=True,
                                 scope='process_tree' if self.process is not None else 'python_only_use_cgroup_for_JVM')


def _diagnostics(model,spec,captured,dimension):
    from sklearn.exceptions import ConvergenceWarning
    d=dict(warnings=[str(w.message) for w in captured],convergence_warnings=sum(issubclass(w.category,ConvergenceWarning) for w in captured))
    require(d['convergence_warnings']==0,'Nonconverged; no retry or parameter change')
    if spec.algorithm=='random_forest':
        actual={k:model.getOrDefault(k) for k in spec.hyperparameters};seed=model.getSeed();actual_dimension=model.numFeatures
    else:
        actual={k:model.get_params()[k] for k in spec.hyperparameters};seed=model.get_params().get('random_state') if spec.algorithm!='svr' else None
        actual_dimension=int(model.n_features_in_)
    require(canonical_json(actual)==canonical_json(spec.hyperparameters) and seed==spec.seed and actual_dimension==dimension,'Fitted model settings/seed/dimension changed')
    if spec.algorithm=='svr':
        d.update(n_iter=int(model.n_iter_),fit_status=int(model.fit_status_))
        require(d['fit_status']==0 and 0<=d['n_iter']<spec.hyperparameters['max_iter'],'SVR nonconverged')
        require(all(np.isfinite(v).all() for v in (model.support_vectors_,model.dual_coef_,model.intercept_)),'Nonfinite SVR parameters')
    if spec.algorithm=='mlp':
        d.update(n_iter=int(model.n_iter_),loss=float(model.loss_),best_loss=float(model.best_loss_),stopping_reason='NOT_EXPOSED',
                 loss_final_minus_best=float(model.loss_-model.best_loss_))
        require(0<model.n_iter_<spec.hyperparameters['max_iter'] and len(model.loss_curve_)==model.n_iter_
                and all(np.isfinite(v).all() for v in [np.asarray(model.loss_curve_),*model.coefs_,*model.intercepts_]),'MLP nonconverged/nonfinite')
    return d


def native_worker(job,*,deadline=False):
    telemetry=PhaseTelemetry(Path(job),'resource_worker.jsonl',role='container_worker')
    try:
        telemetry.emit('container_start','worker_entry_observed') # Exact Docker start/exit remain in container.json.
        return _native_worker(job,deadline=deadline,telemetry=telemetry)
    finally:telemetry.close()


def _native_worker(job,*,deadline,telemetry):
    """Private trusted-supervisor engine. Inputs are already transformed Train.

    Production caller must authorize before creating/launching a capsule. No
    data paths or state loaders are supplied to the estimator worker.
    """
    job=Path(job);packet=contracts.decode(read(job/'task.json'));task=packet['task'];p=protocol()
    spec=trainer.protocol_spec(p,task['algorithm'],task['candidate_id'],task['feature_set'],task['horizon'])
    require(task['spec']==json.loads(canonical_json(spec.__dict__)),'Worker frozen parameters changed')
    require(prep.sha(read(job/'train.npz'))==packet['input_sha256'],'Worker input checksum mismatch')
    with telemetry.phase('data_load_capsule'):
        with np.load(job/'train.npz',allow_pickle=False) as data:x=data['x'];y=data['y']
    require(x.ndim==2 and y.shape==(len(x),) and len(x)>0 and np.isfinite(x).all() and np.isfinite(y).all(),'Invalid Train capsule')
    require(x.shape==tuple(packet['shape']) and len(packet['feature_order'])==x.shape[1],'Capsule dimension changed')
    require(len(y)==packet['preprocessing_ref']['context']['fit_rows']
            and packet['feature_order']==packet['preprocessing_ref']['transformed_feature_order'],'Capsule Train rows/feature ordering mismatch')
    out=job/'bundle';out.mkdir();spark=None;guardian=None
    from threadpoolctl import threadpool_limits
    try:
        if spec.algorithm=='random_forest':
            from pyspark.sql import SparkSession
            with telemetry.phase('spark_initialization'):
                spark=(SparkSession.builder.master(p['resources']['spark_master']).appName('TLCN-Final-One-Fit')
                    .config('spark.driver.memory',p['resources']['spark_driver_memory']).config('spark.sql.session.timeZone','UTC')
                    .config('spark.sql.shuffle.partitions','2').config('spark.ui.enabled','false')
                    .config('spark.sql.warehouse.dir',(job/'warehouse').as_uri()).getOrCreate())
                spark.sparkContext.setLogLevel('ERROR')
            import pandas as pd
            with telemetry.phase('spark_input_preparation'):
                meta=pd.DataFrame({'target_water_level':y})
                train,probe=trainer.prepare_rf_inputs(spark,meta,meta.iloc[:min(16,len(y))],x,x[:min(16,len(y))])
        estimator=trainer.make_estimator(spec)
        if deadline:
            cv.verify_worker_runtime();guardian=cv.FitDeadline(p['resources']['timeout_argv_prefix'],task['id']);guardian.start()
        with telemetry.phase('model_fit'),ResourceSample() as resource,threadpool_limits(limits=2),warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            model=estimator.fit(train) if spark is not None else estimator.fit(x,y)
        if guardian is not None:guardian.cancel();guardian=None
        diagnostics=_diagnostics(model,spec,captured,x.shape[1])
        def predict(m):
            if spark is not None:
                v=m.transform(probe).select('_row','prediction').toPandas().sort_values('_row')
                require(v._row.tolist()==list(range(min(16,len(y)))),'RF readback keys changed');return v.prediction.to_numpy()
            return np.asarray(m.predict(x[:min(16,len(y))]),dtype=float)
        expected=predict(model)
        with telemetry.phase('model_save'):
            if spark is not None:model.write().save(str(out/'model'));fmt='spark_ml'
            elif spec.algorithm=='xgboost':model.save_model(out/'model.ubj');fmt='xgboost_ubj'
            else:
                import joblib
                joblib.dump(model,out/'model.joblib');fmt='joblib'
        with telemetry.phase('model_read_back'):
            if spark is not None:
                from pyspark.ml.regression import RandomForestRegressionModel
                restored=RandomForestRegressionModel.load(str(out/'model'))
            elif spec.algorithm=='xgboost':restored=trainer.make_estimator(spec);restored.load_model(out/'model.ubj')
            else:restored=joblib.load(out/'model.joblib')
            actual=predict(restored);require(np.isfinite(expected).all() and np.isfinite(actual).all(),'Nonfinite readback predictions')
            np.testing.assert_allclose(expected,actual,rtol=1e-10 if spec.algorithm=='mlp' else 1e-12,atol=1e-12)
            _diagnostics(restored,spec,[],x.shape[1])
        metadata=dict(schema='tlcn.final_model',version=1,task=task,input_sha256=packet['input_sha256'],
            fit_split='train',fit_rows=len(x),feature_order=packet['feature_order'],preprocessing_ref=packet['preprocessing_ref'],
            serialization=fmt,roundtrip='PASS',model_files_sha256=inventory(out),diagnostics=diagnostics,
            resource=resource.payload(),runtime=trainer.library_versions(spec.algorithm),engine_files=trainer._estimator_implementation_sha256(),
            final_implementation=local.local.implementation(),fixture_only=packet['fixture_only'],probe_split='train',validation_evaluated=False,test_accessed=False)
        try:metadata['cgroup']=trainer.gate_memory_observation()
        except (OSError,ValueError):metadata['cgroup']=None
        metadata['metadata_sha256']=digest(metadata);write(out/'metadata.json',canonical_json(metadata).encode())
        verify_artifact(out,task)
    except BaseException as exc:
        details=dict(error=type(exc).__name__,message=str(exc),warnings=[str(w.message) for w in locals().get('captured',[])])
        m=locals().get('model')
        for key in ('n_iter_','fit_status_','loss_','best_loss_'):
            value=getattr(m,key,None)
            if isinstance(value,(int,float,np.number)) and np.isfinite(value):details[key]=float(value)
        sample=locals().get('resource')
        if sample is not None and hasattr(sample,'seconds'):details['resource']=sample.payload()
        if not (job/'failure.json').exists():write(job/'failure.json',canonical_json(details).encode())
        raise
    finally:
        if guardian is not None:guardian.cancel()
        if spark is not None:
            with telemetry.phase('spark_shutdown'):spark.stop()


class NativeSyntheticBackend:
    def run(self,job,task):native_worker(job)
    def idle(self,attempt):return True


class DockerBackend:
    def run(self,job,task):
        p=protocol();docker=cv.Docker();docker.preflight(p)
        name='tlcn-final-'+job.name;image=p['resources']['image_id']
        args=['create','--name',name,'--cpus','2','--memory','2g','--memory-swap','2g','--network','none','--hostname','localhost',
              '--env','OMP_NUM_THREADS=2','--env','OPENBLAS_NUM_THREADS=2','--env','MKL_NUM_THREADS=2',
              '--env','TLCN_CV_IMAGE_ID='+image,'--env','SPARK_LOCAL_DIRS=/tmp','--workdir','/opt/final_job',
              '--mount',f'type=bind,source={ROOT},target=/opt/project,readonly',
              '--mount',f'type=bind,source={job},target=/opt/final_job','--entrypoint','/usr/bin/timeout',image,
              '--signal=TERM','--kill-after=30s','3600','/opt/ml-venv/bin/python','-B','-u','-c',
              "import sys;sys.path.insert(0,'/opt/project');from ml.final_v1.final_training_runner import native_worker;native_worker('/opt/final_job',deadline=True)"]
        docker.call(*args);result=None
        try:
            result=docker.call('start','-a',name,timeout=3600,check=False)
            write(job/'stdout.log',result.stdout.encode());write(job/'stderr.log',result.stderr.encode())
            info=docker.inspect(name);write(job/'container.json',canonical_json(info).encode())
            require(result.returncode==0 and info['State']['ExitCode']==0 and not info['State']['OOMKilled'], 'Worker failed/OOM/timeout; inspect retained logs/container')
            require((job/'bundle/metadata.json').is_file(),'Worker did not publish verified bundle')
            docker.call('rm',name) # Own successful worker only; failed evidence retained.
        except BaseException as exc:
            # Stop only the uniquely named worker CREATED HERE, including on
            # Ctrl-C. Preserve the exited container and all available evidence.
            try:
                info=docker.inspect(name)
                if info['State']['Running']:
                    docker.call('stop','--time','30',name,check=False);info=docker.inspect(name)
                logs=docker.call('logs',name,check=False)
                for leaf,raw in (('stdout.log',logs.stdout),('stderr.log',logs.stderr)):
                    if not (job/leaf).exists():write(job/leaf,raw.encode())
                if not (job/'container.json').exists():write(job/'container.json',canonical_json(info).encode())
            except Exception as error:exc.add_note('Owned worker/evidence requires inspection: '+str(error))
            if isinstance(exc,subprocess.TimeoutExpired):raise TimeoutError('Owned Final worker timeout; no retry') from exc
            raise
    def idle(self,attempt):
        r=cv.Docker().call('inspect','tlcn-final-'+attempt,check=False)
        if r.returncode:
            require('No such object' in r.stderr or 'No such container' in r.stderr,'Cannot verify worker stopped; Docker unavailable')
            return True
        return not json.loads(r.stdout)[0]['State']['Running']


def _training_path(root,run_id,training_id):
    contracts.validate_run_id(training_id)
    return root/f'ml/models/final_runs/{training_id}'


def _model_path(base,task):return base/'models'/task['algorithm']/task['feature_set']/f"horizon_{task['horizon']}h"


@contextmanager
def directories(root,path):
    require(path.is_relative_to(root) and '..' not in path.parts,'Output escapes owned run')
    with ExitStack() as stack:
        stack.enter_context(prep.io.publication._directory_chain(root));current=root
        for part in path.relative_to(root).parts:
            current=current/part;current.mkdir(exist_ok=True);stack.enter_context(prep.io.publication._directory_handle(current))
        yield path


def _run(root,plan,training_id,input_loader,backend,*,resume=False,max_tasks=36,only=None,ack_interrupted=False,guard,inject=lambda point,path:None,local_confirmation=None):
    """One supervisor, per-fit durable result, fail-fast. No terminal task retry."""
    b=plan.validate();guard();base=_training_path(root,b['final_run_id'],training_id)
    require(type(max_tasks) is int and 1<=max_tasks<=36,'Invalid task budget')
    if only is not None:require(only in {t['id'] for t in b['tasks']} and max_tasks==1,'Rehearsal must request exactly one frozen cell')
    parent=base.parent
    with directories(root,parent),cv.FileLock(parent/'final-training-supervisor.lock'):
        if resume:require((base/'checkpoint.sqlite3').is_file(),'Resume requires existing Final checkpoint')
        else:
            require(not os.path.lexists(base/'checkpoint.sqlite3') and not os.path.lexists(base/'models')
                and not os.path.lexists(base/'evidence'),'Existing checkpoint/model/evidence; do not retry or overwrite')
        with directories(root,base):
            with FinalCheckpoint(base/'checkpoint.sqlite3',plan,create=not resume,only=only,guard=guard) as cp:
                if local_confirmation is not None:cp.confirm_local(local_confirmation)
                for row in cp.rows():
                    dest=_model_path(base,json.loads(row['task']))
                    if row['status']=='INTERRUPTED':require(backend.idle(row['attempt']),'Interrupted worker is still active or cannot be verified stopped')
                    if row['status']=='SUCCESS':
                        record=json.loads(row['payload']);verify_artifact(dest,json.loads(row['task']),record['details']['metadata_sha256'])
                    if row['status']=='INTERRUPTED' and json.loads(row['payload'])['details'].get('orphan_output'):
                        record=json.loads(row['payload']);proof=record['details'].get('orphan_artifact')
                        require(ack_interrupted and proof is not None,'Published orphan requires inspected artifact and --ack-interrupted; never auto-SUCCESS')
                        verify_artifact(dest,json.loads(row['task']),proof['metadata_sha256'])
                    if row['status']=='RUNNING':
                        require(ack_interrupted and backend.idle(row['attempt']),'Unresolved worker; inspect before --ack-interrupted, never retry')
                        require(not dest.exists(),'ORPHAN_OUTPUT; separate reconciliation required, no automatic SUCCESS')
                        cp.finish(json.loads(row['task']),row['attempt'],'INTERRUPTED',dict(reason='Prior process ended; worker verified stopped',evidence=str(base/'evidence'/row['attempt'])))
                pending=[json.loads(r['task']) for r in cp.rows() if r['status']=='PENDING' and (only is None or r['id']==only)]
                for task in pending[:max_tasks]:
                    guard();dest=_model_path(base,task)
                    require(not os.path.lexists(dest),'Pending cell has unexpected/orphan output; inspect before any fit')
                    aid=cp.begin(task);job=base/'evidence'/aid;started=time.perf_counter();proof=None;host_telemetry=None
                    try:
                        with directories(root,job):pass
                        host_telemetry=PhaseTelemetry(job,'resource_host.jsonl',role='host_supervisor')
                        inject('after_begin',job)
                        with host_telemetry.phase('data_load_preprocessing_transform'):x,y,features=input_loader(task)
                        host_telemetry.close()
                        with (job/'train.npz').open('xb') as f:np.savez(f,x=x,y=y);f.flush();os.fsync(f.fileno())
                        packet=dict(task=task,shape=list(x.shape),feature_order=features,input_sha256=prep.sha(read(job/'train.npz')),
                            preprocessing_ref=b['states'][task['feature_set']+'/'+str(task['horizon'])],final_implementation=b['implementation'],fixture_only=b['fixture_only'])
                        write(job/'task.json',canonical_json(packet).encode());inject('before_fit',job)
                        backend.run(job,task);inject('after_fit',job)
                        proof=verify_artifact(job/'bundle',task)
                        metadata=contracts.decode(read(job/'bundle/metadata.json'))
                        require(metadata['input_sha256']==packet['input_sha256'] and metadata['preprocessing_ref']==packet['preprocessing_ref'],'Worker input/state binding changed')
                        require(metadata['fit_rows']==packet['preprocessing_ref']['context']['fit_rows'] and metadata['feature_order']==packet['feature_order'],'Worker rows/features changed')
                        require(metadata['final_implementation']==b['implementation'] and metadata['fixture_only'] is b['fixture_only'] and metadata['probe_split']=='train'
                            and metadata['validation_evaluated'] is False and metadata['test_accessed'] is False,'Worker implementation/Train-only contract changed')
                        guard()
                        require(not os.path.lexists(dest),'Existing model destination; never overwrite')
                        with directories(root,dest.parent),prep.io.publication._directory_handle(job):
                            require(prep.io.publication.filesystem_contract(job)['volume_serial']==prep.io.publication.filesystem_contract(dest.parent)['volume_serial'],'Cross-volume publication prohibited')
                            inject('before_publish',job);verify_artifact(job/'bundle',task)
                            require(prep.io.publication._kernel().MoveFileExW(str(job/'bundle'),str(dest),8),'Atomic no-replace model publication refused')
                        inject('after_publish_before_commit',dest)
                        proof=verify_artifact(dest,task,proof['metadata_sha256'])
                        stderr=read(job/'stderr.log').decode(errors='replace') if (job/'stderr.log').exists() else ''
                        cp.finish(task,aid,'SUCCESS',dict(proof,runtime_seconds=time.perf_counter()-started,resource=metadata['resource'],diagnostics=metadata['diagnostics'],
                            broken_pipe_observed='BrokenPipeError' in stderr,backend_runtime=metadata['runtime'],cgroup=metadata.get('cgroup'),telemetry=telemetry_evidence(job)))
                        del x,y;gc.collect()
                    except BaseException as exc:
                        status='INTERRUPTED' if isinstance(exc,(KeyboardInterrupt,SystemExit)) or dest.exists() else 'FAILED'
                        cp.finish(task,aid,status,dict(error=type(exc).__name__,message=str(exc),runtime_seconds=time.perf_counter()-started,
                            orphan_output=dest.exists(),evidence=str(job),
                            telemetry=telemetry_evidence(job),
                            orphan_artifact=proof if dest.exists() else None,
                            worker_failure=contracts.decode(read(job/'failure.json')) if (job/'failure.json').exists() else None,
                            container_state=json.loads(read(job/'container.json'))['State'] if (job/'container.json').exists() else None))
                        raise
                    finally:
                        if host_telemetry is not None:host_telemetry.close()
                return dict(counts=dict(__import__('collections').Counter(r['status'] for r in cp.rows())),checkpoint=str(cp.path))


class SyntheticTrainingRun:
    """No production path option. Exact owner confines all inputs and outputs."""
    def __init__(self,fixture_runner,selection_evidence):
        require(type(fixture_runner) is prep.SyntheticPreprocessingRunner,'Owned fixture runner required')
        require(type(selection_evidence) is contracts.SyntheticSelectionEvidence,'Explicit synthetic selection evidence required')
        selection_evidence.validate();self.fixture=fixture_runner;self.root=fixture_runner.root
        self.guard();rows=json.loads(selection_evidence.canonical_raw)['selections']
        selected=[(r['algorithm'],r['feature_set'],r['horizon_hours'],r['selected_candidate_id'],r['folds']) for r in rows]
        self.plan=_build_plan(self.root,fixture_runner.final_run_id,selected,owner=fixture_runner.owner,selection_reference=selection_evidence.fixture_sha256)
    def guard(self):
        self.fixture._guard();require(self.root==self.fixture.root and not self.root.is_relative_to(ROOT),'Fixture cannot train production')
    def run(self,training_id,*,backend=None,**kwargs):
        self.guard();backend=backend or NativeSyntheticBackend()
        return _run(self.root,self.plan,training_id,lambda t:prepared_input(self.root,self.plan,t,owner=self.fixture.owner),backend,guard=self.guard,**kwargs)


def execute_production(plan,training_id,*,requests=None,run_manifest=None,approval_inputs=None,operator_session=None,**kwargs):
    """Existing provider verifier or exact, live local-console session only."""
    require(type(plan) is TrainingPlan,'Typed frozen training plan required')
    if operator_session is not None:
        from .local_training_execution import LocalTrainingSession
        require(type(operator_session) is LocalTrainingSession,'Exact interactive local training session required')
        require(operator_session.fixture_only is False,'Synthetic session cannot authorize production')
        return operator_session.execute(ROOT,plan,training_id,**kwargs)
    def guard():
        require(type(run_manifest) is contracts.FinalRunManifest and type(requests) is dict,'FINAL_TRAINING_NOT_AUTHORIZED: exact model/checkpoint approvals required')
        for t in plan.body['tasks']:
            if kwargs.get('only') is not None and t['id']!=kwargs['only']:continue
            for operation in ('FINAL_MODEL_FIT','FINAL_CHECKPOINT_MUTATION'):
                request=requests.get((t['id'],operation))
                require(type(request) is contracts.ApprovalRequest,'Missing exact execution request')
                request.validate(run_manifest)
                require(request.operation==operation and request.horizon==t['horizon'] and request.final_run_id==training_id,'Wrong exact Final operation/run')
                if operation=='FINAL_MODEL_FIT':require(request.algorithm==t['algorithm'] and request.feature_set==t['feature_set'],'Wrong model scope')
                expected=_model_path(_training_path(ROOT,RUN,training_id),t) if operation=='FINAL_MODEL_FIT' else _training_path(ROOT,RUN,training_id)/'checkpoint.sqlite3'
                require(request.destination==expected.relative_to(ROOT).as_posix(),'Wrong exact execution destination')
                decision=approval.verify_production(request,run_manifest,**(approval_inputs or {}))
                require(decision.execution_permitted,'FINAL_TRAINING_NOT_AUTHORIZED: '+decision.reason)
    guard();require(plan.body['fixture_only'] is False,'No fixture plan in production')
    return _run(ROOT,plan,training_id,lambda t:prepared_input(ROOT,plan,t),DockerBackend(),guard=guard,**kwargs)


def checkpoint_status(path):
    """Read-only inspection; never creates DB, changes statuses or retries."""
    path=Path(path).absolute();require(path.is_file() and not path.is_symlink() and not path.is_junction(),'Missing/linked checkpoint')
    db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,isolation_level=None)
    try:
        db.row_factory=sqlite3.Row;db.execute('PRAGMA query_only=ON');db.execute('PRAGMA trusted_schema=OFF');db.execute('BEGIN')
        meta=dict(db.execute('SELECT key,value FROM meta'));plan=TrainingPlan(meta['plan'].encode());plan.validate()
        cp=FinalCheckpoint(path,plan,only=json.loads(meta['only']));cp.db=db;cp.validate()
        proofs={}
        for r in cp.rows():
            if r['status']=='SUCCESS':
                record=json.loads(r['payload']);proofs[r['id']]=verify_artifact(_model_path(path.parent,json.loads(r['task'])),json.loads(r['task']),record['details']['metadata_sha256'])
        return dict(counts=dict(__import__('collections').Counter(r['status'] for r in cp.rows())),records=cp.rows(),verified_artifacts=proofs,
                    local_confirmations=json.loads(meta.get('local_confirmations','[]')),only=json.loads(meta['only']),plan_sha256=meta['plan_sha'])
    finally:db.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description='36 frozen Final fits, sequential; plan/status are read-only, production execution needs separate approval.')
    parser.add_argument('mode',choices=('plan','preflight','rehearsal-plan','status','run','rehearsal'))
    parser.add_argument('--training-run-id')
    parser.add_argument('--cell',nargs=3,metavar=('ALGORITHM','FEATURE_SET','HORIZON'))
    parser.add_argument('--resume',action='store_true');parser.add_argument('--ack-interrupted',action='store_true')
    args=parser.parse_args(argv)
    args.training_run_id=args.training_run_id or ('final_v1_rehearsal_001' if args.mode in ('rehearsal','rehearsal-plan') else RUN)
    if args.mode in ('run','rehearsal'):
        from . import local_training_execution
        return local_training_execution.main(argv if argv is not None else sys.argv[1:])
    if args.mode=='status':
        print(canonical_json(checkpoint_status(_training_path(ROOT,RUN,args.training_run_id)/'checkpoint.sqlite3')));return 0
    plan=production_plan();body=plan.body
    only=None
    if args.mode in ('rehearsal-plan','rehearsal'):
        require(args.cell is not None,'One frozen --cell required for rehearsal')
        a,f,h=args.cell;only=a+'__'+f+'__'+str(int(h))
        require(only in {t['id'] for t in body['tasks']},'Unknown frozen cell')
    if args.mode in ('run','rehearsal'):
        execute_production(plan,args.training_run_id,resume=args.resume,ack_interrupted=args.ack_interrupted,max_tasks=1 if only else 36,only=only)
    else:
        if args.mode=='preflight':cv.Docker().preflight(protocol())
        print(canonical_json(dict(status='PLAN_ONLY',plan_sha256=plan.sha256,plan=body,
            rehearsal_task=only,production_execution='NOT_AUTHORIZED',output_created=False)))
    return 0


if __name__=='__main__':
    from importlib import import_module
    try:raise SystemExit(import_module('ml.final_v1.final_training_runner').main())
    except (ContractError,OSError,sqlite3.Error) as exc:print('BLOCKED: '+str(exc),file=sys.stderr);raise SystemExit(1)
