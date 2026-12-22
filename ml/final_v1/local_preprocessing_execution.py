"""Nine-state local operator CLI, reusing cohort console/SQLite/NTFS primitives.

Trust model: an interactive single operator and that user's protected code and
files. This is not a signature service or protection against hostile same-user
code, OS compromise, or filesystem rollback. No remote approval fallback. An
interrupted reservation is never reset, resumed or automatically reconciled.
"""
import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import sqlite3
import sys
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

from . import final_preprocessing_runner as runner
from . import local_cohort_execution as local
from .policy import ContractError, EXPERIMENT, LOCATION, HISTORICAL_ITEMS, canonical_json, digest

io = runner.io
OPERATION = 'FINAL_PREPROCESSING_FIT'
RUN_ID = 'final_v1_cohorts_002'
_TOKEN = object()
_PROJECT = runner.ROOT
_DDL = (
    'CREATE TABLE metadata (body TEXT NOT NULL)',
    'CREATE TABLE operations (operation TEXT NOT NULL,feature_set TEXT NOT NULL,horizon INTEGER NOT NULL,destination TEXT NOT NULL,state TEXT NOT NULL,receipt_sha TEXT,PRIMARY KEY(operation,feature_set,horizon))',
    'CREATE TABLE events (seq INTEGER PRIMARY KEY,body TEXT NOT NULL,previous_sha TEXT NOT NULL,sha TEXT NOT NULL)',
)


def require(value, message):
    if not value:
        raise ContractError(message)


def destination(run_id, feature_set, horizon):
    require((feature_set, horizon) in runner.COMBINATIONS and type(horizon) is int,
            'Only nine exact feature-set/horizon combinations allowed')
    if type(run_id) is str and run_id.startswith('synthetic_'):
        io.publication._run_id(run_id,synthetic=True)
    else:
        runner.run.validate_run_id(run_id)
    return f'ml/models/final_runs/{run_id}/preprocessing/{feature_set}/horizon_{horizon}h'


def _root_guard(root, run_id, owner):
    require(type(root) is Path or isinstance(root, Path), 'Canonical root required')
    require(root.is_absolute() and '..' not in root.parts, 'Canonical root required')
    if owner is None:
        require(root == _PROJECT and run_id == RUN_ID, 'Only published Final run 002 is permitted')
    else:
        require(type(owner) is io.SyntheticCohortIO, 'Exact owned synthetic fixture required')
        owner._owned()
        require(root == owner.root and not root.is_relative_to(_PROJECT), 'Fixture cannot reach production')
        io.publication._run_id(run_id, synthetic=True)


def _vacant(root, run_id):
    targets = (root/f'ml/models/final_runs/{run_id}/preprocessing',
               root/f'ml/models/final_preprocessing_approvals/{run_id}')
    with io.publication._directory_chain(root):
        for target in targets:
            for parent in reversed(target.parents):
                if parent.is_relative_to(root) and os.path.lexists(parent):
                    with io.publication._directory_handle(parent):
                        pass
            require(not os.path.lexists(target), 'Preprocessing output/audit exists; no retry, overwrite or recovery')


@dataclass(frozen=True)
class PreprocessingPreflight:
    scope_raw: bytes

    @property
    def scope(self):
        return io.publication._decode(self.scope_raw)


def _inspect_cohort(root, run_id, h, config, owner):
    """Checksums, footer and projected metadata ONLY; never feature/target values."""
    guard = lambda: _root_guard(root, run_id, owner)
    guard()
    parent = root/f'ml/models/final_runs/{run_id}/cohorts/horizon_{h}h'
    documents = {}
    with io.publication._directory_chain(parent):
        require({p.name for p in parent.iterdir()} == {io.CONTENT_NAME,io.MANIFEST_NAME,
            'source_references.json','excluded_rows.json','boundary_evidence.json'}, 'Exact published cohort inventory required')
        for name in (io.MANIFEST_NAME,'source_references.json','excluded_rows.json','boundary_evidence.json'):
            documents[name] = io._read(parent/name,guard)
        m = io.publication._decode(documents[io.MANIFEST_NAME])
        body = m.copy(); checksum = body.pop('manifest_sha256',None)
        require(checksum == digest(body) and m['schema_name'] == 'tlcn.final_cohort_io_materialization'
                and m['schema_version'] == 1 and m['final_run_id'] == run_id and m['experiment_id'] == EXPERIMENT
                and m['horizon'] == h and m['location'] == LOCATION, 'Wrong published cohort manifest identity')
        require(m['historical'] == dict(HISTORICAL_ITEMS) and m['policy_sha256'] == io.POLICY_SHA256
                and m['materialization_status'] == 'MATERIALIZED_VERIFIED' and m['boundary'] == 'PASS_ON_READBACK'
                and m['approved_for_final_training'] is False, 'G4/source/policy/frozen selection mismatch')
        if owner is None:
            require(m['fixture_only'] is False and checksum == runner.G4_MANIFEST[h]
                    and m['content_sha256'] == runner.G4_CONTENT[h], 'Published G4 checksum reference mismatch')
            reference = next(x for x in runner.KNOWN_PLANS if x.horizon == h)
            require(all(m[k] == getattr(reference,k) for k in ('plan_sha256','original_membership_sha256',
                'retained_membership_sha256','excluded_membership_sha256','validation_membership_sha256')), 'PLAN_ONLY/membership mismatch')
        else:
            require(m['fixture_only'] is True and m['content_sha256'] not in runner.G4_CONTENT.values(), 'Real data fixture forbidden')
            evidence = next(e for e in owner.preflight().plans if e.authorized_plan.plan.contract.horizon == h)
            plan = io.materializer._plan(evidence)
            require(all(m[k] == getattr(plan,k) for k in ('plan_sha256','original_membership_sha256',
                'retained_membership_sha256','excluded_membership_sha256','validation_membership_sha256')), 'Synthetic authenticated source mismatch')
        with io.metadata._readonly_file(parent/io.CONTENT_NAME,guard) as stream:
            observed = io.metadata._file_hash(stream,guard)
            require(observed == m['content_sha256'], 'Cohort content checksum mismatch before projection')
            stream.seek(0)
            footer = pq.ParquetFile(stream)
            schema = footer.schema_arrow
            for name in (*config.names('extended',h),'target_water_level'):
                require(name in schema.names and (pa.types.is_floating(schema.field(name).type)
                    or pa.types.is_integer(schema.field(name).type)), 'Wrong predictor/target footer schema')
            guard()
            table = footer.read(columns=list(io.metadata.METADATA_COLUMNS),use_threads=False).combine_chunks()
            rows = runner._metadata_rows(table,h,'train')
            content_size = stream.seek(0,os.SEEK_END)
            require(footer.metadata.num_rows == len(rows) == m['retained_rows'], 'Wrong target-valid row count')
            schema_sha = digest([dict(name=f.name,type=str(f.type),nullable=f.nullable) for f in schema])
        inventory = [dict(path=n,sha256=runner.sha(raw),size_bytes=len(raw))
            for n,raw in documents.items() if n != io.MANIFEST_NAME]
        inventory.append(dict(path=io.CONTENT_NAME,sha256=observed,size_bytes=content_size))
        inventory.sort(key=lambda x:x['path'])
        require(inventory == m['artifact_inventory'] and digest(inventory) == m['artifact_inventory_sha256'], 'Cohort inventory mismatch')
        require(runner.membership_digest(rows) == m['retained_membership_sha256'], 'Exact retained membership mismatch')
        boundary = io.publication._decode(documents['boundary_evidence.json'])
        latest = max(r.target_time for r in rows)
        cutoff = runner.wall_time(boundary['cutoff'])
        require(boundary['result'] == 'PASS' and boundary['horizon'] == h and boundary['location'] == LOCATION
                and latest <= cutoff and latest == runner.wall_time(boundary['latest_retained_target'])
                and boundary['retained_membership_sha256'] == m['retained_membership_sha256']
                and boundary['validation_membership_sha256'] == m['validation_membership_sha256'], 'Boundary failure')
        if owner is not None:
            require(cutoff == plan.earliest_validation_cutoff, 'Authenticated Validation cutoff mismatch')
        else:
            ref = next(x for x in runner.run.PLAN_REFERENCES if x.horizon == h)
            require((m['original_rows'],len(rows),m['excluded_rows'],m['validation_rows'],cutoff.isoformat()) ==
                (ref.original_train,ref.retained,ref.excluded,ref.validation,ref.cutoff), 'G4 baseline rows/cutoff mismatch')
        return dict(horizon=h,cohort_content_sha256=observed,cohort_manifest_sha256=checksum,
            cohort_membership_sha256=m['retained_membership_sha256'],validation_membership_sha256=m['validation_membership_sha256'],
            plan_sha256=m['plan_sha256'],schema_sha256=schema_sha,columns=len(schema),fit_rows=len(rows),
            validation_rows=m['validation_rows'],validation_minimum_cutoff=boundary['cutoff'],latest_fit_target=latest.isoformat(),
            source_references_sha256=runner.sha(documents['source_references.json']))


def _preflight(root, run_id, config, *, owner=None):
    _root_guard(root,run_id,owner); _vacant(root,run_id)
    require(type(config) is runner.FrozenPreprocessing, 'Frozen preprocessing config required')
    cohorts = [_inspect_cohort(root,run_id,h,config,owner) for h in (1,3,6)]
    claims = [dict(next(c for c in cohorts if c['horizon']==h), feature_set=f,operation=OPERATION,
        ordered_features=list(config.names(f,h)), destination=destination(run_id,f,h),
        artifact_names=[runner.STATE_NAME,runner.META_NAME],artifact_schema='tlcn.final_preprocessing_state',
        artifact_sha256=None,artifact_status='NOT_CREATED') for f,h in runner.COMBINATIONS]
    scope = dict(schema_name='tlcn.local_preprocessing_operator_scope',schema_version=1,
        experiment_id=EXPERIMENT,final_run_id=run_id,root=str(root),location=LOCATION,operation=OPERATION,
        historical=dict(HISTORICAL_ITEMS),policy_sha256=io.POLICY_SHA256,
        feature_manifest_sha256=config.feature_sha256,protocol_sha256=config.protocol_sha256,
        config_sha256=config.sha256,historical_engine_files=runner._engine_identity(),implementation=local.implementation(),
        claims=claims,trust_model='LOCAL_INTERACTIVE_SINGLE_OPERATOR' if owner is None else 'OWNED_SYNTHETIC_FIXTURE',
        denied=['FINAL_MODEL_FIT','VALIDATION_EVALUATION','FINAL_CHECKPOINT_MUTATION','TEST_READ','MATERIALIZATION_RETRY','RECOVERY'],
        execution_ready=False,approved_for_final_training=False)
    return PreprocessingPreflight(canonical_json(scope).encode())


def _answers(run_id, reader, writer, scope_raw):
    writer('Review exact nine-state preprocessing write scope; no model fitting/evaluation/checkpoint/Test:\n')
    writer(json.dumps(json.loads(scope_raw),indent=2,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n')
    writer('Type exactly APPROVE PREPROCESSING '+run_id+': ')
    require(reader().rstrip('\r\n') == 'APPROVE PREPROCESSING '+run_id, 'Operator did not confirm exact preprocessing run ID')
    writer('Type exactly FIT 9 FINAL STATES ONLY: ')
    require(reader().rstrip('\r\n') == 'FIT 9 FINAL STATES ONLY', 'Operator did not confirm nine-state fit scope')


class LocalPreprocessingSession:
    """Process-bound exact session and nine durable non-resettable reservations."""
    def __init__(self,*args,**kwargs):
        raise ContractError('Use interactive CLI; no caller-issued preprocessing approval')

    @classmethod
    def _create(cls,root,report,config,*,owner=None):
        require(type(report) is PreprocessingPreflight, 'Authenticated preflight required')
        run_id = report.scope['final_run_id']
        if owner is None:
            local._interactive_console()
            fresh, fresh_config = production_preflight(run_id)
            require(Path(root)==_PROJECT and fresh.scope_raw==report.scope_raw and fresh_config==config,
                    'Fresh authenticated nine-state scope required')
            _answers(run_id,sys.__stdin__.readline,lambda s:(sys.__stdout__.write(s),sys.__stdout__.flush()),report.scope_raw)
        else:
            _root_guard(Path(root),run_id,owner)
            require(_preflight(Path(root),run_id,config,owner=owner)==report,'Fresh synthetic scope required')
        _vacant(root,run_id)
        self = object.__new__(cls)
        self._token=_TOKEN; self._pid=os.getpid(); self._root=Path(root); self._owner=owner; self._closed=False
        self._scope_raw=report.scope_raw; self._config=config; self.final_run_id=run_id; self._expected_run=run_id
        self.fixture_only=owner is not None; self._nonce=uuid.uuid4().hex
        self._stamp=local._code_stamp(report.scope['implementation']['files'])
        self._audit=self._root/f'ml/models/final_preprocessing_approvals/{run_id}'
        self._path=self._audit/'operator_audit.sqlite3'
        self._meta=canonical_json(dict(schema_name='tlcn.local_preprocessing_operator_audit',schema_version=1,
            scope=report.scope,scope_sha256=runner.sha(report.scope_raw),operator=getpass.getuser(),pid=self._pid,
            session_nonce=self._nonce,confirmed_at=datetime.now(timezone.utc).isoformat(),
            confirmations=['APPROVE PREPROCESSING '+run_id,'FIT 9 FINAL STATES ONLY'],
            evidence_kind='SYNTHETIC_OPERATOR_SIMULATION' if self.fixture_only else 'LOCAL_CONSOLE_CONFIRMATION_NOT_DIGITAL_SIGNATURE'))
        with io.publication._directory_chain(self._root), ExitStack() as stack:
            parent=self._root
            for part in ('ml','models','final_preprocessing_approvals'):
                parent=parent/part; parent.mkdir(exist_ok=True); stack.enter_context(io.publication._directory_handle(parent))
            self._audit.mkdir()  # Exclusive run namespace; no ledger reopen for approval.
            with io.publication._directory_handle(self._audit):
                fd=os.open(self._path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_BINARY,0o600);os.close(fd)
                with self._connect(initialize=True) as db:
                    db.execute('BEGIN IMMEDIATE')
                    for sql in _DDL:db.execute(sql)
                    db.execute('INSERT INTO metadata VALUES (?)',(self._meta,))
                    for c in report.scope['claims']:
                        db.execute('INSERT INTO operations VALUES (?,?,?,?,?,NULL)',
                            (OPERATION,c['feature_set'],c['horizon'],c['destination'],'RESERVED'))
                        self._event(db,c['feature_set'],c['horizon'],'RESERVED',None)
                    self._validate(db);db.execute('COMMIT')
        return self

    def _live(self):
        require(type(self) is LocalPreprocessingSession and self._token is _TOKEN and self._pid==os.getpid()
                and not self._closed and self.final_run_id==self._expected_run,'Unowned/closed/restarted preprocessing session; RECOVERY_REQUIRED')
        _root_guard(self._root,self.final_run_id,self._owner)
        require(self.fixture_only is (self._owner is not None),'Fixture/production authority mismatch')
        scope=io.publication._decode(self._scope_raw)
        require(json.loads(self._meta)['scope']==scope and json.loads(self._meta)['scope_sha256']==runner.sha(self._scope_raw), 'Approval scope changed')
        require(self._audit==self._root/f'ml/models/final_preprocessing_approvals/{self.final_run_id}'
                and self._path==self._audit/'operator_audit.sqlite3','Audit path changed')
        require(scope['implementation']['files'] and self._stamp==local._code_stamp(scope['implementation']['files']), 'Final implementation changed during approval')
        require(type(self._config) is runner.FrozenPreprocessing and self._config.sha256==scope['config_sha256']
                and scope['historical']==dict(HISTORICAL_ITEMS) and scope['policy_sha256']==io.POLICY_SHA256,
                'Preprocessing config/source/frozen policy changed')
        return scope

    @contextmanager
    def _connect(self,*,initialize=False):
        self._live()
        with io.publication._directory_chain(self._audit), local.primitives._db_handle(self._path):
            db=sqlite3.connect(self._path.as_uri()+'?mode=rw',uri=True,isolation_level=None,timeout=.25)
            try:
                db.row_factory=sqlite3.Row
                db.execute('PRAGMA trusted_schema=OFF');db.execute('PRAGMA busy_timeout=250')
                mode=db.execute('PRAGMA journal_mode=DELETE' if initialize else 'PRAGMA journal_mode').fetchone()[0]
                require(mode=='delete','DELETE journal required')
                db.execute('PRAGMA synchronous=FULL')
                require(db.execute('PRAGMA synchronous').fetchone()[0]==2,'FULL synchronous required')
                yield db
            finally:
                if db.in_transaction:db.execute('ROLLBACK')
                db.close()

    def _event(self,db,f,h,state,receipt):
        last=db.execute('SELECT seq,sha FROM events ORDER BY seq DESC LIMIT 1').fetchone()
        seq,prev=(last['seq']+1,last['sha']) if last else (1,'0'*64)
        body=canonical_json(dict(operation=OPERATION,feature_set=f,horizon=h,state=state,receipt_sha=receipt))
        db.execute('INSERT INTO events VALUES (?,?,?,?)',(seq,body,prev,digest([prev,json.loads(body)])))

    def _validate(self,db):
        require(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','Preprocessing audit corruption')
        objects=db.execute("SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
        require({r['name']:r['sql'] for r in objects if r['type']=='table'}=={s.split()[2]:s for s in _DDL}
                and all(r['type']=='table' for r in objects),'Unexpected preprocessing audit schema/triggers')
        require([r[0] for r in db.execute('SELECT body FROM metadata')]==[self._meta],'Audit metadata changed')
        replay={};prev='0'*64
        for i,e in enumerate(db.execute('SELECT * FROM events ORDER BY seq'),1):
            b=json.loads(e['body']);key=(b['feature_set'],b['horizon'])
            require(b['operation']==OPERATION and canonical_json(b)==e['body'] and e['seq']==i
                    and e['previous_sha']==prev and e['sha']==digest([prev,b]),'Audit event chain mismatch')
            old=replay.get(key)
            require((old is None and b['state']=='RESERVED') or (old is not None and (old[0],b['state']) in
                (('RESERVED','ACTIVE'),('ACTIVE','CONSUMED'),('RESERVED','RECOVERY_REQUIRED'),('ACTIVE','RECOVERY_REQUIRED'))),'Replay/illegal preprocessing transition')
            require((b['state']=='CONSUMED' and type(b['receipt_sha']) is str and len(b['receipt_sha'])==64
                and all(x in '0123456789abcdef' for x in b['receipt_sha'])) or (b['state']!='CONSUMED' and b['receipt_sha'] is None),'Invalid publication proof')
            replay[key]=(b['state'],b['receipt_sha']);prev=e['sha']
        rows={(r['feature_set'],r['horizon']):dict(r) for r in db.execute('SELECT * FROM operations')}
        claims={(c['feature_set'],c['horizon']):c['destination'] for c in json.loads(self._scope_raw)['claims']}
        require(set(rows)==set(claims)==set(replay)==set(runner.COMBINATIONS)
            and all(rows[k]['operation']==OPERATION and rows[k]['destination']==claims[k]
                and (rows[k]['state'],rows[k]['receipt_sha'])==replay[k] for k in rows),'Nine-state operations/scope mismatch')
        return rows

    def claim(self,f,h):
        self._live(); destination(self.final_run_id,f,h)
        return next(c for c in json.loads(self._scope_raw)['claims'] if (c['feature_set'],c['horizon'])==(f,h))

    def begin(self,root,f,h):
        self._live();require(Path(root)==self._root,'Wrong approved project root')
        require(json.loads(self._scope_raw)['implementation']==local.implementation(),'Final implementation SHA changed')
        self.claim(f,h)
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE');rows=self._validate(db)
            require(rows[(f,h)]['state']=='RESERVED' and not any(r['state']=='ACTIVE' for r in rows.values()),'Duplicate/concurrent/inactive fit or RECOVERY_REQUIRED')
            require(not any(r['state']=='RECOVERY_REQUIRED' for r in rows.values()),'Batch requires separate audit; never resume')
            require(not os.path.lexists(self._root/destination(self.final_run_id,f,h)),'Preprocessing output exists; no overwrite/refit')
            db.execute("UPDATE operations SET state='ACTIVE' WHERE feature_set=? AND horizon=?",(f,h))
            self._event(db,f,h,'ACTIVE',None);self._validate(db);db.execute('COMMIT')

    def authorize(self,root,operation,f,h,dest):
        self._live()
        require(Path(root)==self._root and operation==OPERATION and type(operation) is str,'Only FINAL_PREPROCESSING_FIT on approved root')
        require(dest==destination(self.final_run_id,f,h),'Wrong exact preprocessing destination')
        with self._connect() as db:
            db.execute('BEGIN');row=self._validate(db)[(f,h)]
            require(row['state']=='ACTIVE' and row['destination']==dest,'Inactive/replayed preprocessing approval')

    def verify_context(self,context):
        c=context.payload;claim=self.claim(c['feature_set'],c['horizon'])
        for key in ('cohort_content_sha256','cohort_manifest_sha256','cohort_membership_sha256',
                'validation_membership_sha256','fit_rows','validation_rows','validation_minimum_cutoff','latest_fit_target'):
            require(c[key]==claim[key],'Approved cohort content/membership/boundary mismatch: '+key)
        scope=self._live()
        require(c['final_run_id']==self.final_run_id and c['config_sha256']==scope['config_sha256']
            and c['feature_names']==claim['ordered_features'] and c['feature_manifest_sha256']==scope['feature_manifest_sha256']
            and c['protocol_sha256']==scope['protocol_sha256'] and c['fit_split']=='train'
            and c['scope']==('SYNTHETIC_FIXTURE' if self.fixture_only else 'FINAL_ONLY_EFFECTIVE_TRAIN'),'Wrong approved preprocessing input/config/scope')

    def finish(self,root,state,receipt):
        self.verify_context(state.context);c=state.context.payload;f,h=c['feature_set'],c['horizon']
        dest=destination(self.final_run_id,f,h)
        guard=lambda:self.authorize(root,OPERATION,f,h,dest)
        guard();require(json.loads(self._scope_raw)['implementation']==local.implementation(),'Final implementation changed')
        require(type(receipt) is io.publication.PublicationReceipt and receipt.destination==str(self._root/dest)
            and receipt.fixture_only==self.fixture_only and receipt.status=='PUBLISHED_UNCOMMITTED','Wrong state publication receipt')
        with io.publication._directory_chain(self._root/dest):
            require({p.name for p in (self._root/dest).iterdir()}=={runner.STATE_NAME,runner.META_NAME},'Partial state publication')
            raw=io._read(self._root/dest/runner.STATE_NAME,guard)
            meta_raw=io._read(self._root/dest/runner.META_NAME,guard);meta=io.publication._decode(meta_raw)
        require(raw==state.raw and meta['context']==c and meta['state_sha256']==runner.sha(raw)
                and meta['readback']=='PASS' and meta['fixture_only']==self.fixture_only,'State artifact read-back/context mismatch')
        body=meta.copy();checksum=body.pop('manifest_sha256')
        require(checksum==digest(body)==receipt.manifest_sha256,'State manifest/receipt mismatch')
        runner.load_state_bytes(raw,context=state.context,expected_sha256=meta['state_sha256'])
        proof=digest(dict(manifest_sha256=checksum,state_sha256=runner.sha(raw),context_sha256=state.context.sha256))
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE');rows=self._validate(db)
            require(rows[(f,h)]['state']=='ACTIVE','Duplicate consumption')
            db.execute("UPDATE operations SET state='CONSUMED',receipt_sha=? WHERE feature_set=? AND horizon=?",(proof,f,h))
            self._event(db,f,h,'CONSUMED',proof);self._validate(db);db.execute('COMMIT')

    def status(self):
        with self._connect() as db:
            db.execute('BEGIN');return self._validate(db)

    def interrupt(self):
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE');rows=self._validate(db)
            for (f,h),row in rows.items():
                if row['state'] in ('RESERVED','ACTIVE'):
                    db.execute("UPDATE operations SET state='RECOVERY_REQUIRED' WHERE feature_set=? AND horizon=?",(f,h))
                    self._event(db,f,h,'RECOVERY_REQUIRED',None)
            self._validate(db);db.execute('COMMIT')


def _confirm_fixture(fixture_runner,replies):
    require(type(fixture_runner) is runner.SyntheticPreprocessingRunner,'Exact owned synthetic runner required')
    fixture_runner._guard()
    report=_preflight(fixture_runner.root,fixture_runner.final_run_id,fixture_runner.config,owner=fixture_runner.owner)
    answers=iter(replies)
    _answers(fixture_runner.final_run_id,lambda:next(answers,''),lambda s:None,report.scope_raw)
    return LocalPreprocessingSession._create(fixture_runner.root,report,fixture_runner.config,owner=fixture_runner.owner)


def production_preflight(final_run_id):
    require(final_run_id==RUN_ID,'Only Final run 002; no retry/recovery of other runs')
    root=_PROJECT
    sys.path[:0]=[str(root/'ml/src'),str(root/'ml/src/cv_comparison')]
    from compare_cv_models import open_checkpoint
    import cv_runner
    with open_checkpoint('tabular_cv_v1') as (store,protocol):
        require(cv_runner.file_sha(store.path/'checkpoint.sqlite3')==dict(HISTORICAL_ITEMS)['cv_checkpoint_sha256']
            and len(store.attempts())==144 and store.db.execute('SELECT count(*) FROM events').fetchone()[0]==288,'Historical CV baseline mismatch')
        for f in runner.FEATURE_SETS:
            for h in (1,3,6):
                for a in ('random_forest','xgboost','svr','mlp'):
                    require(cv_runner.select_cell(store,protocol,a,f,h)['status']=='selected','Frozen CV selection not eligible')
    config=runner.FrozenPreprocessing.from_bytes((root/'ml/reports/feature_selection/selected_features.yaml').read_bytes(),
                                               (root/'ml/config/tabular_protocol.yaml').read_bytes())
    return _preflight(root,final_run_id,config),config


def main(argv=None):
    parser=argparse.ArgumentParser(description='Guarded local Final preprocessing only; no models, evaluation or Test.')
    parser.add_argument('mode',choices=('preflight','execute'))
    parser.add_argument('--final-run-id',required=True)
    args=parser.parse_args(argv)
    try:
        if args.mode=='execute':local._interactive_console()  # Before production context or I/O.
        report,config=production_preflight(args.final_run_id)
        if args.mode=='preflight':
            print(canonical_json(dict(status='PREFLIGHT_ONLY_PASS',scope=report.scope,approval='NOT_REQUESTED',
                output_created=False,feature_target_values_read=False,execution_ready=False)))
            return 0
        session=LocalPreprocessingSession._create(_PROJECT,report,config)
        try:
            receipts=[runner.execute_local_preprocessing(_PROJECT,feature_set=f,horizon=h,operator_session=session)
                      for f,h in runner.COMBINATIONS]
            require(all(r['state']=='CONSUMED' for r in session.status().values()),'Incomplete nine-state batch; separate audit required')
            print(canonical_json(dict(status='PREPROCESSING_PUBLISHED_UNCOMMITTED',final_run_id=args.final_run_id,
                audit=str(session._path),destinations=[r.destination for r in receipts],approved_for_final_training=False)))
            session._closed=True
            return 0
        except BaseException as exc:
            try:session.interrupt()
            except Exception as error:exc.add_note('Audit unavailable; preserve ledger/output for separate audit: '+str(error))
            raise
    except (ContractError,OSError,sqlite3.Error) as exc:
        print('BLOCKED: '+str(exc),file=sys.stderr)
        return 1


if __name__=='__main__':
    # Never mint a __main__ session/token when invoked with python -m.
    from importlib import import_module
    raise SystemExit(import_module('ml.final_v1.local_preprocessing_execution').main())
