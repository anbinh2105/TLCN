"""Local single-operator cohort CLI, not a multi-user approval provider.

Trust root: the logged-in operator, an actual interactive Windows console,
and code/files protected by that operator's OS account. This does not protect
against malicious code running as the same user, OS compromise, or rolling
back the entire filesystem. No signatures/keys, remote permits or test-mode
production fallback. Every confirmed run is reserved durably and never resumed.
"""
import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import sqlite3
import sys
import uuid

from . import approval_provisioning as primitives
from . import production_cohort_io as io
from . import cohort_publication as publication
from . import final_run_contract as run
from .policy import ContractError, HISTORICAL_ITEMS, EXPERIMENT, LOCATION, canonical_json, digest


OPERATIONS = ("FINAL_COHORT_MATERIALIZE", "FINAL_COHORT_PUBLISH")
_TOKEN = object()
_PROJECT = Path(__file__).absolute().parents[2]
_DDL = (
    "CREATE TABLE metadata (body TEXT NOT NULL)",
    "CREATE TABLE operations (operation TEXT NOT NULL,horizon INTEGER NOT NULL,destination TEXT NOT NULL,state TEXT NOT NULL,receipt_sha TEXT,PRIMARY KEY(operation,horizon))",
    "CREATE TABLE events (seq INTEGER PRIMARY KEY,body TEXT NOT NULL,previous_sha TEXT NOT NULL,sha TEXT NOT NULL)",
)


def require(value, message):
    if not value:
        raise ContractError(message)


def implementation():
    """Current Final-only source identity; historical identities stay references."""
    files = []
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name.startswith("test_"):
            continue
        with io.metadata._readonly_file(path.absolute(), lambda: None) as stream:
            raw = stream.read()
        files.append(dict(path="ml/final_v1/"+path.name, sha256=io.materializer.file_bytes_sha(raw)))
    return dict(files=files, sha256=digest(dict(schema_name="tlcn.final_implementation", schema_version=1, files=files)))


def _code_stamp(files):
    # Fast change detector between full SHA checks at scope creation, horizon
    # activation and verified publication. A same-user hostile timestamp/code
    # rewrite is outside the documented local-operator trust model.
    values=[]
    for path in (Path(__file__).parent, *(_PROJECT/f['path'] for f in files)):
        info=path.lstat()
        require(not info.st_file_attributes & 0x400,'Reparse point in Final implementation')
        values.append((str(path),info.st_size,info.st_mtime_ns))
    return tuple(values)


def _entry(e):
    p = io.materializer._plan(e)
    return dict(horizon=p.contract.horizon, plan_sha256=p.plan_sha256,
        original_membership_sha256=p.original_membership_sha256, retained_membership_sha256=p.retained_membership_sha256,
        excluded_membership_sha256=p.excluded_membership_sha256, validation_membership_sha256=p.validation_membership_sha256,
        train_source=p.contract.train.payload(), validation_source=p.contract.validation.payload(),
        original=p.original_train_count, retained=p.retained_count, excluded=p.excluded_count, validation=p.validation_count,
        cutoff=p.earliest_validation_cutoff.isoformat(), policy_sha256=p.policy.sha256)


def _scope(root, final_run_id, report, *, fixture_owner=None):
    root = Path(root)
    require(root.is_absolute() and ".." not in root.parts, "Canonical project root required")
    if fixture_owner is None:
        require(root == _PROJECT, "Local execution is bound to this project root")
        run.validate_run_id(final_run_id)
    else:
        require(type(fixture_owner) is io.SyntheticCohortIO, "Exact owned fixture type required")
        fixture_owner._owned()
        require(root == fixture_owner.source_root, "Synthetic authority cannot reach a production root")
        publication._run_id(final_run_id, synthetic=True)
    require(type(report) is io.PreflightResult and len(report.plans) == 3
            and {e.authorized_plan.plan.contract.horizon for e in report.plans} == {1,3,6}, "Complete authenticated metadata required")
    for e in report.plans:
        if fixture_owner is None:
            io._known_binding(e, final_run_id)
            reference = next(x for x in run.PLAN_REFERENCES if x.horizon == e.authorized_plan.plan.contract.horizon)
            a = _entry(e)
            require((a['original'],a['retained'],a['excluded'],a['validation'],a['cutoff']) ==
                    (reference.original_train,reference.retained,reference.excluded,reference.validation,reference.cutoff),
                    "Authenticated cohort counts/cutoff differ from approved baseline")
        else:
            require(e.manifest_sha256 == fixture_owner.anchor and e.manifest_sha256 != io.metadata.MANIFEST_SHA256,
                    "Synthetic source authentication mismatch")
    body = dict(experiment_id=EXPERIMENT, final_run_id=final_run_id, root=str(root), location=LOCATION,
        operations=list(OPERATIONS), horizons=[1,3,6], historical=dict(HISTORICAL_ITEMS),
        policy_sha256=io.POLICY_SHA256, implementation=implementation(),
        metadata_authorization_sha256=io.metadata.AUTHORIZATION_SHA256,
        plans=sorted((_entry(e) for e in report.plans),key=lambda x:x['horizon']),
        destinations=[dict(operation=op,horizon=h,destination=f"ml/models/final_runs/{final_run_id}/cohorts/horizon_{h}h"+
            ("/content.parquet" if op==OPERATIONS[0] else "")) for h in (1,3,6) for op in OPERATIONS],
        trust_model="OWNED_SYNTHETIC_FIXTURE" if fixture_owner is not None else "LOCAL_INTERACTIVE_SINGLE_OPERATOR",
        denied=["TEST_READ","PREPROCESSING_FIT","MODEL_FIT","VALIDATION_EVALUATION","CHECKPOINT_MUTATION","RETRY","RECOVER"],
        approved_for_final_training=False)
    return canonical_json(body).encode()


def _vacant(root, final_run_id):
    # Inspect existing ancestors with non-reparse directory handles. No output.
    target = root/f"ml/models/final_runs/{final_run_id}"
    with publication._directory_chain(root):
        for parent in reversed(target.parents):
            if parent.is_relative_to(root) and parent.exists():
                with publication._directory_handle(parent):
                    pass
        require(not os.path.lexists(target), "Final run namespace exists; no overwrite/retry")
        audit = root/f"ml/models/final_cohort_approvals/{final_run_id}"
        require(not os.path.lexists(audit), "Approval already exists; replay/duplicate run requires separate audit")


def _answers(final_run_id, reader, writer, scope_raw):
    writer("Review exact cohort write scope (no preprocessing/training/evaluation):\n")
    writer(json.dumps(json.loads(scope_raw),indent=2,sort_keys=True,ensure_ascii=True,allow_nan=False)+"\n")
    writer(f"Type exactly APPROVE {final_run_id}: ")
    require(reader().rstrip("\r\n") == "APPROVE "+final_run_id, "Operator did not confirm exact Final run ID")
    writer("Type exactly WRITE COHORTS 1,3,6 ONLY: ")
    require(reader().rstrip("\r\n") == "WRITE COHORTS 1,3,6 ONLY", "Operator did not confirm exact write scope")


def _interactive_console():
    require(os.name == "nt" and sys.stdin is sys.__stdin__ and sys.stdout is sys.__stdout__
            and sys.stdin.isatty() and sys.stdout.isatty(), "Actual interactive Windows Terminal required; redirected input denied")
    from ctypes import wintypes as w
    import ctypes
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.GetStdHandle.argtypes=[w.DWORD];k.GetStdHandle.restype=w.HANDLE
    k.GetConsoleMode.argtypes=[w.HANDLE,ctypes.POINTER(w.DWORD)]
    for n in (-10,-11):
        mode=w.DWORD()
        require(k.GetConsoleMode(k.GetStdHandle(n & 0xffffffff),ctypes.byref(mode)), "Real console handles required; no pipe/test provider")


class LocalCohortSession:
    """Live, process-bound capability plus six durable, non-resettable operations.

    Metadata and events form an auditable hash chain, not a digital signature.
    SQL FULL/DELETE + BEGIN IMMEDIATE mirrors the tested Step 9F.7h primitives.
    Consumption and external directory publication are separate transactions.
    """
    def __init__(self, *args, **kwargs):
        raise ContractError("Use interactive CLI; no caller-issued local approval")

    @classmethod
    def _create(cls, root, scope_raw, *, fixture_owner=None):
        if fixture_owner is None:
            # Production minting itself enforces console confirmation. Calling
            # this private factory with a dict/SHA cannot skip the interaction.
            _interactive_console()
            _,fresh_scope=_production_context(json.loads(scope_raw)['final_run_id'])
            require(Path(root)==_PROJECT and fresh_scope==scope_raw,'Fresh authenticated approval scope required')
            _answers(json.loads(scope_raw)['final_run_id'],sys.__stdin__.readline,
                lambda text:(sys.__stdout__.write(text),sys.__stdout__.flush()),scope_raw)
        else:
            require(type(fixture_owner) is io.SyntheticCohortIO,'Exact owned fixture type required')
            fixture_owner._owned()
            require(Path(root)==fixture_owner.source_root and not Path(root).is_relative_to(_PROJECT),
                    'Fixture cannot mint production authority')
        scope = json.loads(scope_raw)
        _vacant(root, scope['final_run_id'])
        self=object.__new__(cls)
        self._token=_TOKEN;self._root=Path(root);self._scope_raw=scope_raw
        self._fixture_owner=fixture_owner;self._pid=os.getpid();self._nonce=uuid.uuid4().hex;self._closed=False
        self.final_run_id=scope['final_run_id'];self.fixture_only=fixture_owner is not None
        self._expected_run=self.final_run_id
        self._active_evidence={}
        self._code_stamp=_code_stamp(scope['implementation']['files'])
        self._audit=self._root/f"ml/models/final_cohort_approvals/{self.final_run_id}"
        self._path=self._audit/'operator_audit.sqlite3'
        self._meta=canonical_json(dict(schema_name="tlcn.local_cohort_operator_audit",schema_version=1,
            scope=scope,scope_sha256=io.materializer.file_bytes_sha(scope_raw),operator=getpass.getuser(),pid=self._pid,
            session_nonce=self._nonce,confirmed_at=datetime.now(timezone.utc).isoformat(),
            confirmations=["APPROVE "+self.final_run_id,"WRITE COHORTS 1,3,6 ONLY"],
            evidence_kind="SYNTHETIC_OPERATOR_SIMULATION" if self.fixture_only else "LOCAL_CONSOLE_CONFIRMATION_NOT_DIGITAL_SIGNATURE"))
        with publication._directory_chain(self._root):
            parent=self._root
            with ExitStack() as stack:
                for part in ('ml','models','final_cohort_approvals'):
                    parent=parent/part;parent.mkdir(exist_ok=True)
                    stack.enter_context(publication._directory_handle(parent))
                self._audit.mkdir()  # Exclusive per run; never reopen for new approval.
                with publication._directory_handle(self._audit):
                    fd=os.open(self._path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_BINARY,0o600);os.close(fd)
                    with self._connect(initialize=True) as db:
                        db.execute('BEGIN IMMEDIATE')
                        for sql in _DDL:db.execute(sql)
                        db.execute('INSERT INTO metadata VALUES (?)',(self._meta,))
                        for claim in scope['destinations']:
                            db.execute('INSERT INTO operations VALUES (?,?,?,?,NULL)',
                                (claim['operation'],claim['horizon'],claim['destination'],'RESERVED'))
                            self._event(db,claim['operation'],claim['horizon'],'RESERVED',None)
                        self._validate(db);db.execute('COMMIT')
        return self

    @contextmanager
    def _connect(self, *, initialize=False):
        require(self._token is _TOKEN and self._pid==os.getpid() and not self._closed
                and self.final_run_id==self._expected_run, "Unowned/closed/restarted session; RECOVERY_REQUIRED")
        require(self._audit==self._root/f"ml/models/final_cohort_approvals/{self.final_run_id}"
                and self._path==self._audit/'operator_audit.sqlite3', "Audit path changed")
        meta=json.loads(self._meta)
        require(meta['scope']==json.loads(self._scope_raw)
                and meta['scope_sha256']==io.materializer.file_bytes_sha(self._scope_raw), 'Approval scope bytes changed')
        if self._fixture_owner is not None:
            self._fixture_owner._owned()
            require(self._root==self._fixture_owner.source_root and self.fixture_only is True, "Fixture cannot authorize production")
        else:
            require(self._root==_PROJECT and self.fixture_only is False, "Production project binding mismatch")
        with publication._directory_chain(self._audit),primitives._db_handle(self._path):
            db=sqlite3.connect(self._path.as_uri()+'?mode=rw',uri=True,isolation_level=None,timeout=.25)
            try:
                db.row_factory=sqlite3.Row
                db.execute('PRAGMA trusted_schema=OFF');db.execute('PRAGMA busy_timeout=250')
                if initialize:require(db.execute('PRAGMA journal_mode=DELETE').fetchone()[0]=='delete','DELETE journal required')
                else:require(db.execute('PRAGMA journal_mode').fetchone()[0]=='delete','Unexpected journal mode')
                db.execute('PRAGMA synchronous=FULL')
                require(db.execute('PRAGMA synchronous').fetchone()[0]==2,'FULL synchronous required')
                yield db
            finally:
                if db.in_transaction:db.execute('ROLLBACK')
                db.close()

    def _event(self,db,op,h,state,receipt):
        last=db.execute('SELECT seq,sha FROM events ORDER BY seq DESC LIMIT 1').fetchone()
        seq,prev=(last['seq']+1,last['sha']) if last else (1,'0'*64)
        body=canonical_json(dict(operation=op,horizon=h,state=state,receipt_sha=receipt))
        db.execute('INSERT INTO events VALUES (?,?,?,?)',(seq,body,prev,digest([prev,json.loads(body)])))

    def _validate(self,db):
        require(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','Operator audit corruption')
        objects=db.execute("SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
        require({r['name']:r['sql'] for r in objects if r['type']=='table'}=={s.split()[2]:s for s in _DDL}
                and all(r['type']=='table' for r in objects),'Unexpected audit schema/triggers')
        require([r[0] for r in db.execute('SELECT body FROM metadata')]==[self._meta],'Approval evidence/scope changed')
        replay={};prev='0'*64
        for i,e in enumerate(db.execute('SELECT * FROM events ORDER BY seq'),1):
            b=json.loads(e['body']);key=(b['operation'],b['horizon'])
            require(e['seq']==i and e['previous_sha']==prev and e['sha']==digest([prev,b]),'Audit event chain mismatch')
            old=replay.get(key)
            require((old is None and b['state']=='RESERVED') or (old is not None and (old[0],b['state']) in
                (('RESERVED','ACTIVE'),('ACTIVE','CONSUMED'),('RESERVED','RECOVERY_REQUIRED'),('ACTIVE','RECOVERY_REQUIRED'))),
                'Replay/illegal approval transition')
            require((b['state']=='CONSUMED' and type(b['receipt_sha']) is str and len(b['receipt_sha'])==64)
                    or (b['state']!='CONSUMED' and b['receipt_sha'] is None),'Invalid consumption evidence')
            replay[key]=(b['state'],b['receipt_sha']);prev=e['sha']
        rows={(r['operation'],r['horizon']):dict(r) for r in db.execute('SELECT * FROM operations')}
        claims={(x['operation'],x['horizon']):x['destination'] for x in json.loads(self._scope_raw)['destinations']}
        require(set(rows)==set(claims)==set(replay) and all(rows[k]['destination']==claims[k]
                and (rows[k]['state'],rows[k]['receipt_sha'])==replay[k] for k in rows),'Audit operations/scope mismatch')
        return rows

    def _assert_scope(self,root,evidence,*,fresh=True):
        require(Path(root)==self._root,'Wrong approved project root')
        scope=json.loads(self._scope_raw)
        require(self._code_stamp==_code_stamp(scope['implementation']['files']), 'Final implementation files changed during approval')
        if not fresh:
            # MetadataPlanResult and every nested cohort row/identity are frozen
            # immutable values, fully authenticated before activation. Reusing
            # THIS exact object avoids reserializing 22k rows per handle open.
            h=evidence.authorized_plan.plan.contract.horizon
            require(self._active_evidence.get(h) is evidence,'Unactivated or substituted metadata evidence')
            return
        p=io.materializer._plan(evidence)
        if fresh:
            require(scope['implementation']==implementation(),'Materializer/Final implementation identity changed')
        require(scope['historical']==dict(HISTORICAL_ITEMS) and scope['policy_sha256']==io.POLICY_SHA256,
                'Historical source/freeze/policy binding mismatch')
        require(_entry(evidence)==next(x for x in scope['plans'] if x['horizon']==p.contract.horizon),
                'Source/PLAN_ONLY/membership/count scope mismatch')
        if not self.fixture_only:io._known_binding(evidence,self.final_run_id)

    def plan_sha(self,h):
        return next(x['plan_sha256'] for x in json.loads(self._scope_raw)['plans'] if x['horizon']==h)

    def begin(self,root,evidence):
        self._assert_scope(root,evidence);h=evidence.authorized_plan.plan.contract.horizon
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE');rows=self._validate(db)
            require(all(rows[(op,h)]['state']=='RESERVED' for op in OPERATIONS),'Replay/duplicate horizon or RECOVERY_REQUIRED')
            for op in OPERATIONS:
                db.execute("UPDATE operations SET state='ACTIVE' WHERE operation=? AND horizon=?",(op,h))
                self._event(db,op,h,'ACTIVE',None)
            self._validate(db);db.execute('COMMIT')
        self._active_evidence[h]=evidence

    def authorize(self,root,evidence,operation,horizon,destination):
        require(type(operation) is str and operation in OPERATIONS and type(horizon) is int and horizon in (1,3,6),
                'Only exact cohort operations/horizons allowed; no fitting/evaluation/Test')
        require(evidence.authorized_plan.plan.contract.horizon==horizon,'Wrong horizon')
        self._assert_scope(root,evidence,fresh=False)
        with self._connect() as db:
            db.execute('BEGIN');row=self._validate(db)[(operation,horizon)]
            require(row['state']=='ACTIVE' and row['destination']==destination,'Wrong destination/replayed/inactive operation')

    def finish(self,root,evidence,prepared,receipt):
        self._assert_scope(root,evidence)
        h=evidence.authorized_plan.plan.contract.horizon
        destination=f'ml/models/final_runs/{self.final_run_id}/cohorts/horizon_{h}h'
        def guard():
            self.authorize(root,evidence,OPERATIONS[0],h,destination+'/content.parquet')
            self.authorize(root,evidence,OPERATIONS[1],h,destination)
        guard()
        require(type(receipt) is publication.PublicationReceipt and receipt.destination==str(self._root/destination)
                and receipt.fixture_only==self.fixture_only and receipt.status=='PUBLISHED_UNCOMMITTED','Invalid publication receipt')
        raw=io._read(self._root/destination/io.MANIFEST_NAME,guard)
        body=publication._decode(raw)
        io._readback(self._root/destination,prepared,self.final_run_id,guard=guard,fixture_only=self.fixture_only,manifest=body)
        require(body['manifest_sha256']==receipt.manifest_sha256,'Receipt/content mismatch')
        proof=digest(dict(manifest_sha256=body['manifest_sha256'],content_sha256=body['content_sha256'],
                         inventory_sha256=body['artifact_inventory_sha256']))
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE');rows=self._validate(db)
            require(all(rows[(op,h)]['state']=='ACTIVE' for op in OPERATIONS),'Already consumed/inactive')
            for op in OPERATIONS:
                db.execute("UPDATE operations SET state='CONSUMED',receipt_sha=? WHERE operation=? AND horizon=?",(proof,op,h))
                self._event(db,op,h,'CONSUMED',proof)
            self._validate(db);db.execute('COMMIT')

    def interrupt(self):
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE');rows=self._validate(db)
            for (op,h),row in rows.items():
                if row['state'] in ('RESERVED','ACTIVE'):
                    db.execute("UPDATE operations SET state='RECOVERY_REQUIRED' WHERE operation=? AND horizon=?",(op,h))
                    self._event(db,op,h,'RECOVERY_REQUIRED',None)
            self._validate(db);db.execute('COMMIT')

    def status(self):
        with self._connect() as db:
            db.execute('BEGIN');return self._validate(db)


def _confirm_fixture(owner,final_run_id,report,replies):
    """Test-only input seam, cannot mint a capability outside owned Temp."""
    owner._owned();scope=_scope(owner.source_root,final_run_id,report,fixture_owner=owner)
    answers=iter(replies)
    _answers(final_run_id,lambda:next(answers,''),lambda text:None,scope)
    return LocalCohortSession._create(owner.source_root,scope,fixture_owner=owner)


def _production_context(final_run_id):
    run.validate_run_id(final_run_id)
    root=_PROJECT
    # Official read-only CV validator; no claim that a SHA is a signature.
    sys.path[:0]=[str(root/'ml/src'),str(root/'ml/src/cv_comparison')]
    from compare_cv_models import open_checkpoint
    import cv_runner
    with open_checkpoint('tabular_cv_v1') as (store,protocol):
        require(cv_runner.file_sha(store.path/'checkpoint.sqlite3')==dict(HISTORICAL_ITEMS)['cv_checkpoint_sha256'],
                'CV checkpoint differs from frozen baseline')
        require(len(store.attempts())==144 and store.db.execute('SELECT count(*) FROM events').fetchone()[0]==288,
                'CV attempt/event baseline changed')
        for f in ('minimal','core','extended'):
            for h in (1,3,6):
                for a in ('random_forest','xgboost','svr','mlp'):
                    require(cv_runner.select_cell(store,protocol,a,f,h)['status']=='selected','Frozen selection is not eligible')
    raw=(root/'ml/data/splits/_split_manifest.json').read_bytes()
    roster=tuple(sorted(p for h in (1,3,6) for p in io.metadata.published_roster(raw,h)))
    report=io.preflight_only(root,manifest_raw=raw,file_roster=roster)
    scope=_scope(root,final_run_id,report)
    _vacant(root,final_run_id)
    return report,scope


def main(argv=None):
    parser=argparse.ArgumentParser(description='Local operator cohort execution only; no preprocessing/model fitting.')
    parser.add_argument('mode',choices=('preflight','execute'))
    parser.add_argument('--final-run-id',required=True)
    args=parser.parse_args(argv)
    try:
        if args.mode=='execute':_interactive_console()  # No pipe can reach data or approval writes.
        report,scope=_production_context(args.final_run_id)
        if args.mode=='preflight':
            print(canonical_json(dict(metadata=report.summary(),scope=json.loads(scope),approval='NOT_REQUESTED',output_created=False)))
            return 0
        # Factory reauthenticates and prompts on actual console before any write.
        session=LocalCohortSession._create(_PROJECT,scope)
        try:
            receipts=[io.execute_local_materialization(_PROJECT,evidence=e,operator_session=session) for e in report.plans]
            require(all(r['state']=='CONSUMED' for r in session.status().values()),'Incomplete batch; separate audit required')
            print(canonical_json(dict(status='COHORTS_PUBLISHED_UNCOMMITTED',final_run_id=args.final_run_id,
                audit=str(session._path),destinations=[r.destination for r in receipts],approved_for_final_training=False)))
            session._closed=True
            return 0
        except BaseException:
            session.interrupt()
            raise
    except (ContractError,OSError,sqlite3.Error) as exc:
        print('BLOCKED: '+str(exc),file=sys.stderr)
        return 1


if __name__=='__main__':
    # -m loads this file as __main__. Mint sessions in the canonical module so
    # exact class and process-token identities match the I/O guard's import.
    from importlib import import_module
    raise SystemExit(import_module('ml.final_v1.local_cohort_execution').main())
