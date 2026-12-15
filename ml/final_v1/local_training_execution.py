"""Local single-operator Final training entrypoint; no new approval ledger.

The existing console guard mints a live canonical class/token/PID session.
Confirmation evidence lives in the existing Final checkpoint. Its PENDING ->
RUNNING -> terminal transition provides durable per-cell no-replay. Checksums
are audit bindings, not signatures or protection against hostile same-user code.
No cohort/preprocessing approval, remote provider or caller dict grants fitting.
"""
import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

from . import final_training_runner as runner
from .policy import ContractError, EXPERIMENT, LOCATION, canonical_json, digest

OPERATIONS=('FINAL_MODEL_FIT','FINAL_CHECKPOINT_MUTATION')
REHEARSAL_RUN='final_v1_rehearsal_001'
REHEARSAL_RUNS=frozenset((REHEARSAL_RUN,'final_v1_rehearsal_002'))
OFFICIAL_TRAIN_RUN='final_v1_train_001'
REHEARSAL_CELL='random_forest__extended__1'
_TOKEN=object()


def require(value,message):
    if not value:raise ContractError(message)


def scope(root,plan,training_id,*,only=None,resume=False,ack_interrupted=False,max_new_fits=None,task_ids=None):
    require(type(plan) is runner.TrainingPlan,'Typed authenticated frozen plan required')
    b=plan.validate();root=Path(root)
    require(root.is_absolute() and '..' not in root.parts,'Canonical project root required')
    runner.contracts.validate_run_id(training_id)
    if only is not None:
        require(only==REHEARSAL_CELL and training_id in REHEARSAL_RUNS,
                'Resource rehearsal is limited to the approved RF/Extended/+1h run namespaces')
    else:require(training_id in (runner.RUN,OFFICIAL_TRAIN_RUN),
                 'Official 36 fits must use an explicitly approved Final training namespace')
    if max_new_fits is None:max_new_fits=1 if only is not None else 36
    require(type(max_new_fits) is int and 1<=max_new_fits<=(1 if only is not None else 36),
            'Invalid exact new-fit limit')
    require(type(resume) is bool and type(ack_interrupted) is bool and (not ack_interrupted or resume),'Explicit resume required for interrupted inspection')
    available=[t for t in b['tasks'] if only is None or t['id']==only]
    ids=[t['id'] for t in available[:max_new_fits]] if task_ids is None else task_ids
    require(type(ids) is list and len(ids)==max_new_fits and len(set(ids))==len(ids)
            and set(ids).issubset({t['id'] for t in available}),'Exact pending fit scope required')
    tasks=[t for t in available if t['id'] in ids]
    base=runner._training_path(root,b['final_run_id'],training_id)
    claims=[dict(task=t,preprocessing=b['states'][t['feature_set']+'/'+str(t['horizon'])],
        model_destination=runner._model_path(base,t).relative_to(root).as_posix(),
        checkpoint_destination=(base/'checkpoint.sqlite3').relative_to(root).as_posix()) for t in tasks]
    return dict(schema='tlcn.local_final_training_scope',version=1,experiment_id=EXPERIMENT,location=LOCATION,
        root=str(root),cohort_run_id=b['final_run_id'],training_run_id=training_id,
        purpose='RESOURCE_REHEARSAL' if only else 'FINAL_TRAINING',counts_as_official_final_fit=only is None,
        only=only,max_tasks=max_new_fits,max_new_fits=max_new_fits,task_ids=ids,resume=resume,ack_interrupted=ack_interrupted,
        operations=list(OPERATIONS),plan_sha256=plan.sha256,historical=b['historical'],
        selection_reference=b['selection_reference'],implementation=b['implementation'],resources=b['resources'],
        claims=claims,fixture_only=b['fixture_only'],trust_model='LOCAL_INTERACTIVE_SINGLE_OPERATOR',
        denied=['TEST_READ','VALIDATION_EVALUATION','FINAL_PREPROCESSING_FIT','RETRY','OVERWRITE','HYPERPARAMETER_CHANGE'])


def _availability(root,plan,training_id,*,only=None,resume=False,ack_interrupted=False,max_new_fits=None):
    base=runner._training_path(root,plan.body['final_run_id'],training_id)
    ids=None
    if resume:
        status=runner.checkpoint_status(base/'checkpoint.sqlite3')
        require(status['only']==only and status['plan_sha256']==plan.sha256,'Checkpoint rehearsal/plan scope mismatch')
        pending=[r['id'] for r in status['records'] if r['status']=='PENDING' and (only is None or r['id']==only)]
        limit=(1 if only is not None else len(pending)) if max_new_fits is None else max_new_fits
        require(len(pending)>=limit,'Not enough PENDING cells for this confirmed fit limit; terminal cells are never retried')
        ids=pending[:limit]
    else:limit=(1 if only is not None else 36) if max_new_fits is None else max_new_fits
    claim=scope(root,plan,training_id,only=only,resume=resume,ack_interrupted=ack_interrupted,
                max_new_fits=limit,task_ids=ids)
    with runner.prep.io.publication._directory_chain(root):
        for parent in reversed(base.parents):
            if parent.is_relative_to(root) and os.path.lexists(parent):
                with runner.prep.io.publication._directory_handle(parent):pass
        if os.path.lexists(base):
            with runner.prep.io.publication._directory_handle(base):pass
        if resume:
            require(bool(claim['claims']),'No unattempted cells; terminal fits must never be retried')
        else:
            if only is not None:require(not os.path.lexists(base),'Rehearsal namespace already used; inspect, never overwrite')
            require(not any(os.path.lexists(base/p) for p in ('checkpoint.sqlite3','models','evidence')),
                    'Final model/checkpoint/evidence exists; explicit inspected resume required')
    return claim


def _answers(claim,reader,writer):
    run_id=claim['training_run_id'];one=claim['only'] is not None
    first=('APPROVE REHEARSAL ' if one else 'APPROVE FINAL TRAINING ')+run_id
    second=('FIT 1 FROZEN RF EXTENDED 1H ONLY' if one else
            (f'FIT NEXT {claim["max_new_fits"]} PENDING FROZEN FINAL MODELS ONLY'
             if claim['resume'] else f'FIT {claim["max_new_fits"]} FROZEN FINAL MODELS ONLY'))
    writer('Review exact Train-only model/checkpoint write scope. No Validation/Test/preprocessing fit:\n')
    writer(json.dumps(claim,sort_keys=True,indent=2,ensure_ascii=True,allow_nan=False)+'\n')
    for expected in (first,second):
        writer('Type exactly '+expected+': ')
        require(reader().rstrip('\r\n')==expected,'Operator did not confirm exact training run and fit scope')
    return [first,second]


def validate_confirmation_history(raw,plan,path,only):
    """Read-only audit validation; this function never issues a capability."""
    history=json.loads(raw);require(type(history) is list and history and canonical_json(history)==raw,'Invalid local confirmation history')
    previous='0'*64;nonces=set()
    for entry in history:
        require(set(entry)=={'previous_sha256','evidence','sha256'},'Invalid confirmation envelope')
        evidence=entry['evidence'];claim=evidence['scope']
        require(entry['previous_sha256']==previous and entry['sha256']==digest(dict(previous_sha256=previous,evidence=evidence)),
                'Local confirmation chain checksum mismatch')
        expected=scope(Path(claim['root']),plan,path.parent.name,only=only,resume=claim['resume'],ack_interrupted=claim['ack_interrupted'],
                       max_new_fits=claim['max_new_fits'],task_ids=claim['task_ids'])
        require(claim==expected and Path(claim['root'])/claim['claims'][0]['checkpoint_destination']==path,'Confirmation plan/run/path scope changed')
        require(set(evidence)=={'scope','scope_sha256','operator','pid','session_nonce','confirmed_at','confirmations','evidence_kind'},'Invalid confirmation evidence schema')
        require(evidence['scope_sha256']==digest(claim) and evidence['session_nonce'] not in nonces
                and len(evidence['session_nonce'])==32 and type(evidence['pid']) is int and evidence['pid']>0
                and type(evidence['operator']) is str and evidence['operator'],'Invalid/replayed operator evidence')
        require(evidence['evidence_kind']==('SYNTHETIC_OPERATOR_SIMULATION' if plan.body['fixture_only'] else 'LOCAL_CONSOLE_CONFIRMATION_NOT_DIGITAL_SIGNATURE'),
                'Fixture/production evidence mismatch')
        expected_answers=_answers(claim,iter(evidence['confirmations']).__next__,lambda text:None)
        require(evidence['confirmations']==expected_answers,'Wrong stored confirmations')
        require(datetime.fromisoformat(evidence['confirmed_at']).tzinfo is not None,'Missing approval UTC clock')
        nonces.add(evidence['session_nonce']);previous=entry['sha256']
    return history


class LocalTrainingSession:
    """Exact process-local operator capability; checkpoint is the durable record."""
    def __init__(self,*args,**kwargs):raise ContractError('Use interactive training CLI; caller-issued permission denied')

    @classmethod
    def _create(cls,root,plan,training_id,*,owner=None,only=None,resume=False,ack_interrupted=False,max_new_fits=None):
        if owner is None:
            runner.local.local._interactive_console() # Before source/context/value/output I/O.
            require(Path(root)==runner.ROOT and plan.body['fixture_only'] is False,'Production root/plan required')
            require(runner.production_plan().raw==plan.raw,'Fresh authenticated selections/cohorts/states required')
        else:
            require(type(owner) is runner.SyntheticTrainingRun,'Exact owned Temp training fixture required')
            owner.guard();require(Path(root)==owner.root and owner.plan.raw==plan.raw,'Fixture cannot reach production')
        claim=_availability(Path(root),plan,training_id,only=only,resume=resume,ack_interrupted=ack_interrupted,max_new_fits=max_new_fits)
        if owner is None:
            confirmations=_answers(claim,sys.__stdin__.readline,lambda text:(sys.__stdout__.write(text),sys.__stdout__.flush()))
            require(runner.production_plan().raw==plan.raw,'Authenticated scope changed during confirmation')
            require(_availability(Path(root),plan,training_id,only=only,resume=resume,ack_interrupted=ack_interrupted,max_new_fits=max_new_fits)==claim,'Output namespace changed')
        else:
            confirmations=[('APPROVE REHEARSAL ' if only else 'APPROVE FINAL TRAINING ')+training_id,
                ('FIT 1 FROZEN RF EXTENDED 1H ONLY' if only else
                 (f'FIT NEXT {claim["max_new_fits"]} PENDING FROZEN FINAL MODELS ONLY' if resume else
                  f'FIT {claim["max_new_fits"]} FROZEN FINAL MODELS ONLY'))]
        self=object.__new__(cls)
        self._token=_TOKEN;self._pid=os.getpid();self._closed=False;self._used=False
        self._root=Path(root);self._plan=plan;self._owner=owner;self.fixture_only=owner is not None
        self._raw=canonical_json(claim).encode();self._stamp=runner.local.local._code_stamp(claim['implementation']['files'])
        self._evidence=canonical_json(dict(scope=claim,scope_sha256=digest(claim),operator=getpass.getuser(),pid=self._pid,
            session_nonce=uuid.uuid4().hex,confirmed_at=datetime.now(timezone.utc).isoformat(),confirmations=confirmations,
            evidence_kind='SYNTHETIC_OPERATOR_SIMULATION' if self.fixture_only else 'LOCAL_CONSOLE_CONFIRMATION_NOT_DIGITAL_SIGNATURE')).encode()
        return self

    def authorize(self,root,plan,training_id,operation,destination,*,task=None,only=None,resume=False,ack_interrupted=False):
        require(type(self) is LocalTrainingSession and self._token is _TOKEN and self._pid==os.getpid() and not self._closed,
                'Exact live canonical training session/token/process required')
        require(type(operation) is str and operation in OPERATIONS,'Only exact model fit and Final checkpoint mutation permitted')
        require(Path(root)==self._root and type(plan) is runner.TrainingPlan and plan.raw==self._plan.raw,'Wrong training root/plan')
        if self._owner is None:require(self._root==runner.ROOT and self.fixture_only is False and not plan.body['fixture_only'],'No synthetic production approval')
        else:self._owner.guard();require(self._root==self._owner.root and self.fixture_only is True,'Owned Temp scope required')
        # The immutable plan and exact scope bytes were fully validated at
        # confirmation. Re-validate the plan once per workflow guard, rather
        # than parsing both frozen YAML files again for EACH of 36 claims.
        claim=json.loads(self._raw)
        require(claim['plan_sha256']==plan.sha256 and claim['training_run_id']==training_id and claim['only']==only
                and claim['resume'] is resume and claim['ack_interrupted'] is ack_interrupted
                and claim['operations']==list(OPERATIONS) and json.loads(self._evidence)['scope']==claim,'Operator scope changed')
        require(self._stamp==runner.local.local._code_stamp(claim['implementation']['files']),'Training implementation changed during approval')
        if operation=='FINAL_CHECKPOINT_MUTATION':require(destination==claim['claims'][0]['checkpoint_destination'],'Wrong exact Final checkpoint destination')
        else:
            require(task is not None and any(c['task']==task and c['model_destination']==destination for c in claim['claims']),
                    'Wrong exact frozen task/horizon/features/model destination')
        return claim

    def execute(self,root,plan,training_id,*,only=None,resume=False,ack_interrupted=False,max_tasks=None,backend=None,inject=None):
        claim=json.loads(self._raw)
        require(not self._used,'Training session already used; no replay/automatic retry')
        require(max_tasks in (None,claim['max_new_fits']),'Cannot expand or silently reduce approved fit scope')
        require(self.fixture_only or (backend is None and inject is None),'No caller backend/failure injection in production')
        def guard():
            plan.validate()
            self.authorize(root,plan,training_id,OPERATIONS[1],claim['claims'][0]['checkpoint_destination'],only=only,resume=resume,ack_interrupted=ack_interrupted)
            for c in claim['claims']:
                self.authorize(root,plan,training_id,OPERATIONS[0],c['model_destination'],task=c['task'],only=only,resume=resume,ack_interrupted=ack_interrupted)
        guard();self._used=True
        backend=backend or (runner.NativeSyntheticBackend() if self.fixture_only else runner.DockerBackend())
        loader=lambda t:runner.prepared_input(Path(root),plan,t,owner=self._owner.fixture.owner if self.fixture_only else None)
        try:
            if not self.fixture_only:runner.cv.Docker().preflight(runner.protocol())
            return runner._run(Path(root),plan,training_id,loader,backend,guard=guard,only=only,resume=resume,
                ack_interrupted=ack_interrupted,max_tasks=claim['max_tasks'],local_confirmation=json.loads(self._evidence),
                inject=inject or (lambda point,path:None))
        finally:self._closed=True


def _confirm_fixture(training,replies,*,only=REHEARSAL_CELL,training_id=REHEARSAL_RUN,resume=False,ack_interrupted=False,max_new_fits=None):
    require(type(training) is runner.SyntheticTrainingRun,'Exact owned Temp fixture required');training.guard()
    claim=_availability(training.root,training.plan,training_id,only=only,resume=resume,ack_interrupted=ack_interrupted,max_new_fits=max_new_fits)
    _answers(claim,iter(replies).__next__,lambda text:None)
    return LocalTrainingSession._create(training.root,training.plan,training_id,owner=training,only=only,resume=resume,
                                        ack_interrupted=ack_interrupted,max_new_fits=max_new_fits)


def main(argv=None):
    parser=argparse.ArgumentParser(description='Interactive local Final fits; plan/preflight/status never fit or create output.')
    parser.add_argument('mode',choices=('plan','preflight','run','rehearsal-plan','rehearsal-preflight','rehearsal','status'))
    parser.add_argument('--training-run-id');parser.add_argument('--cell',nargs=3)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--ack-interrupted',action='store_true')
    parser.add_argument('--max-new-fits',type=int)
    args=parser.parse_args(argv);rehearsal=args.mode.startswith('rehearsal')
    training_id=args.training_run_id or (REHEARSAL_RUN if rehearsal else runner.RUN)
    only=REHEARSAL_CELL if rehearsal else None
    try:
        if args.mode in ('run','rehearsal'):runner.local.local._interactive_console()
        require(args.cell is None or (rehearsal and args.cell==['random_forest','extended','1']),'First rehearsal supports RF/Extended/+1h only')
        if args.mode=='status':
            print(canonical_json(runner.checkpoint_status(runner._training_path(runner.ROOT,runner.RUN,training_id)/'checkpoint.sqlite3')));return 0
        plan=runner.production_plan()
        claim=_availability(runner.ROOT,plan,training_id,only=only,resume=args.resume,
                            ack_interrupted=args.ack_interrupted,max_new_fits=args.max_new_fits)
        if args.mode not in ('run','rehearsal'):
            if args.mode in ('preflight','rehearsal-preflight'):runner.cv.Docker().preflight(runner.protocol())
            disk=shutil.disk_usage(runner.ROOT)
            print(canonical_json(dict(status='PREFLIGHT_ONLY_PASS' if args.mode.endswith('preflight') else 'PLAN_ONLY',scope=claim,
                disk_free_bytes=disk.free,approval='NOT_REQUESTED',output_created=False,feature_target_values_read=False)))
            return 0
        session=LocalTrainingSession._create(runner.ROOT,plan,training_id,only=only,resume=args.resume,
                                             ack_interrupted=args.ack_interrupted,max_new_fits=args.max_new_fits)
        result=runner.execute_production(plan,training_id,operator_session=session,only=only,resume=args.resume,
            ack_interrupted=args.ack_interrupted,max_tasks=claim['max_tasks'])
        print(canonical_json(dict(status='REHEARSAL_TERMINAL' if rehearsal else 'FINAL_BATCH_TERMINAL',result=result,
            counts_as_official_final_fit=not rehearsal,validation_evaluated=False,test_accessed=False)))
        return 0
    except (ContractError,OSError,ValueError,runner.sqlite3.Error) as exc:
        print('BLOCKED: '+str(exc),file=sys.stderr);return 1


if __name__=='__main__':
    from importlib import import_module
    raise SystemExit(import_module('ml.final_v1.local_training_execution').main())
