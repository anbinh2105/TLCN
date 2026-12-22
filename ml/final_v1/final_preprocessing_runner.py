"""Final-only Train preprocessing using the unchanged historical numeric engine.

One JSON numeric state per feature-set/horizon, four algorithm views. No pickle,
estimator, Spark session, historical-state loading, Validation fitting or Test.
Production entry is gated by the existing exact PREPROCESSING approval verifier;
cohort operator approval does not grant that operation. Synthetic publication
is restricted to an existing owned Temp cohort fixture, without a test_mode flag.
"""
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import uuid

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from . import production_cohort_io as io
from . import approval_provisioning as approval
from . import final_run_contract as run
from .policy import ContractError, HISTORICAL_ITEMS, EXPERIMENT, LOCATION, canonical_json, digest
from .cohort import membership_digest, wall_time
from .materialization_authorization import KNOWN_PLANS

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT/'ml/src'))
import preprocessing as prep
import common

ENGINE_FILES = (("ml/src/preprocessing.py", "37d3fc86afdbbfc35cfbf2303f0f15bced98f4e8e9bb00565231f52e899456ae"),
                ("ml/src/common.py", "89d49993fdc2b184cf378d883606a6728776780bb1598e914efa53df2174e7d9"))
FEATURE_SHA = dict(HISTORICAL_ITEMS)['feature_manifest_sha256']
PROTOCOL_SHA = dict(HISTORICAL_ITEMS)['historical_protocol_sha256']
G4_CONTENT = {
    1: "2a1eb247153da04eb3e9d388df27ca831e3be616cc140d2cd0903c585dfc08b9",
    3: "9202650d06056ccc4c54ced3f9654736abc3a58a3941cf16e1062cd068a75736",
    6: "521af7cadbf151232b58635807d89651a7b59fbc8c6c700ae6b3ac356a484a74"}
G4_MANIFEST = {1:"f03fec396086063d14aafe40ee17e43af00dbc66516231c4b4d3487ee4c33a1e",
               3:"6046d9248d8741fca2a2576585cfca21dabb602676c9ddfb2306b5bfc04c3858",
               6:"d36b62249effc00b7c6725829b35655a8b74f3a83ea933456105d0135f4ab5af"}
FEATURE_SETS = ('minimal','core','extended')
COMBINATIONS = tuple((f,h) for f in FEATURE_SETS for h in (1,3,6))
STATE_NAME, META_NAME = 'state.json', 'state_manifest.json'


def require(value, message):
    if not value: raise ContractError(message)


def sha(raw): return hashlib.sha256(raw).hexdigest()


def _engine_identity():
    require(Path(prep.__file__).resolve()==ROOT/'ml/src/preprocessing.py'
            and Path(common.__file__).resolve()==ROOT/'ml/src/common.py','Historical module path collision')
    for name,expected in ENGINE_FILES:
        require(sha((ROOT/name).read_bytes())==expected,'Historical preprocessing implementation changed')
    return dict(ENGINE_FILES)


def _runtime():
    import sklearn
    return dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__)


@dataclass(frozen=True)
class FrozenPreprocessing:
    features: tuple
    feature_sha256: str
    protocol_sha256: str
    policy_raw: bytes
    feature_raw: bytes
    protocol_raw: bytes

    @classmethod
    def from_bytes(cls, feature_raw, protocol_raw):
        require(type(feature_raw) is bytes and sha(feature_raw)==FEATURE_SHA,'Frozen feature manifest checksum mismatch')
        require(type(protocol_raw) is bytes and sha(protocol_raw)==PROTOCOL_SHA,'Historical preprocessing protocol checksum mismatch')
        _engine_identity()
        selection=yaml.safe_load(feature_raw);protocol=yaml.safe_load(protocol_raw)
        names=common.validate_feature_selection(selection,EXPERIMENT,selection['feature_sets']['extended']['columns'])
        expected=dict(source='authenticated_pinned_train_split_only',official_full_train_states_in_cv='prohibited',
            median='exact_train_fold_only',indicators='selective_null_nan_train_fold_only_manifest_order',
            scaling='train_fold_numeric_only_svr_mlp',indicators_scaled=False,all_missing_or_infinity='fail_closed',
            state_storage='memory_only',dimensions='dynamic_per_fold_not_official_14_26_40')
        require(protocol['preprocessing']==expected and protocol['experiment_id']==EXPERIMENT,'Unexpected preprocessing rules')
        return cls(tuple((f,tuple(names[f])) for f in FEATURE_SETS),sha(feature_raw),sha(protocol_raw),
                   canonical_json(prep.STATE_POLICY).encode(),feature_raw,protocol_raw)

    def names(self, feature_set, horizon):
        require(type(horizon) is int and horizon in (1,3,6) and feature_set in FEATURE_SETS,'Wrong feature-set/horizon')
        require(self.feature_sha256==FEATURE_SHA and self.protocol_sha256==PROTOCOL_SHA
                and self.policy_raw==canonical_json(prep.STATE_POLICY).encode(),'Preprocessing config changed')
        require(sha(self.feature_raw)==FEATURE_SHA and sha(self.protocol_raw)==PROTOCOL_SHA,'Frozen config content changed')
        selection=yaml.safe_load(self.feature_raw)
        require(self.features==tuple((f,tuple(selection['feature_sets'][f]['columns'])) for f in FEATURE_SETS),
                'Ordered features differ from frozen manifest bytes')
        return dict(self.features)[feature_set]

    @property
    def sha256(self):
        return digest(dict(features={k:list(v) for k,v in self.features},feature_sha256=self.feature_sha256,
            protocol_sha256=self.protocol_sha256,policy=json.loads(self.policy_raw),engine_files=_engine_identity(),
            final_boundary_policy_sha256=io.POLICY_SHA256,target_column='target_water_level',categorical_encoding='none'))


@dataclass(frozen=True)
class FitContext:
    raw: bytes
    @property
    def payload(self): return io.publication._decode(self.raw)
    @property
    def sha256(self): return sha(self.raw)


def _metadata_rows(table, h, split):
    for name in io.metadata.TIMES:
        t=table[name].type
        require(pa.types.is_timestamp(t) and t.unit=='ns' and t.tz is None,'Unsupported timestamp representation')
    rows=io.metadata._rows(table.select(list(io.metadata.METADATA_COLUMNS)),pa)
    keys=[(r.location_id,r.forecast_origin,r.horizon_hours) for r in rows]
    require(rows and len(set(keys))==len(keys),'Empty/duplicate keys')
    start,end=(datetime(2021,1,1),datetime(2024,1,1)) if split=='train' else (datetime(2024,1,1),datetime(2025,1,1))
    require(split in ('train','validation'),'Test/unknown split forbidden')
    for r in rows:
        require(r.location_id==LOCATION and r.horizon_hours==h and r.split==split and r.experiment_id==EXPERIMENT
                and r.target_is_valid is True and r.target_usable is True,'Wrong row scope/flags/location')
        require(start<=r.target_time<end and r.target_time-r.forecast_origin==timedelta(hours=h)
                and r.forecast_origin-r.feature_cutoff_time==timedelta(hours=1),'Temporal membership/alignment violation')
    return rows


def _frame(table, config, feature_set, h, *, split):
    names=config.names(feature_set,h)
    require(set(prep.SAMPLE_COLUMNS)|set(names)<=set(table.column_names),'Missing selected feature/sample columns')
    _metadata_rows(table,h,split)
    for name in (*names,'target_water_level'):
        t=table[name].type
        require(pa.types.is_floating(t) or pa.types.is_integer(t),'Numeric predictor/target required; no categorical coercion')
    # Provenance/quality metadata cannot enter X; y is checked/copied, never fit.
    return table.select(list(prep.SAMPLE_COLUMNS)+list(names)).to_pandas()


def _authenticate(artifacts, config, feature_set, h, *, fixture_owner=None):
    """Authenticate all bytes BEFORE decoding feature/target values."""
    names=config.names(feature_set,h)
    require(type(artifacts) is dict and set(artifacts)=={io.CONTENT_NAME,io.MANIFEST_NAME,
        'source_references.json','excluded_rows.json','boundary_evidence.json'},'Exact cohort inventory required')
    require(all(type(v) is bytes for v in artifacts.values()),'Immutable artifact bytes required')
    m=io.publication._decode(artifacts[io.MANIFEST_NAME]);body=m.copy();checksum=body.pop('manifest_sha256',None)
    require(checksum==digest(body),'Cohort manifest checksum mismatch')
    require(m['schema_name']=='tlcn.final_cohort_io_materialization' and m['schema_version']==1
            and m['experiment_id']==EXPERIMENT and m['horizon']==h and m['location']==LOCATION,'Wrong cohort identity')
    require(m['historical']==dict(HISTORICAL_ITEMS) and m['policy_sha256']==io.POLICY_SHA256,'Wrong source/policy/frozen selection')
    require(m['materialization_status']=='MATERIALIZED_VERIFIED' and m['boundary']=='PASS_ON_READBACK'
            and m['approved_for_final_training'] is False,'G4 content/boundary evidence missing')
    inventory=[dict(path=n,sha256=sha(artifacts[n]),size_bytes=len(artifacts[n])) for n in sorted(set(artifacts)-{io.MANIFEST_NAME})]
    require(inventory==m['artifact_inventory'] and digest(inventory)==m['artifact_inventory_sha256'],'Cohort inventory checksum mismatch')
    require(sha(artifacts[io.CONTENT_NAME])==m['content_sha256'],'Cohort content SHA mismatch')
    if fixture_owner is None:
        require(m['final_run_id']=='final_v1_cohorts_002' and m['fixture_only'] is False
                and m['content_sha256']==G4_CONTENT[h] and checksum==G4_MANIFEST[h],'Published G4 reference mismatch')
        reference=next(x for x in KNOWN_PLANS if x.horizon==h)
        require(all(m[k]==getattr(reference,k) for k in ('plan_sha256','original_membership_sha256',
            'retained_membership_sha256','excluded_membership_sha256','validation_membership_sha256')),'G4 membership/PLAN_ONLY mismatch')
    else:
        require(type(fixture_owner) is io.SyntheticCohortIO,'Exact owned fixture required')
        fixture_owner._owned()
        require(m['fixture_only'] is True and m['final_run_id'].startswith('synthetic_')
                and m['content_sha256'] not in G4_CONTENT.values(),'Real cohort cannot be fitted by synthetic entry')
        fresh=next(e for e in fixture_owner.preflight().plans if e.authorized_plan.plan.contract.horizon==h)
        plan=io.materializer._plan(fresh)
        require(all(m[k]==getattr(plan,k) for k in ('plan_sha256','original_membership_sha256',
            'retained_membership_sha256','excluded_membership_sha256','validation_membership_sha256')),'Fixture PLAN_ONLY/source membership mismatch')
    source=io.publication._decode(artifacts['source_references.json'])
    boundary=io.publication._decode(artifacts['boundary_evidence.json'])
    excluded=io.publication._decode(artifacts['excluded_rows.json'])
    require(source['plan_sha256']==m['plan_sha256'] and source['adapter_evidence_sha256']==m['adapter_evidence_sha256']
            and source['policy_sha256']==io.POLICY_SHA256,'Cohort source binding mismatch')
    if fixture_owner is not None:
        require(source['original_train']==plan.contract.train.payload() and source['validation_metadata']==plan.contract.validation.payload()
                and boundary['cutoff']==io.materializer.timestamp(plan.earliest_validation_cutoff), 'Actual Validation/source boundary reference mismatch')
    require(boundary['result']=='PASS' and boundary['horizon']==h and boundary['location']==LOCATION
            and boundary['retained_membership_sha256']==m['retained_membership_sha256']
            and boundary['validation_membership_sha256']==m['validation_membership_sha256'],'Boundary/source evidence mismatch')
    table=pq.ParquetFile(pa.BufferReader(artifacts[io.CONTENT_NAME])).read(use_threads=False).combine_chunks()
    rows=_metadata_rows(table,h,'train')
    require(len(rows)==m['retained_rows'] and membership_digest(rows)==m['retained_membership_sha256'],'Effective cohort rows/membership mismatch')
    cutoff=wall_time(boundary['cutoff']);latest=max(r.target_time for r in rows)
    require(latest<=cutoff and latest==wall_time(boundary['latest_retained_target']),'Final boundary violation')
    require(boundary['retained_rows']==len(rows) and boundary['excluded_rows']==m['excluded_rows']
            and m['original_rows']==len(rows)+m['excluded_rows'] and m['excluded_rows']>0,'Wrong effective/original counts; never re-purge')
    require(len(excluded['rows'])==m['excluded_rows'] and excluded['membership_sha256']==m['excluded_membership_sha256'],'Excluded reference mismatch')
    ctx=FitContext(canonical_json(dict(schema_name='tlcn.final_preprocessing_input',schema_version=1,
        final_run_id=m['final_run_id'],horizon=h,feature_set=feature_set,fit_rows=len(rows),fit_split='train',
        feature_names=list(names),feature_manifest_sha256=config.feature_sha256,protocol_sha256=config.protocol_sha256,
        config_sha256=config.sha256,cohort_content_sha256=m['content_sha256'],cohort_manifest_sha256=checksum,
        table_snapshot_sha256=io.materializer.table_binding(table),
        cohort_membership_sha256=m['retained_membership_sha256'],validation_membership_sha256=m['validation_membership_sha256'],
        validation_rows=m['validation_rows'],validation_minimum_cutoff=boundary['cutoff'],latest_fit_target=latest.isoformat(),
        policy_sha256=io.POLICY_SHA256,frozen_selection_sha256=dict(HISTORICAL_ITEMS)['frozen_selection_sha256'],
        historical_engine_files=_engine_identity(),runner_source_sha256=sha(Path(__file__).read_bytes()),
        scope='SYNTHETIC_FIXTURE' if fixture_owner is not None else 'FINAL_ONLY_EFFECTIVE_TRAIN')).encode())
    _frame(table,config,feature_set,h,split='train')
    return table,ctx


@dataclass(frozen=True)
class FinalPreprocessingState:
    raw: bytes
    context: FitContext

    def validate(self):
        p=io.publication._decode(self.raw);body=p.copy();checksum=body.pop('payload_sha256',None)
        c=self.context.payload;n=len(c['feature_names']);rows=c['fit_rows']
        require(checksum==digest(body) and p.get('schema_name')=='tlcn.final_preprocessing_state'
                and type(p.get('schema_version')) is int and p['schema_version']==1,'Final state schema/checksum mismatch; no v2 fallback')
        require(p['context']==c and p['context_sha256']==self.context.sha256 and p['policy']==prep.STATE_POLICY,'State context/config/policy mismatch')
        require(c['historical_engine_files']==_engine_identity() and c['runner_source_sha256']==sha(Path(__file__).read_bytes()),'Preprocessing implementation mismatch')
        require(p['runtime']==_runtime() and p['fit_split']=='train' and p['fit_rows']==rows,'Runtime or fit scope/rows mismatch')
        require(p['raw_feature_order']==c['feature_names'],'Raw feature ordering mismatch')
        require(type(rows) is int and rows>0 and c['feature_set'] in FEATURE_SETS and type(c['horizon']) is int
                and c['horizon'] in (1,3,6) and c['feature_manifest_sha256']==FEATURE_SHA
                and c['protocol_sha256']==PROTOCOL_SHA and c['fit_split']=='train','Invalid Final preprocessing context')
        counts=p['train_missing_counts'];selected=[name for name,count in zip(c['feature_names'],counts) if count>0]
        order=c['feature_names']+[name+'__missing' for name in selected]
        require(len(counts)==n and all(type(x) is int and 0<=x<rows for x in counts),'All-null/invalid missing counts')
        require(p['indicator_feature_names']==selected and p['indicator_count']==len(selected)
                and p['transformed_feature_order']==order and p['transformed_dimension']==len(order),'Indicator names/order/dimension mismatch')
        for v in (p['medians'],p['scaler']['mean'],p['scaler']['variance'],p['scaler']['scale']):
            a=np.asarray(v,dtype=float);require(a.shape==(n,) and np.isfinite(a).all(),'Invalid numeric state parameters')
        require(np.all(np.asarray(p['scaler']['scale'])>0) and np.all(np.asarray(p['scaler']['variance'])>=0)
                and p['scaler']['fit_rows']==rows and set(p['constant_train_features'])<=set(c['feature_names']),'Invalid scaler/constants')
        return p

    def transform(self,table,config,*,model,split='train'):
        p=self.validate();c=self.context.payload
        require(model in prep.TABULAR_MODELS and split in ('train','validation'),'No Test/unknown model transform')
        require(config.sha256==c['config_sha256'],'Wrong preprocessing config')
        require(c['feature_names']==list(config.names(c['feature_set'],c['horizon'])),'Feature ordering/context mismatch')
        rows=_metadata_rows(table,c['horizon'],split)
        expected=c['cohort_membership_sha256'] if split=='train' else c['validation_membership_sha256']
        require(membership_digest(rows)==expected,'Transform wrong cohort/horizon membership')
        if split=='validation':require(wall_time(c['latest_fit_target'])<=min(r.feature_cutoff_time for r in rows),'Validation boundary failure')
        frame=_frame(table,config,c['feature_set'],c['horizon'],split=split)
        prep._scope(frame);prep._target_guard(frame)
        matrix=prep._pandas_matrix(frame,c['feature_names']);mask=np.isnan(matrix)
        values=np.where(mask,np.asarray(p['medians']),matrix)
        if p['policy']['model_scaling'][model]:values=(values-np.asarray(p['scaler']['mean']))/np.asarray(p['scaler']['scale'])
        positions=[c['feature_names'].index(name) for name in p['indicator_feature_names']]
        values=np.concatenate([values,mask[:,positions].astype(float)],axis=1)
        require(np.isfinite(values).all() and np.isin(values[:,len(c['feature_names']):],[0,1]).all(),'Nonfinite predictors/scaled indicators')
        out=pd.concat([frame[prep.SAMPLE_COLUMNS].copy(),pd.DataFrame(values,index=frame.index,columns=p['transformed_feature_order'])],axis=1)
        require(out[prep.SAMPLE_COLUMNS].equals(frame[prep.SAMPLE_COLUMNS]),'Target/key mutation')
        return prep.PreprocessedBatch(out,tuple(c['feature_names']),tuple(p['transformed_feature_order']),
            dict(fit_split='train',fit_rows=c['fit_rows'],rows_before=len(frame),rows_after=len(out),output_all_finite=True))

    def spark_preprocessor(self):
        """Hydrate the same official RF adapter as v2; never start Spark or refit."""
        p=self.validate();engine=prep.SparkMedianPreprocessor(p['raw_feature_order'])
        engine.medians_=np.asarray(p['medians']);engine.fit_split_='train';engine.fit_rows_=p['fit_rows']
        engine.missing_counts_=p['train_missing_counts'];engine.constant_features_=p['constant_train_features']
        engine.indicator_feature_names_=p['indicator_feature_names'];engine.feature_order_=p['transformed_feature_order']
        engine.indicator_cols_=[f'__ml_missing_{i}' for i in range(p['indicator_count'])]
        return engine


def _fit(table,context,config):
    c=context.payload;frame=_frame(table,config,c['feature_set'],c['horizon'],split='train')
    require(c['feature_names']==list(config.names(c['feature_set'],c['horizon'])) and c['config_sha256']==config.sha256,'Fit preprocessing config/order mismatch')
    require(len(frame)==c['fit_rows'] and membership_digest(_metadata_rows(table,c['horizon'],'train'))==c['cohort_membership_sha256'],'Fit cohort changed')
    require(io.materializer.table_binding(table)==c['table_snapshot_sha256'],'Authenticated Train content changed before fit')
    engine=prep.MedianScalerPreprocessor(c['feature_names'],scale=True,missing_indicators=True).fit(frame)
    p=dict(schema_name='tlcn.final_preprocessing_state',schema_version=1,context=c,context_sha256=context.sha256,
        raw_feature_order=c['feature_names'],fit_split='train',fit_rows=engine.fit_rows_,policy=json.loads(config.policy_raw),
        medians=engine.imputer.statistics_.tolist(),scaler=dict(mean=engine.scaler.mean_.tolist(),variance=engine.scaler.var_.tolist(),
            scale=engine.scaler.scale_.tolist(),fit_rows=int(engine.scaler.n_samples_seen_)),
        train_missing_counts=engine.missing_counts_,constant_train_features=engine.constant_features_,
        indicator_feature_names=engine.indicator_feature_names_,indicator_count=len(engine.indicator_feature_names_),
        transformed_feature_order=engine.feature_order_,transformed_dimension=len(engine.feature_order_),runtime=_runtime())
    p['payload_sha256']=digest(p)
    state=FinalPreprocessingState(canonical_json(p).encode(),context);state.validate()
    for model in prep.TABULAR_MODELS:state.transform(table,config,model=model)
    return state


def load_state_bytes(raw,*,context,expected_sha256):
    require(type(raw) is bytes and type(expected_sha256) is str and len(expected_sha256)==64 and sha(raw)==expected_sha256,'Trusted state artifact SHA required before JSON load')
    state=FinalPreprocessingState(raw,context);state.validate();return state


def _read_bundle(root,run_id,h,guard):
    parent=root/f'ml/models/final_runs/{run_id}/cohorts/horizon_{h}h'
    result={}
    for name in (io.CONTENT_NAME,io.MANIFEST_NAME,'source_references.json','excluded_rows.json','boundary_evidence.json'):
        guard()
        with io.metadata._readonly_file(parent/name,guard) as stream:result[name]=stream.read()
    return result


def _publish(root,state,table,config,*,guard,fixture_only,inject=lambda point,path:None):
    c=state.context.payload;stage=dest=None;renamed=False
    try:
        with ExitStack() as stack:
            stack.enter_context(io.publication._directory_chain(root));parent=root
            for part in ('ml','models','final_runs',c['final_run_id'],'preprocessing',c['feature_set']):
                guard();parent=parent/part;parent.mkdir(exist_ok=True);stack.enter_context(io.publication._directory_handle(parent))
            io.publication.filesystem_contract(parent);dest=parent/f"horizon_{c['horizon']}h"
            require(not os.path.lexists(dest),'Preprocessing state exists; no overwrite/retry')
            stage=parent/('.staging-'+uuid.uuid4().hex);guard();stage.mkdir()
            with io.publication._directory_handle(stage):
                inject('after_stage',stage);io._write(stage/STATE_NAME,state.raw,guard)
                metadata=dict(schema_name='tlcn.final_preprocessing_artifact',schema_version=1,context=c,
                    state_sha256=sha(state.raw),payload_sha256=state.validate()['payload_sha256'],
                    fit_rows=c['fit_rows'],feature_order=state.validate()['transformed_feature_order'],
                    readback='PASS',checkpoint_committed=False,approved_for_final_training=False,fixture_only=fixture_only)
                metadata['manifest_sha256']=digest(metadata)
                io._write(stage/META_NAME,canonical_json(metadata).encode(),guard)
            def verify(path):
                require({p.name for p in path.iterdir()}=={STATE_NAME,META_NAME},'Partial/extra state inventory')
                with io.publication._directory_chain(path):
                    raw=io._read(path/STATE_NAME,guard);meta=io._read(path/META_NAME,guard)
                    require(meta==canonical_json(metadata).encode(),'State manifest changed')
                    loaded=load_state_bytes(raw,context=state.context,expected_sha256=metadata['state_sha256'])
                    for model in prep.TABULAR_MODELS:
                        a=state.transform(table,config,model=model);b=loaded.transform(table,config,model=model)
                        require(a.frame.equals(b.frame),'State transform read-back mismatch')
            verify(stage);inject('before_publish',stage);verify(stage)
            require(io.publication.filesystem_contract(stage)['volume_serial']==io.publication.filesystem_contract(parent)['volume_serial'],'Same-volume state publication required')
            guard()
            if not io.publication._kernel().MoveFileExW(str(stage),str(dest),8):raise ContractError('Atomic no-replace state publication refused')
            renamed=True;inject('after_publish_before_checkpoint',dest);verify(dest)
            return io.publication.PublicationReceipt('PUBLISHED_UNCOMMITTED',str(dest),str(stage),metadata['manifest_sha256'],
                digest([dict(path=STATE_NAME,sha256=sha(state.raw),size_bytes=len(state.raw))]),fixture_only=fixture_only)
    except Exception as exc:
        raise io.publication.PublicationFailure('ORPHAN_OUTPUT' if renamed else 'FAILED_VALIDATION' if isinstance(exc,ContractError) else 'INTERRUPTED',
            str(stage) if stage else None,str(dest) if dest else None,str(exc)) from exc


def fit_production(project_root,*,final_run_id,horizon,feature_set,cohort_manifest_path,content_sha256,membership_sha256,
                   feature_manifest_raw,protocol_raw,request=None,run_manifest=None,approval_inputs=None):
    """No values I/O or fit without exact future FINAL_PREPROCESSING_FIT approval."""
    def guard():
        require(type(request) is run.ApprovalRequest and type(run_manifest) is run.FinalRunManifest,
                'PRODUCTION_PREPROCESSING_NOT_AUTHORIZED: exact PREPROCESSING_FIT approval required')
        request.validate(run_manifest)
        require(request.operation=='FINAL_PREPROCESSING_FIT' and request.final_run_id==final_run_id
                and request.horizon==horizon and request.feature_set==feature_set,'Wrong exact preprocessing operation/scope')
        decision=approval.verify_production(request,run_manifest,**(approval_inputs or {}))
        require(decision.execution_permitted,'PRODUCTION_PREPROCESSING_NOT_AUTHORIZED: '+decision.reason)
    guard()
    root=Path(project_root);run.validate_run_id(final_run_id)
    require(final_run_id=='final_v1_cohorts_002' and type(horizon) is int and horizon in G4_CONTENT,'Wrong Final cohort run/horizon')
    require(Path(cohort_manifest_path)==root/f'ml/models/final_runs/{final_run_id}/cohorts/horizon_{horizon}h/{io.MANIFEST_NAME}','Wrong cohort manifest path')
    config=FrozenPreprocessing.from_bytes(feature_manifest_raw,protocol_raw)
    config.names(feature_set,horizon)
    require(not os.path.lexists(root/f'ml/models/final_runs/{final_run_id}/preprocessing/{feature_set}/horizon_{horizon}h'),
            'Preprocessing state exists; no refit/overwrite')
    artifacts=_read_bundle(root,final_run_id,horizon,guard)
    require(content_sha256==G4_CONTENT[horizon] and membership_sha256==next(x.retained_membership_sha256 for x in KNOWN_PLANS if x.horizon==horizon),'Wrong requested cohort binding')
    table,context=_authenticate(artifacts,config,feature_set,horizon)
    state=_fit(table,context,config)
    return _publish(root,state,table,config,guard=guard,fixture_only=False)


def execute_local_preprocessing(project_root,*,feature_set,horizon,operator_session,inject=lambda point,path:None):
    """Exact live local session; old provider guard remains unchanged.

    Each state must become ACTIVE durably BEFORE any cohort values are read.
    Existing authentication, numerical engine and publisher are reused intact.
    """
    from .local_preprocessing_execution import LocalPreprocessingSession,OPERATION,destination
    require(type(operator_session) is LocalPreprocessingSession,'Interactive local preprocessing session required')
    root=Path(project_root);session=operator_session
    session.begin(root,feature_set,horizon)
    dest=destination(session.final_run_id,feature_set,horizon)
    guard=lambda:session.authorize(root,OPERATION,feature_set,horizon,dest)
    try:
        guard();inject('before_values_io',None)
        artifacts=_read_bundle(root,session.final_run_id,horizon,guard)
        table,context=_authenticate(artifacts,session._config,feature_set,horizon,fixture_owner=session._owner)
        session.verify_context(context);guard();inject('before_fit',None)
        state=_fit(table,context,session._config);inject('after_fit_before_publish',None)
        receipt=_publish(root,state,table,session._config,guard=guard,fixture_only=session.fixture_only,inject=inject)
        session.finish(root,state,receipt)
        return receipt
    except BaseException as exc:
        try:session.interrupt()
        except Exception as error:exc.add_note('Audit unavailable; preserve output/ledger for separate audit: '+str(error))
        raise


class SyntheticPreprocessingRunner:
    """Functional runner using real synthetic cohort Parquet in owned Temp only."""
    def __init__(self,owner,config,*,final_run_id='synthetic_final_preprocessing'):
        require(type(owner) is io.SyntheticCohortIO,'Owned synthetic cohort fixture required')
        owner._owned();io.publication._run_id(final_run_id,synthetic=True)
        self.owner,self.root,self.config,self.final_run_id=owner,owner.root,config,final_run_id

    def _guard(self):
        self.owner._owned();require(self.root==self.owner.root and not self.root.is_relative_to(ROOT),'No production fixture output')

    def prepare(self,feature_set,horizon):
        self._guard();self.config.names(feature_set,horizon)
        return _authenticate(_read_bundle(self.root,self.final_run_id,horizon,self._guard),self.config,feature_set,horizon,fixture_owner=self.owner)

    def fit(self,feature_set,horizon,*,inject=lambda point,path:None):
        self._guard();self.config.names(feature_set,horizon)
        require(not os.path.lexists(self.root/f'ml/models/final_runs/{self.final_run_id}/preprocessing/{feature_set}/horizon_{horizon}h'),
                'Preprocessing state exists; no refit/overwrite')
        table,context=self.prepare(feature_set,horizon)
        state=_fit(table,context,self.config)
        receipt=_publish(self.root,state,table,self.config,guard=self._guard,fixture_only=True,inject=inject)
        return state,receipt
