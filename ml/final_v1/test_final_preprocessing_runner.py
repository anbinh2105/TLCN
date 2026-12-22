"""Synthetic Parquet, fit-only Train statistics and owned atomic JSON fixtures."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import json
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

from ml.final_v1 import final_preprocessing_runner as runner
from ml.final_v1 import production_cohort_io as io
from ml.final_v1.policy import ContractError,canonical_json,digest
from ml.final_v1.test_metadata_adapter import SyntheticFiles
from ml.final_v1.test_final_run_contract import request_fixture,manifest_fixture


RUN='synthetic_final_preprocessing'


def config():
    return runner.FrozenPreprocessing.from_bytes((runner.ROOT/'ml/reports/feature_selection/selected_features.yaml').read_bytes(),
                                                (runner.ROOT/'ml/config/tabular_protocol.yaml').read_bytes())


def provenance(table,value):
    return pa.array([dict(source_time=t,quality_flag='synthetic',is_recovered=False,recovery_method=None,
        present=True,usable=True,value_valid=True,not_a_predictor=value) for t in table['forecast_origin'].to_pylist()])


@contextmanager
def fixture(change=None):
    cfg=config();files=SyntheticFiles();old=files.features;names=list(cfg.names('extended',1))
    mapping=dict(zip(old,names))
    files.m['columns']=[mapping.get(n,n) for n in files.columns]+['synthetic_provenance']
    files.m['feature_sets']={f:list(cfg.names(f,1)) for f in runner.FEATURE_SETS}
    for h in (1,3,6):
        for split in ('train','validation'):
            path=files.path(split,h);table=files.tables[path].rename_columns([mapping.get(n,n) for n in files.tables[path].column_names])
            n=table.num_rows
            for j,name in enumerate(names):
                values=[float(i+j*10+h) for i in range(n)]
                if j==0:values[0]=None
                if j==1:values[1]=float('nan')
                if j==2:values=[5.0]*n
                if j in (17,25) and n>3:values[2 if j==17 else 3]=None
                if split=='validation' and j==3:values=[None]*n
                table=table.set_column(table.column_names.index(name),name,pa.array(values,pa.float64()))
            table=table.set_column(table.column_names.index('target_water_level'),'target_water_level',pa.array([10000.0+i for i in range(n)]))
            table=table.append_column('synthetic_provenance',provenance(table,999999.0))
            if change:table=change(table,split,h)
            files.tables[path]=table;files.replace_file(path,table)
    sources=tuple(io.materializer.SourceParquetBytes(io.FileIdentity(p,runner.sha(raw)),raw) for p,raw in sorted(files.data.items()))
    owner=io.SyntheticCohortIO(files.raw,sources)
    try:
        report=owner.preflight()
        for e in report.plans:owner.execute(e.authorized_plan.plan.contract.horizon,e.authorized_plan.plan.plan_sha256,final_run_id=RUN)
        yield runner.SyntheticPreprocessingRunner(owner,cfg,final_run_id=RUN),files
    finally:
        owner.cleanup_fixture()
        if owner.root.exists():raise AssertionError('Preprocessing fixture cleanup incomplete')


def artifacts(r,h=1):
    return runner._read_bundle(r.root,RUN,h,r._guard)


def rehash_bundle(a):
    m=json.loads(a[io.MANIFEST_NAME]);m.pop('manifest_sha256')
    m['content_sha256']=runner.sha(a[io.CONTENT_NAME])
    inventory=[dict(path=n,sha256=runner.sha(a[n]),size_bytes=len(a[n])) for n in sorted(set(a)-{io.MANIFEST_NAME})]
    m['artifact_inventory']=inventory;m['artifact_inventory_sha256']=digest(inventory);m['manifest_sha256']=digest(m)
    a[io.MANIFEST_NAME]=canonical_json(m).encode()
    return a


class FinalPreprocessingTests(unittest.TestCase):
    def test_all_nine_combinations_and_four_algorithm_views(self):
        with fixture() as (r,_):
            self.assertEqual(len(runner.COMBINATIONS),9)
            for f,h in runner.COMBINATIONS:
                with self.subTest(feature=f,horizon=h):
                    table,ctx=r.prepare(f,h)
                    state,receipt=r.fit(f,h)
                    p=state.validate();names=list(r.config.names(f,h))
                    self.assertEqual(p['fit_rows'],12-h)
                    self.assertEqual(p['raw_feature_order'],names)
                    self.assertEqual(p['policy'],runner.prep.STATE_POLICY)
                    self.assertEqual(p['context']['cohort_content_sha256'],ctx.payload['cohort_content_sha256'])
                    self.assertEqual(p['context']['cohort_membership_sha256'],ctx.payload['cohort_membership_sha256'])
                    frame=runner._frame(table,r.config,f,h,split='train')
                    baseline=runner.prep.MedianScalerPreprocessor(names,scale=True).fit(frame)
                    np.testing.assert_array_equal(p['medians'],baseline.imputer.statistics_)
                    np.testing.assert_array_equal(p['scaler']['mean'],baseline.scaler.mean_)
                    np.testing.assert_array_equal(p['scaler']['variance'],baseline.scaler.var_)
                    self.assertEqual(p['scaler']['scale'][2],1.0)
                    matrix=runner.prep._pandas_matrix(frame,names);mask=np.isnan(matrix)
                    positions=[names.index(n) for n in baseline.indicator_feature_names_]
                    unscaled=np.concatenate([baseline.imputer.transform(matrix),mask[:,positions].astype(float)],axis=1)
                    for model in runner.prep.TABULAR_MODELS:
                        batch=state.transform(table,r.config,model=model)
                        expected=unscaled if model in ('random_forest','xgboost') else baseline.transform(frame)
                        np.testing.assert_allclose(batch.frame[list(batch.predictor_order)].to_numpy(),expected,rtol=1e-12,atol=1e-12)
                        self.assertTrue(batch.frame[runner.prep.SAMPLE_COLUMNS].equals(frame[runner.prep.SAMPLE_COLUMNS]))
                    self.assertEqual(p['transformed_dimension'],len(names)+len(p['indicator_feature_names']))
                    self.assertEqual(receipt.status,'PUBLISHED_UNCOMMITTED')
                    path=Path(receipt.destination)
                    raw=(path/runner.STATE_NAME).read_bytes()
                    loaded=runner.load_state_bytes(raw,context=ctx,expected_sha256=runner.sha(raw))
                    self.assertEqual(loaded.raw,state.raw)
                    self.assertEqual(set(p['indicator_feature_names']),set(names)&{names[0],names[1],'tide_lag_1h','tide_roll_std_12h'})
                    rf=state.spark_preprocessor() # No SparkSession/transform invocation.
                    np.testing.assert_array_equal(rf.medians_,p['medians'])
                    self.assertEqual(rf.feature_order_,p['transformed_feature_order'])

    def test_input_and_cohort_files_unchanged(self):
        with fixture() as (r,_):
            before=artifacts(r);table,ctx=r.prepare('minimal',1)
            snap=io.materializer.table_binding(table)
            state,receipt=r.fit('minimal',1)
            self.assertEqual(before,artifacts(r))
            self.assertEqual(snap,io.materializer.table_binding(table))

    def test_validation_transform_uses_frozen_train_statistics(self):
        with fixture() as (r,files):
            state,_=r.fit('minimal',1);before=state.raw
            val=files.tables[files.path('validation',1)]
            batch=state.transform(val,r.config,model='svr',split='validation')
            self.assertEqual(state.raw,before)
            self.assertEqual(len(batch.frame),3)
            self.assertNotIn('wl_mean_lag_12h__missing',batch.predictor_order)
            self.assertEqual(batch.frame.target_water_level.tolist(),val['target_water_level'].to_pylist())

    def test_no_fit_on_validation_or_test(self):
        with fixture() as (r,_):
            table,ctx=r.prepare('minimal',1)
            for split in ('validation','test'):
                changed=table.set_column(table.column_names.index('split'),'split',pa.array([split]*table.num_rows))
                with patch.object(runner.prep.MedianScalerPreprocessor,'fit',side_effect=AssertionError('Statistics leaked')):
                    with self.assertRaises(ContractError):runner._fit(changed,ctx,r.config)

    def test_target_and_provenance_never_used_as_predictors(self):
        with fixture() as (r,_):
            table,ctx=r.prepare('extended',1);state=runner._fit(table,ctx,r.config)
            baseline=state.validate()
        def change(table,split,h):
            changed=table.set_column(table.column_names.index('target_water_level'),'target_water_level',pa.array([1e12]*table.num_rows))
            return changed.set_column(changed.column_names.index('synthetic_provenance'),'synthetic_provenance',provenance(changed,-1e99))
        with fixture(change) as (r,_):
            table,ctx=r.prepare('extended',1);other=runner._fit(table,ctx,r.config)
            for key in ('medians','scaler','train_missing_counts'):self.assertEqual(baseline[key],other.validate()[key])
            self.assertNotIn('target_water_level',other.validate()['raw_feature_order'])

    def test_authenticated_content_cannot_change_between_check_and_fit(self):
        with fixture() as (r,_):
            table,ctx=r.prepare('minimal',1);name=r.config.names('minimal',1)[0]
            changed=table.set_column(table.column_names.index(name),name,pa.array([999.0]*table.num_rows))
            with patch.object(runner.prep.MedianScalerPreprocessor,'fit',side_effect=AssertionError('Tampered fit')):
                with self.assertRaisesRegex(ContractError,'content changed'):runner._fit(changed,ctx,r.config)

    def test_missing_feature_refused(self):
        with fixture() as (r,_):
            table,ctx=r.prepare('minimal',1)
            with self.assertRaises(ContractError):runner._fit(table.drop([r.config.names('minimal',1)[0]]),ctx,r.config)

    def test_wrong_feature_dtype_refused(self):
        with fixture() as (r,_):
            table,ctx=r.prepare('minimal',1);name=r.config.names('minimal',1)[0]
            bad=table.set_column(table.column_names.index(name),name,pa.array(['1']*table.num_rows))
            with self.assertRaisesRegex(ContractError,'Numeric'):runner._fit(bad,ctx,r.config)

    def test_wrong_horizon_refused(self):
        with fixture() as (r,_):
            for h in (2,True,0):
                with self.assertRaises(ContractError):r.prepare('minimal',h)

    def test_wrong_content_checksum_refused_before_fit(self):
        with fixture() as (r,_):
            a=artifacts(r);a[io.CONTENT_NAME]+=b'tamper'
            with patch.object(runner.prep.MedianScalerPreprocessor,'fit',side_effect=AssertionError('Fit reached')):
                with self.assertRaisesRegex(ContractError,'checksum'):
                    runner._authenticate(a,r.config,'minimal',1,fixture_owner=r.owner)

    def test_wrong_membership_refused_even_rehashed(self):
        with fixture() as (r,_):
            a=artifacts(r);m=json.loads(a[io.MANIFEST_NAME]);m['retained_membership_sha256']='0'*64
            m.pop('manifest_sha256');m['manifest_sha256']=digest(m);a[io.MANIFEST_NAME]=canonical_json(m).encode()
            with self.assertRaisesRegex(ContractError,'membership'):runner._authenticate(a,r.config,'minimal',1,fixture_owner=r.owner)

    def test_wrong_config_order_and_digest_refused(self):
        c=config()
        changed=replace(c,features=tuple((f,tuple(reversed(names))) for f,names in c.features))
        with self.assertRaisesRegex(ContractError,'Ordered features'):changed.names('minimal',1)
        with self.assertRaises(ContractError):replace(c,protocol_sha256='0'*64).names('minimal',1)
        with self.assertRaises(ContractError):replace(c,policy_raw=b'{}').names('minimal',1)
        with self.assertRaises(ContractError):runner.FrozenPreprocessing.from_bytes(c.feature_raw+b'changed',c.protocol_raw)

    def test_boundary_failure_and_forged_later_cutoff_refused(self):
        with fixture() as (r,_):
            for cutoff in ('2023-12-31T20:00:00','2024-01-01T00:00:00'):
                a=artifacts(r);b=json.loads(a['boundary_evidence.json']);b['cutoff']=cutoff
                a['boundary_evidence.json']=canonical_json(b).encode();rehash_bundle(a)
                with self.assertRaisesRegex(ContractError,'boundary'):runner._authenticate(a,r.config,'minimal',1,fixture_owner=r.owner)

    def test_all_missing_and_infinity_fail_closed(self):
        for value in (None,float('inf')):
            def change(table,split,h):
                name=config().names('minimal',h)[0]
                return table.set_column(table.column_names.index(name),name,pa.array([value]*table.num_rows,pa.float64()))
            with fixture(change) as (r,_):
                table,ctx=r.prepare('minimal',1)
                with self.assertRaises(ValueError):runner._fit(table,ctx,r.config)

    def test_invalid_target_never_imputed(self):
        with fixture() as (r,_):
            table,ctx=r.prepare('minimal',1)
            for value in (None,float('nan'),float('inf')):
                bad=table.set_column(table.column_names.index('target_water_level'),'target_water_level',pa.array([value]*table.num_rows,pa.float64()))
                with self.assertRaises(ValueError):runner._fit(bad,ctx,r.config)

    def test_independent_fits_not_shared_between_states(self):
        with fixture() as (r,_):
            a,_=r.fit('minimal',1);b,_=r.fit('minimal',6)
            self.assertEqual(a.validate()['fit_rows'],11);self.assertEqual(b.validate()['fit_rows'],6)
            self.assertNotEqual(a.validate()['medians'],b.validate()['medians'])

    def test_deterministic_state_and_roundtrip(self):
        with fixture() as (r,_):
            table,ctx=r.prepare('core',3)
            a=runner._fit(table,ctx,r.config);b=runner._fit(table,ctx,r.config)
            self.assertEqual(a.raw,b.raw)
            self.assertEqual(a.validate()['indicator_count'],3)
            self.assertEqual(a.validate()['transformed_dimension'],22)

    def test_trusted_checksum_and_context_required_for_load(self):
        with fixture() as (r,_):
            table,ctx=r.prepare('minimal',1);state=runner._fit(table,ctx,r.config)
            with self.assertRaises(ContractError):runner.load_state_bytes(state.raw,context=ctx,expected_sha256='0'*64)
            changed=json.loads(ctx.raw);changed['horizon']=3;bad=runner.FitContext(canonical_json(changed).encode())
            with self.assertRaises(ContractError):runner.load_state_bytes(state.raw,context=bad,expected_sha256=runner.sha(state.raw))
            old=canonical_json(dict(schema_version=2)).encode()
            with self.assertRaises(ContractError):runner.load_state_bytes(old,context=ctx,expected_sha256=runner.sha(old))

    def test_old_v2_statistics_not_read_or_reused(self):
        with fixture() as (r,_):
            with patch.object(runner.prep.FittedTabularState,'load',side_effect=AssertionError('Loaded old fitted state')), \
                 patch.object(runner.prep.FittedTabularState,'fit',side_effect=AssertionError('Original cohort wrapper used')):
                state,_=r.fit('minimal',1)
            self.assertEqual(state.validate()['fit_rows'],11)

    def test_no_refit_or_overwrite_existing_state(self):
        with fixture() as (r,_):
            _,receipt=r.fit('minimal',1);path=Path(receipt.destination)
            before={p.name:p.read_bytes() for p in path.iterdir()}
            with patch.object(runner.prep.MedianScalerPreprocessor,'fit',side_effect=AssertionError('Unexpected refit')):
                with self.assertRaisesRegex(ContractError,'no refit'):r.fit('minimal',1)
            self.assertEqual(before,{p.name:p.read_bytes() for p in path.iterdir()})

    def test_partial_staging_never_published(self):
        with fixture() as (r,_):
            def inject(point,path):
                if point=='before_publish':(path/runner.STATE_NAME).write_bytes(b'partial')
            with self.assertRaises(io.publication.PublicationFailure) as caught:r.fit('minimal',1,inject=inject)
            self.assertFalse(Path(caught.exception.destination).exists())

    def test_crash_after_publication_is_orphan_no_auto_retry(self):
        with fixture() as (r,_):
            def inject(point,path):
                if point=='after_publish_before_checkpoint':raise RuntimeError('Synthetic crash')
            with self.assertRaises(io.publication.PublicationFailure) as caught:r.fit('minimal',1,inject=inject)
            self.assertEqual(caught.exception.state,'ORPHAN_OUTPUT')
            self.assertTrue(Path(caught.exception.destination).is_dir())
            with self.assertRaises(ContractError):r.fit('minimal',1)

    def test_production_auth_missing_before_any_values_io(self):
        args=dict(project_root=runner.ROOT,final_run_id='final_v1_cohorts_002',horizon=1,feature_set='minimal',
            cohort_manifest_path='not opened',content_sha256='0'*64,membership_sha256='0'*64,
            feature_manifest_raw=b'',protocol_raw=b'')
        with patch.object(runner,'_read_bundle',side_effect=AssertionError('Production values read')):
            with self.assertRaisesRegex(ContractError,'PRODUCTION_PREPROCESSING_NOT_AUTHORIZED'):runner.fit_production(**args)

    def test_cohort_approval_cannot_grant_preprocessing_fit(self):
        args=dict(project_root=runner.ROOT,final_run_id='final_v1_cohorts_002',horizon=1,feature_set='minimal',
            cohort_manifest_path='not opened',content_sha256='0'*64,membership_sha256='0'*64,
            feature_manifest_raw=b'',protocol_raw=b'',request=request_fixture(),run_manifest=manifest_fixture())
        with patch.object(runner,'_read_bundle',side_effect=AssertionError('Production values read')):
            with self.assertRaisesRegex(ContractError,'Wrong exact preprocessing'):runner.fit_production(**args)

    def test_preprocessing_request_without_trusted_provider_still_denied(self):
        with patch.object(runner,'_read_bundle',side_effect=AssertionError('Production values read')):
            with self.assertRaisesRegex(ContractError,'PRODUCTION_PREPROCESSING_NOT_AUTHORIZED'):
                runner.fit_production(runner.ROOT,final_run_id=manifest_fixture().final_run_id,horizon=1,feature_set='extended',
                    cohort_manifest_path='not opened',content_sha256='0'*64,membership_sha256='0'*64,feature_manifest_raw=b'',protocol_raw=b'',
                    request=request_fixture(operation='FINAL_PREPROCESSING_FIT'),run_manifest=manifest_fixture())


if __name__=='__main__':unittest.main()
