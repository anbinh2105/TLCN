"""Step 7A: synthetic preprocessing fits only; no real split values or artifacts."""
import copy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml/src"))
sys.path.insert(0,str(ROOT/"test"))
import preprocessing as p
import common
from test_ml_dataset_splitter import record, request, CONFIG, SELECTION, SETS


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def scaffold(root):
    """Six tiny synthetic files under an isolated temporary project."""
    for rel in ["ml/config/experiment.yaml", "ml/reports/feature_selection/selected_features.yaml",
                SELECTION["provenance"]["candidate_schema_path"]]:
        target=root/rel;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/rel).read_bytes())
    source=json.loads((ROOT/"ml/data/splits/_split_manifest.json").read_text(encoding="utf-8"))
    source["datasets"]={};source["output_sha256"]={}
    for split in ["train","validation"]:
        for h in [1,3,6]:
            base=datetime(2022 if split=="train" else 2024,1,2)
            rows=[]
            for i,x in enumerate([1.0,None,3.0,5.0]):
                row=record((base+timedelta(hours=i)).isoformat(),h)
                row.update(split=split,wl_mean_lag_1h=x,target_water_level=100.0+i)
                rows.append(row)
            relative=f"{common.EXPERIMENT_ID}/{split}/horizon_{h}h"
            folder=root/"ml/data/splits"/relative;folder.mkdir(parents=True)
            table=pa.Table.from_pylist(rows).select(source["columns"])
            pq.write_table(table,folder/"part.parquet")
            (folder/"_SUCCESS").write_bytes(b"")
            source["datasets"][relative]=dict(split=split,horizon_hours=h,rows=4)
            for file in folder.iterdir():
                source["output_sha256"][file.relative_to(root/"ml/data/splits").as_posix()]=sha(file)
    source["config_sha256"]=sha(root/"ml/config/experiment.yaml")
    source["feature_manifest_sha256"]=sha(root/"ml/reports/feature_selection/selected_features.yaml")
    (root/"ml/data/splits/_split_manifest.json").write_text(json.dumps(source),encoding="utf-8")


class PreprocessingContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix="tlcn-7a-contract-")
        cls.root=Path(cls.temp.name);scaffold(cls.root)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def contract(self,name="minimal",horizon=1):
        return p.resolve_preprocessing_contract(self.root,feature_set=name,horizon=horizon)

    def test_resolver_order_count_and_new_split_horizon_paths(self):
        for name,count in [("minimal",9),("core",19),("extended",26)]:
            for h in [1,3,6]:
                contract=self.contract(name,h)
                self.assertEqual(list(contract.feature_names),SETS[name])
                self.assertEqual(len(contract.feature_names),count)
                for split in ["train","validation"]:
                    self.assertEqual(p.preprocessing_split_path(contract,split),self.root/"ml/data/splits"/common.EXPERIMENT_ID/split/f"horizon_{h}h")

    def test_no_legacy_branch_or_set_fallback(self):
        for eid in ["primary","tide_comparison"]:
            with self.assertRaises(ValueError):p.resolve_preprocessing_contract(self.root,experiment_id=eid)
        for name in ["full","core_plus_tide","baseline"]:
            with self.assertRaises(ValueError):self.contract(name)

    def test_reader_preserves_synthetic_rows_and_target_alignment(self):
        contract=self.contract("extended",3)
        frame=p.load_preprocessing_split(contract,"validation")
        self.assertEqual(len(frame),4)
        self.assertEqual(frame.columns.tolist(),list(contract.columns))
        self.assertEqual(frame.wl_mean_lag_1h.isna().sum(),1)
        self.assertTrue((frame.target_time-frame.forecast_origin==pd.Timedelta(hours=3)).all())

    def test_test_denied_before_file_or_dataframe_reads(self):
        contract=self.contract()
        with patch.object(p,"_sha") as hashed,patch.object(pd,"read_parquet") as read, self.assertRaises(PermissionError):
            p.load_preprocessing_split(contract,"test",spark=MagicMock())
        hashed.assert_not_called();read.assert_not_called()

    def test_metadata_check_has_no_fit_no_dataframe_scan(self):
        with patch.object(p.MedianScalerPreprocessor,"fit",side_effect=AssertionError("fit")), \
             patch.object(p.SparkMedianPreprocessor,"fit",side_effect=AssertionError("fit")), \
             patch.object(p.XGBoostNativePreprocessor,"fit",side_effect=AssertionError("fit")), \
             patch.object(pd,"read_parquet",side_effect=AssertionError("value scan")):
            result=p.run_checks(self.root)
        self.assertFalse(result["fit_performed"])
        self.assertEqual(result["contracts_checked"],9)
        self.assertEqual(result["checked_splits"],["train","validation"])

    def test_checksum_tamper_denied_before_read(self):
        contract=self.contract();path=p.preprocessing_split_path(contract,"train")/"part.parquet"
        original=path.read_bytes()
        try:
            path.write_bytes(original+b"tamper")
            with patch.object(pd,"read_parquet") as read,self.assertRaisesRegex(ValueError,"checksum"):
                p.load_preprocessing_split(contract,"train")
            read.assert_not_called()
        finally:path.write_bytes(original)

    def test_test_path_in_manifest_denied_without_following_path(self):
        path=self.root/"ml/data/splits/_split_manifest.json";original=path.read_bytes()
        altered=json.loads(original)
        altered["output_sha256"][common.EXPERIMENT_ID+"/test/horizon_1h/part.parquet"]="0"*64
        try:
            path.write_text(json.dumps(altered),encoding="utf-8")
            with patch.object(pq,"ParquetFile") as opened,self.assertRaises(ValueError):self.contract()
            opened.assert_not_called()
        finally:path.write_bytes(original)

    def test_policy_required_and_model_mapping(self):
        contract=self.contract()
        with self.assertRaises(TypeError):p.TabularPreprocessing(contract,model="svr")
        for model,engine in [("random_forest",p.SparkMedianPreprocessor),("xgboost",p.MedianScalerPreprocessor),
                             ("svr",p.MedianScalerPreprocessor),("mlp",p.MedianScalerPreprocessor)]:
            obj=p.TabularPreprocessing(contract,model=model,missing_policy="median_indicators")
            self.assertIsInstance(obj.engine,engine)
            if model!="random_forest":self.assertEqual(obj.engine.scale,model in ["svr","mlp"])
        self.assertIsInstance(p.TabularPreprocessing(contract,model="xgboost",missing_policy="native_nan_indicators").engine,p.XGBoostNativePreprocessor)
        with self.assertRaises(ValueError):p.TabularPreprocessing(contract,model="mlp",missing_policy="native_nan_indicators")
        with self.assertRaises(NotImplementedError):p.TabularPreprocessing(contract,model="lstm",missing_policy="median_indicators")
        train=p.load_preprocessing_split(contract,"train")
        val=p.load_preprocessing_split(contract,"validation")
        native=p.TabularPreprocessing(contract,model="xgboost",missing_policy="native_nan_indicators").fit(train)
        batch=native.transform(val,split="validation")
        self.assertEqual(batch.audit["rows_after"],len(val))
        self.assertEqual(batch.audit["imputed_cells"],0)
        self.assertEqual(batch.audit["remaining_missing_cells"],1)
        pd.testing.assert_frame_equal(batch.frame[p.SAMPLE_COLUMNS],val[p.SAMPLE_COLUMNS])

    def test_same_cohort_across_sets_target_untouched_and_transformed_dimensions(self):
        batches=[]
        for name,count in [("minimal",9),("core",19),("extended",26)]:
            contract=self.contract(name)
            train=p.load_preprocessing_split(contract,"train")
            val=p.load_preprocessing_split(contract,"validation")
            original=val.copy(deep=True)
            obj=p.TabularPreprocessing(contract,model="svr",missing_policy="median_indicators").fit(train)
            batch=obj.transform(val,split="validation")
            pd.testing.assert_frame_equal(val,original)
            pd.testing.assert_frame_equal(batch.frame[p.SAMPLE_COLUMNS],val[p.SAMPLE_COLUMNS])
            self.assertEqual(batch.audit["rows_before"],4);self.assertEqual(batch.audit["rows_after"],4)
            self.assertEqual(batch.audit["imputed_cells"],1)
            self.assertTrue(batch.audit["output_all_finite"])
            self.assertEqual(len(batch.raw_feature_names),count);self.assertEqual(len(batch.predictor_order),count+1)
            self.assertEqual(obj.engine.indicator_feature_names_,["wl_mean_lag_1h"])
            batches.append(batch)
        self.assertTrue(p.assert_paired_cohort(batches[0],batches[1]))
        self.assertTrue(p.assert_paired_cohort(batches[1],batches[2]))
        wrong=copy.deepcopy(batches[2]);wrong.frame.loc[0,"target_water_level"]+=1
        with self.assertRaises(ValueError):p.assert_paired_cohort(batches[0],wrong)

    def test_bad_targets_duplicate_keys_or_identity_rejected(self):
        contract=self.contract();train=p.load_preprocessing_split(contract,"train")
        for bad in [np.nan,float("inf"),-float("inf")]:
            with self.subTest(target=bad),self.assertRaises(ValueError):
                p.TabularPreprocessing(contract,model="mlp",missing_policy="median_indicators").fit(train.assign(target_water_level=bad))
        with self.assertRaises(ValueError):p.validate_preprocessing_frame(pd.concat([train,train]),contract,"train")
        with self.assertRaises(ValueError):p.validate_preprocessing_frame(train.assign(experiment_id="primary"),contract,"train")
        with self.assertRaises(ValueError):p.validate_preprocessing_frame(train.assign(target_is_valid=False),contract,"train")
        nullable=pd.Series([True,pd.NA,True,True],dtype="boolean")
        for flag in ["target_is_valid","target_usable"]:
            with self.subTest(flag=flag),self.assertRaises(ValueError):
                p.validate_preprocessing_frame(train.assign(**{flag:nullable}),contract,"train")
        with self.assertRaises(ValueError):p.validate_preprocessing_frame(train.assign(split=None),contract,"train")

    def test_failed_fit_or_changed_feature_order_cannot_transform(self):
        contract=self.contract();train=p.load_preprocessing_split(contract,"train")
        obj=p.TabularPreprocessing(contract,model="mlp",missing_policy="median_indicators").fit(train)
        obj.engine.feature_names.reverse()
        with self.assertRaises(RuntimeError):obj.transform(train,split="train")
        with self.assertRaises(ValueError):obj.fit(train.assign(wl_mean_lag_1h=np.nan))
        with self.assertRaises(RuntimeError):obj.transform(train,split="train")


class NumericPolicyTests(unittest.TestCase):
    def train(self):return pd.DataFrame(dict(x=[1.0,np.nan,3.0,5.0],constant=[7.0]*4,split=["train"]*4))

    def test_complete_train_has_no_indicators_even_if_validation_is_missing(self):
        train=self.train().assign(x=[1.0,2.0,3.0,4.0])
        val=pd.DataFrame(dict(x=[None],constant=[None],split=["validation"]))
        obj=p.MedianScalerPreprocessor(["x","constant"],scale=False).fit(train)
        self.assertEqual(obj.indicator_feature_names_,[])
        self.assertEqual(obj.feature_order_,["x","constant"])
        np.testing.assert_array_equal(obj.transform(val),[[2.5,7.0]])
        self.assertEqual(obj.indicator_feature_names_,[])
        native=p.XGBoostNativePreprocessor(["x","constant"]).fit(train)
        self.assertEqual(native.transform(val).shape,(1,2))
        self.assertEqual(native.indicator_feature_names_,[])

    def test_indicator_order_follows_predictors_not_frame_column_or_missing_order(self):
        train=pd.DataFrame(dict(x=[1.0,None,3.0],constant=[7.0]*3,z=[None,4.0,6.0],split=["train"]*3))
        val=pd.DataFrame(dict(x=[None,10.0],constant=[None,7.0],z=[8.0,np.nan],split=["validation"]*2))
        for scale in [False,True]:
            obj=p.MedianScalerPreprocessor(["z","constant","x"],scale=scale).fit(train)
            self.assertEqual(obj.indicator_feature_names_,["z","x"])
            self.assertEqual(obj.feature_order_,["z","constant","x","z__missing","x__missing"])
            result=obj.transform(val)
            self.assertEqual(result.shape,(2,5))
            np.testing.assert_array_equal(result[:,3:],[[0.0,1.0],[1.0,0.0]])
        native=p.XGBoostNativePreprocessor(["z","constant","x"]).fit(train)
        self.assertEqual(native.indicator_feature_names_,["z","x"])
        np.testing.assert_array_equal(native.transform(val).to_numpy()[:,3:],[[0.0,1.0],[1.0,0.0]])

    def test_train_median_scaler_state_unchanged_by_extreme_validation(self):
        train=self.train();obj=p.MedianScalerPreprocessor(["x","constant"],scale=True).fit(train)
        med=obj.imputer.statistics_.copy();mean=obj.scaler.mean_.copy();scale=obj.scaler.scale_.copy()
        val=pd.DataFrame(dict(x=[None,100000.0],constant=[None,7.0],split=["validation"]*2))
        with patch.object(obj.imputer,"fit",side_effect=AssertionError("refit")), \
             patch.object(obj.scaler,"fit",side_effect=AssertionError("refit")):
            result=obj.transform(val)
        self.assertEqual(result.shape,(2,3));self.assertTrue(np.isfinite(result).all())
        self.assertEqual(obj.indicator_feature_names_,["x"])
        np.testing.assert_array_equal(result[:,2:],[ [1.0],[0.0] ])
        np.testing.assert_array_equal(med,obj.imputer.statistics_)
        np.testing.assert_array_equal(mean,obj.scaler.mean_);np.testing.assert_array_equal(scale,obj.scaler.scale_)
        self.assertEqual(obj.constant_features_,["constant"])

    def test_all_null_failed_refit_leaves_no_usable_state(self):
        for cls in [lambda:p.MedianScalerPreprocessor(["x"],scale=False),lambda:p.XGBoostNativePreprocessor(["x"])]:
            obj=cls().fit(self.train())
            with self.assertRaises(ValueError):obj.fit(self.train().assign(x=np.nan))
            with self.assertRaises(RuntimeError):obj.transform(self.train())

    def test_train_infinity_fails_before_learning_and_clears_previous_indicator_state(self):
        for bad in [float("inf"),-float("inf")]:
            for cls in [lambda:p.MedianScalerPreprocessor(["x"],scale=True),lambda:p.XGBoostNativePreprocessor(["x"])]:
                obj=cls().fit(self.train())
                with patch("sklearn.impute.SimpleImputer.fit",side_effect=AssertionError("unsafe fit")),self.assertRaises(ValueError):
                    obj.fit(self.train().assign(x=bad))
                self.assertIsNone(obj.indicator_feature_names_)
                with self.assertRaises(RuntimeError):obj.transform(self.train())

    def test_null_nan_imputed_but_infinity_rejected_for_both_paths(self):
        for native in [False,True]:
            obj=(p.XGBoostNativePreprocessor(["x"]) if native else p.MedianScalerPreprocessor(["x"],scale=False)).fit(self.train())
            val=pd.DataFrame(dict(x=[None,np.nan],split=["validation"]*2))
            result=np.asarray(obj.transform(val))
            self.assertEqual(result.shape,(2,2))
            if native:self.assertTrue(np.isnan(result[:,0]).all())
            else:np.testing.assert_array_equal(result[:,0],[3.0,3.0])
            for bad in [float("inf"),-float("inf")]:
                with self.assertRaises(ValueError):obj.transform(val.assign(x=bad))

    def test_fit_and_transform_test_denied_and_null_split_rejected(self):
        obj=p.MedianScalerPreprocessor(["x"],scale=False).fit(self.train())
        for split in ["validation","test",None]:
            with self.assertRaises((ValueError,PermissionError)):obj.fit(self.train().assign(split=split))
        obj.fit(self.train())
        with self.assertRaises(PermissionError):obj.transform(self.train().assign(split="test"))
        mixed=self.train();mixed.loc[0,"split"]=None
        with self.assertRaises(ValueError):obj.fit(mixed)

    def test_forbidden_predictors_rejected_before_fit(self):
        for name in ["target_water_level","location_id","target_is_valid","tide_lag_1h_provenance"]:
            with self.assertRaises(ValueError):p.MedianScalerPreprocessor([name],scale=False)

    def test_lstm_pending_denies_gold_read_and_split_row_sequences(self):
        spark=MagicMock();rows=MagicMock()
        with self.assertRaises(NotImplementedError):p._gold_sequence_source(spark,"gold",ROOT,["wl_mean"])
        for window in [12,24,48]:
            with self.assertRaises(NotImplementedError):
                p.build_lstm_batch(spark,rows,split="validation",sequence_hours=window)
        with self.assertRaises(PermissionError):p.build_lstm_batch(spark,rows,split="test")
        spark.read.parquet.assert_not_called();rows.select.assert_not_called();rows.filter.assert_not_called()


class FittedStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix="tlcn-7b-state-")
        cls.root=Path(cls.temp.name);scaffold(cls.root)
        # Upstream candidate bytes are a hash-only dependency, never fit inputs.
        candidate=cls.root/SELECTION["provenance"]["candidate_schema_path"]
        upstream=candidate.parent/"part-fixture.parquet"
        pq.write_table(pa.table({"fixture":[1]}),upstream)
        path=cls.root/"ml/data/splits/_split_manifest.json"
        value=json.loads(path.read_text(encoding="utf-8"))
        value["input_sha256"]={upstream.relative_to(cls.root).as_posix():sha(upstream)}
        path.write_text(json.dumps(value),encoding="utf-8")

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_nine_versioned_states_roundtrip_all_model_views_and_binary_masks(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-7b-artifact-") as temp:
            paths=[]
            for h in [1,3,6]:
                for name in ["minimal","core","extended"]:
                    contract=p.resolve_preprocessing_contract(self.root,feature_set=name,horizon=h)
                    train=p.load_preprocessing_split(contract,"train")
                    val=p.load_preprocessing_split(contract,"validation")
                    state=p.FittedTabularState(contract).fit(train)
                    fingerprint=p._state_digest(state.payload)
                    path=Path(temp)/common.EXPERIMENT_ID/f"v{p.STATE_VERSION}"/name/f"horizon_{h}h"/"state.json"
                    state.save(path);paths.append(path)
                    loaded=p.FittedTabularState.load(path,contract)
                    n=len(contract.feature_names)
                    self.assertEqual(len(state.payload["scaler"]["mean"]),n)
                    self.assertEqual(state.payload["fit_split"],"train")
                    self.assertEqual(state.payload["fit_rows"],4)
                    self.assertEqual(state.payload["schema_version"],2)
                    self.assertEqual(state.payload["indicator_feature_names"],["wl_mean_lag_1h"])
                    self.assertEqual(state.payload["indicator_count"],1)
                    self.assertEqual(state.payload["transformed_dimension"],n+1)
                    for split,frame in [("train",train),("validation",val)]:
                        outputs={}
                        for model in p.TABULAR_MODELS:
                            a=state.transform(frame,split=split,model=model)
                            b=loaded.transform(frame,split=split,model=model)
                            self.assertTrue(p.assert_paired_cohort(a,b))
                            values=a.frame[list(a.predictor_order)].to_numpy()
                            np.testing.assert_allclose(values,b.frame[list(b.predictor_order)].to_numpy(),rtol=1e-12,atol=1e-12)
                            np.testing.assert_array_equal(values[:,n:],np.isnan(p._pandas_matrix(frame,["wl_mean_lag_1h"])).astype(float))
                            self.assertTrue(np.isfinite(values).all())
                            self.assertEqual(values.shape,(4,n+1));outputs[model]=values
                        np.testing.assert_array_equal(outputs["random_forest"],outputs["xgboost"])
                        np.testing.assert_array_equal(outputs["svr"],outputs["mlp"])
                    self.assertEqual(p._state_digest(state.payload),fingerprint)
                    with self.assertRaises(FileExistsError):loaded.save(path)
                    with self.assertRaises(PermissionError):loaded.transform(val,split="test",model="svr")
            self.assertEqual(len(paths),9)

    def test_state_corruption_version_order_horizon_and_policy_fail_closed(self):
        contract=p.resolve_preprocessing_contract(self.root)
        train=p.load_preprocessing_split(contract,"train")
        state=p.FittedTabularState(contract).fit(train)
        cases=[]
        for key,value in [("schema_version",True),("horizon_hours",3),("experiment_id","primary")]:
            bad=copy.deepcopy(state.payload);bad[key]=value;cases.append(bad)
        bad=copy.deepcopy(state.payload);bad["raw_feature_order"].reverse();cases.append(bad)
        bad=copy.deepcopy(state.payload);bad["medians"][0]+=1;cases.append(bad)
        bad=copy.deepcopy(state.payload);bad["policy"]["median"]="approximate";cases.append(bad)
        bad=copy.deepcopy(state.payload);bad["scaler"]["scale"][0]=0;bad["payload_sha256"]=p._state_digest(bad);cases.append(bad)
        with tempfile.TemporaryDirectory(prefix="tlcn-7b-corrupt-") as temp:
            path=Path(temp)/"state.json"
            for i,bad in enumerate(cases):
                path.write_text(json.dumps(bad),encoding="utf-8")
                with self.subTest(case=i),self.assertRaises(ValueError):p.FittedTabularState.load(path,contract)

    def test_validation_only_missing_is_audited_without_changing_state_or_schema(self):
        contract=p.resolve_preprocessing_contract(self.root)
        train=p.load_preprocessing_split(contract,"train")
        val=p.load_preprocessing_split(contract,"validation")
        first,second,third=contract.feature_names[:3]
        train.loc[0,second]=np.nan
        val.loc[0,third]=np.nan
        state=p.FittedTabularState(contract).fit(train)
        before=copy.deepcopy(state.payload)
        wrapper=p.TabularPreprocessing(contract,model="xgboost",missing_policy="median_indicators").fit(train)
        with patch.object(p.MedianScalerPreprocessor,"fit",side_effect=AssertionError("Validation refit")):
            for model in p.TABULAR_MODELS:
                batch=state.transform(val,split="validation",model=model)
                self.assertEqual(batch.audit["validation_only_missing_features"],[third])
                self.assertEqual(batch.audit["validation_only_missing_cells"],1)
                self.assertEqual(batch.audit["rows_after"],4)
                pd.testing.assert_frame_equal(batch.frame[p.SAMPLE_COLUMNS],val[p.SAMPLE_COLUMNS])
                self.assertEqual(len(batch.predictor_order),len(contract.feature_names)+2)
                self.assertNotIn(third+"__missing",batch.predictor_order)
                np.testing.assert_array_equal(batch.frame[[first+"__missing",second+"__missing"]].to_numpy(),
                                              np.isnan(val[[first,second]].to_numpy()).astype(float))
                if model in ["random_forest","xgboost"]:
                    self.assertEqual(batch.frame.loc[0,third],state.payload["medians"][2])
            wrapped=wrapper.transform(val,split="validation")
        self.assertEqual(wrapped.audit["validation_only_missing_features"],[third])
        self.assertEqual(state.payload,before)
        self.assertEqual(state.payload["indicator_feature_names"],[first,second])

    def test_zero_indicator_state_roundtrip_imputes_validation_without_new_columns(self):
        contract=p.resolve_preprocessing_contract(self.root)
        train=p.load_preprocessing_split(contract,"train").fillna({"wl_mean_lag_1h":2.0})
        val=p.load_preprocessing_split(contract,"validation")
        state=p.FittedTabularState(contract).fit(train)
        self.assertEqual(state.payload["indicator_feature_names"],[])
        self.assertEqual(state.payload["indicator_count"],0)
        self.assertEqual(state.payload["transformed_dimension"],len(contract.feature_names))
        with tempfile.TemporaryDirectory(prefix="tlcn-selective-empty-") as temp:
            path=Path(temp)/"state.json";state.save(path)
            loaded=p.FittedTabularState.load(path,contract)
            for model in p.TABULAR_MODELS:
                batch=loaded.transform(val,split="validation",model=model)
                self.assertEqual(batch.predictor_order,contract.feature_names)
                self.assertEqual(batch.audit["validation_only_missing_features"],["wl_mean_lag_1h"])
                self.assertTrue(np.isfinite(batch.frame[list(batch.predictor_order)].to_numpy()).all())

    def test_loader_rejects_semantically_invalid_indicator_schema_and_old_policy(self):
        contract=p.resolve_preprocessing_contract(self.root)
        train=p.load_preprocessing_split(contract,"train")
        first,second=contract.feature_names[:2]
        train.loc[0,second]=np.nan
        state=p.FittedTabularState(contract).fit(train)
        cases=[]
        for key,value in [("indicator_feature_names",[first,first]),("indicator_feature_names",[second,first]),
                          ("indicator_feature_names",[first,"target_water_level"]),
                          ("indicator_feature_names",[first]),("indicator_feature_names",None),
                          ("indicator_count",1),("indicator_count",True),("transformed_dimension",999),
                          ("transformed_feature_order",list(contract.feature_names)),
                          ("train_missing_counts",[0]*len(contract.feature_names)),("schema_version",1)]:
            bad=copy.deepcopy(state.payload);bad[key]=value;cases.append(bad)
        old=copy.deepcopy(state.payload)
        old["policy"]["indicators"]="one_per_raw_predictor_original_mask_binary_unscaled"
        cases.append(old)
        with tempfile.TemporaryDirectory(prefix="tlcn-selective-corrupt-") as temp:
            path=Path(temp)/"state.json"
            for i,bad in enumerate(cases):
                # Valid checksum cannot legitimize an inconsistent or old schema.
                bad["payload_sha256"]=p._state_digest(bad)
                path.write_text(json.dumps(bad),encoding="utf-8")
                with self.subTest(case=i),self.assertRaises(ValueError):p.FittedTabularState.load(path,contract)

    def test_opt_in_guard_before_config_values_or_spark_and_output_no_overwrite(self):
        with patch.object(p,"load_experiment") as config,self.assertRaises(PermissionError):
            p.run_development_fit(self.root,self.root/"unused",spark=MagicMock())
        config.assert_not_called()
        with tempfile.TemporaryDirectory(prefix="tlcn-7b-plan-") as temp:
            new=Path(temp)/"new"
            root,out,contracts=p.prepare_development_fit(self.root,new,prepare=True)
            self.assertEqual(len(contracts),9);self.assertFalse(out.exists())
            new.mkdir()
            with self.assertRaises(FileExistsError):p.prepare_development_fit(self.root,new,prepare=True)

    def test_cli_requires_explicit_fit_full_matrix_and_never_accepts_test(self):
        cases=[["--output-root","unused"],
               ["--prepare-development-fit","--output-root","unused","--splits","train","test"],
               ["--prepare-development-fit","--output-root","unused","--feature-sets","minimal"],
               ["--check","--prepare-development-fit","--output-root","unused"]]
        for args in cases:
            with self.subTest(args=args),patch.object(p,"prepare_development_fit") as prepare,redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):p.main(args)
            prepare.assert_not_called()

    def test_missing_int96_footer_bounds_fail_closed_before_fit_or_output(self):
        relative=common.EXPERIMENT_ID+"/train/horizon_1h/part.parquet"
        file=self.root/"ml/data/splits"/relative
        manifest_path=self.root/"ml/data/splits/_split_manifest.json"
        original,manifest_bytes=file.read_bytes(),manifest_path.read_bytes()
        table=pq.read_table(file)
        try:
            pq.write_table(table,file,use_deprecated_int96_timestamps=True,write_statistics=False)
            value=json.loads(manifest_bytes)
            value["output_sha256"][relative]=sha(file)
            manifest_path.write_text(json.dumps(value),encoding="utf-8")
            with tempfile.TemporaryDirectory(prefix="tlcn-7b-blocked-") as temp:
                output=Path(temp)/"not-created"
                with patch.object(p.MedianScalerPreprocessor,"fit") as fit,patch.object(pd,"read_parquet") as read, \
                     self.assertRaisesRegex(PermissionError,"Cannot prove requested development interval"):
                    p.prepare_development_fit(self.root,output,prepare=True)
                fit.assert_not_called();read.assert_not_called();self.assertFalse(output.exists())
        finally:
            file.write_bytes(original);manifest_path.write_bytes(manifest_bytes)


class PublishedInt96PreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["PYSPARK_PYTHON"]=sys.executable;os.environ["PYSPARK_DRIVER_PYTHON"]=sys.executable
        os.environ["SPARK_LOCAL_IP"]="127.0.0.1"
        from pyspark.sql import SparkSession
        cls.spark=(SparkSession.builder.master("local[2]").appName("TLCN-7B1-Synthetic-INT96-Preflight")
                   .config("spark.ui.enabled","false").config("spark.ui.showConsoleProgress","false")
                   .config("spark.sql.session.timeZone","UTC").config("spark.sql.shuffle.partitions","2").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):cls.spark.stop()

    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix="tlcn-7b1-published-");self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);scaffold(self.root)
        for name in ["common.py","split_dataset.py"]:
            path=self.root/"ml/src"/name;path.parent.mkdir(exist_ok=True)
            path.write_bytes((ROOT/"ml/src"/name).read_bytes())
        self.manifest_path=self.root/"ml/data/splits/_split_manifest.json"
        self.manifest=json.loads(self.manifest_path.read_text(encoding="utf-8"))
        candidate=self.root/SELECTION["provenance"]["candidate_schema_path"]
        upstream=candidate.parent/"part-fixture.parquet";pq.write_table(pa.table({"fixture":[1]}),upstream)
        self.manifest["input_sha256"]={upstream.relative_to(self.root).as_posix():sha(upstream)}
        self.tables={}
        for split in ["train","validation"]:
            for h in [1,3,6]:
                base=datetime(2023,12,31,20) if split=="train" else datetime(2024,1,1)
                rows=[]
                for i in range(4):
                    row=record((base+timedelta(hours=i)).isoformat(),h)
                    row.update(split=split,wl_mean_lag_1h=None if i==1 else float(i+1))
                    rows.append(row)
                self.tables[(split,h)]=pa.Table.from_pylist(rows).select(self.manifest["columns"])
                relative=f"{common.EXPERIMENT_ID}/{split}/horizon_{h}h"
                interval=common.split_interval(CONFIG,common.EXPERIMENT_ID,split)
                self.manifest["datasets"][relative]["interval"]=[str(v) for v in interval]
                self.write_table(split,h,self.tables[(split,h)])
        self.seal_fixture()
        # Only fixtures patch the trust anchor. Production has no hash override.
        self.pin=patch.object(p,"STEP6B_SPLIT_MANIFEST_SHA256",sha(self.manifest_path))
        self.pin.start();self.addCleanup(self.pin.stop)

    def path(self,split="train",h=1):
        return self.root/"ml/data/splits"/common.EXPERIMENT_ID/split/f"horizon_{h}h"/"part.parquet"

    def write_table(self,split,h,table,*,bounds=False):
        pq.write_table(table,self.path(split,h),use_deprecated_int96_timestamps=not bounds,write_statistics=bounds)

    def seal_fixture(self):
        self.manifest["output_sha256"]={}
        for file in (self.root/"ml/data/splits"/common.EXPERIMENT_ID).rglob("*"):
            if file.is_file():self.manifest["output_sha256"][file.relative_to(self.root/"ml/data/splits").as_posix()]=sha(file)
        self.manifest_path.write_text(json.dumps(self.manifest),encoding="utf-8")

    def repin_fixture(self):
        self.seal_fixture();self.pin.stop()
        self.pin=patch.object(p,"STEP6B_SPLIT_MANIFEST_SHA256",sha(self.manifest_path))
        self.pin.start();self.addCleanup(self.pin.stop)

    def test_pinned_int96_full_scan_pass_missing_retained_and_year_boundary(self):
        receipt=p.preflight_development_splits(self.root,spark=self.spark)
        self.assertEqual(len(receipt.rows),6);self.assertEqual(set(receipt.rows.values()),{4})
        contract=p.resolve_preprocessing_contract(self.root,feature_set="extended",horizon=6)
        with self.assertRaises(PermissionError):p.load_preprocessing_split(contract,"validation")
        with patch.object(p.MedianScalerPreprocessor,"fit") as fit,self.assertRaises(PermissionError):
            p.FittedTabularState(contract).fit(pd.DataFrame())
        fit.assert_not_called()
        # Windows timezone conversion must never shift already-normalized clock.
        with patch("pyspark.sql.types.time.mktime",side_effect=AssertionError("host timezone conversion")):
            frame=p.load_preprocessing_split(contract,"validation",preflight=receipt)
        self.assertEqual(len(frame),4);self.assertEqual(frame.wl_mean_lag_1h.isna().sum(),1)
        self.assertEqual(frame.target_time.iloc[0].tz_localize(None),pd.Timestamp("2024-01-01"))
        self.assertEqual(frame.forecast_origin.iloc[0].year,2023)

    def test_checksum_mismatch_blocks_before_spark_values(self):
        file=self.path();file.write_bytes(file.read_bytes()+b"tamper")
        spark=MagicMock()
        with self.assertRaisesRegex(ValueError,"checksum"):p.preflight_development_splits(self.root,spark=spark)
        spark.read.parquet.assert_not_called()

    def test_self_consistent_but_untrusted_manifest_rejected(self):
        file=self.path();file.write_bytes(file.read_bytes()+b"changed")
        self.seal_fixture()  # Internal checksums match; external pinned SHA does NOT.
        spark=MagicMock()
        with self.assertRaises(PermissionError):p.preflight_development_splits(self.root,spark=spark)
        spark.read.parquet.assert_not_called()

    def test_extra_or_missing_part_blocks_without_record_read(self):
        file=self.path();extra=file.with_name("unexpected.parquet");extra.write_bytes(file.read_bytes())
        with self.assertRaises(ValueError):p.prepare_row_preflight(self.root)
        # Own synthetic fixture only; simulate a missing declared file by renaming.
        extra.rename(self.root/"extra-fixture-saved")
        file.rename(self.root/"missing-fixture-saved")
        with self.assertRaises(ValueError):p.prepare_row_preflight(self.root)

    def test_footer_bounds_path_still_checks_interval_even_when_pinned(self):
        table=self.tables[("train",1)]
        self.write_table("train",1,table,bounds=True);self.repin_fixture()
        contract=p.resolve_preprocessing_contract(self.root,feature_set="extended",horizon=1)
        self.assertEqual(p.verify_split_integrity(contract,"train"),self.path().parent)
        rows=table.to_pylist();rows[0]=record("2024-01-01",1);rows[0]["split"]="train"
        bad=pa.Table.from_pylist(rows,schema=table.schema)
        self.write_table("train",1,bad,bounds=True);self.repin_fixture()
        contract=p.resolve_preprocessing_contract(self.root,feature_set="extended",horizon=1)
        with self.assertRaises(PermissionError):p.verify_split_integrity(contract,"train")

    def test_single_bad_row_never_filtered_away(self):
        original=self.tables[("train",1)]
        variants=[]
        for target in ["2025-01-01","2024-01-01","2020-12-31"]:
            rows=original.to_pylist();rows[0]=record(target,1);rows[0]["split"]="train";variants.append(rows)
        rows=original.to_pylist();rows[0]["target_time"]=None;variants.append(rows)
        rows=original.to_pylist();rows[1]=copy.deepcopy(rows[0]);variants.append(rows)
        rows=original.to_pylist();rows[0]["feature_cutoff_time"]=rows[0]["forecast_origin"];variants.append(rows)
        rows=original.to_pylist();rows[0]["target_water_level"]=float("inf");variants.append(rows)
        rows=original.to_pylist();rows[0]["horizon_hours"]=3;variants.append(rows)
        rows=original.to_pylist();rows[0]=record("2023-12-31 20:00",3);rows[0]["split"]="train";variants.append(rows)
        rows=original.to_pylist();rows[0]["target_is_valid"]=False;variants.append(rows)
        rows=original.to_pylist();rows[0]["tide_lag_1h_provenance"]["is_recovered"]=False;variants.append(rows)
        for i,rows in enumerate(variants):
            table=pa.Table.from_pylist(rows,schema=original.schema)
            self.write_table("train",1,table);self.repin_fixture()
            with self.subTest(case=i),self.assertRaises((ValueError,PermissionError)):
                p.preflight_development_splits(self.root,spark=self.spark)

    def test_late_validation_failure_prevents_any_fit_or_artifact_directory(self):
        original=self.tables[("validation",6)];rows=original.to_pylist()
        rows[-1]["target_water_level"]=None
        self.write_table("validation",6,pa.Table.from_pylist(rows,schema=original.schema));self.repin_fixture()
        output=self.root/"ml/models/preprocessing/not-created"
        with patch.object(p.FittedTabularState,"fit") as fit,patch.object(p.FittedTabularState,"save") as save, \
             patch.object(p.MedianScalerPreprocessor,"fit") as median,patch.object(p.SparkMedianPreprocessor,"fit") as spark_median, \
             self.assertRaises(ValueError):
            p.run_development_fit(self.root,output,prepare=True,spark=self.spark)
        fit.assert_not_called();save.assert_not_called();median.assert_not_called();spark_median.assert_not_called();self.assertFalse(output.exists())

    def test_schema_or_required_provenance_missing_blocks_before_values(self):
        original=self.tables[("train",1)]
        self.write_table("train",1,original.select(list(reversed(original.column_names))));self.repin_fixture()
        with self.assertRaises(ValueError):p.prepare_row_preflight(self.root)
        rows=original.to_pylist()
        for row in rows:del row["tide_lag_1h_provenance"]["source_time"]
        self.write_table("train",1,pa.Table.from_pylist(rows).select(original.column_names));self.repin_fixture()
        with self.assertRaises(ValueError):p.prepare_row_preflight(self.root)


class SparkPreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["PYSPARK_PYTHON"]=sys.executable;os.environ["PYSPARK_DRIVER_PYTHON"]=sys.executable
        os.environ["SPARK_LOCAL_IP"]="127.0.0.1"
        from pyspark.sql import SparkSession,types as T
        cls.spark=(SparkSession.builder.master("local[2]").appName("TLCN-7A-Synthetic-Preprocessing")
                   .config("spark.ui.enabled","false").config("spark.ui.showConsoleProgress","false")
                   .config("spark.sql.session.timeZone","UTC").config("spark.sql.shuffle.partitions","2").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")
        cls.schema=T.StructType([T.StructField("id",T.IntegerType()),T.StructField("x",T.DoubleType()),
                                 T.StructField("constant",T.DoubleType()),T.StructField("split",T.StringType())])

    @classmethod
    def tearDownClass(cls):cls.spark.stop()

    def frame(self,rows):return self.spark.createDataFrame(rows,self.schema)

    def test_spark_train_median_missing_indicators_and_no_refit(self):
        from pyspark.ml.feature import Imputer
        from pyspark.ml.functions import vector_to_array
        train=self.frame([(1,1.0,7.0,"train"),(2,None,7.0,"train"),(3,3.0,7.0,"train"),(4,5.0,7.0,"train")])
        val=self.frame([(8,None,None,"validation"),(9,10000.0,7.0,"validation")])
        obj=p.SparkMedianPreprocessor(["x","constant"],relative_error=0.0).fit(train)
        surrogate=obj.medians_.copy()
        with patch.object(Imputer,"fit",side_effect=AssertionError("validation refit")):
            out=obj.transform(val)
            rows=out.select("id",vector_to_array("features").alias("values")).orderBy("id").collect()
        self.assertEqual([r.id for r in rows],[8,9]);self.assertEqual(rows[0]["values"],[3.0,7.0,1.0])
        self.assertEqual(obj.indicator_feature_names_,["x"])
        np.testing.assert_array_equal(obj.medians_,surrogate)
        self.assertEqual(obj.constant_features_,["constant"])
        with self.assertRaises(PermissionError):obj.transform(self.frame([(1,1.0,7.0,"test")]))
        with self.assertRaises(ValueError):obj.fit(val)
        with self.assertRaises(RuntimeError):obj.transform(val)
        obj.fit(train)
        for bad in [float("inf"),-float("inf")]:
            with self.assertRaises(ValueError):obj.transform(self.frame([(1,bad,7.0,"validation")]))
        with self.assertRaises(ValueError):obj.fit(self.frame([(1,None,7.0,"train")]))
        with self.assertRaises(RuntimeError):obj.transform(val)

    def test_rf_manifest_bound_batch_retains_paired_cohort_and_targets(self):
        with tempfile.TemporaryDirectory(prefix="tlcn-7a-rf-") as temp:
            root=Path(temp);scaffold(root)
            contract=p.resolve_preprocessing_contract(root,feature_set="minimal",horizon=1)
            train_pdf=p.load_preprocessing_split(contract,"train");val_pdf=p.load_preprocessing_split(contract,"validation")
            # Read only synthetic fixture files with the Spark reader.
            train=self.spark.read.parquet(str(p.preprocessing_split_path(contract,"train")))
            val=self.spark.read.parquet(str(p.preprocessing_split_path(contract,"validation")))
            obj=p.TabularPreprocessing(contract,model="random_forest",missing_policy="median_indicators",spark_median_relative_error=0.0).fit(train)
            batch=obj.transform(val,split="validation")
            self.assertEqual(batch.audit["rows_after"],4);self.assertEqual(batch.audit["imputed_cells"],1)
            self.assertEqual(len(batch.predictor_order),10)
            self.assertTrue(p.assert_paired_cohort(batch,batch))
            self.assertEqual(len(train_pdf),4);self.assertEqual(len(val_pdf),4)

    def test_exact_even_odd_median_matches_sklearn_and_saved_state_adapter(self):
        train=self.frame([(1,1.0,1.0,"train"),(2,9.0,3.0,"train"),(3,None,5.0,"train")])
        spark_engine=p.SparkMedianPreprocessor(["x","constant"]).fit(train)
        pandas_engine=p.MedianScalerPreprocessor(["x","constant"],scale=True).fit(
            pd.DataFrame({"x":[1.0,9.0,None],"constant":[1.0,3.0,5.0],"split":["train"]*3}))
        np.testing.assert_array_equal(spark_engine.medians_,[5.0,3.0])
        np.testing.assert_array_equal(spark_engine.medians_,pandas_engine.imputer.statistics_)
        with self.assertRaises(ValueError):p.SparkMedianPreprocessor(["x"],relative_error=0.001)

    def test_spark_selective_order_and_zero_indicator_match_pandas(self):
        from pyspark.ml.functions import vector_to_array
        for rows,selected in [([(1,1.0,None,"train"),(2,None,7.0,"train"),(3,3.0,9.0,"train")],["constant","x"]),
                              ([(1,1.0,7.0,"train"),(2,3.0,9.0,"train")],[])]:
            train=self.frame(rows)
            val=self.frame([(9,None,None,"validation"),(10,6.0,8.0,"validation")])
            engine=p.SparkMedianPreprocessor(["constant","x"]).fit(train)
            self.assertEqual(engine.indicator_feature_names_,selected)
            pandas_train=pd.DataFrame(rows,columns=["id","x","constant","split"])
            pandas_val=pd.DataFrame([(9,None,None,"validation"),(10,6.0,8.0,"validation")],columns=pandas_train.columns)
            reference=p.MedianScalerPreprocessor(["constant","x"],scale=False).fit(pandas_train)
            result=engine.transform(val).select("id",vector_to_array("features").alias("v")).orderBy("id").collect()
            np.testing.assert_allclose([r.v for r in result],reference.transform(pandas_val))
            self.assertEqual(engine.feature_order_,reference.feature_order_)
            self.assertEqual(len(result[0].v),2+len(selected))

    def test_saved_selective_state_adapter_uses_persisted_list_and_audits_validation(self):
        from pyspark.ml.functions import vector_to_array
        with tempfile.TemporaryDirectory(prefix="tlcn-selective-spark-") as temp:
            root=Path(temp);scaffold(root)
            contract=p.resolve_preprocessing_contract(root)
            train=p.load_preprocessing_split(contract,"train")
            val=p.load_preprocessing_split(contract,"validation")
            extra=contract.feature_names[1]
            val.loc[0,extra]=np.nan
            state=p.FittedTabularState(contract).fit(train)
            path=root/"fixture-state"/"state.json";state.save(path)
            restored=p.FittedTabularState.load(path,contract)
            engine=restored.spark_preprocessor()
            spark_val=self.spark.read.parquet(str(p.preprocessing_split_path(contract,"validation")))
            from pyspark.sql import functions as F
            spark_val=spark_val.withColumn(extra,F.when(F.col("target_water_level")==100.0,F.lit(None).cast("double")).otherwise(F.col(extra)))
            result=engine.transform(spark_val).select("forecast_origin",vector_to_array("features").alias("v")).orderBy("forecast_origin").collect()
            reference=restored.transform(val,split="validation",model="random_forest")
            np.testing.assert_allclose([r.v for r in result],reference.frame[list(reference.predictor_order)].to_numpy())
            wrapper=p.TabularPreprocessing(contract,model="random_forest",missing_policy="median_indicators")
            wrapper.fit(self.spark.read.parquet(str(p.preprocessing_split_path(contract,"train"))))
            batch=wrapper.transform(spark_val,split="validation")
            self.assertEqual(batch.audit["validation_only_missing_features"],[extra])
            self.assertEqual(batch.audit["validation_only_missing_cells"],1)
            self.assertEqual(batch.predictor_order,reference.predictor_order)


if __name__=="__main__":unittest.main()
