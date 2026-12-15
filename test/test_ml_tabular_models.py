"""9A: small synthetic estimators/temporary artifacts; no real training/evaluation."""
import copy
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
import warnings
import importlib.metadata as metadata
from contextlib import redirect_stderr
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml/src"));sys.path.insert(0,str(ROOT/"test"))
import train_models as t
import evaluate_models as e
import preprocessing as p
from test_ml_preprocessing import scaffold

HP={
 "random_forest":dict(numTrees=2,maxDepth=2,maxBins=16,featureSubsetStrategy="all",subsamplingRate=1.0,minInstancesPerNode=1),
 "xgboost":dict(n_estimators=2,max_depth=2,learning_rate=0.1,subsample=1.0,colsample_bytree=1.0,objective="reg:squarederror",n_jobs=1),
 "svr":dict(kernel="rbf",C=2.0,epsilon=0.1,gamma="scale"),
 "mlp":dict(hidden_layer_sizes=[3],activation="identity",solver="lbfgs",alpha=0.01,learning_rate_init=0.001,max_iter=2000,tol=1e-5,early_stopping=False),
}


def spec(algorithm="svr",feature_set="minimal",h=1):
 return t.ModelSpec(algorithm,feature_set,h,copy.deepcopy(HP[algorithm]),None if algorithm=="svr" else 7)


def fixture(root):
 scaffold(root)
 for h in t.HORIZONS:
  for fs in p.FEATURE_SETS:
   c=p.resolve_preprocessing_contract(root,feature_set=fs,horizon=h)
   train=p.load_preprocessing_split(c,"train")
   path=root/"ml/models/preprocessing"/p.EXPERIMENT_ID/"v2"/fs/f"horizon_{h}h"/"state.json"
   p.FittedTabularState(c).fit(train).save(path)


class TabularContractTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.temp=tempfile.TemporaryDirectory(prefix="tlcn-9a-model-fixture-");cls.root=Path(cls.temp.name);fixture(cls.root)
 @classmethod
 def tearDownClass(cls):cls.temp.cleanup()
 def context(self,algorithm="svr",fs="minimal",h=1):return t.load_context(self.root,spec(algorithm,fs,h))
 def frame(self,c,split="train"):return p.load_preprocessing_split(c.contract,split)

 def test_evaluator_has_no_baseline_comparison_api(self):
  import inspect
  self.assertFalse(hasattr(e,"paired_comparison"))
  self.assertFalse(hasattr(e,"baseline_predictions"))
  self.assertNotIn("compare_baselines",inspect.signature(e.run).parameters)

 def test_neutral_spark_runtime_preserves_existing_configuration(self):
  import spark_runtime
  pyspark=types.ModuleType("pyspark")
  pyspark.__path__=[]
  sql=types.ModuleType("pyspark.sql")
  builder=MagicMock()
  builder.master.return_value=builder
  builder.appName.return_value=builder
  builder.config.return_value=builder
  sql.SparkSession=types.SimpleNamespace(builder=builder)
  pyspark.sql=sql
  with patch.dict(sys.modules,{"pyspark":pyspark,"pyspark.sql":sql}):
   session=spark_runtime.spark_session()
  self.assertIs(session,builder.getOrCreate.return_value)
  builder.master.assert_called_once_with("local[2]")
  builder.appName.assert_called_once_with("TLCN-ML-V1")
  self.assertEqual(builder.config.call_args_list,[
   unittest.mock.call("spark.sql.session.timeZone","UTC"),
   unittest.mock.call("spark.sql.shuffle.partitions","4"),
  ])

 def test_matrix_36_and_actual_nine_state_metadata_dimensions(self):
  self.assertEqual(len(t.model_matrix()),36)
  self.assertEqual(len({tuple(row.values()) for row in t.model_matrix()}),36)
  # Official states are metadata only: no real Parquet records are read.
  for h in t.HORIZONS:
   for fs,raw,dimension in [("minimal",9,14),("core",19,26),("extended",26,40)]:
    c=t.load_context(ROOT,spec("svr",fs,h))
    self.assertEqual(len(c.contract.feature_names),raw)
    self.assertEqual(c.state.payload["transformed_dimension"],dimension)
    self.assertEqual(c.state.payload["schema_version"],2)

 def test_no_legacy_aliases_or_implicit_configuration(self):
  for bad in [replace(spec(),feature_set="core14"),replace(spec(),experiment_id="primary"),replace(spec(),horizon=2),
              replace(spec(),algorithm="lstm"),replace(spec(),hyperparameters={}),replace(spec(),seed=7),
              replace(spec("mlp"),hyperparameters={**HP["mlp"],"early_stopping":True}),
              replace(spec("xgboost"),hyperparameters={**HP["xgboost"],"eval_set":[]})]:
   with self.subTest(spec=bad),self.assertRaises(ValueError):bad.validate()

 def test_scaling_indicators_and_frozen_state_all_model_views(self):
  for fs in p.FEATURE_SETS:
   for h in t.HORIZONS:
    c=self.context("svr",fs,h);train=self.frame(c);val=self.frame(c,"validation")
    saved=copy.deepcopy(c.state.payload)
    with patch.object(p.FittedTabularState,"fit",side_effect=AssertionError("refit")), \
         patch.object(p.MedianScalerPreprocessor,"fit",side_effect=AssertionError("refit")):
     for algorithm in ["xgboost","svr","mlp"]:
      view=t.load_context(self.root,spec(algorithm,fs,h))
      out=t.transformed(view,val,split="validation")
      raw=p._pandas_matrix(val,list(view.contract.feature_names));imputed=np.where(np.isnan(raw),view.state.payload["medians"],raw)
      expected=imputed if algorithm=="xgboost" else (imputed-view.state.payload["scaler"]["mean"])/view.state.payload["scaler"]["scale"]
      order=view.state.payload["transformed_feature_order"];n=len(view.contract.feature_names)
      np.testing.assert_allclose(out[order[:n]].to_numpy(),expected)
      self.assertTrue(np.isin(out[order[n:]].to_numpy(),[0,1]).all())
      pd.testing.assert_frame_equal(out[p.SAMPLE_COLUMNS],val[p.SAMPLE_COLUMNS])
      self.assertEqual(out[order].shape[1],n+view.state.payload["indicator_count"])
    self.assertEqual(c.state.payload,saved)

 def test_training_validation_and_test_denied_before_fit(self):
  c=self.context();train=self.frame(c)
  for split in ["validation","test"]:
   with patch.object(t,"make_estimator") as factory,self.assertRaises((ValueError,PermissionError)):
    t.fit_model(c,train.assign(split=split))
   factory.assert_not_called()
  with patch.object(t,"load_context") as context,self.assertRaises(PermissionError):t.run(MagicMock(),ROOT,Path("unused"),spec())
  context.assert_not_called()
  with patch.object(t,"load_context") as context,self.assertRaises(PermissionError):e.run(MagicMock(),ROOT,Path("unused"),spec(),metadata_sha256="x",split="test",prepare_validation_evaluation=True)
  context.assert_not_called()

 def test_svr_and_mlp_seed_roundtrip_no_refit_or_row_drop(self):
  for algorithm in ["svr","mlp"]:
   c=self.context(algorithm);train=self.frame(c);val=self.frame(c,"validation")
   with patch.object(p.FittedTabularState,"fit",side_effect=AssertionError("refit")):
    bundle=t.fit_model(c,train)
    before=t.predict_model(bundle,c,val)
    again=t.predict_model(t.fit_model(c,train),c,val)
   np.testing.assert_allclose(before.prediction,again.prediction,rtol=1e-12,atol=1e-12)
   with tempfile.TemporaryDirectory(prefix="tlcn-9a-roundtrip-") as temp:
    saved=t.save_model(bundle,c,temp)
    loaded=t.load_model(saved["directory"],c,metadata_sha256=saved["metadata_sha256"])
    after=t.predict_model(loaded,c,val)
    pd.testing.assert_frame_equal(before,after)
    self.assertEqual(len(after),4)
    with self.assertRaises(FileExistsError):t.save_model(bundle,c,temp)
   with self.assertRaises(PermissionError):t.predict_model(bundle,c,val,split="test")

 def test_metadata_payload_corruption_and_wrong_state_block_before_joblib(self):
  c=self.context();bundle=t.fit_model(c,self.frame(c))
  with tempfile.TemporaryDirectory(prefix="tlcn-9a-tamper-") as temp:
   saved=t.save_model(bundle,c,temp);directory=Path(saved["directory"]);metadata=directory/"metadata.json"
   original=metadata.read_bytes()
   bad=json.loads(original);bad["transformed_feature_order"].reverse();metadata.write_text(json.dumps(bad))
   with patch("joblib.load") as load,self.assertRaises(ValueError):t.load_model(directory,c,metadata_sha256=t.sha(metadata))
   load.assert_not_called();metadata.write_bytes(original)
   payload=directory/"model.joblib";payload.write_bytes(payload.read_bytes()+b"changed")
   with patch("joblib.load") as load,self.assertRaises(ValueError):t.load_model(directory,c,metadata_sha256=saved["metadata_sha256"])
   load.assert_not_called()
   with self.assertRaises(ValueError):t.load_model(directory,self.context(fs="core"),metadata_sha256=saved["metadata_sha256"])

 def test_mlp_convergence_warning_is_not_silently_accepted(self):
  from sklearn.exceptions import ConvergenceWarning
  estimator=MagicMock()
  def fit(*args):warnings.warn("fixture convergence",ConvergenceWarning);return estimator
  estimator.fit.side_effect=fit
  c=self.context("mlp")
  with patch.object(t,"make_estimator",return_value=estimator),self.assertRaisesRegex(ValueError,"converge"):
   t.fit_model(c,self.frame(c))

 def test_xgboost_constructor_contract_with_mock_and_missing_dependency_clear(self):
  module=types.ModuleType("xgboost");module.XGBRegressor=MagicMock()
  with patch.dict(sys.modules,{"xgboost":module}):
   t.make_estimator(spec("xgboost"))
   module.XGBRegressor.assert_called_once_with(device="cpu",random_state=7,**HP["xgboost"])
  with patch.dict(sys.modules,{"xgboost":None}),self.assertRaisesRegex(ImportError,"not installed"):
   t.make_estimator(spec("xgboost"))

 def test_cli_fail_closed_before_opening_config_spark_or_data(self):
  args=["--artifact-root","unused","--algorithm","svr","--feature-set","minimal","--horizon","1","--hyperparameters","not-read.json"]
  with patch.object(t,"spec_from_args") as config,redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):t.main(args)
  config.assert_not_called()
  args=["--model-directory","unused","--metadata-sha256","x","--algorithm","svr","--feature-set","minimal","--horizon","1"]
  with patch.object(t,"load_context") as context,redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):e.main(args)
  context.assert_not_called()

 def test_training_runner_reads_only_train_after_full_preflight(self):
  c=self.context();frame=self.frame(c)
  with tempfile.TemporaryDirectory(prefix="tlcn-9a-run-") as temp, \
       patch.object(t,"load_context",return_value=c), \
       patch.object(p,"preflight_development_splits",return_value="receipt"), \
       patch.object(p,"load_preprocessing_split",return_value=frame) as read:
   result=t.run(MagicMock(),self.root,temp,spec(),prepare_development_training=True)
   self.assertTrue(Path(result["directory"]).is_dir())
   self.assertEqual(read.call_count,1)
   self.assertEqual(read.call_args.args[1],"train")
   self.assertEqual(read.call_args.kwargs["preflight"],"receipt")

 def test_failed_preflight_and_missing_published_receipt_prevent_fit_and_artifacts(self):
  c=self.context()
  with tempfile.TemporaryDirectory(prefix="tlcn-9a-blocked-") as temp, \
       patch.object(t,"load_context",return_value=c), \
       patch.object(p,"preflight_development_splits",side_effect=ValueError("bad row")), \
       patch.object(p,"load_preprocessing_split") as read,patch.object(t,"fit_model") as fit, \
       self.assertRaisesRegex(ValueError,"bad row"):
   t.run(MagicMock(),self.root,temp,spec(),prepare_development_training=True)
  read.assert_not_called();fit.assert_not_called()
  real=t.load_context(ROOT,spec());frame=MagicMock()
  with patch.object(t,"make_estimator") as factory,self.assertRaises(PermissionError):t.fit_model(real,frame)
  factory.assert_not_called();frame.select.assert_not_called()

 def test_xgboost_fit_receives_only_finite_unscaled_train_arrays_no_eval_set(self):
  c=self.context("xgboost");train=self.frame(c);estimator=MagicMock()
  with patch.object(t,"make_estimator",return_value=estimator),patch.object(t,"validate_bundle"):
   t.fit_model(c,train)
  args=estimator.fit.call_args.args
  self.assertEqual(estimator.fit.call_args.kwargs,{})
  self.assertEqual(args[0].shape,(4,c.state.payload["transformed_dimension"]))
  self.assertTrue(np.isfinite(args[0]).all())
  np.testing.assert_array_equal(args[1],train.target_water_level.to_numpy())
  self.assertEqual(args[0][0,0],1.0)  # Raw numerical value, not standardized.

 def test_prediction_nan_shape_and_state_memory_tamper_fail_closed(self):
  c=self.context();train=self.frame(c);val=self.frame(c,"validation");bundle=t.fit_model(c,train)
  for values in [np.full(4,np.nan),np.zeros(3)]:
   with patch.object(bundle.model,"predict",return_value=values),self.assertRaises(ValueError):
    t.predict_model(bundle,c,val)
  mutated=copy.deepcopy(c.state.payload)
  try:
   c.state.payload["medians"][0]+=1
   c.state.payload["payload_sha256"]=p._state_digest(c.state.payload)
   with self.assertRaises(ValueError):c.validate()
  finally:c.state.payload=mutated

 def test_evaluation_metrics_validation_guards_and_undefined_r2(self):
  c=self.context();frame=self.frame(c,"validation");ml=frame[p.SAMPLE_COLUMNS].copy()
  ml["prediction"]=ml.target_water_level+1.0
  actual=e.regression_metrics(ml,horizon=1)
  self.assertEqual(actual["n_evaluated"],4);self.assertEqual(actual["coverage"],1)
  self.assertEqual(actual["mae"],1);self.assertEqual(actual["rmse"],1);self.assertAlmostEqual(actual["r2"],0.2)
  one=ml.iloc[:1];self.assertIsNone(e.regression_metrics(one,horizon=1)["r2"])
  constant=ml.assign(target_water_level=2.0)
  self.assertEqual(e.regression_metrics(constant,horizon=1)["r2_undefined_reason"],"constant_target")
  for bad in [ml.assign(prediction=np.inf),ml.assign(target_usable=False),ml.assign(split="test"),pd.concat([ml,ml])]:
   with self.assertRaises((ValueError,PermissionError)):e.regression_metrics(bad,horizon=1)

 def test_evaluator_predicts_only_validation(self):
  c=self.context();frame=self.frame(c,"validation");bundle=t.fit_model(c,self.frame(c))
  with patch.object(t,"load_context",return_value=c),patch.object(t,"load_model",return_value=bundle), \
       patch.object(p,"preflight_development_splits",return_value="receipt"), \
       patch.object(p,"load_preprocessing_split",return_value=frame) as read, \
       patch.object(t,"fit_model",side_effect=AssertionError("evaluator fit")):
   result=e.run(MagicMock(),self.root,"unused",spec(),metadata_sha256="fixture",prepare_validation_evaluation=True)
   self.assertEqual(result["metrics"]["n_evaluated"],4)
   self.assertEqual(read.call_args.args[1],"validation")



class FactoryExtractionTests(unittest.TestCase):
 """9E.2a: constructors, mocks and metadata only; no Spark session/model fit."""

 def test_four_backends_forward_identical_hyperparameters_and_seeds(self):
  import model_factory as factory
  backends={"random_forest":("pyspark.ml.regression","RandomForestRegressor"),
            "xgboost":("xgboost","XGBRegressor"),"svr":("sklearn.svm","SVR"),
            "mlp":("sklearn.neural_network","MLPRegressor")}
  for algorithm,(module_name,class_name) in backends.items():
   for api in (factory.make_estimator,t.make_estimator):
    with self.subTest(algorithm=algorithm,api=api.__module__):
     module=types.ModuleType(module_name);constructor=MagicMock();setattr(module,class_name,constructor)
     given=spec(algorithm);original=copy.deepcopy(given.hyperparameters)
     expected=copy.deepcopy(original)
     if algorithm=="random_forest":
      expected.update(featuresCol="features",labelCol="target_water_level",predictionCol="prediction",seed=7)
     elif algorithm=="xgboost":expected.update(device="cpu",random_state=7)
     elif algorithm=="mlp":expected["random_state"]=7
     with patch.dict(sys.modules,{module_name:module}):
      self.assertIs(api(given),constructor.return_value)
     constructor.assert_called_once_with(**expected)
     self.assertEqual(given.hyperparameters,original)

 def test_actual_cpu_constructors_for_both_protocol_candidates_without_fit(self):
  from sklearn.svm import SVR
  from sklearn.neural_network import MLPRegressor
  from xgboost import XGBRegressor
  protocol=t.load_tabular_protocol(ROOT)
  for algorithm,cls in (("xgboost",XGBRegressor),("svr",SVR),("mlp",MLPRegressor)):
   for candidate in protocol["algorithms"][algorithm]["candidates"]:
    given=t.protocol_spec(protocol,algorithm,candidate["id"],"minimal",1)
    model=t.make_estimator(given)
    self.assertIsInstance(model,cls)
    params=model.get_params()
    for key,value in given.hyperparameters.items():self.assertEqual(params[key],value)
    if algorithm!="svr":self.assertEqual(params["random_state"],42)
    else:self.assertNotIn("random_state",params)
    if algorithm=="xgboost":self.assertEqual(params["device"],"cpu")

 def test_invalid_specs_preserve_errors_before_backend_import(self):
  import model_factory as factory
  bad_specs=[replace(spec(),algorithm="unknown"),replace(spec(),hyperparameters={}),
             replace(spec(),hyperparameters={**HP["svr"],"unknown":1}),replace(spec(),seed=42),
             replace(spec("mlp"),hyperparameters={**HP["mlp"],"early_stopping":True}),
             replace(spec("xgboost"),hyperparameters={**HP["xgboost"],"objective":"binary:logistic"})]
  for given in bad_specs:
   with self.assertRaises(ValueError) as direct:given.validate()
   for api in (factory.make_estimator,t.make_estimator):
    with self.assertRaises(type(direct.exception)) as actual:api(given)
    self.assertEqual(str(actual.exception),str(direct.exception))
  protocol=t.load_tabular_protocol(ROOT)
  with patch.object(factory,"make_estimator") as constructor,self.assertRaises(ValueError):
   t.protocol_spec(protocol,"mlp","candidate_c","minimal",1)
  constructor.assert_not_called()
  changed=copy.deepcopy(protocol);changed["algorithms"]["svr"]["candidates"][0]["parameters"]["C"]=-1
  with self.assertRaises(ValueError):t.validate_tabular_protocol(changed)

 def test_validation_once_and_json_copy_keeps_input_unchanged(self):
  original=copy.deepcopy(HP["mlp"])
  given=types.SimpleNamespace(algorithm="mlp",hyperparameters=copy.deepcopy(original),seed=7,validate=MagicMock())
  module=types.ModuleType("sklearn.neural_network")
  def mutate(**kwargs):kwargs["hidden_layer_sizes"].append(999);return "fixture"
  module.MLPRegressor=MagicMock(side_effect=mutate)
  with patch.dict(sys.modules,{"sklearn.neural_network":module}):
   self.assertEqual(t.make_estimator(given),"fixture")
  given.validate.assert_called_once_with()
  self.assertEqual(given.hyperparameters,original)

 def test_xgboost_import_error_is_identical_and_never_falls_back(self):
  import model_factory as factory
  message="XGBoost is not installed; do not install automatically or substitute another model"
  for api in (factory.make_estimator,t.make_estimator):
   with patch.dict(sys.modules,{"xgboost":None}),self.assertRaises(ImportError) as error:
    api(spec("xgboost"))
   self.assertEqual(str(error.exception),message)
   self.assertIsInstance(error.exception.__cause__,ImportError)

 def test_wrapper_signature_dynamic_delegation_and_legacy_patch_point(self):
  import inspect
  import model_factory as factory
  self.assertEqual(str(inspect.signature(t.make_estimator)),"(spec)")
  self.assertEqual(inspect.signature(t.make_estimator),inspect.signature(factory.make_estimator))
  given=spec()
  with patch.object(factory,"make_estimator",return_value="fixture") as delegate:
   self.assertEqual(t.make_estimator(given),"fixture")
  delegate.assert_called_once_with(given)
  context=types.SimpleNamespace(spec=spec("xgboost"),contract=object(),
                               state=types.SimpleNamespace(payload={"transformed_feature_order":["x0"]}))
  ready=pd.DataFrame({"x0":[1.0],"target_water_level":[2.0]})
  estimator=MagicMock()
  with patch.object(p,"_require_row_preflight"),patch.object(p,"_scope"), \
       patch.object(t,"transformed",return_value=ready),patch.object(t,"_metadata",return_value={}), \
       patch.object(t,"validate_bundle"),patch.object(t,"make_estimator",return_value=estimator) as legacy, \
       patch.object(factory,"make_estimator",side_effect=AssertionError("legacy patch bypassed")):
   bundle=t.fit_model(context,ready)
  legacy.assert_called_once_with(context.spec)
  self.assertIs(bundle.model,estimator.fit.return_value)
  estimator.fit.assert_called_once()

 def test_factory_leaf_import_orders_and_script_cli_do_not_start_spark(self):
  import ast,subprocess
  source=(ROOT/"ml/src/model_factory.py").read_text()
  tree=ast.parse(source)
  self.assertEqual([n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))],["make_estimator"])
  self.assertEqual([ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))],["import json"])
  for order in (("model_factory","train_models","evaluate_models"),("evaluate_models","train_models","model_factory")):
   script=("import sys,importlib;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");"+
           "mods=[importlib.import_module(n) for n in "+repr(order)+"];"+
           "import train_models as t,model_factory as f,evaluate_models as e;"+
           "assert t._model_factory is f and e.trainer is t;"+
           "assert t.ModelSpec.__module__=='train_models'")
   subprocess.run([sys.executable,"-B","-c",script],check=True,capture_output=True,text=True)
  leaf="import sys;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");import model_factory;assert not {'train_models','preprocessing','pyspark','sklearn','xgboost'}.intersection(sys.modules)"
  subprocess.run([sys.executable,"-B","-c",leaf],check=True,capture_output=True,text=True)
  path=str(ROOT/"ml/src/train_models.py")
  for mode in ([],["--prepare-controlled-pilot"],["--prepare-full-fold-resource-gate"]):
   result=subprocess.run([sys.executable,"-B",path,*mode,"--help"],capture_output=True,text=True)
   self.assertEqual(result.returncode,0,result.stderr)
  base=[sys.executable,"-B",path,"--prepare-full-fold-resource-gate","--algorithm","mlp","--fold","fold_2"]
  result=subprocess.run(base+["--candidate","mlp_regularized"],capture_output=True,text=True)
  self.assertEqual(result.returncode,2);self.assertIn("unrecognized arguments",result.stderr)
  result=subprocess.run([sys.executable,"-B",path],capture_output=True,text=True)
  self.assertEqual(result.returncode,2)

 def test_metadata_v2_and_factory_tamper_fail_before_deserialization(self):
  relative=f"{p.EXPERIMENT_ID}/train/horizon_1h"
  contract=types.SimpleNamespace(project_root=ROOT,feature_names=["x0"],split_manifest_sha256="a"*64,
      split_manifest={"output_sha256":{relative+"/part.parquet":"b"*64},"datasets":{relative:{"rows":4}}})
  context=types.SimpleNamespace(spec=spec(),contract=contract,validate=MagicMock(),
      state=types.SimpleNamespace(payload={"transformed_feature_order":["x0"],"transformed_dimension":1,"payload_sha256":"c"*64}),
      state_path=ROOT/"ml/models/preprocessing/fixture/state.json",state_sha256="d"*64)
  metadata=t._metadata(context,4)
  self.assertEqual(metadata["schema_version"],2)
  self.assertEqual(metadata["implementation_provenance_version"],2)
  self.assertEqual(metadata["implementation_sha256"]["model_factory.py"],t.sha(ROOT/"ml/src/model_factory.py"))
  self.assertEqual(metadata["implementation_sha256"]["tabular_protocol.py"],t.sha(ROOT/"ml/src/tabular_protocol.py"))
  self.assertEqual(metadata["implementation_sha256"]["resource_monitor.py"],t.sha(ROOT/"ml/src/resource_monitor.py"))
  t.validate_bundle(t.ModelBundle(None,metadata),context)
  with tempfile.TemporaryDirectory(prefix="tlcn-factory-metadata-fixture-") as temporary:
   directory=Path(temporary)/p.EXPERIMENT_ID/"svr/minimal/horizon_1h";directory.mkdir(parents=True)
   (directory/"model.joblib").write_bytes(b"non-executable fixture payload, not a model")
   current={**metadata,"serialization":"joblib","model_files_sha256":t._inventory(directory)}
   variants=[]
   old=copy.deepcopy(current);old["schema_version"]=1;variants.append(old)
   missing=copy.deepcopy(current);missing["implementation_sha256"].pop("model_factory.py");variants.append(missing)
   changed=copy.deepcopy(current);changed["implementation_sha256"]["model_factory.py"]="0"*64;variants.append(changed)
   missing_protocol=copy.deepcopy(current);missing_protocol["implementation_sha256"].pop("tabular_protocol.py");variants.append(missing_protocol)
   changed_protocol=copy.deepcopy(current);changed_protocol["implementation_sha256"]["tabular_protocol.py"]="0"*64;variants.append(changed_protocol)
   missing_monitor=copy.deepcopy(current);missing_monitor["implementation_sha256"].pop("resource_monitor.py");variants.append(missing_monitor)
   changed_monitor=copy.deepcopy(current);changed_monitor["implementation_sha256"]["resource_monitor.py"]="0"*64;variants.append(changed_monitor)
   for value in variants:
    (directory/"metadata.json").write_text(json.dumps(value))
    with patch("joblib.load") as deserialize,self.assertRaises(ValueError):
     t.load_model(directory,context,metadata_sha256=t.sha(directory/"metadata.json"))
    deserialize.assert_not_called()
   (directory/"metadata.json").write_text(json.dumps(current))
   digest=t.sha(directory/"metadata.json");actual_sha=t.sha
   for implementation in ("model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py"):
    def changed_implementation(path):
     return "0"*64 if Path(path).name==implementation else actual_sha(path)
    with patch.object(t,"sha",side_effect=changed_implementation),patch("joblib.load") as deserialize,self.assertRaises(ValueError):
     t.load_model(directory,context,metadata_sha256=digest)
    deserialize.assert_not_called()
   with patch("joblib.load",side_effect=AssertionError("fixture reached authenticated deserialize")) as deserialize, \
        self.assertRaisesRegex(AssertionError,"authenticated deserialize"):
    t.load_model(directory,context,metadata_sha256=digest)
   deserialize.assert_called_once()


class XGBoostCPUTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  try: metadata.version("xgboost-cpu")
  except metadata.PackageNotFoundError:raise unittest.SkipTest("Use the pinned ML CPU image for real XGBoost smoke tests")
  import xgboost
  cls.xgb=xgboost

 def test_cpu_distribution_version_and_runtime_metadata(self):
  self.assertEqual(self.xgb.__version__,"3.4.1")
  self.assertEqual(metadata.version("xgboost-cpu"),"3.4.1")
  with self.assertRaises(metadata.PackageNotFoundError):metadata.version("xgboost")
  self.assertFalse(self.xgb.build_info()["USE_CUDA"])
  versions=t.library_versions("xgboost")
  self.assertEqual(versions["xgboost"],"3.4.1")
  self.assertEqual(versions["xgboost_distribution"],"xgboost-cpu")
  self.assertEqual(versions["pyspark"],"4.1.1")

 def test_native_cpu_14_26_40_dimensions_and_ubj_roundtrip(self):
  rng=np.random.default_rng(7)
  with tempfile.TemporaryDirectory(prefix="tlcn-xgb-native-") as temp:
   for dimension,indicators in [(14,5),(26,7),(40,14)]:
    x=rng.normal(size=(32,dimension))
    x[:,-indicators:]=rng.integers(0,2,size=(32,indicators))
    y=2*x[:,0]-x[:,1]+0.1*x[:,2]
    model=t.make_estimator(spec("xgboost"));model.fit(x,y)
    prediction=model.predict(x)
    self.assertEqual(model.n_features_in_,dimension)
    self.assertTrue(np.isfinite(prediction).all())
    config=json.loads(model.get_booster().save_config())
    self.assertEqual(config["learner"]["generic_param"]["device"],"cpu")
    path=Path(temp)/f"model_{dimension}.ubj"
    model.save_model(path)
    restored=t.make_estimator(spec("xgboost"));restored.load_model(path)
    np.testing.assert_array_equal(prediction,restored.predict(x))

 def test_trainer_evaluator_state_policy_and_artifact_checksums_all_sets(self):
  import pyarrow as pa
  import pyarrow.parquet as pq
  with tempfile.TemporaryDirectory(prefix="tlcn-xgb-integrated-") as temp:
   root=Path(temp);scaffold(root)
   from build_features import _make_feature_metadata
   definitions,_,_=_make_feature_metadata()
   # The official JSON supplies only ordered indicator names, never data values.
   # All Parquet changes and learned statistics below belong to temporary fixtures.
   for h in t.HORIZONS:
    relative=f"{p.EXPERIMENT_ID}/train/horizon_{h}h/part.parquet"
    file=root/"ml/data/splits"/relative
    table=pq.read_table(file);rows=table.to_pylist()
    official=ROOT/"ml/models/preprocessing"/p.EXPERIMENT_ID/"v2/extended"/f"horizon_{h}h/state.json"
    names=json.loads(official.read_text())["indicator_feature_names"]
    for name in names:
     rows[1][name]=None
     provenance=definitions[name].get("provenance_column")
     if provenance:
      trace=rows[1][provenance]
      for item in trace if isinstance(trace,list) else [trace]:
       item["usable"]=False;item["value_valid"]=False
    pq.write_table(pa.Table.from_pylist(rows,schema=table.schema),file)
   manifest_path=root/"ml/data/splits/_split_manifest.json"
   manifest=json.loads(manifest_path.read_text())
   for relative in manifest["output_sha256"]:
    manifest["output_sha256"][relative]=t.sha(root/"ml/data/splits"/relative)
   manifest_path.write_text(json.dumps(manifest))
   for h in t.HORIZONS:
    for fs in p.FEATURE_SETS:
     contract=p.resolve_preprocessing_contract(root,feature_set=fs,horizon=h)
     state=p.FittedTabularState(contract).fit(p.load_preprocessing_split(contract,"train"))
     state.save(root/"ml/models/preprocessing"/p.EXPERIMENT_ID/"v2"/fs/f"horizon_{h}h/state.json")
   for fs,dimension in [("minimal",14),("core",26),("extended",40)]:
    context=t.load_context(root,spec("xgboost",fs))
    train=p.load_preprocessing_split(context.contract,"train")
    val=p.load_preprocessing_split(context.contract,"validation")
    state_sha=t.sha(context.state_path)
    with patch.object(p.FittedTabularState,"fit",side_effect=AssertionError("refit")), \
         patch.object(p.MedianScalerPreprocessor,"fit",side_effect=AssertionError("refit")):
     ready=t.transformed(context,train,split="train")
     order=context.state.payload["transformed_feature_order"];n=len(context.contract.feature_names)
     self.assertEqual(len(order),dimension)
     self.assertEqual(ready[order].iloc[0,0],train.iloc[0]["wl_mean_lag_1h"])
     self.assertTrue(np.isin(ready[order[n:]].to_numpy(),[0,1]).all())
     bundle=t.fit_model(context,train)
     before=t.predict_model(bundle,context,val)
     saved=t.save_model(bundle,context,root/"artifacts")
     loaded=t.load_model(saved["directory"],context,metadata_sha256=saved["metadata_sha256"])
     after=t.predict_model(loaded,context,val)
    np.testing.assert_allclose(before.prediction,after.prediction,rtol=1e-12,atol=1e-12)
    pd.testing.assert_frame_equal(before[p.SAMPLE_COLUMNS],val[p.SAMPLE_COLUMNS])
    self.assertEqual(loaded.metadata["transformed_feature_order"],order)
    self.assertEqual(loaded.metadata["versions"]["xgboost_distribution"],"xgboost-cpu")
    self.assertEqual(e.regression_metrics(e.predictions_pandas(after),horizon=1)["n_evaluated"],4)
    self.assertEqual(t.sha(context.state_path),state_sha)


class SparkRFTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  os.environ["PYSPARK_PYTHON"]=sys.executable;os.environ["PYSPARK_DRIVER_PYTHON"]=sys.executable;os.environ["SPARK_LOCAL_IP"]="127.0.0.1"
  from pyspark.sql import SparkSession
  cls.spark=(SparkSession.builder.master("local[2]").appName("TLCN-9A-Synthetic-Models")
             .config("spark.sql.session.timeZone","UTC").config("spark.sql.shuffle.partitions","2")
             .config("spark.ui.enabled","false").config("spark.ui.showConsoleProgress","false").getOrCreate())
  cls.spark.sparkContext.setLogLevel("ERROR")
 @classmethod
 def tearDownClass(cls):cls.spark.stop()

 def test_small_spark_rf_frozen_state_vector_and_roundtrip(self):
  from pyspark.ml.functions import vector_to_array
  with tempfile.TemporaryDirectory(prefix="tlcn-9a-rf-") as temp:
   root=Path(temp);fixture(root);c=t.load_context(root,spec("random_forest"))
   train=self.spark.read.parquet(str(p.preprocessing_split_path(c.contract,"train")))
   val=self.spark.read.parquet(str(p.preprocessing_split_path(c.contract,"validation")))
   with patch.object(p.SparkMedianPreprocessor,"fit",side_effect=AssertionError("RF imputer refit")):
    ready=t.transformed(c,train,split="train")
    vectors=np.asarray([r.v for r in ready.select(vector_to_array("features").alias("v")).collect()])
    reference=c.state.transform(p.load_preprocessing_split(c.contract,"train"),split="train",model="random_forest")
    expected=reference.frame[list(reference.predictor_order)].to_numpy()
    np.testing.assert_allclose(vectors,expected)
    bundle=t.fit_model(c,train)
    before=e.predictions_pandas(t.predict_model(bundle,c,val)).sort_values(p.KEYS).reset_index(drop=True)
    saved=t.save_model(bundle,c,root/"artifacts")
    loaded=t.load_model(saved["directory"],c,metadata_sha256=saved["metadata_sha256"])
    after=e.predictions_pandas(t.predict_model(loaded,c,val)).sort_values(p.KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(before,after)
    self.assertEqual(len(before),4)

if __name__=="__main__":unittest.main()
