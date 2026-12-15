"""9E.2d/e: extraction contracts with trusted temporary fixtures; no estimator fit."""
import ast
import copy
from contextlib import ExitStack
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"ml/src"),str(ROOT/"test")]
import train_models as t
import model_artifacts as artifacts

NEW_MODULES=("model_artifacts.py","resource_gates.py","temporal_cv.py")
BASELINE_AST={"load_context":"f440fbb1eed5990d22eea6796a7a300d7b215564f26ee41499de0fafddcaa4cd","_metadata":"566d1cb5c5d75d9c4a63fc5078e77d449452f937d214941c746f12af559ff3b7","validate_bundle":"cb3cc307693132b1e1fd1f5c7d9983c37b9835fbb670a667accca28cfaf0cfb2","artifact_directory":"56ccb01f29363d3a5217eafc6499a40bf7f8f15036a49a55e0f95a4fc40912de","_allowed_directory":"38be8a04b977f96cadd1bca71050f35743151fc80edd87f33836e660f1ffba08","_inventory":"5fb2e7fd729ccc7f81b312df707c35f9aea68ab8c1f6c31678c8ecd5f2e0a006","save_model":"d2d51971e8090f42f0808ee4d0aa4e9efb0db3ef9e254615e253234fd82a210c","load_model":"52adfc542d9fcd3f5c3cac3b9562ba045025765d56372028359d4c9f8da76f99","resource_gate_spec":"c41b9e0906c19c988ec862ad3920eb867646883781860230afd855466d1267d8","require_gate_resources":"b964f69254e4b6f063cbd1fead5e7f7524cf7b9075744c862a05315181ffe5d3","gate_execution_memory":"6719fa24f698847ec3353478335c48e0dfb46e2aca7101a1f1cef7ac4da2f26f","run_full_fold_gate":"c69ad6c13c69c9bc138f5a6628b104ea0af23851aad3d9ad28d74eee1b732ea8","resource_gate_main":"4551d52ad09e476cf1611a309314210db3b560a6e389e599d469d9e4a6273c65","temporal_fold":"6eeb3ea860fd3a70954ce19eca5faf9c04000b0d4290658b0d28ad53fb11dab2","prepare_rf_inputs":"90984c514d36ebd9a526f4c0d2bf4dcc61a485c96e9f21b1991f9dc852be284c","fit_cv_candidate":"9770198829be552b27640ae3fffbde19877e59c97404d8feacc055ef86972f25","select_cv_candidate":"c824f85fb4f9f5af120cc945d21eef986111a7b7ddd44b656890869d6e40b419","cv_reproducibility":"03edf82bdd7782460c31513dd1568b5ab155a8157eb89a6624b405a4a5e4e5f0","assert_final_training_boundary":"d24aec48c03e08bcb751b35acd3b6df04fa2966e91f54225f7455a428aa23108","FoldPreprocessing.__init__":"09474438cdff12318153186ee0017f7134188898f42ed9273ba0ddd16e417514","FoldPreprocessing.transform":"7e43b66f81561aa805d9cb06486eddd678e7bed5fccf7f7fee73c253d80c705f"}
BASELINE_SIGNATURES={"temporal_fold":"frame, contract, protocol, fold_id, *, projected=False","prepare_rf_inputs":"spark, fit_meta, tune_meta, x_fit, x_tune","fit_cv_candidate":"fold_state, spec, *, spark=None, compute_metrics=True, roundtrip=False, on_stage=None","resource_gate_spec":"protocol, fold_id, algorithm='random_forest'","require_gate_resources":"*, expected_memory_bytes=2147483648","gate_execution_memory":"protocol, fold_id, evidence_json=None, *, algorithm='random_forest'","run_full_fold_gate":"spark, project_root, fold_id, *, prepare_gate=False, algorithm='random_forest'","resource_gate_main":"argv","select_cv_candidate":"protocol, algorithm, feature_set, horizon, results","cv_reproducibility":"fold_state, spec, protocol_path","assert_final_training_boundary":"train, validation","load_context":"project_root, spec","_metadata":"context, rows","validate_bundle":"bundle, context","artifact_directory":"root, spec","_allowed_directory":"directory, context","_inventory":"directory","save_model":"bundle, context, artifact_root","load_model":"directory, context, *, metadata_sha256"}
ARTIFACT_FUNCTIONS=["load_context","_metadata","validate_bundle","artifact_directory","_allowed_directory","_inventory","save_model","load_model"]

class OriginalNames(ast.NodeTransformer):
    """Undo facade qualification and only the intentional provenance roster expansion."""
    def visit_Attribute(self,node):
        if isinstance(node.value,ast.Name) and node.value.id=="api":
            return ast.copy_location(ast.Name(id=node.attr,ctx=node.ctx),node)
        return self.generic_visit(node)
    def visit_Call(self,node):
        if (isinstance(node.func,ast.Name) and node.func.id=="getattr" and len(node.args)==3
                and isinstance(node.args[0],ast.Name) and node.args[0].id=="api"
                and isinstance(node.args[1],ast.Constant) and node.args[1].value=="print"):
            return ast.copy_location(ast.Name(id="print",ctx=ast.Load()),node)
        return self.generic_visit(node)
    def visit_Tuple(self,node):
        self.generic_visit(node)
        if any(isinstance(x,ast.Constant) and x.value=="resource_monitor.py" for x in node.elts):
            node.elts=[x for x in node.elts if not (isinstance(x,ast.Constant) and x.value in NEW_MODULES)]
        return node

def assert_original(test,module,names):
    tree=ast.parse(Path(module.__file__).read_text())
    nodes={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    for public,implementation in names.items():
        node=copy.deepcopy(nodes[implementation])
        position=next(i for i,a in enumerate(node.args.kwonlyargs) if a.arg=="api")
        del node.args.kwonlyargs[position];del node.args.kw_defaults[position]
        node.name=public.split(".")[-1]
        node=OriginalNames().visit(node)
        test.assertEqual(hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest(),
                         BASELINE_AST[public],public)

def context(algorithm="svr"):
    protocol=t.load_tabular_protocol(ROOT)
    panel=protocol["algorithms"][algorithm]
    spec=t.protocol_spec(protocol,algorithm,panel["candidates"][0]["id"],"minimal",1)
    relative=f"{spec.experiment_id}/train/horizon_1h"
    contract=types.SimpleNamespace(project_root=ROOT,feature_names=["x0"],split_manifest_sha256="a"*64,
        split_manifest={"output_sha256":{relative+"/part.parquet":"b"*64},"datasets":{relative:{"rows":4}}})
    return types.SimpleNamespace(spec=spec,contract=contract,validate=MagicMock(),
        state=types.SimpleNamespace(payload={"transformed_feature_order":["x0"],"transformed_dimension":1,"payload_sha256":"c"*64}),
        state_path=ROOT/"ml/models/preprocessing/fixture/state.json",state_sha256="d"*64)

class FixtureRegressor:
    """Picklable test backend; deliberately has no fit method."""
    def __init__(self,spec):
        self.spec=spec;self.n_features_in_=1;self.numFeatures=1
    def get_params(self):
        return dict(self.spec.hyperparameters,random_state=self.spec.seed,device="cpu")
    def getOrDefault(self,key):return self.spec.hyperparameters[key]
    def getSeed(self):return self.spec.seed
    def predict(self,values):return np.asarray(values)[:,0]*2+1
    def write(self):return self
    def save(self,directory):
        path=Path(directory);path.mkdir();(path/"fixture.json").write_text(json.dumps(self.spec.__dict__))
    @classmethod
    def load(cls,directory):
        return cls(t.ModelSpec(**json.loads((Path(directory)/"fixture.json").read_text())))
    def save_model(self,path):Path(path).write_text(json.dumps(self.spec.__dict__))
    def load_model(self,path):self.spec=t.ModelSpec(**json.loads(Path(path).read_text()))

def backend_fixtures(stack):
    for name,attribute in (("sklearn.svm","SVR"),("sklearn.neural_network","MLPRegressor"),
                           ("xgboost","XGBRegressor"),("pyspark.ml.regression","RandomForestRegressionModel")):
        module=types.ModuleType(name);setattr(module,attribute,FixtureRegressor)
        stack.enter_context(patch.dict(sys.modules,{name:module}))

class ModelArtifactsExtractionTests(unittest.TestCase):
    def test_original_bodies_and_public_signatures(self):
        assert_original(self,artifacts,{name:name for name in ARTIFACT_FUNCTIONS})
        for name in ARTIFACT_FUNCTIONS:
            parsed=ast.parse("def f("+BASELINE_SIGNATURES[name]+"):\n pass").body[0]
            actual=ast.parse(inspect.getsource(getattr(t,name))).body[0]
            self.assertEqual(ast.dump(parsed.args),ast.dump(actual.args))
            self.assertEqual(getattr(t,name).__module__,"train_models")

    def test_wrappers_delegate_dynamically_with_explicit_facade(self):
        cases={"artifact_directory":(("root","spec"),{}),"_allowed_directory":(("path","context"),{}),
               "_inventory":(("directory",),{}),"_metadata":(("context",4),{}),
               "validate_bundle":(("bundle","context"),{}),"load_context":(("root","spec"),{}),
               "save_model":(("bundle","context","root"),{}),
               "load_model":(("path","context"),{"metadata_sha256":"digest"})}
        for name,(args,kwargs) in cases.items():
            with patch.object(artifacts,name,return_value="delegated") as delegate:
                self.assertEqual(getattr(t,name)(*args,**kwargs),"delegated")
            delegate.assert_called_once_with(*args,**kwargs,api=t)
        with self.assertRaises(TypeError):artifacts.artifact_directory("root",object())

    def test_class_identity_and_lazy_evaluator_compatibility(self):
        import evaluate_models as evaluator
        self.assertIs(evaluator.trainer,t)
        for name in ("ModelContext","ModelBundle","ModelSpec"):
            self.assertEqual(getattr(t,name).__module__,"train_models")
            self.assertFalse(hasattr(artifacts,name))

    def test_backend_routes_roundtrip_without_fitting_or_official_artifacts(self):
        for algorithm,filename,serialization in (
                ("random_forest","model/fixture.json","spark_ml"),("xgboost","model.ubj","xgboost_ubj"),
                ("svr","model.joblib","joblib"),("mlp","model.joblib","joblib")):
            c=context(algorithm);model=FixtureRegressor(c.spec)
            bundle=t.ModelBundle(model,t._metadata(c,4))
            with ExitStack() as stack,tempfile.TemporaryDirectory(prefix="tlcn-extraction-fixture-") as temp:
                backend_fixtures(stack);stack.enter_context(patch.object(t,"make_estimator",side_effect=FixtureRegressor))
                saved=t.save_model(bundle,c,temp);directory=Path(saved["directory"])
                self.assertTrue((directory/filename).is_file())
                loaded=t.load_model(directory,c,metadata_sha256=saved["metadata_sha256"])
                self.assertIs(type(loaded.model),FixtureRegressor)
                self.assertEqual(loaded.metadata["serialization"],serialization)
                self.assertEqual(loaded.model.get_params(),model.get_params())
                np.testing.assert_array_equal(loaded.model.predict([[1],[2],[3],[4]]),model.predict([[1],[2],[3],[4]]))
                with self.assertRaises(FileExistsError):t.save_model(bundle,c,temp)

    def test_artifact_validation_precedes_deserialization_for_every_new_module(self):
        c=context();metadata=t._metadata(c,4)
        with tempfile.TemporaryDirectory(prefix="tlcn-auth-fixture-") as temp:
            path=t.artifact_directory(temp,c.spec);path.mkdir(parents=True)
            (path/"model.joblib").write_bytes(b"not executable")
            current={**metadata,"serialization":"joblib","model_files_sha256":t._inventory(path)}
            roster=current["implementation_sha256"]
            for name in ("model_artifacts.py","resource_gates.py","temporal_cv.py"):
                if not (ROOT/"ml/src"/name).exists():continue
                self.assertEqual(roster[name],t.sha(ROOT/"ml/src"/name))
                for mode in ("missing","wrong"):
                    value=copy.deepcopy(current)
                    if mode=="missing":value["implementation_sha256"].pop(name)
                    else:value["implementation_sha256"][name]="0"*64
                    (path/"metadata.json").write_text(json.dumps(value))
                    with patch("joblib.load") as deserialize,self.assertRaises(ValueError):
                        t.load_model(path,c,metadata_sha256=t.sha(path/"metadata.json"))
                    deserialize.assert_not_called()
            (path/"metadata.json").write_text(json.dumps(current))
            digest=t.sha(path/"metadata.json")
            for mode in ("wrong_metadata_hash","extra_payload","changed_payload"):
                if mode=="extra_payload":(path/"unexpected.bin").write_bytes(b"extra")
                if mode=="changed_payload":(path/"model.joblib").write_bytes(b"changed")
                with patch("joblib.load") as deserialize,self.assertRaises(ValueError):
                    t.load_model(path,c,metadata_sha256="0"*64 if mode=="wrong_metadata_hash" else digest)
                deserialize.assert_not_called()

    def test_directory_identity_and_symlinks_fail_closed(self):
        c=context()
        with self.assertRaises(ValueError):t._allowed_directory(ROOT/"wrong",c)
        with patch.object(t.Path,"is_symlink",return_value=True),self.assertRaises(PermissionError):
            t._allowed_directory(t.artifact_directory(tempfile.gettempdir(),c.spec),c)

    def test_legacy_validation_and_metadata_patch_points_remain_live(self):
        c=context()
        with patch.object(t,"_metadata",return_value={"schema_version":"fixture"}) as metadata,              self.assertRaisesRegex(ValueError,"schema_version"):
            t.validate_bundle(t.ModelBundle(None,{}),c)
        metadata.assert_called_once()
        with patch.object(t,"validate_bundle",side_effect=RuntimeError("legacy validation")),              self.assertRaisesRegex(RuntimeError,"legacy validation"):
            t.save_model(t.ModelBundle(None,{}),c,"unused")

import resource_gates as gates
GATE_FUNCTIONS=["resource_gate_spec","require_gate_resources","gate_execution_memory","run_full_fold_gate","resource_gate_main"]

class ResourceGatesExtractionTests(unittest.TestCase):
    def test_original_bodies_and_public_signatures(self):
        assert_original(self,gates,{name:name for name in GATE_FUNCTIONS})
        for name in GATE_FUNCTIONS:
            parsed=ast.parse("def f("+BASELINE_SIGNATURES[name]+"):\n pass").body[0]
            actual=ast.parse(inspect.getsource(getattr(t,name))).body[0]
            self.assertEqual(ast.dump(parsed.args),ast.dump(actual.args))

    def test_wrappers_delegate_at_call_time(self):
        cases={"resource_gate_spec":(("protocol","fold_2"),{"algorithm":"mlp"}),
               "require_gate_resources":((),{"expected_memory_bytes":2147483648}),
               "gate_execution_memory":(("protocol","fold_2","evidence"),{"algorithm":"mlp"}),
               "run_full_fold_gate":(("spark","root","fold_2"),{"prepare_gate":True,"algorithm":"mlp"}),
               "resource_gate_main":((["--help"],),{})}
        # Wrappers forward original defaults explicitly, including positional defaults.
        expected_args={"resource_gate_spec":("protocol","fold_2","mlp")}
        for name,(args,kwargs) in cases.items():
            with patch.object(gates,name,return_value="fixture") as implementation:
                self.assertEqual(getattr(t,name)(*args,**kwargs),"fixture")
            if name=="resource_gate_spec":implementation.assert_called_once_with(*expected_args[name],api=t)
            else:implementation.assert_called_once_with(*args,**kwargs,api=t)

    def test_scope_candidates_and_protocol_are_unchanged(self):
        protocol=t.load_tabular_protocol(ROOT)
        for algorithm in t.ALGORITHMS:
            for fold in ("fold_1","fold_2"):
                spec=t.resource_gate_spec(protocol,fold,algorithm)
                self.assertEqual((spec.feature_set,spec.horizon),("minimal",1))
                self.assertEqual(spec,t.protocol_spec(protocol,algorithm,
                    protocol["algorithms"][algorithm]["candidates"][0]["id"],"minimal",1))
        for fold in ("fold_3","validation","test","pilot"):
            with self.assertRaises(ValueError):t.resource_gate_spec(protocol,fold)
        with self.assertRaises(ValueError):t.resource_gate_spec(protocol,"fold_1","lstm")

    def evidence(self):
        protocol=t.load_tabular_protocol(ROOT)
        return protocol,dict(step="9D.4b",algorithm="mlp",retry_ordinal=1,previous_limit_bytes=2147483648,
            prior_container="tlcn-ml-9d4b-fixture-2g",image_id=protocol["resources"]["image_id"],
            implementation_sha256=t.sha(t.__file__),implementation_provenance_version=2,
            implementation_files_sha256=t._estimator_implementation_sha256(),
            protocol_sha256=t.sha(ROOT/"ml/config/tabular_protocol.yaml"),exit_code=137,
            docker_oom_killed=True,cgroup_oom_kill=0,resource_headroom_verified=True)

    def test_oom_requires_current_complete_implementation_for_every_new_module(self):
        protocol,evidence=self.evidence()
        self.assertEqual(t.gate_execution_memory(protocol,"fold_2",algorithm="mlp"),2147483648)
        self.assertEqual(t.gate_execution_memory(protocol,"fold_2",json.dumps(evidence),algorithm="mlp"),3221225472)
        for name in NEW_MODULES:
            if not (ROOT/"ml/src"/name).is_file():continue
            self.assertEqual(evidence["implementation_files_sha256"][name],t.sha(ROOT/"ml/src"/name))
            for mode in ("missing","wrong","source_drift"):
                wrong=copy.deepcopy(evidence)
                if mode=="missing":wrong["implementation_files_sha256"].pop(name)
                elif mode=="wrong":wrong["implementation_files_sha256"][name]="0"*64
                original_sha=t.sha
                def observed(path):return "0"*64 if mode=="source_drift" and Path(path).name==name else original_sha(path)
                with patch.object(t,"sha",side_effect=observed),self.assertRaises(PermissionError):
                    t.gate_execution_memory(protocol,"fold_2",json.dumps(wrong),algorithm="mlp")

    def test_non_oom_retry_scope_headroom_and_image_fail_closed(self):
        protocol,evidence=self.evidence()
        for update in ({"docker_oom_killed":False},{"resource_headroom_verified":False},
                       {"retry_ordinal":2},{"image_id":"wrong"},{"step":"9D.4a"},
                       {"algorithm":"svr"},{"exit_code":0},{"protocol_sha256":"0"*64},
                       {"previous_limit_bytes":3221225472}):
            with self.assertRaises(PermissionError):
                t.gate_execution_memory(protocol,"fold_2",json.dumps({**evidence,**update}),algorithm="mlp")

    def test_cli_keeps_live_resource_checks_before_spark(self):
        args=["--prepare-full-fold-resource-gate","--algorithm","mlp","--fold","fold_2"]
        with patch.object(t,"memory_checkpoint"),patch.object(t,"require_gate_resources",side_effect=PermissionError("patched limit")) as limit,              self.assertRaisesRegex(PermissionError,"patched limit"):
            t.resource_gate_main(args)
        limit.assert_called_once_with(expected_memory_bytes=2147483648)

    def test_oom_checks_remain_enforcement_not_monitor_best_effort(self):
        with patch.object(t.Path,"is_file",return_value=False),self.assertRaises(PermissionError):
            t.require_gate_resources()
        with patch.object(t.Path,"read_text",side_effect=OSError("broken strict reader")),self.assertRaises(OSError):
            t.gate_memory_observation()
        protocol,evidence=self.evidence()
        with patch.object(t,"_estimator_implementation_sha256",return_value={}),self.assertRaises(PermissionError):
            t.gate_execution_memory(protocol,"fold_2",json.dumps(evidence),algorithm="mlp")

    def test_builtin_and_trainer_stdout_patches_are_resolved_at_call_time(self):
        for name in ("builtins","trainer"):
            target=patch("builtins.print") if name=="builtins" else patch.object(t,"print",create=True)
            with target as output,patch.object(t.prep,"preflight_development_splits",side_effect=ValueError("fixture stop")),                  self.assertRaisesRegex(ValueError,"fixture stop"):
                t.run_full_fold_gate(MagicMock(),ROOT,"fold_2",prepare_gate=True,algorithm="mlp")
            output.assert_called_once_with("RESOURCE_GATE_PREFLIGHT_START fold=fold_2",flush=True)


import temporal_cv as temporal
TEMPORAL_FUNCTIONS=["temporal_fold","prepare_rf_inputs","fit_cv_candidate","select_cv_candidate","cv_reproducibility","assert_final_training_boundary"]


class TemporalCVExtractionTests(unittest.TestCase):
    def test_original_scientific_bodies_including_fold_preprocessing(self):
        names={name:name for name in TEMPORAL_FUNCTIONS}
        names.update({"FoldPreprocessing.__init__":"initialize_fold","FoldPreprocessing.transform":"transform_fold"})
        assert_original(self,temporal,names)

    def test_public_signatures_and_identity_classes_stay_in_trainer(self):
        for name in TEMPORAL_FUNCTIONS:
            before=ast.parse("def f("+BASELINE_SIGNATURES[name]+"):\n pass").body[0]
            current=ast.parse(inspect.getsource(getattr(t,name))).body[0]
            self.assertEqual(ast.dump(before.args),ast.dump(current.args))
        for name in ("CVTrainSource","ProjectedCVTrainSource","PilotTrainSource","FoldPreprocessing"):
            self.assertEqual(getattr(t,name).__module__,"train_models")
            self.assertFalse(hasattr(temporal,name))
        for name in ("_CV_TRAIN_PROOF","_PROJECTED_CV_PROOF"):
            self.assertFalse(hasattr(temporal,name))

    def test_function_wrappers_preserve_live_delegate_lookup(self):
        cases={
          "temporal_fold":(("frame","contract","protocol","fold_2"),{"projected":True}),
          "prepare_rf_inputs":(("spark","fit_meta","tune_meta","x_fit","x_tune"),{}),
          "fit_cv_candidate":(("state","spec"),{"spark":None,"compute_metrics":False,"roundtrip":True,"on_stage":None}),
          "select_cv_candidate":(("protocol","svr","minimal",1,[]),{}),
          "cv_reproducibility":(("state","spec","protocol_path"),{}),
          "assert_final_training_boundary":(("train","validation"),{})}
        for name,(args,kwargs) in cases.items():
            with patch.object(temporal,name,return_value="delegated") as implementation:
                self.assertEqual(getattr(t,name)(*args,**kwargs),"delegated")
            implementation.assert_called_once_with(*args,**kwargs,api=t)

    def test_fold_class_methods_delegate_without_moving_class_identity(self):
        source=object();protocol={}
        with patch.object(temporal,"initialize_fold",return_value=None) as initialize:
            instance=t.FoldPreprocessing(source,protocol,"fold_2","minimal")
        initialize.assert_called_once_with(instance,source,protocol,"fold_2","minimal",
                                            pilot=False,on_stage=None,api=t)
        with patch.object(temporal,"transform_fold",return_value="batch") as transform:
            self.assertEqual(instance.transform("spec",partition="tune"),"batch")
        transform.assert_called_once_with(instance,"spec",partition="tune",api=t)

    def test_backend_fit_predict_roundtrips_with_mocks_only(self):
        import pandas as pd
        from test_ml_temporal_protocol import TemporalProtocolTests
        from test_ml_preprocessing import scaffold
        with tempfile.TemporaryDirectory(prefix="tlcn-cv-extraction-") as temp:
            root=Path(temp);scaffold(root)
            (root/"ml/config/tabular_protocol.yaml").write_bytes((ROOT/"ml/config/tabular_protocol.yaml").read_bytes())
            fixture=TemporalProtocolTests();fixture.root=root;fixture.protocol=t.load_tabular_protocol(root)
            for algorithm in t.ALGORITHMS:
                with fixture.state(fold="fold_2") as state:
                    spec=fixture.candidate(algorithm);keys=state.fold["tune"][t.prep.SAMPLE_COLUMNS].copy()
                    prediction=keys.target_water_level.to_numpy(dtype=float)
                    dimensions=len(state.engine.feature_order_)
                    model=MagicMock();model.fit.return_value=model
                    model.n_features_in_=dimensions;model.numFeatures=dimensions
                    model.fit_status_=0;model.n_iter_=2
                    model.get_params.return_value=dict(spec.hyperparameters,random_state=spec.seed)
                    model.predict.return_value=prediction
                    model.support_=np.array([0,1])
                    model.loss_curve_=[0.1,0.05];model.loss_=0.05;model.best_loss_=0.04
                    model.coefs_=[np.zeros((dimensions,32)),np.zeros((32,1))]
                    model.intercepts_=[np.zeros(32),np.zeros(1)]
                    model.hidden_layer_sizes=[32];model.n_layers_=3;model.n_outputs_=1
                    model.activation="relu";model.out_activation_="identity"
                    model.transform.return_value.select.return_value.toPandas.return_value=pd.DataFrame(
                        {"_row":range(len(keys)),"prediction":prediction})
                    fake_spark=MagicMock();fake_spark.conf.get.return_value="UTC"
                    rf=types.ModuleType("pyspark.ml.regression");rf.RandomForestRegressionModel=MagicMock()
                    rf.RandomForestRegressionModel.load.return_value=model
                    stages=[]
                    with patch.object(t,"make_estimator",return_value=model) as constructor,                          patch.object(t,"prepare_rf_inputs",return_value=("rf_train","rf_tune")),                          patch("joblib.dump") as dump,patch("joblib.load",return_value=model),                          patch.dict(sys.modules,{"pyspark.ml.regression":rf}):
                        fitted,checks=t.fit_cv_candidate(state,spec,spark=fake_spark,
                            compute_metrics=False,roundtrip=True,on_stage=stages.append)
                    self.assertIs(fitted,model)
                    self.assertEqual(checks["roundtrip"],"PASS");self.assertEqual(checks["coverage"],1)
                    self.assertEqual(checks["n_evaluated"],len(keys));self.assertNotIn("rmse",checks)
                    pd.testing.assert_frame_equal(keys,state.fold["tune"][t.prep.SAMPLE_COLUMNS])
                    self.assertIn("before_estimator_fit",stages)
                    constructor.assert_called_with(spec)
                    if algorithm!="random_forest":
                        args=model.fit.call_args.args
                        self.assertEqual(args[0].shape,(len(state.fold["fit"]),dimensions))
                        np.testing.assert_array_equal(args[1],state.fold["fit"].target_water_level)
                        self.assertTrue(np.isin(args[0][:,9:],[0,1]).all())
                    if algorithm in ("svr","mlp"):dump.assert_called_once()


class ImportAndFacadeTests(unittest.TestCase):
    def test_leaf_modules_import_without_trainer_or_backends(self):
        script=("import sys;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");"+
                "import model_artifacts,resource_gates,temporal_cv;"+
                "assert not {'train_models','preprocessing','pyspark','sklearn','xgboost','numpy'}.intersection(sys.modules)")
        subprocess.run([sys.executable,"-B","-c",script],check=True,capture_output=True,text=True)

    def test_import_orders_and_class_identity_in_fresh_process(self):
        for order in (
            ["resource_gates","temporal_cv","model_artifacts","train_models","evaluate_models"],
            ["evaluate_models","model_artifacts","train_models","temporal_cv","resource_gates"]):
            script=("import sys,importlib;sys.path.insert(0,"+repr(str(ROOT/"ml/src"))+");"+
                    "[importlib.import_module(n) for n in "+repr(order)+"];"+
                    "import train_models as t,evaluate_models as e,temporal_cv as c,resource_gates as g,model_artifacts as a;"+
                    "assert e.trainer is t and t._temporal_cv is c and t._resource_gates is g and t._model_artifacts is a;"+
                    "assert all(getattr(t,n).__module__=='train_models' for n in ('ModelSpec','ModelContext','ModelBundle','CVTrainSource','ProjectedCVTrainSource','PilotTrainSource','FoldPreprocessing'))")
            subprocess.run([sys.executable,"-B","-c",script],check=True,capture_output=True,text=True)

    def test_implementation_roster_exactly_covers_all_participating_modules(self):
        required={"train_models.py","model_factory.py","tabular_protocol.py","resource_monitor.py",*NEW_MODULES}
        self.assertEqual(set(t._estimator_implementation_sha256()),required)
        for name,digest in t._estimator_implementation_sha256().items():
            self.assertEqual(digest,t.sha(ROOT/"ml/src"/name))
        self.assertTrue(required <= set(t._metadata(context(),4)["implementation_sha256"]))



