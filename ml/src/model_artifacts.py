"""model_artifacts implementation; explicit trainer facade preserves legacy patch points.

No import of trainer, source reads, backend startup or job execution at import.
Identity/proof-token classes remain in trainer; api is supplied only by wrappers.
"""
import builtins as _builtins


def load_context(project_root, spec, *, api):
    spec.validate()
    root=api.Path(project_root).resolve()
    contract=api.prep.resolve_preprocessing_contract(root,experiment_id=spec.experiment_id,
                                                feature_set=spec.feature_set,horizon=spec.horizon)
    path=root/"ml/models/preprocessing"/spec.experiment_id/"v2"/spec.feature_set/f"horizon_{spec.horizon}h"/"state.json"
    state=api.prep.FittedTabularState.load(path,contract)
    context=api.ModelContext(spec,contract,state,path,api.sha(path))
    context.validate()
    return context


def _metadata(context, rows, *, api):
    c=context.contract;s=context.state.payload;spec=context.spec
    relative=f"{spec.experiment_id}/train/horizon_{spec.horizon}h"
    return dict(schema_version=2,implementation_provenance_version=2,**spec.identity,hyperparameters=api.json.loads(api._json(spec.hyperparameters)),seed=spec.seed,
                seed_policy="deterministic_no_seed" if spec.algorithm=="svr" else "explicit_seed",
                fit_split="train",fit_rows=rows,train_target_years=[2021,2022,2023],
                raw_feature_order=list(c.feature_names),transformed_feature_order=s["transformed_feature_order"],
                transformed_dimension=s["transformed_dimension"],
                preprocessing=dict(path=context.state_path.relative_to(c.project_root).as_posix(),sha256=context.state_sha256,
                                   payload_sha256=s["payload_sha256"],schema_version=2),
                training_provenance=dict(split_manifest_sha256=c.split_manifest_sha256,dataset=relative,
                                         files_sha256={k:v for k,v in c.split_manifest["output_sha256"].items() if api.Path(k).parent.as_posix()==relative}),
                implementation_sha256={name:api.sha(api.Path(api.__file__).with_name(name)) for name in ("train_models.py","common.py","preprocessing.py","model_factory.py","tabular_protocol.py","resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                versions=api.library_versions(spec.algorithm),compute_device="cpu",convergence="converged_or_not_applicable")


def validate_bundle(bundle, context, *, api):
    context.validate()
    expected=api._metadata(context,bundle.metadata.get("fit_rows"))
    for key,value in expected.items():
        if bundle.metadata.get(key)!=value:raise ValueError(f"Model/state/provenance metadata mismatch: {key}")
    relative=f"{context.spec.experiment_id}/train/horizon_{context.spec.horizon}h"
    if type(bundle.metadata.get("fit_rows")) is not int or bundle.metadata["fit_rows"]!=context.contract.split_manifest["datasets"][relative]["rows"]:
        raise ValueError("Training cohort size mismatch")
    if bundle.model is not None:
        if context.spec.algorithm=="random_forest":
            from pyspark.ml.regression import RandomForestRegressionModel
            if not isinstance(bundle.model,RandomForestRegressionModel):raise TypeError("Expected Spark RF model")
            dimension=bundle.model.numFeatures
            actual={key:bundle.model.getOrDefault(key) for key in context.spec.hyperparameters}
            seed=bundle.model.getSeed()
        else:
            from sklearn.svm import SVR
            from sklearn.neural_network import MLPRegressor
            if context.spec.algorithm=="xgboost":
                from xgboost import XGBRegressor
                cls=XGBRegressor
            else:cls=SVR if context.spec.algorithm=="svr" else MLPRegressor
            if not isinstance(bundle.model,cls):raise TypeError("Estimator class does not match model identity")
            dimension=bundle.model.n_features_in_
            actual={key:bundle.model.get_params()[key] for key in context.spec.hyperparameters}
            seed=None if context.spec.algorithm=="svr" else bundle.model.get_params()["random_state"]
            if context.spec.algorithm=="xgboost" and bundle.model.get_params().get("device")!="cpu":
                raise ValueError("XGBoost compute device must remain CPU")
        if dimension!=expected["transformed_dimension"] or api._json(actual)!=api._json(context.spec.hyperparameters) or seed!=context.spec.seed:
            raise ValueError("Fitted estimator dimension/hyperparameters/seed mismatch")


def artifact_directory(root, spec, *, api):
    spec.validate()
    return api.Path(root)/spec.experiment_id/spec.algorithm/spec.feature_set/f"horizon_{spec.horizon}h"


def _allowed_directory(directory, context, *, api):
    path=api.Path(directory)
    expected=(context.spec.experiment_id,context.spec.algorithm,context.spec.feature_set,f"horizon_{context.spec.horizon}h")
    if tuple(path.parts[-4:])!=expected:raise ValueError("Model artifact layout/identity mismatch")
    resolved=path.resolve()
    allowed=[(context.contract.project_root/"ml/models").resolve(),api.Path(api.tempfile.gettempdir()).resolve()]
    if not any(resolved.is_relative_to(p) and resolved!=p for p in allowed) or path.is_symlink():
        raise PermissionError("Model artifact must be in ML models or private staging")
    return resolved


def _inventory(directory, *, api):
    files={}
    for path in directory.rglob("*"):
        if path.is_symlink() or path.is_junction():raise PermissionError("No linked model artifact paths")
        if path.is_file() and path!=directory/"metadata.json":files[path.relative_to(directory).as_posix()]=api.sha(path)
    if not files:raise ValueError("Missing model payload files")
    return files


def save_model(bundle, context, artifact_root, *, api):
    api.validate_bundle(bundle,context)
    path=api._allowed_directory(api.artifact_directory(artifact_root,context.spec),context)
    if path.exists():raise FileExistsError("Refuse to overwrite model artifacts")
    path.mkdir(parents=True,exist_ok=False)
    algorithm=context.spec.algorithm
    if algorithm=="random_forest":bundle.model.write().save(str(path/"model"));fmt="spark_ml"
    elif algorithm=="xgboost":bundle.model.save_model(path/"model.ubj");fmt="xgboost_ubj"
    else:
        import joblib
        joblib.dump(bundle.model,path/"model.joblib");fmt="joblib"
    metadata={**bundle.metadata,"serialization":fmt,"model_files_sha256":api._inventory(path)}
    with (path/"metadata.json").open("x",encoding="utf-8") as stream:stream.write(api._json(metadata)+"\n")
    return dict(directory=str(path),metadata_sha256=api.sha(path/"metadata.json"))


def load_model(directory, context, *, metadata_sha256, api):
    path=api._allowed_directory(directory,context)
    if not isinstance(metadata_sha256,str) or len(metadata_sha256)!=64 or api.sha(path/"metadata.json")!=metadata_sha256:
        raise ValueError("Expected authenticated model metadata SHA-256 before backend deserialization")
    metadata=api.json.loads((path/"metadata.json").read_text(encoding="utf-8"))
    api.validate_bundle(api.ModelBundle(None,metadata),context)
    if metadata.get("model_files_sha256")!=api._inventory(path):raise ValueError("Model payload roster/SHA-256 mismatch")
    algorithm=context.spec.algorithm
    expected={"random_forest":"spark_ml","xgboost":"xgboost_ubj","svr":"joblib","mlp":"joblib"}[algorithm]
    if metadata.get("serialization")!=expected:raise ValueError("Wrong serialization backend")
    if algorithm=="random_forest":
        from pyspark.ml.regression import RandomForestRegressionModel
        model=RandomForestRegressionModel.load(str(path/"model"))
    elif algorithm=="xgboost":model=api.make_estimator(context.spec);model.load_model(path/"model.ubj")
    else:
        import joblib
        model=joblib.load(path/"model.joblib")
    bundle=api.ModelBundle(model,metadata);api.validate_bundle(bundle,context)
    return bundle

