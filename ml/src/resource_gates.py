"""resource_gates implementation; explicit trainer facade preserves legacy patch points.

No import of trainer, source reads, backend startup or job execution at import.
Identity/proof-token classes remain in trainer; api is supplied only by wrappers.
"""
import builtins as _builtins


def resource_gate_spec(protocol, fold_id, algorithm='random_forest', *, api):
    """Candidate A only: RF/XGBoost/SVR/MLP folds 1/2."""
    api.validate_tabular_protocol(protocol)
    if fold_id not in ("fold_1", "fold_2"):
        raise ValueError("Resource gate accepts only fold_1/fold_2; no pilot/prefix scope")
    if algorithm not in ("random_forest", "xgboost", "svr", "mlp"):
        raise ValueError("Only approved RF/XGBoost/SVR/MLP Candidate A / Fold 1/2 gates are enabled")
    candidate_id = {"random_forest": "rf_small", "xgboost": "xgb_small", "svr": "svr_regularized", "mlp": "mlp_small"}[algorithm]
    spec = api.protocol_spec(protocol, algorithm, candidate_id, "minimal", 1)
    if algorithm == "random_forest":
        expected = dict(numTrees=100, maxDepth=6, maxBins=32, minInstancesPerNode=5,
                        featureSubsetStrategy="sqrt", subsamplingRate=1.0)
    elif algorithm == "xgboost":
        expected = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=1.0,
                        colsample_bytree=1.0, reg_lambda=1.0, tree_method="hist", n_jobs=2,
                        objective="reg:squarederror")
        if protocol["algorithms"][algorithm]["candidates"][0]["id"] != candidate_id:
            raise ValueError("XGBoost Candidate A order differs from the approved YAML contract")
    elif algorithm == "svr":
        expected = dict(kernel="rbf", C=1.0, epsilon=0.05, gamma="scale", cache_size=256, max_iter=100000, tol=0.001)
        if protocol["algorithms"][algorithm]["candidates"][0]["id"] != candidate_id:
            raise ValueError("SVR Candidate A order differs from the approved YAML contract")
    else:
        expected = dict(hidden_layer_sizes=[32], activation="relu", solver="adam", alpha=0.001,
                        learning_rate_init=0.001, max_iter=2000, tol=0.0001, early_stopping=False,
                        shuffle=False, n_iter_no_change=40)
        if protocol["algorithms"][algorithm]["candidates"][0]["id"] != candidate_id:
            raise ValueError("MLP Candidate A order differs from the approved YAML contract")
    if spec.hyperparameters != expected or spec.seed != (None if algorithm == "svr" else 42):
        raise ValueError("Candidate A differs from the approved gate contract; do not override YAML")
    return spec


def require_gate_resources(*, expected_memory_bytes=2147483648, api):
    """Check actual cgroup limits before creating Spark or scanning source data."""
    memory = api.Path("/sys/fs/cgroup/memory.max")
    cpu = api.Path("/sys/fs/cgroup/cpu.max")
    if (expected_memory_bytes not in (2147483648, 3221225472)
            or not memory.is_file() or memory.read_text().strip() != str(expected_memory_bytes)
            or not cpu.is_file() or cpu.read_text().strip() != "200000 100000"):
        raise PermissionError("Full-fold gate CPU/memory limits differ from the approved execution")


def gate_execution_memory(protocol, fold_id, evidence_json=None, *, algorithm='random_forest', api):
    """Step-scoped exception; host supervisor verifies Docker evidence/headroom.

    No Docker socket is exposed to ML containers. The supervisor supplies its
    inspected prior outcome; the default path remains pinned to 2 GiB.
    """
    if evidence_json is None:
        return 2147483648
    try:
        evidence = api.json.loads(evidence_json)
        prior = evidence["prior_container"]
        scope = {"9D.1b": ("fold_1", "tlcn-ml-9d1b-", "random_forest"),
                 "9D.1c": ("fold_2", "tlcn-ml-9d1c-", "random_forest"),
                 "9D.2a": ("fold_1", "tlcn-ml-9d2a-", "xgboost"),
                 "9D.2b": ("fold_2", "tlcn-ml-9d2b-", "xgboost"),
                 "9D.3a": ("fold_1", "tlcn-ml-9d3a-", "svr"),
                 "9D.3b": ("fold_2", "tlcn-ml-9d3b-", "svr"),
                 "9D.4a": ("fold_1", "tlcn-ml-9d4a-", "mlp"),
                 "9D.4b": ("fold_2", "tlcn-ml-9d4b-", "mlp")}.get(evidence["step"])
        if (scope is None or fold_id != scope[0] or algorithm != scope[2]
                or evidence.get("algorithm", "random_forest") != algorithm or evidence["retry_ordinal"] != 1
                or evidence["previous_limit_bytes"] != 2147483648
                or not isinstance(prior, str) or not prior.startswith(scope[1]) or not prior.endswith("-2g")
                or evidence["image_id"] != protocol["resources"]["image_id"]
                or evidence["implementation_sha256"] != api.sha(api.__file__)
                or type(evidence.get("implementation_provenance_version")) is not int
                or evidence["implementation_provenance_version"] != 2
                or evidence.get("implementation_files_sha256") != api._estimator_implementation_sha256()
                or evidence["protocol_sha256"] != api.sha(api.Path(api.__file__).parents[1]/"config/tabular_protocol.yaml")
                or evidence["exit_code"] == 0
                or not (evidence["docker_oom_killed"] is True or evidence["cgroup_oom_kill"] > 0)
                or evidence["resource_headroom_verified"] is not True):
            raise ValueError("Unverified or out-of-scope OOM retry")
    except (KeyError, TypeError, ValueError) as exc:
        raise PermissionError("3-GiB exception requires this step's verified 2-GiB OOM and safe resource check") from exc
    return 3221225472


def run_full_fold_gate(spark, project_root, fold_id, *, prepare_gate=False, algorithm='random_forest', api):
    """One complete fold, one fit, no metrics/ranking/files or official state use.

    The external supervisor must launch fold 2 only after fold 1 passes, with
    GNU timeout and the unchanged CPU/memory limits for each container.
    """
    if not prepare_gate:
        raise PermissionError("Explicit --prepare-full-fold-resource-gate opt-in required")
    protocol = api.load_tabular_protocol(project_root)
    spec = api.resource_gate_spec(protocol, fold_id, algorithm)
    candidate_id = {"random_forest": "rf_small", "xgboost": "xgb_small", "svr": "svr_regularized", "mlp": "mlp_small"}[algorithm]
    started = api.time.perf_counter()
    getattr(api, "print", _builtins.print)(f"RESOURCE_GATE_PREFLIGHT_START fold={fold_id}", flush=True)
    receipt = api.prep.preflight_development_splits(project_root, spark=spark)
    api.gc.collect()  # Release only expired Python references from this preflight.
    api.memory_checkpoint("after_full_preflight", spark)
    source = api.authenticate_projected_cv_train(spark, project_root, "minimal", 1, preflight=receipt)
    api.prep._require_row_preflight(source.contract, receipt)
    preflight_seconds = api.time.perf_counter() - started
    getattr(api, "print", _builtins.print)(f"PASS: resource gate full preflight fold={fold_id} seconds={preflight_seconds:.3f}", flush=True)
    preprocess_started = api.time.perf_counter()
    checkpoint = lambda stage: api.memory_checkpoint(stage, spark)
    state = api.FoldPreprocessing(source, protocol, fold_id, "minimal", pilot=False, on_stage=checkpoint)
    if algorithm in ("svr", "mlp") and (state.engine.fit_split_ != "train"
            or state.engine.fit_rows_ != len(state.fold["fit"])
            or state.engine.scaler is None or state.engine.scaler.n_samples_seen_ != len(state.fold["fit"])):
        raise ValueError(f"{algorithm.upper()} preprocessing/scaler must be fitted on this fold-fit cohort only")
    fit_before = api._frame_digest(state.fold["fit"][api.prep.SAMPLE_COLUMNS])
    tune_before = api._frame_digest(state.fold["tune"][api.prep.SAMPLE_COLUMNS])
    cohort = dict(fold_id=fold_id, fit_before_purge=len(state.fold["fit"])+len(state.fold["purged"]),
                  purged_count=len(state.fold["purged"]), fit_rows=len(state.fold["fit"]),
                  tune_rows=len(state.fold["tune"]), predictor_count=len(state.names),
                  indicator_count=len(state.engine.indicator_feature_names_),
                  indicator_features=state.engine.indicator_feature_names_,
                  transformed_dimension=len(state.engine.feature_order_),
                  fit_interval=[state.fold["fit"].target_time.min().isoformat(),state.fold["fit"].target_time.max().isoformat()],
                  tune_interval=[state.fold["tune"].target_time.min().isoformat(),state.fold["tune"].target_time.max().isoformat()],
                  fit_cohort_digest=fit_before, tune_cohort_digest=tune_before)
    if algorithm in ("svr", "mlp"):
        cohort["scaler_fit_rows"] = int(state.engine.scaler.n_samples_seen_)
        cohort["scaling_policy"] = "fold_fit_numeric_only_indicators_unscaled"
    preprocessing_seconds = api.time.perf_counter() - preprocess_started
    getattr(api, "print", _builtins.print)("RESOURCE_GATE_COHORT " + api._json(cohort), flush=True)
    getattr(api, "print", _builtins.print)(f"RESOURCE_GATE_FIT_START fold={fold_id} algorithm={algorithm} candidate={candidate_id}", flush=True)
    _, checks = api.fit_cv_candidate(state, spec, spark=spark, compute_metrics=False, roundtrip=True,
                                 on_stage=checkpoint)
    checks["resource_gate"] = True
    if (fit_before != api._frame_digest(state.fold["fit"][api.prep.SAMPLE_COLUMNS])
            or tune_before != api._frame_digest(state.fold["tune"][api.prep.SAMPLE_COLUMNS])):
        raise ValueError("Full-fold gate changed sample keys or targets")
    return dict(**spec.identity, **cohort, candidate_id=candidate_id, status="success", resource_gate=True,
                selection_eligible=False, preflight="PASS", preflight_seconds=preflight_seconds,
                preprocessing_seconds=preprocessing_seconds, execution_seconds=api.time.perf_counter()-started,
                checks=checks, hyperparameters=spec.hyperparameters, seed=spec.seed,
                implementation_provenance_version=2,
                implementation_files_sha256=api._estimator_implementation_sha256(),
                versions=api.library_versions(algorithm), protocol_sha256=api.sha(api.Path(project_root)/"ml/config/tabular_protocol.yaml"))


def resource_gate_main(argv, *, api):
    parser = api.argparse.ArgumentParser(description="Approved RF/XGBoost/SVR/MLP Candidate A / Minimal / +1h full-fold gate; no metrics")
    parser.add_argument("--prepare-full-fold-resource-gate", action="store_true", required=True)
    parser.add_argument("--project-root", type=api.Path, default=api.PROJECT_ROOT)
    parser.add_argument("--fold", choices=("fold_1", "fold_2"), required=True)
    parser.add_argument("--algorithm", choices=("random_forest", "xgboost", "svr", "mlp"), default="random_forest")
    args = parser.parse_args(argv)
    protocol = api.load_tabular_protocol(args.project_root)
    api.resource_gate_spec(protocol, args.fold, args.algorithm)
    limit_bytes = api.gate_execution_memory(protocol, args.fold, api.os.environ.get("TLCN_GATE_OOM_RETRY_EVIDENCE"), algorithm=args.algorithm)
    api.memory_checkpoint("container_startup")
    api.require_gate_resources(expected_memory_bytes=limit_bytes)
    from pyspark.sql import SparkSession
    resources = protocol["resources"]
    spark = (SparkSession.builder.master(resources["spark_master"]).appName("TLCN-ML-V1-Full-Fold-Resource-Gate")
             .config("spark.driver.memory", resources["spark_driver_memory"])
             .config("spark.sql.session.timeZone", resources["spark_session_timezone"])
             .config("spark.sql.shuffle.partitions", "2").config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        result = api.run_full_fold_gate(spark, args.project_root, args.fold, prepare_gate=True, algorithm=args.algorithm)
        observation = api.gate_memory_observation(limit_bytes=limit_bytes)
        result["memory_observation"] = observation
        peak, events = observation["peak_bytes"], observation["events"]
        if peak >= 0.9 * limit_bytes:
            getattr(api, "print", _builtins.print)(f"WARNING: resource gate peak cgroup memory is >=90% of the {limit_bytes//(1024**3)}-GiB execution limit", flush=True)
        if events.get("oom", 0) or events.get("oom_kill", 0):
            getattr(api, "print", _builtins.print)("RESOURCE_GATE_MEMORY " + api._json(result["memory_observation"]), flush=True)
            raise MemoryError("Resource gate recorded cgroup OOM events; no second fold/automatic retry")
        getattr(api, "print", _builtins.print)("RESOURCE_GATE_RESULT " + api._json(result), flush=True)
    except Exception:
        # Preserve the original failure even when the JVM has already died.
        try:
            getattr(api, "print", _builtins.print)("RESOURCE_GATE_FAILURE_MEMORY " + api._json(api.gate_memory_observation(limit_bytes=limit_bytes)), flush=True)
        except Exception as diagnostic_error:
            getattr(api, "print", _builtins.print)(f"WARNING: cgroup failure diagnostics unavailable: {diagnostic_error}", flush=True)
        raise
    finally:
        primary_failed = api.sys.exc_info()[0] is not None
        try:
            spark.stop()
        except Exception as cleanup_error:
            if not primary_failed:
                raise
            getattr(api, "print", _builtins.print)(f"WARNING: Spark cleanup failed after primary gate error: {cleanup_error}", flush=True)

