"""temporal_cv implementation; explicit trainer facade preserves legacy patch points.

No import of trainer, source reads, backend startup or job execution at import.
Identity/proof-token classes remain in trainer; api is supplied only by wrappers.
"""
import builtins as _builtins


def temporal_fold(frame, contract, protocol, fold_id, *, projected=False, api):
    """Pure chronological partition; not an authorization to fit preprocessing."""
    api.validate_tabular_protocol(protocol)
    if projected:
        api.validate_projected_frame(frame, contract)
    else:
        api.prep.validate_preprocessing_frame(frame, contract, "train")
    matches = [f for f in protocol["folds"] if f["id"] == fold_id]
    if len(matches) != 1:
        raise ValueError("Unknown temporal fold")
    fold = matches[0]
    time = api.feature_wall_time(frame.target_time)
    boundary = api.pd.Timestamp(fold["fit_end"])
    effective_end = boundary - api.pd.Timedelta(hours=contract.horizon)
    fit = frame.loc[(time >= api.pd.Timestamp(fold["fit_start"])) & (time < effective_end)].copy()
    tune = frame.loc[(time >= api.pd.Timestamp(fold["tune_start"])) & (time < api.pd.Timestamp(fold["tune_end"]))].copy()
    purged = frame.loc[(time >= effective_end) & (time < boundary), api.prep.KEYS + ["target_time"]].copy()
    sort = ["target_time", "location_id", "forecast_origin", "horizon_hours"]
    fit = fit.sort_values(sort, kind="stable").reset_index(drop=True)
    tune = tune.sort_values(sort, kind="stable").reset_index(drop=True)
    if fit.empty or tune.empty:
        raise ValueError("Empty fit/tune fold; no automatic alternative years")
    if not fit[api.prep.KEYS].merge(tune[api.prep.KEYS], on=api.prep.KEYS, how="inner").empty:
        raise ValueError("Fold target keys overlap")
    if api.feature_wall_time(fit.target_time).max() > api.feature_wall_time(tune.feature_cutoff_time).min():
        raise ValueError("Fold fitted labels exceed earliest tune observation cutoff")
    return dict(id=fold_id, fit=fit, tune=tune, purged=purged,
                effective_fit_end=effective_end.isoformat(), boundaries=dict(fold),
                cohort_digest=api._frame_digest(tune[api.prep.SAMPLE_COLUMNS]))


def prepare_rf_inputs(spark, fit_meta, tune_meta, x_fit, x_tune, *, api):
    """Preserve the original RF row order/partitioning and exact vector values."""
    from pyspark.ml.linalg import Vectors
    train = spark.createDataFrame([(float(y), Vectors.dense(x)) for y, x in
                                  zip(fit_meta.target_water_level, x_fit)], ["target_water_level", "features"])
    tune = spark.createDataFrame([(int(i), Vectors.dense(x)) for i, x in enumerate(x_tune)], ["_row", "features"])
    return train, tune


def fit_cv_candidate(fold_state, spec, *, spark=None, compute_metrics=True, roundtrip=False, on_stage=None, api):
    """Single ephemeral task; caller must enforce the protocol process timeout.

    No grid is launched, no files are written and no official full-Train state
    is accessed. Candidate failures propagate; callers must not silently retry.
    """
    spec.validate()
    panel = fold_state.protocol["algorithms"][spec.algorithm]
    if not any(spec == api.protocol_spec(fold_state.protocol, spec.algorithm, c["id"], spec.feature_set, spec.horizon)
               for c in panel["candidates"]):
        raise ValueError("Estimator is not a predeclared protocol candidate")
    fit_meta, x_fit = fold_state.transform(spec, partition="fit")
    tune_meta, x_tune = fold_state.transform(spec, partition="tune")
    expected_dimension = x_fit.shape[1]
    if on_stage is not None:
        on_stage("after_transformation")
    if spec.algorithm == "random_forest":
        if spark is None or spark.conf.get("spark.sql.session.timeZone") != "UTC":
            raise ValueError("RF fold requires UTC Spark session")
        train, tune = api.prepare_rf_inputs(spark, fit_meta, tune_meta, x_fit, x_tune)
        del x_fit, x_tune
        api.gc.collect()
        if on_stage is not None:
            on_stage("after_rf_input_preparation")
    if on_stage is not None:
        on_stage("before_estimator_construction")
    estimator = api.make_estimator(spec)
    fit_started = api.time.perf_counter()
    if fold_state.pilot:
        getattr(api, "print", _builtins.print)(f"PILOT_FIT_START algorithm={spec.algorithm} fit_rows={len(fit_meta)} tune_rows={len(tune_meta)}", flush=True)
    from sklearn.exceptions import ConvergenceWarning
    with api.warnings.catch_warnings(record=True) as captured:
        api.warnings.simplefilter("always", ConvergenceWarning)
        if on_stage is not None:
            on_stage("before_estimator_fit")
        if spec.algorithm == "random_forest":
            estimator_started = api.time.perf_counter()
            model = estimator.fit(train)
            estimator_fit_seconds = api.time.perf_counter() - estimator_started
            if on_stage is not None:
                on_stage("after_estimator_fit")
            predict_started = api.time.perf_counter()
            result = model.transform(tune).select("_row", "prediction").toPandas().sort_values("_row")
            if result._row.tolist() != list(range(len(tune_meta))):
                raise ValueError("RF prediction keys changed")
            prediction = result.prediction.to_numpy(dtype=float)
            prediction_seconds = api.time.perf_counter() - predict_started
        else:
            estimator_started = api.time.perf_counter()
            model = estimator.fit(x_fit, fit_meta.target_water_level.to_numpy(dtype=float))
            estimator_fit_seconds = api.time.perf_counter() - estimator_started
            if on_stage is not None:
                on_stage("after_estimator_fit")
            if spec.algorithm == "svr":
                n_iter = getattr(model, "n_iter_", None)
                fit_status = getattr(model, "fit_status_", None)
                convergence = dict(n_iter=int(n_iter) if isinstance(n_iter, (int, api.np.integer)) else None,
                                   fit_status=int(fit_status) if isinstance(fit_status, (int, api.np.integer)) else None,
                                   max_iter=spec.hyperparameters["max_iter"],
                                   convergence_warning_count=sum(issubclass(w.category, ConvergenceWarning) for w in captured))
                convergence["reached_max_iter"] = (convergence["n_iter"] is not None
                                                     and convergence["n_iter"] >= convergence["max_iter"])
                support = getattr(model, "support_", None)
                if isinstance(support, api.np.ndarray) and support.ndim == 1:
                    convergence["n_support_vectors"] = int(support.size)
                getattr(api, "print", _builtins.print)("SVR_CONVERGENCE " + api._json(convergence), flush=True)
                if (convergence["n_iter"] is None or convergence["fit_status"] is None
                        or convergence["fit_status"] != 0 or convergence["convergence_warning_count"]
                        or convergence["reached_max_iter"]):
                    raise ValueError("SVR nonconverged or convergence evidence unavailable; no retry/parameter change")
            if spec.algorithm == "mlp":
                # Only training/optimizer diagnostics; never inspect Tune loss.
                n_iter = getattr(model, "n_iter_", None)
                curve = api.np.asarray(getattr(model, "loss_curve_", []), dtype=float)
                loss = getattr(model, "loss_", None)
                best_loss = getattr(model, "best_loss_", None)
                weights = list(getattr(model, "coefs_", [])) + list(getattr(model, "intercepts_", []))
                finite_loss = lambda value: isinstance(value, (int, float, api.np.number)) and bool(api.np.isfinite(value))
                convergence = dict(n_iter=int(n_iter) if isinstance(n_iter, (int, api.np.integer)) else None,
                                   max_iter=spec.hyperparameters["max_iter"],
                                   loss=float(loss) if finite_loss(loss) else None,
                                   best_loss=float(best_loss) if finite_loss(best_loss) else None,
                                   loss_curve_length=int(curve.size),
                                   loss_first=float(curve[0]) if curve.ndim == 1 and curve.size and api.np.isfinite(curve[0]) else None,
                                   loss_last=float(curve[-1]) if curve.ndim == 1 and curve.size and api.np.isfinite(curve[-1]) else None,
                                   parameters_finite=bool(weights) and all(bool(api.np.isfinite(w).all()) for w in weights),
                                   convergence_warning_count=sum(issubclass(w.category, ConvergenceWarning) for w in captured),
                                   estimator_fit_seconds=estimator_fit_seconds)
                convergence["reached_max_iter"] = (convergence["n_iter"] is not None
                                                     and convergence["n_iter"] >= convergence["max_iter"])
                curve_finite = curve.ndim == 1 and curve.size > 0 and api.np.isfinite(curve).all()
                convergence["minimum_loss_observed"] = float(curve.min()) if curve_finite else None
                convergence["loss_final_minus_best"] = (convergence["loss"]-convergence["best_loss"]
                                                        if convergence["loss"] is not None and convergence["best_loss"] is not None else None)
                getattr(api, "print", _builtins.print)("MLP_CONVERGENCE " + api._json(convergence), flush=True)
                if (convergence["n_iter"] is None or convergence["n_iter"] <= 0
                        or convergence["reached_max_iter"] or convergence["convergence_warning_count"]
                        or convergence["loss"] is None or convergence["best_loss"] is None
                        or curve.ndim != 1 or curve.size != convergence["n_iter"] or not api.np.isfinite(curve).all()
                        or not convergence["parameters_finite"]):
                    raise ValueError("MLP nonconverged/nonfinite or convergence evidence unavailable; no retry/parameter change")
            predict_started = api.time.perf_counter()
            prediction = model.predict(x_tune)
            prediction_seconds = api.time.perf_counter() - predict_started
        if any(issubclass(w.category, ConvergenceWarning) for w in captured) or getattr(model, "fit_status_", 0) != 0:
            raise ValueError(f"Candidate nonconverged; fit_predict_seconds={api.time.perf_counter()-fit_started:.6f}; ineligible, no automatic parameter change")
    fit_predict_seconds = api.time.perf_counter() - fit_started
    dimension = model.numFeatures if spec.algorithm == "random_forest" else model.n_features_in_
    if dimension != expected_dimension:
        raise ValueError("Fitted pilot/CV model feature dimension mismatch")
    prediction = api.np.asarray(prediction, dtype=float)
    if prediction.shape != (len(tune_meta),) or not api.np.isfinite(prediction).all():
        raise ValueError("Pilot/CV prediction shape or finite check failed; no dropped rows")
    metrics = dict(n_evaluated=len(tune_meta), n_eligible=len(tune_meta), coverage=1.0,
                   cohort_digest=fold_state.fold["cohort_digest"])
    if compute_metrics:
        import evaluate_models as evaluation
        metrics = evaluation.temporal_cv_metrics(tune_meta, prediction, contract=fold_state.contract,
                                                 protocol=fold_state.protocol, fold_id=fold_state.fold["id"])
    if spec.algorithm in ("svr", "mlp"):
        metrics["convergence"] = convergence
    if spec.algorithm == "mlp":
        metrics["resolved_estimator_parameters"] = model.get_params(deep=False)
        metrics["network"] = dict(hidden_layer_sizes=list(model.hidden_layer_sizes), n_layers=int(model.n_layers_),
                                  activation=model.activation, output_activation=model.out_activation_,
                                  n_outputs=int(model.n_outputs_), weight_shapes=[list(w.shape) for w in model.coefs_])
    if roundtrip:
        # Temporary backend-native artifacts only; no official model/state paths.
        with api.tempfile.TemporaryDirectory(prefix="tlcn-pilot-roundtrip-") as temp:
            path = api.Path(temp)
            if spec.algorithm == "random_forest":
                from pyspark.ml.regression import RandomForestRegressionModel
                model.save(str(path / "model"))
                restored = RandomForestRegressionModel.load(str(path / "model"))
                result = restored.transform(tune).select("_row", "prediction").toPandas().sort_values("_row")
                if result._row.tolist() != list(range(len(tune_meta))):
                    raise ValueError("RF roundtrip changed prediction keys")
                again = result.prediction.to_numpy(dtype=float)
            elif spec.algorithm == "xgboost":
                model.save_model(path / "model.ubj")
                restored = api.make_estimator(spec)
                restored.load_model(path / "model.ubj")
                again = restored.predict(x_tune)
            else:
                import joblib
                joblib.dump(model, path / "model.joblib")
                restored = joblib.load(path / "model.joblib")
                if spec.algorithm == "svr":
                    if (type(restored) is not type(model) or restored.get_params() != model.get_params()
                            or restored.n_features_in_ != expected_dimension
                            or restored.fit_status_ != model.fit_status_ or restored.n_iter_ != model.n_iter_):
                        raise ValueError("SVR roundtrip model type/parameters/shape/convergence identity mismatch")
                if spec.algorithm == "mlp":
                    if (type(restored) is not type(model) or restored.get_params() != model.get_params()
                            or restored.n_features_in_ != expected_dimension or restored.n_iter_ != model.n_iter_
                            or restored.n_layers_ != model.n_layers_ or restored.n_outputs_ != model.n_outputs_
                            or restored.loss_ != model.loss_ or restored.best_loss_ != model.best_loss_
                            or len(restored.coefs_) != len(model.coefs_) or len(restored.intercepts_) != len(model.intercepts_)):
                        raise ValueError("MLP roundtrip model type/parameters/shape/convergence identity mismatch")
                    for before, after in zip(model.coefs_+model.intercepts_, restored.coefs_+restored.intercepts_):
                        api.np.testing.assert_array_equal(before, after)
                    api.np.testing.assert_array_equal(model.loss_curve_, restored.loss_curve_)
                again = restored.predict(x_tune)
            if spec.algorithm == "xgboost":
                # Native UBJ on this pinned CPU backend preserves predictions
                # exactly; synthetic tests exercise the actual save/load API.
                api.np.testing.assert_array_equal(prediction, api.np.asarray(again, dtype=float))
                metrics["roundtrip_policy"] = "xgboost_cpu_ubj_exact_numeric_values"
            elif spec.algorithm == "mlp":
                # Float64 MLP/joblib fixtures verify this BLAS-aware tolerance;
                # the measured difference is also reported rather than assumed.
                api.np.testing.assert_allclose(prediction, again, rtol=1e-10, atol=1e-12)
                metrics.update(roundtrip_policy="sklearn_mlp_joblib_rtol_1e-10_atol_1e-12",
                               roundtrip_model_identity="PASS", roundtrip_model_type=type(restored).__module__+"."+type(restored).__name__,
                               roundtrip_max_abs_error=float(api.np.max(api.np.abs(prediction-api.np.asarray(again, dtype=float)))))
            else:
                api.np.testing.assert_allclose(prediction, again, rtol=1e-12, atol=1e-12)
                if spec.algorithm == "svr":
                    metrics.update(roundtrip_policy="sklearn_svr_joblib_rtol_1e-12_atol_1e-12",
                                   roundtrip_model_identity="PASS", roundtrip_model_type=type(restored).__module__+"."+type(restored).__name__,
                                   roundtrip_max_abs_error=float(api.np.max(api.np.abs(prediction-api.np.asarray(again, dtype=float)))))
        metrics["roundtrip"] = "PASS"
    metrics["fit_predict_seconds"] = fit_predict_seconds
    metrics["estimator_fit_seconds"] = estimator_fit_seconds
    metrics["prediction_seconds"] = prediction_seconds
    metrics["pilot"] = fold_state.pilot
    return model, metrics


def select_cv_candidate(protocol, algorithm, feature_set, horizon, results, *, api):
    """Rank only complete identical cohorts; do not salvage partial/nonconverged fits."""
    api.validate_tabular_protocol(protocol)
    ids = [c["id"] for c in protocol["algorithms"][algorithm]["candidates"]]
    folds = [f["id"] for f in protocol["folds"]]
    if len(results) != len(ids)*len(folds):
        raise ValueError("Need an explicit success/failure result for every candidate and fold")
    seen, cohorts, scores = set(), {}, {}
    for row in results:
        identity = (row["candidate_id"], row["fold_id"])
        if identity in seen or identity[0] not in ids or identity[1] not in folds:
            raise ValueError("Duplicate/unknown CV result")
        seen.add(identity)
        if row["identity"] != api.protocol_spec(protocol, algorithm, identity[0], feature_set, horizon).identity:
            raise ValueError("CV result model identity mismatch")
        if row["status"] not in ("success", "nonconverged", "timeout", "oom", "failed"):
            raise ValueError("Unknown candidate execution status")
        if row["status"] != "success":
            continue
        metrics = row["metrics"]
        if (metrics.get("pilot", False) or metrics.get("resource_gate", False)
                or metrics["coverage"] != 1.0 or metrics["n_evaluated"] <= 0
                or metrics["n_evaluated"] != metrics["n_eligible"]
                or not all(api.np.isfinite(metrics[k]) and metrics[k] >= 0 for k in ("rmse", "mae"))
                or len(metrics.get("cohort_digest", "")) != 64):
            raise ValueError("Incomplete/non-finite/unidentified CV cohort")
        cohort = (metrics["cohort_digest"], metrics["n_evaluated"])
        if identity[1] in cohorts and cohorts[identity[1]] != cohort:
            raise ValueError("Candidates evaluated on different fold keys/targets")
        cohorts[identity[1]] = cohort
        scores[identity] = metrics
    eligible = [i for i in ids if all((i, f) in scores for f in folds)]
    if not eligible:
        raise ValueError("Both candidates failed/nonconverged; cell blocked")
    means = {i: {k: float(api.np.mean([scores[(i, f)][k] for f in folds])) for k in ("rmse", "mae")} for i in eligible}
    best = min(means[i]["rmse"] for i in eligible)
    tied = [i for i in eligible if means[i]["rmse"] <= best + protocol["selection"]["rmse_tie_absolute_tolerance"]]
    best_mae = min(means[i]["mae"] for i in tied)
    winner = next(i for i in ids if i in tied and means[i]["mae"] <= best_mae + protocol["selection"]["mae_tie_absolute_tolerance"])
    return dict(candidate_id=winner, spec=api.protocol_spec(protocol, algorithm, winner, feature_set, horizon),
                mean_metrics=means, protocol_id=protocol["protocol_id"], selection_split="train_temporal_cv_only")


def cv_reproducibility(fold_state, spec, protocol_path, *, api):
    protocol = api.load_tabular_protocol(fold_state.contract.project_root)
    if protocol != fold_state.protocol or api.sha(protocol_path) != api.sha(fold_state.contract.project_root / "ml/config/tabular_protocol.yaml"):
        raise ValueError("Protocol changed during CV")
    c = fold_state.contract
    candidates = [candidate["id"] for candidate in protocol["algorithms"][spec.algorithm]["candidates"]
                  if api.protocol_spec(protocol, spec.algorithm, candidate["id"], spec.feature_set, spec.horizon) == spec]
    if len(candidates) != 1:
        raise ValueError("Unknown protocol model identity")
    return dict(**spec.identity, implementation_provenance_version=2,
                protocol_id=protocol["protocol_id"], protocol_sha256=api.sha(protocol_path),
                candidate_id=candidates[0], pilot=fold_state.pilot, selection_eligible=not fold_state.pilot,
                selection_metric="equal_mean_fold_rmse",
                hyperparameters=spec.hyperparameters, seed=spec.seed, versions=api.library_versions(spec.algorithm),
                fold=fold_state.fold["boundaries"], effective_fit_end=fold_state.fold["effective_fit_end"],
                purged_keys=api.json.loads(fold_state.fold["purged"].to_json(orient="records", date_format="iso", date_unit="ns")),
                purged_count=len(fold_state.fold["purged"]),
                cohort_digest=fold_state.fold["cohort_digest"],
                split_manifest_sha256=c.split_manifest_sha256,
                config_sha256=api.sha(c.project_root / "ml/config/experiment.yaml"),
                feature_manifest_sha256=api.sha(c.project_root / "ml/reports/feature_selection/selected_features.yaml"),
                implementation_sha256={n: api.sha(api.Path(api.__file__).with_name(n)) for n in
                                       ("train_models.py", "evaluate_models.py", "preprocessing.py", "common.py", "model_factory.py", "tabular_protocol.py", "resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")},
                preprocessing_policy=protocol["preprocessing"],
                predictor_order=fold_state.names, transformed_order=fold_state.engine.feature_order_,
                indicator_features=fold_state.engine.indicator_feature_names_)


def assert_final_training_boundary(train, validation, *, api):
    """No automatic deletion/refit if full-Train labels postdate early Val origins."""
    if train.empty or validation.empty:
        raise ValueError("Need complete Train/Validation keyed cohorts for final boundary check")
    if not train.split.eq("train").all() or not validation.split.eq("validation").all():
        raise PermissionError("Final boundary check accepts Train/Validation only")
    if api.feature_wall_time(train.target_time).max() > api.feature_wall_time(validation.feature_cutoff_time).min():
        raise ValueError("Full-Train fitted labels exceed earliest Validation cutoff; separate explicit boundary decision required")


def initialize_fold(self, source, protocol, fold_id, feature_set, *, pilot=False, on_stage=None, api):
    if isinstance(source, api.PilotTrainSource) and (not pilot or source.protocol != protocol):
        raise PermissionError("Bounded pilot source cannot authorize full temporal CV")
    source.validate()
    self.source, self.protocol = source, api.json.loads(api._json(protocol))
    projected = isinstance(source, api.ProjectedCVTrainSource)
    if projected and source.contract.feature_set != feature_set:
        raise ValueError("Projected source/feature set identity mismatch")
    self.fold = api.temporal_fold(source.frame, source.contract, protocol, fold_id, projected=projected)
    self.pilot = bool(pilot)
    if pilot:
        policy = protocol["pilot"]
        if (fold_id, feature_set, source.contract.horizon) != (policy["fold"], policy["feature_set"], policy["horizon"]):
            raise ValueError("Pilot is restricted to fold 1 / Minimal / +1h")
        self.fold["fit"] = self.fold["fit"].head(policy["fit_prefix_rows_max"]).copy()
        self.fold["tune"] = self.fold["tune"].head(policy["tune_prefix_rows_max"]).copy()
        self.fold["cohort_digest"] = api._frame_digest(self.fold["tune"][api.prep.SAMPLE_COLUMNS])
    self.contract = api.prep.resolve_preprocessing_contract(source.contract.project_root,
                            feature_set=feature_set, horizon=source.contract.horizon)
    self.names = list(self.contract.feature_names)
    if on_stage is not None:
        on_stage("after_fold_selection")
    self.engine = api.prep.MedianScalerPreprocessor(self.names, scale=True, missing_indicators=True)
    self.engine.fit(self.fold["fit"])
    if on_stage is not None:
        on_stage("after_preprocessing_fit")
    self._fit_digest = api._frame_digest(self.fold["fit"])
    self._tune_digest = api._frame_digest(self.fold["tune"])


def transform_fold(self, spec, *, partition, api):
    spec.validate()
    self.source.validate()
    if partition not in ("fit", "tune"):
        raise PermissionError("Only authenticated fold fit/tune, no Validation or Test")
    if (spec.feature_set, spec.horizon, spec.experiment_id) != (
            self.contract.feature_set, self.contract.horizon, self.contract.experiment_id):
        raise ValueError("Fold model/state identity mismatch")
    frame = self.fold[partition]
    expected = self._fit_digest if partition == "fit" else self._tune_digest
    if api._frame_digest(frame) != expected:
        raise ValueError("Fold partition changed")
    if spec.algorithm in ("random_forest", "xgboost"):
        # Do not allocate scaled numeric data only to overwrite it for trees.
        api.prep._scope(frame)
        api.prep._target_guard(frame)
        matrix = api.prep._pandas_matrix(frame, self.names)
        values = self.engine.imputer.transform(matrix)
        positions = [self.names.index(name) for name in self.engine.indicator_feature_names_]
        if self.engine.missing_indicators:
            values = api.np.concatenate([values, api.np.isnan(matrix[:, positions]).astype(float)], axis=1)
    else:
        values = self.engine.transform(frame)
    if len(values) != len(frame) or not api.np.isfinite(values).all() or not api.np.isin(values[:, len(self.names):], [0, 1]).all():
        raise ValueError("Non-finite predictors or scaled indicators")
    return frame[api.prep.SAMPLE_COLUMNS].copy(), values

