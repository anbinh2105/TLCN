"""ML V1 tabular training: one explicit configuration, Train only.

No preprocessing fit, Validation metrics, reports or prediction-file writes.
All real execution is opt-in while execution_ready=false. The versioned temporal
protocol has a separate authenticated Train-only API; no CV runs on CLI startup.
Train+Validation refit and LSTM remain unavailable.
"""
from __future__ import annotations

import argparse
import gc
from dataclasses import dataclass
import hashlib
import json
import os
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import platform
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
import preprocessing as prep
import model_factory as _model_factory
import tabular_protocol as _tabular_protocol
import resource_monitor as _resource_monitor
import temporal_cv as _temporal_cv
import resource_gates as _resource_gates
import model_artifacts as _model_artifacts
from common import PROJECT_ROOT, EXPERIMENT_ID, FEATURE_SETS, require_split_access, feature_wall_time, validate_split_frame

ALGORITHMS = ("random_forest", "xgboost", "svr", "mlp")
HORIZONS = (1, 3, 6)
REQUIRED_PARAMS = {
    "random_forest": {"numTrees", "maxDepth", "maxBins", "featureSubsetStrategy", "subsamplingRate", "minInstancesPerNode"},
    "xgboost": {"n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "objective", "n_jobs"},
    "svr": {"kernel", "C", "epsilon", "gamma"},
    "mlp": {"hidden_layer_sizes", "activation", "solver", "alpha", "learning_rate_init", "max_iter", "tol", "early_stopping"},
}
OPTIONAL_PARAMS = {
    "random_forest": set(), "xgboost": {"reg_lambda", "tree_method"},
    "svr": {"cache_size", "max_iter", "tol"}, "mlp": {"shuffle", "n_iter_no_change"},
}


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _estimator_implementation_sha256():
    """Bind trainer, constructor, protocol and diagnostics code for evidence."""
    return {name: sha(Path(__file__).with_name(name))
            for name in ("train_models.py", "model_factory.py", "tabular_protocol.py", "resource_monitor.py", "model_artifacts.py", "resource_gates.py", "temporal_cv.py")}


@dataclass(frozen=True)
class ModelSpec:
    algorithm: str
    feature_set: str
    horizon: int
    hyperparameters: dict
    seed: int | None = None
    experiment_id: str = EXPERIMENT_ID

    def validate(self):
        if (self.experiment_id != EXPERIMENT_ID or self.algorithm not in ALGORITHMS
                or self.feature_set not in FEATURE_SETS or type(self.horizon) is not int or self.horizon not in HORIZONS):
            raise ValueError("Expected ML V1 tabular identity, feature set and horizon; no legacy aliases")
        if (not isinstance(self.hyperparameters, dict)
                or not REQUIRED_PARAMS[self.algorithm] <= set(self.hyperparameters)
                or not set(self.hyperparameters) <= REQUIRED_PARAMS[self.algorithm] | OPTIONAL_PARAMS[self.algorithm]):
            raise ValueError("Pass the explicit hyperparameter contract; unknown parameters/default search are prohibited")
        _json(self.hyperparameters)
        if self.algorithm == "svr":
            if self.seed is not None:raise ValueError("SVR is deterministic and has no random_state/seed parameter")
        elif type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("An explicit nonnegative seed is required for RF/XGBoost/MLP")
        if self.algorithm == "mlp" and (self.hyperparameters["early_stopping"] is not False
                or not self.hyperparameters["hidden_layer_sizes"]):
            raise ValueError("Pass an explicit MLP architecture; early stopping/validation splitting is not enabled")
        if self.algorithm == "xgboost" and self.hyperparameters["objective"] != "reg:squarederror":
            raise ValueError("Only explicit squared-error regression objective is supported")

    @property
    def identity(self):
        return dict(experiment_id=self.experiment_id, algorithm=self.algorithm,
                    feature_set=self.feature_set, horizon_hours=self.horizon)


def model_matrix():
    return [dict(experiment_id=EXPERIMENT_ID, algorithm=a, feature_set=f, horizon_hours=h)
            for a in ALGORITHMS for f in FEATURE_SETS for h in HORIZONS]


def protocol_spec(protocol, algorithm, candidate_id, feature_set, horizon):
    panel = protocol["algorithms"][algorithm]
    matches = [c for c in panel["candidates"] if c["id"] == candidate_id]
    if len(matches) != 1:
        raise ValueError("Unknown/duplicate protocol candidate")
    parameters = {**panel["fixed"], **matches[0]["parameters"]}
    spec = ModelSpec(algorithm, feature_set, horizon, parameters, panel["seed"])
    spec.validate()
    return spec


def validate_tabular_protocol(protocol):
    """Keep trainer-owned ModelSpec/candidate callbacks as legacy patch points."""
    return _tabular_protocol.validate_tabular_protocol(
        protocol, candidate_spec=protocol_spec, spec_type=ModelSpec,
        algorithms=ALGORITHMS, feature_sets=FEATURE_SETS, experiment_id=EXPERIMENT_ID,
        split_manifest_sha256=prep.STEP6B_SPLIT_MANIFEST_SHA256,
        required_params=REQUIRED_PARAMS, optional_params=OPTIONAL_PARAMS)


def load_tabular_protocol(project_root=PROJECT_ROOT):
    """Keep the public loader and runtime validator patch point."""
    return _tabular_protocol.load_tabular_protocol(
        project_root, validator=validate_tabular_protocol)


def _frame_digest(frame):
    """Bind source values, keys, order and schema, including audit-only structs."""
    digest = hashlib.sha256(_json(list(frame.columns)).encode())
    digest.update(pd.util.hash_pandas_object(frame.astype(str), index=True).values.tobytes())
    return digest.hexdigest()


_CV_TRAIN_PROOF = object()


@dataclass(frozen=True)
class CVTrainSource:
    contract: prep.PreprocessingContract
    frame: pd.DataFrame
    digest: str
    _token: object

    def validate(self):
        if self._token is not _CV_TRAIN_PROOF:
            raise PermissionError("CV requires authenticated full Train source, never official statistics")
        prep._require_published_manifest(self.contract)
        prep.verify_split_integrity(self.contract, "train")
        if _frame_digest(self.frame) != self.digest:
            raise ValueError("Authenticated Train frame changed")
        rows = prep.validate_preprocessing_frame(self.frame, self.contract, "train")
        relative = f"{self.contract.experiment_id}/train/horizon_{self.contract.horizon}h"
        if rows != self.contract.split_manifest["datasets"][relative]["rows"]:
            raise ValueError("Authenticated Train source lost or added rows")


def authenticate_cv_train(spark, project_root, horizon, *, prepare_temporal_cv=False):
    """Metadata/checksums first; full Spark provenance scan of Train ONLY.

    This is not a DevelopmentPreflight token and never authorizes official-state
    fitting. Validation file metadata may be authenticated, not its row values.
    No official preprocessing state, Gold or candidate source is opened.
    """
    if not prepare_temporal_cv:
        raise PermissionError("Explicit temporal CV opt-in required")
    if type(horizon) is not int or horizon not in HORIZONS:
        raise ValueError("Unsupported horizon")
    if spark.conf.get("spark.sql.session.timeZone") != "UTC":
        raise ValueError("Use UTC Spark session to retain VN business wall-clock values")
    root, contracts, paths = prep.prepare_row_preflight(project_root)
    contract = contracts[("train", horizon)]
    path = prep.verify_split_integrity(contract, "train")
    if path != paths[("train", horizon)]:
        raise ValueError("Authenticated path changed")
    raw = spark.read.parquet(str(path))
    rows = prep.validate_preprocessing_frame(raw, contract, "train")
    relative = path.relative_to(root / "ml/data/splits").as_posix()
    if rows != contract.split_manifest["datasets"][relative]["rows"]:
        raise ValueError("CV source count differs from pinned manifest")
    frame = raw.toPandas()
    for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
        frame[name] = feature_wall_time(frame[name]).astype("datetime64[ns]")
    source = CVTrainSource(contract, frame, _frame_digest(frame), _CV_TRAIN_PROOF)
    source.validate()
    return source


def projected_columns(contract):
    """Predictors plus keyed targets; retain daily availability evidence if used."""
    columns = prep.SAMPLE_COLUMNS + list(contract.feature_names)
    for name in contract.feature_names:
        if name.startswith("discharge_lag_"):
            columns += [name + "_source_date", name + "_source_age_days"]
    return list(dict.fromkeys(columns))


def validate_projected_frame(frame, contract):
    """Model-view checks only; full provenance is authenticated BEFORE projection."""
    if list(frame.columns) != projected_columns(contract):
        raise ValueError("Projected predictor/key order differs from manifest")
    if frame.empty or frame[prep.KEYS + ["target_time", "feature_cutoff_time"]].isna().any().any():
        raise ValueError("Empty/null projected sample keys")
    result = validate_split_frame(frame, config=contract.config, experiment_id=contract.experiment_id,
                                  split="train", horizon=contract.horizon, feature_names=contract.feature_names)
    prep._pandas_matrix(frame, list(contract.feature_names))
    return result["rows"]


_PROJECTED_CV_PROOF = object()


@dataclass(frozen=True)
class ProjectedCVTrainSource:
    """Narrow model view tied to the unchanged full six-split preflight receipt."""
    contract: prep.PreprocessingContract
    frame: pd.DataFrame
    digest: str
    preflight: prep.DevelopmentPreflight
    _token: object

    def validate(self):
        if self._token is not _PROJECTED_CV_PROOF:
            raise PermissionError("Projected view requires authenticated source construction")
        prep._require_published_manifest(self.contract)
        prep._require_row_preflight(self.contract, self.preflight)
        prep.verify_split_integrity(self.contract, "train")
        if _frame_digest(self.frame) != self.digest:
            raise ValueError("Authenticated projected values changed")
        rows = validate_projected_frame(self.frame, self.contract)
        relative = f"{self.contract.experiment_id}/train/horizon_{self.contract.horizon}h"
        if rows != self.contract.split_manifest["datasets"][relative]["rows"]:
            raise ValueError("Projection changed the authenticated Train row count")


def authenticate_projected_cv_train(spark, project_root, feature_set, horizon, *, preflight):
    """Project only AFTER full row-level checks and reverified source hashes.

    The original INT96/full-schema/provenance validator is unchanged. Its real
    receipt plus identical file bytes authorizes this view, not arbitrary narrow
    Parquet. No wide pandas frame or official fitted state is ever created here.
    """
    if spark.conf.get("spark.sql.session.timeZone") != "UTC":
        raise ValueError("Projected CV requires the unchanged UTC Spark session")
    contract = prep.resolve_preprocessing_contract(project_root, feature_set=feature_set, horizon=horizon)
    prep._require_published_manifest(contract)
    prep._require_row_preflight(contract, preflight)
    path = prep.verify_split_integrity(contract, "train")
    raw = spark.read.parquet(str(path))
    columns = projected_columns(contract)
    narrow = raw.select(*columns)
    frame = narrow.toPandas()
    del narrow, raw  # Logical plans only; this flow introduces no cache/persist.
    gc.collect()
    for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
        frame[name] = feature_wall_time(frame[name]).astype("datetime64[ns]")
    source = ProjectedCVTrainSource(contract, frame, _frame_digest(frame), preflight, _PROJECTED_CV_PROOF)
    source.validate()
    return source


@dataclass(frozen=True)
class PilotTrainSource:
    """Bounded pilot observations backed by a real six-split preflight receipt."""
    contract: prep.PreprocessingContract
    frame: pd.DataFrame
    digest: str
    preflight: prep.DevelopmentPreflight
    population: dict
    protocol: dict

    def validate(self):
        validate_tabular_protocol(self.protocol)
        prep._require_published_manifest(self.contract)
        prep._require_row_preflight(self.contract, self.preflight)
        prep.verify_split_integrity(self.contract, "train")
        if self.contract.horizon != 1 or self.contract.feature_set != "extended":
            raise ValueError("Pilot source requires the authenticated Extended/+1h source")
        if _frame_digest(self.frame) != self.digest:
            raise ValueError("Authenticated pilot observations changed")
        prep.validate_preprocessing_frame(self.frame, self.contract, "train")
        fold = temporal_fold(self.frame, self.contract, self.protocol, "fold_1")
        policy = self.protocol["pilot"]
        for part, key in (("fit", "fit_prefix_rows_max"), ("tune", "tune_prefix_rows_max")):
            if self.population[part] < policy[key] or len(fold[part]) != policy[key]:
                raise ValueError("Insufficient/changed chronological pilot prefix; no scope expansion")
        if len(fold["purged"]) != self.population["purged"]:
            raise ValueError("Pilot purge evidence changed")
        if len(self.frame) != len(fold["fit"]) + len(fold["tune"]) + len(fold["purged"]):
            raise ValueError("Unexpected observations outside pilot years/purge scope")


def authenticate_pilot_train(spark, project_root, *, prepare_pilot=False):
    """Full source-integrity scan, followed by bounded Train-only collection.

    Validation rows are scanned solely by the unchanged integrity preflight.
    Their values never enter pilot fitting, transformations or metrics.
    """
    if not prepare_pilot:
        raise PermissionError("Explicit controlled pilot opt-in required")
    protocol = load_tabular_protocol(project_root)
    if spark.conf.get("spark.sql.session.timeZone") != "UTC":
        raise ValueError("Pilot requires UTC Spark session for business wall-clock")
    proof = prep.preflight_development_splits(project_root, spark=spark)
    contract = prep.resolve_preprocessing_contract(project_root, feature_set="extended", horizon=1)
    raw = prep.load_preprocessing_split(contract, "train", spark=spark, preflight=proof)
    from pyspark.sql import functions as F
    fold = protocol["folds"][0]
    boundary = pd.Timestamp(fold["fit_end"])
    effective = boundary - pd.Timedelta(hours=1)
    def literal(value):
        return F.to_timestamp(F.lit(str(pd.Timestamp(value))))
    timestamp = F.col("target_time")
    fit = raw.filter((timestamp >= literal(fold["fit_start"])) & (timestamp < literal(effective)))
    tune = raw.filter((timestamp >= literal(fold["tune_start"])) & (timestamp < literal(fold["tune_end"])))
    purged = raw.filter((timestamp >= literal(effective)) & (timestamp < literal(boundary)))
    population = dict(fit=fit.count(), tune=tune.count(), purged=purged.count())
    policy = protocol["pilot"]
    if population["fit"] < policy["fit_prefix_rows_max"] or population["tune"] < policy["tune_prefix_rows_max"]:
        raise ValueError("Insufficient valid 2021/2022 samples for the declared pilot")
    order = ["target_time", "location_id", "forecast_origin", "horizon_hours"]
    bounded = fit.orderBy(*order).limit(policy["fit_prefix_rows_max"]).unionByName(
        tune.orderBy(*order).limit(policy["tune_prefix_rows_max"])).unionByName(purged)
    frame = bounded.toPandas()
    for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
        frame[name] = feature_wall_time(frame[name]).astype("datetime64[ns]")
    source = PilotTrainSource(contract, frame, _frame_digest(frame), proof, population, protocol)
    source.validate()
    return source


def temporal_fold(frame, contract, protocol, fold_id, *, projected=False):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _temporal_cv.temporal_fold(frame, contract, protocol, fold_id, projected=projected, api=sys.modules[__name__])


class FoldPreprocessing:
    """Ephemeral fold-only exact medians/scaler/indicators; never saves v2 state."""
    def __init__(self, source, protocol, fold_id, feature_set, *, pilot=False, on_stage=None):
        """Compatibility facade; legacy trainer lookups stay live."""
        return _temporal_cv.initialize_fold(self, source, protocol, fold_id, feature_set, pilot=pilot, on_stage=on_stage, api=sys.modules[__name__])

    def transform(self, spec, *, partition):
        """Compatibility facade; legacy trainer lookups stay live."""
        return _temporal_cv.transform_fold(self, spec, partition=partition, api=sys.modules[__name__])


def prepare_rf_inputs(spark, fit_meta, tune_meta, x_fit, x_tune):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _temporal_cv.prepare_rf_inputs(spark, fit_meta, tune_meta, x_fit, x_tune, api=sys.modules[__name__])


def fit_cv_candidate(fold_state, spec, *, spark=None, compute_metrics=True, roundtrip=False, on_stage=None):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _temporal_cv.fit_cv_candidate(fold_state, spec, spark=spark, compute_metrics=compute_metrics, roundtrip=roundtrip, on_stage=on_stage, api=sys.modules[__name__])


def run_controlled_pilot(spark, project_root, algorithm, candidate_id, *, prepare_pilot=False,
                         compute_metrics=False):
    """One declared pilot fit; external supervisor runs exactly eight sequential tasks."""
    if not prepare_pilot:
        raise PermissionError("Explicit controlled pilot opt-in required")
    protocol = load_tabular_protocol(project_root)
    spec = protocol_spec(protocol, algorithm, candidate_id, "minimal", 1)
    source = authenticate_pilot_train(spark, project_root, prepare_pilot=True)
    state = FoldPreprocessing(source, protocol, "fold_1", "minimal", pilot=True)
    before = _frame_digest(state.fold["tune"][prep.SAMPLE_COLUMNS])
    print(f"PASS: pilot cohort fit={len(state.fold['fit'])} tune={len(state.fold['tune'])} "
          f"population={source.population} purged={len(state.fold['purged'])} "
          f"K={len(state.engine.indicator_feature_names_)} dimensions={len(state.engine.feature_order_)}", flush=True)
    _, checks = fit_cv_candidate(state, spec, spark=spark, compute_metrics=compute_metrics, roundtrip=True)
    if before != _frame_digest(state.fold["tune"][prep.SAMPLE_COLUMNS]):
        raise ValueError("Pilot changed keys/targets")
    details = cv_reproducibility(state, spec, Path(project_root) / "ml/config/tabular_protocol.yaml")
    statistics = dict(predictors=state.names, indicators=state.engine.indicator_feature_names_,
                      medians=state.engine.imputer.statistics_.tolist(),
                      scaler_mean=state.engine.scaler.mean_.tolist(), scaler_scale=state.engine.scaler.scale_.tolist())
    details.update(status="success", fit_rows=len(state.fold["fit"]), tune_rows=len(state.fold["tune"]),
                   fold_preprocessing_sha256=hashlib.sha256(_json(statistics).encode()).hexdigest(),
                   fit_cohort_digest=_frame_digest(state.fold["fit"][prep.SAMPLE_COLUMNS]),
                   population=source.population, predictor_count=len(state.names),
                   indicator_count=len(state.engine.indicator_feature_names_),
                   transformed_dimension=len(state.engine.feature_order_),
                   fit_interval=[state.fold["fit"].target_time.min().isoformat(), state.fold["fit"].target_time.max().isoformat()],
                   tune_interval=[state.fold["tune"].target_time.min().isoformat(), state.fold["tune"].target_time.max().isoformat()],
                   technical_checks=checks, preflight="PASS", selection_eligible=False)
    return details


def pilot_terminal_event(result, *, include_metrics=False):
    """Compact technical event; optional performance numbers require a choice."""
    keys = ("experiment_id", "algorithm", "feature_set", "horizon_hours", "candidate_id", "status",
            "fit_rows", "tune_rows", "population", "predictor_count", "indicator_count", "indicator_features",
            "transformed_dimension", "fit_interval", "tune_interval", "cohort_digest", "purged_count",
            "protocol_sha256", "versions", "preflight", "selection_eligible", "memory_observation",
            "fold_preprocessing_sha256", "fit_cohort_digest")
    event = {k: result[k] for k in keys if k in result}
    event["checks"] = {k: v for k, v in result["technical_checks"].items()
                       if include_metrics or k not in ("mae", "rmse", "r2", "r2_undefined_reason")}
    return event


def pilot_main(argv):
    parser = argparse.ArgumentParser(description="One bounded ML V1 pilot candidate; never full CV/final training")
    parser.add_argument("--prepare-controlled-pilot", action="store_true", required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--display", choices=("technical", "terminal"), default="technical",
                        help="technical omits performance metrics; terminal requires the user's output choice")
    args = parser.parse_args(argv)
    protocol = load_tabular_protocol(args.project_root)
    protocol_spec(protocol, args.algorithm, args.candidate, "minimal", 1)
    memory_file = Path("/sys/fs/cgroup/memory.max")
    cpu_file = Path("/sys/fs/cgroup/cpu.max")
    if (not memory_file.is_file() or memory_file.read_text().strip() != "2147483648"
            or not cpu_file.is_file() or cpu_file.read_text().strip() != "200000 100000"):
        raise PermissionError("Pilot CLI requires the declared isolated 2-CPU/2-GiB container")
    from pyspark.sql import SparkSession
    resources = protocol["resources"]
    spark = (SparkSession.builder.master(resources["spark_master"]).appName("TLCN-ML-V1-Controlled-Pilot")
             .config("spark.driver.memory", resources["spark_driver_memory"])
             .config("spark.sql.session.timeZone", resources["spark_session_timezone"])
             .config("spark.sql.shuffle.partitions", "2").config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        result = run_controlled_pilot(spark, args.project_root, args.algorithm, args.candidate,
                                     prepare_pilot=True, compute_metrics=args.display == "terminal")
        result["memory_observation"] = dict(source="cgroup_v2_memory.peak_container_including_JVM_and_cache",
                                           peak_bytes=int(Path("/sys/fs/cgroup/memory.peak").read_text()),
                                           limit_bytes=2147483648)
        # A single machine-readable terminal event; no report/predictions file.
        print("PILOT_RESULT " + _json(pilot_terminal_event(result, include_metrics=args.display == "terminal")), flush=True)
    finally:
        spark.stop()


def resource_gate_spec(protocol, fold_id, algorithm="random_forest"):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _resource_gates.resource_gate_spec(protocol, fold_id, algorithm, api=sys.modules[__name__])


def require_gate_resources(*, expected_memory_bytes=2147483648):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _resource_gates.require_gate_resources(expected_memory_bytes=expected_memory_bytes, api=sys.modules[__name__])


def gate_memory_observation(*, limit_bytes=2147483648):
    """Preserve strict observation errors and the trainer Path patch point."""
    return _resource_monitor.gate_memory_observation(
        limit_bytes=limit_bytes, path_factory=Path)


def gate_execution_memory(protocol, fold_id, evidence_json=None, *, algorithm="random_forest"):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _resource_gates.gate_execution_memory(protocol, fold_id, evidence_json, algorithm=algorithm, api=sys.modules[__name__])


def memory_checkpoint(stage, spark=None):
    """Keep legacy Path/serializer/stdout lookups and best-effort diagnostics."""
    return _resource_monitor.memory_checkpoint(
        stage, spark, path_factory=Path, serializer=_json, printer=print)


def run_full_fold_gate(spark, project_root, fold_id, *, prepare_gate=False, algorithm="random_forest"):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _resource_gates.run_full_fold_gate(spark, project_root, fold_id, prepare_gate=prepare_gate, algorithm=algorithm, api=sys.modules[__name__])


def resource_gate_main(argv):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _resource_gates.resource_gate_main(argv, api=sys.modules[__name__])


def select_cv_candidate(protocol, algorithm, feature_set, horizon, results):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _temporal_cv.select_cv_candidate(protocol, algorithm, feature_set, horizon, results, api=sys.modules[__name__])


def cv_reproducibility(fold_state, spec, protocol_path):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _temporal_cv.cv_reproducibility(fold_state, spec, protocol_path, api=sys.modules[__name__])


def assert_final_training_boundary(train, validation):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _temporal_cv.assert_final_training_boundary(train, validation, api=sys.modules[__name__])


@dataclass
class ModelContext:
    spec: ModelSpec
    contract: prep.PreprocessingContract
    state: prep.FittedTabularState
    state_path: Path
    state_sha256: str

    def validate(self):
        self.spec.validate()
        self.state._ready()
        if (self.contract.experiment_id, self.contract.feature_set, self.contract.horizon) != (
                self.spec.experiment_id, self.spec.feature_set, self.spec.horizon):
            raise ValueError("Model/state identity mismatch")
        if (self.state.contract != self.contract or sha(self.state_path) != self.state_sha256
                or json.loads(self.state_path.read_text()) != self.state.payload):
            raise ValueError("Preprocessing state reference/checksum changed")


def load_context(project_root, spec):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _model_artifacts.load_context(project_root, spec, api=sys.modules[__name__])


def make_estimator(spec):
    """Keep the legacy patch point; constructor implementation lives in factory."""
    return _model_factory.make_estimator(spec)


def library_versions(algorithm):
    packages=["numpy","pandas","pyarrow","scikit-learn","joblib","pyspark"]
    if algorithm == "xgboost":packages.append("xgboost")
    result={"python":platform.python_version()}
    for package in packages:
        try:result[package]=version(package)
        except PackageNotFoundError:
            if package=="xgboost":
                try:result[package]=version("xgboost-cpu")
                except PackageNotFoundError:result[package]="not-installed"
            elif package=="pyspark":
                import pyspark
                result[package]=pyspark.__version__  # Spark distribution need not have pip metadata.
            else:result[package]="not-installed"
    if algorithm=="xgboost":
        try:version("xgboost-cpu");result["xgboost_distribution"]="xgboost-cpu"
        except PackageNotFoundError:result["xgboost_distribution"]="xgboost"
    return result


def transformed(context, frame, *, split):
    """Reuse frozen Train statistics; this API has no fit/refit operations."""
    require_split_access(split,purpose="preprocessing",project_root=context.contract.project_root)
    context.validate()
    prep.validate_preprocessing_frame(frame,context.contract,split)
    if context.spec.algorithm != "random_forest":
        if not isinstance(frame,pd.DataFrame):raise TypeError("XGBoost/SVR/MLP expect the verified pandas split")
        batch=context.state.transform(frame,split=split,model=context.spec.algorithm)
        if list(batch.predictor_order) != context.state.payload["transformed_feature_order"]:
            raise ValueError("Transformed feature order differs from state")
        return batch.frame
    if isinstance(frame,pd.DataFrame):raise TypeError("Spark RF requires a Spark split")
    from pyspark.sql import functions as F
    from pyspark.ml.functions import vector_to_array
    out=context.state.spark_preprocessor().transform(frame)
    arr=vector_to_array("features");n=len(context.contract.feature_names)
    bad=(F.size(arr)!=context.state.payload["transformed_dimension"])
    for i in range(n,context.state.payload["transformed_dimension"]):bad=bad|~arr[i].isin(0.0,1.0)
    if out.filter(bad).limit(1).count():raise ValueError("RF vector shape/indicator policy mismatch")
    return out.select(*prep.SAMPLE_COLUMNS,"features")


def _metadata(context, rows):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _model_artifacts._metadata(context, rows, api=sys.modules[__name__])


@dataclass
class ModelBundle:
    model: object
    metadata: dict


def validate_bundle(bundle, context):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _model_artifacts.validate_bundle(bundle, context, api=sys.modules[__name__])


def fit_model(context, train, *, preflight=None):
    prep._require_row_preflight(context.contract,preflight)
    prep._scope(train,fit=True)
    estimator=make_estimator(context.spec)
    ready=transformed(context,train,split="train")
    if context.spec.algorithm=="random_forest":
        model=estimator.fit(ready);rows=ready.count()
    else:
        from sklearn.exceptions import ConvergenceWarning
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always",ConvergenceWarning)
            model=estimator.fit(ready[context.state.payload["transformed_feature_order"]].to_numpy(dtype=float),
                                ready["target_water_level"].to_numpy(dtype=float))
        if any(issubclass(w.category,ConvergenceWarning) for w in captured):
            raise ValueError("Estimator did not converge; no automatic retries/tuning or artifact publication")
        rows=len(ready)
    bundle=ModelBundle(model,_metadata(context,rows))
    validate_bundle(bundle,context)
    return bundle


def predict_model(bundle,context,frame,*,split="validation"):
    require_split_access(split,purpose="preprocessing",project_root=context.contract.project_root)
    validate_bundle(bundle,context)
    ready=transformed(context,frame,split=split)
    if context.spec.algorithm=="random_forest":
        from pyspark.sql import functions as F
        out=bundle.model.transform(ready).select(*prep.SAMPLE_COLUMNS,"prediction")
        value=F.col("prediction")
        if out.filter(value.isNull()|F.isnan(value)|(F.abs(value)==float("inf"))).limit(1).count():
            raise ValueError("Non-finite model predictions")
        prep.assert_paired_cohort(prep.PreprocessedBatch(frame,(),(),{}),prep.PreprocessedBatch(out,(),(),{}))
        return out
    out=ready[prep.SAMPLE_COLUMNS].copy()
    prediction=np.asarray(bundle.model.predict(ready[context.state.payload["transformed_feature_order"]].to_numpy(dtype=float)))
    if prediction.shape!=(len(out),) or not np.isfinite(prediction).all():raise ValueError("Prediction shape/finiteness mismatch")
    out["prediction"]=prediction
    if not out[prep.SAMPLE_COLUMNS].equals(frame[prep.SAMPLE_COLUMNS]):raise ValueError("Prediction sample/target alignment changed")
    return out


def artifact_directory(root,spec):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _model_artifacts.artifact_directory(root, spec, api=sys.modules[__name__])


def _allowed_directory(directory,context):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _model_artifacts._allowed_directory(directory, context, api=sys.modules[__name__])


def _inventory(directory):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _model_artifacts._inventory(directory, api=sys.modules[__name__])


def save_model(bundle,context,artifact_root):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _model_artifacts.save_model(bundle, context, artifact_root, api=sys.modules[__name__])


def load_model(directory,context,*,metadata_sha256):
    """Compatibility facade; legacy trainer lookups stay live."""
    return _model_artifacts.load_model(directory, context, metadata_sha256=metadata_sha256, api=sys.modules[__name__])


def run(spark,project_root,artifact_root,spec,*,prepare_development_training=False):
    if not prepare_development_training:raise PermissionError("Explicit development training opt-in required")
    context=load_context(project_root,spec)
    if context.contract.config["migration"]["execution_ready"] is not False:raise PermissionError("Keep full pipeline disabled")
    destination=_allowed_directory(artifact_directory(artifact_root,spec),context)
    if destination.exists():raise FileExistsError("Refuse existing model output")
    make_estimator(spec)  # Missing backend/config fails before data reads.
    # Published INT96 handoff requires all six integrity scans. Validation is
    # inspected for integrity only; no Validation values are passed to fit().
    proof=prep.preflight_development_splits(project_root,spark=spark)
    frame=prep.load_preprocessing_split(context.contract,"train",spark=spark if spec.algorithm=="random_forest" else None,preflight=proof)
    bundle=fit_model(context,frame,preflight=proof)
    saved=save_model(bundle,context,artifact_root)
    loaded=load_model(saved["directory"],context,metadata_sha256=saved["metadata_sha256"])
    before=predict_model(bundle,context,frame,split="train")
    after=predict_model(loaded,context,frame,split="train")
    from evaluate_models import predictions_pandas
    a=predictions_pandas(before).sort_values(prep.KEYS).reset_index(drop=True)
    b=predictions_pandas(after).sort_values(prep.KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[prep.SAMPLE_COLUMNS],b[prep.SAMPLE_COLUMNS])
    np.testing.assert_allclose(a.prediction,b.prediction,rtol=1e-12,atol=1e-12)
    return saved


def spec_arguments(parser):
    parser.add_argument("--algorithm",choices=ALGORITHMS,required=True)
    parser.add_argument("--feature-set",choices=FEATURE_SETS,required=True)
    parser.add_argument("--horizon",type=int,choices=HORIZONS,required=True)
    parser.add_argument("--hyperparameters",type=Path,required=True,help="Explicit JSON config; no tuning defaults")
    parser.add_argument("--seed",type=int)


def spec_from_args(args):
    return ModelSpec(args.algorithm,args.feature_set,args.horizon,json.loads(args.hyperparameters.read_text()),args.seed)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--prepare-full-fold-resource-gate" in argv:
        return resource_gate_main(argv)
    if "--prepare-controlled-pilot" in argv:
        return pilot_main(argv)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=PROJECT_ROOT)
    parser.add_argument("--artifact-root",type=Path,required=True)
    parser.add_argument("--prepare-development-training",action="store_true")
    spec_arguments(parser);args=parser.parse_args(argv)
    if not args.prepare_development_training:parser.error("Explicit --prepare-development-training required")
    spec=spec_from_args(args);load_context(args.project_root,spec)
    if spec.algorithm!="random_forest":make_estimator(spec)  # Spark RF needs the session first.
    from spark_runtime import spark_session
    spark=spark_session()
    try:
        result=run(spark,args.project_root,args.artifact_root,spec,prepare_development_training=True)
        print("PASS: model saved with metadata SHA-256",result)
    finally:spark.stop()


if __name__=="__main__":main()
