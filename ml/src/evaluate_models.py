"""ML V1 tabular Validation evaluation; no fitting or automatic output files.

One algorithm/set/horizon per call. Test, LSTM and Train+Validation refit remain
unavailable.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import preprocessing as prep
import train_models as trainer
from common import PROJECT_ROOT, EXPERIMENT_ID, FEATURE_SETS, feature_wall_time, require_split_access


def validation_only(split,root=PROJECT_ROOT):
    require_split_access(split,purpose="preprocessing",project_root=root)
    if split!="validation":raise PermissionError("Model evaluation supports Validation only")


def predictions_pandas(frame):
    """Only the small keyed prediction cohort, never Gold/candidate predictors."""
    columns=prep.SAMPLE_COLUMNS+["prediction"]
    if isinstance(frame,pd.DataFrame):out=frame[columns].copy()
    else:out=frame.select(*columns).toPandas()
    for name in ("forecast_origin","feature_cutoff_time","target_time"):
        # Arrow Parquet may yield microseconds, Spark toPandas nanoseconds.
        # Upcast the representation only; retain the same VN wall-clock values.
        out[name]=feature_wall_time(out[name]).astype("datetime64[ns]")
    return out


def validate_predictions(frame,horizon):
    if type(horizon) is not int or horizon not in trainer.HORIZONS:raise ValueError("Unsupported horizon")
    if not set(prep.SAMPLE_COLUMNS+["prediction"])<=set(frame):raise ValueError("Missing keyed prediction fields")
    if frame.empty:return
    if frame[prep.KEYS].isna().any().any() or frame[prep.KEYS].duplicated().any():raise ValueError("Null/duplicate prediction keys")
    if not frame.split.eq("validation").fillna(False).all():raise PermissionError("Prediction metrics are Validation only; no Test")
    if not frame.experiment_id.eq(EXPERIMENT_ID).fillna(False).all() or not frame.horizon_hours.eq(horizon).fillna(False).all():raise ValueError("Prediction identity/horizon mismatch")
    if not frame.target_usable.eq(True).fillna(False).all() or not frame.target_is_valid.eq(True).fillna(False).all():raise ValueError("Invalid target flags")
    for name in ("target_water_level","prediction"):
        if not np.isfinite(frame[name].to_numpy(dtype=float)).all():raise ValueError("Non-finite target/prediction; no drop or imputation")
    origin=feature_wall_time(frame.forecast_origin);target=feature_wall_time(frame.target_time)
    cutoff=feature_wall_time(frame.feature_cutoff_time)
    if ((target!=origin+pd.Timedelta(hours=horizon)).any() or (cutoff!=origin-pd.Timedelta(hours=1)).any()
            or not ((target>=pd.Timestamp("2024-01-01"))&(target<pd.Timestamp("2025-01-01"))).all()):
        raise ValueError("Validation prediction timestamp alignment/interval mismatch")


def regression_metrics(frame,*,horizon,n_eligible=None):
    validate_predictions(frame,horizon)
    n=len(frame);total=n if n_eligible is None else n_eligible
    if type(total) is not int or total<n or total<0:raise ValueError("Invalid eligible cohort size")
    if not n:return dict(n_evaluated=0,n_eligible=total,coverage=0.0,mae=None,rmse=None,r2=None,r2_undefined_reason="insufficient_samples")
    y=frame.target_water_level.to_numpy(dtype=float);prediction=frame.prediction.to_numpy(dtype=float)
    with np.errstate(over="raise",invalid="raise"):
        error=y-prediction;mae=float(np.mean(np.abs(error)));mse=float(np.mean(error**2));sst=float(np.sum((y-y.mean())**2))
        r2=1.0-float(np.sum(error**2))/sst if n>=2 and sst>0 else None
    if not all(math.isfinite(v) for v in [mae,mse,sst]+([] if r2 is None else [r2])):raise ValueError("Metric numerical overflow")
    return dict(n_evaluated=n,n_eligible=total,coverage=n/total if total else 0.0,mae=mae,rmse=math.sqrt(mse),r2=r2,
                r2_undefined_reason=None if r2 is not None else "insufficient_samples" if n<2 else "constant_target")


def temporal_cv_metrics(cohort, prediction, *, contract, protocol, fold_id):
    """Separate Train-CV API; Validation/Test access rules above stay unchanged.

    A full keyed tune cohort is required, not a filtered prediction subset.
    Timestamps remain business wall-clock, even on a differently zoned host.
    """
    trainer.validate_tabular_protocol(protocol)
    folds = [f for f in protocol["folds"] if f["id"] == fold_id]
    if len(folds) != 1 or cohort.empty:
        raise ValueError("Unknown/empty CV fold")
    if not set(prep.SAMPLE_COLUMNS) <= set(cohort):
        raise ValueError("CV metrics require sample keys, targets and validity")
    if (cohort[prep.KEYS].isna().any().any() or cohort[prep.KEYS].duplicated().any()
            or not cohort.split.eq("train").all()
            or not cohort.experiment_id.eq(contract.experiment_id).all()
            or not cohort.horizon_hours.eq(contract.horizon).all()
            or not cohort.target_usable.eq(True).all() or not cohort.target_is_valid.eq(True).all()):
        raise ValueError("Invalid CV scope, identity, keys or target")
    time = feature_wall_time(cohort.target_time)
    origin = feature_wall_time(cohort.forecast_origin)
    cutoff = feature_wall_time(cohort.feature_cutoff_time)
    fold = folds[0]
    if (not ((time >= pd.Timestamp(fold["tune_start"])) & (time < pd.Timestamp(fold["tune_end"]))).all()
            or (time != origin + pd.Timedelta(hours=contract.horizon)).any()
            or (cutoff != origin - pd.Timedelta(hours=1)).any()):
        raise ValueError("CV target year/alignment mismatch; no Validation 2024 or Test")
    y = cohort.target_water_level.to_numpy(dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if prediction.shape != y.shape or not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("CV requires finite predictions for every eligible target; no dropping")
    with np.errstate(over="raise", invalid="raise"):
        error = y - prediction
        mae = float(np.mean(np.abs(error)))
        rmse = float(np.sqrt(np.mean(error**2)))
        sst = float(np.sum((y - y.mean())**2))
        r2 = 1 - float(np.sum(error**2))/sst if len(y) >= 2 and sst > 0 else None
    if not all(math.isfinite(v) for v in [mae, rmse, sst] + ([] if r2 is None else [r2])):
        raise ValueError("CV metric numerical overflow")
    return dict(mae=mae, rmse=rmse, r2=r2, n_evaluated=len(y), n_eligible=len(y), coverage=1.0,
                r2_undefined_reason=None if r2 is not None else "insufficient_samples" if len(y) < 2 else "constant_target",
                cohort_digest=trainer._frame_digest(cohort[prep.SAMPLE_COLUMNS]))


def run(spark,project_root,model_directory,spec,*,metadata_sha256,split="validation",
        prepare_validation_evaluation=False):
    validation_only(split,project_root)
    if not prepare_validation_evaluation:raise PermissionError("Explicit Validation evaluation opt-in required")
    context=trainer.load_context(project_root,spec)
    if context.contract.config["migration"]["execution_ready"] is not False:raise PermissionError("Keep full pipeline disabled")
    bundle=trainer.load_model(model_directory,context,metadata_sha256=metadata_sha256)
    proof=prep.preflight_development_splits(project_root,spark=spark)
    frame=prep.load_preprocessing_split(context.contract,"validation",spark=spark if spec.algorithm=="random_forest" else None,preflight=proof)
    predictions=trainer.predict_model(bundle,context,frame,split="validation")
    keyed=predictions_pandas(predictions)
    metrics=regression_metrics(keyed,horizon=spec.horizon)
    if metrics["n_evaluated"]!=context.contract.split_manifest["datasets"][f"{spec.experiment_id}/validation/horizon_{spec.horizon}h"]["rows"]:
        raise ValueError("ML evaluation silently changed eligible row count")
    return dict(identity=spec.identity,cohort="all_eligible_validation",metrics=metrics,predictions=predictions)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=PROJECT_ROOT)
    parser.add_argument("--model-directory",type=Path,required=True)
    parser.add_argument("--metadata-sha256",required=True,help="Authenticated model metadata hash from publication")
    parser.add_argument("--algorithm",choices=trainer.ALGORITHMS,required=True)
    parser.add_argument("--feature-set",choices=FEATURE_SETS,required=True)
    parser.add_argument("--horizon",type=int,choices=trainer.HORIZONS,required=True)
    parser.add_argument("--split",choices=("validation",),default="validation")
    parser.add_argument("--prepare-validation-evaluation",action="store_true")
    parser.add_argument("--display",choices=("terminal",),help="Explicit output choice; no report/prediction files")
    args=parser.parse_args(argv)
    if not args.prepare_validation_evaluation or args.display is None:parser.error("Explicit evaluation opt-in and output choice required")
    validation_only(args.split,args.project_root)
    metadata_path=args.model_directory/"metadata.json"
    if trainer.sha(metadata_path)!=args.metadata_sha256:raise ValueError("Model metadata SHA-256 mismatch")
    metadata=json.loads(metadata_path.read_text())
    spec=trainer.ModelSpec(args.algorithm,args.feature_set,args.horizon,metadata["hyperparameters"],metadata["seed"])
    context=trainer.load_context(args.project_root,spec)
    trainer._allowed_directory(args.model_directory,context)
    from spark_runtime import spark_session
    spark=spark_session()
    try:
        result=run(spark,args.project_root,args.model_directory,spec,metadata_sha256=args.metadata_sha256,
                   prepare_validation_evaluation=True)
        print(result["identity"],result["cohort"],result["metrics"])
    finally:spark.stop()


if __name__=="__main__":main()
