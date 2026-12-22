"""Estimator constructors only; callers retain ModelSpec and data-access policy.

No trainer import, configuration reads, preprocessing fit or estimator fit.
Backend imports stay lazy, including Spark RF which needs an existing session.
"""
import json


def make_estimator(spec):
    spec.validate()
    hp = json.loads(json.dumps(spec.hyperparameters, sort_keys=True, allow_nan=False))
    if spec.algorithm == "random_forest":
        from pyspark.ml.regression import RandomForestRegressor
        return RandomForestRegressor(featuresCol="features", labelCol="target_water_level",
                                     predictionCol="prediction", seed=spec.seed, **hp)
    if spec.algorithm == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError("XGBoost is not installed; do not install automatically or substitute another model") from exc
        return XGBRegressor(device="cpu", random_state=spec.seed, **hp)
    if spec.algorithm == "svr":
        from sklearn.svm import SVR
        return SVR(**hp)
    from sklearn.neural_network import MLPRegressor
    return MLPRegressor(random_state=spec.seed, **hp)
