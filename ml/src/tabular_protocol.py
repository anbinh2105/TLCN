"""Tabular temporal policy and YAML loading, with explicit trainer-owned hooks.

No trainer, estimator or data-access imports. ModelSpec/protocol_spec stay in
the trainer; missing or invalid hooks fail closed before configuration loading.
"""
from pathlib import Path

import numpy as np
import yaml


def validate_tabular_protocol(protocol, *, candidate_spec, spec_type, algorithms,
                              feature_sets, experiment_id, split_manifest_sha256,
                              required_params, optional_params):
    """Reject unsafe edits using the caller's explicit candidate/spec contract."""
    if not callable(candidate_spec) or not isinstance(spec_type, type):
        raise TypeError("Explicit candidate callback and ModelSpec type are required")
    protocol_spec = candidate_spec
    ALGORITHMS, FEATURE_SETS, EXPERIMENT_ID = algorithms, feature_sets, experiment_id
    REQUIRED_PARAMS, OPTIONAL_PARAMS = required_params, optional_params
    expected_folds = [
        dict(id="fold_1", fit_start="2021-01-01", fit_end="2022-01-01", tune_start="2022-01-01", tune_end="2023-01-01"),
        dict(id="fold_2", fit_start="2021-01-01", fit_end="2023-01-01", tune_start="2023-01-01", tune_end="2024-01-01"),
    ]
    if (protocol.get("schema_version") != 1 or protocol.get("protocol_id") != "ml_v1_tabular_temporal_v1"
            or protocol.get("experiment_id") != EXPERIMENT_ID or protocol.get("seed") != 42
            or protocol.get("folds") != expected_folds
            or protocol.get("split_manifest_sha256") != split_manifest_sha256):
        raise ValueError("Unsupported protocol identity, folds, seed or pinned source")
    scope = protocol["scope"]
    if scope != dict(target_years=[2021, 2022, 2023], horizons=[1, 3, 6], feature_sets=list(FEATURE_SETS),
                     assignment="target_time", timezone="Asia/Ho_Chi_Minh",
                     stored_clock="business_wall_clock_no_additional_utc_conversion"):
        raise ValueError("Temporal protocol is Train-only with unchanged business timestamps")
    if (protocol["boundary"]["purge_fit_tail_hours"] != "horizon"
            or protocol["boundary"]["tune_embargo_hours"] != 0
            or protocol["preprocessing"]["official_full_train_states_in_cv"] != "prohibited"
            or protocol["preprocessing"]["indicators_scaled"] is not False):
        raise ValueError("Fold boundary/preprocessing isolation policy changed")
    resources = protocol["resources"]
    if (resources["concurrency"] != 1 or resources["cpu_limit"] != 2 or resources["memory_limit_mib"] != 2048
            or resources["spark_master"] != "local[2]" or resources["gpu"] != "prohibited"
            or resources["spark_session_timezone"] != "UTC" or resources["per_fit_wall_seconds"] != 1800):
        raise ValueError("CPU/sequential/resource budget changed")
    selection = protocol["selection"]
    if (selection["primary"] != "mean_fold_rmse" or selection["secondary"] != "mean_fold_mae"
            or selection["fold_weighting"] != "equal" or selection["required_coverage"] != 1.0
            or selection["require_success_all_folds"] is not True
            or selection["rmse_tie_absolute_tolerance"] != 0.0001
            or selection["mae_tie_absolute_tolerance"] != 0.0001):
        raise ValueError("Unsupported selection/cohort contract")
    if set(protocol["algorithms"]) != set(ALGORITHMS):
        raise ValueError("Expected four tabular algorithms")
    for algorithm, panel in protocol["algorithms"].items():
        if len(panel["candidates"]) != 2 or len({c["id"] for c in panel["candidates"]}) != 2:
            raise ValueError("Exactly two predeclared candidates per algorithm required")
        if panel["seed"] != (None if algorithm == "svr" else 42):
            raise ValueError("Seed mismatch; SVR has no random_state")
        for candidate in panel["candidates"]:
            if set(panel["fixed"]) & set(candidate["parameters"]):
                raise ValueError("Candidate may not override fixed parameters")
            spec = protocol_spec(protocol, algorithm, candidate["id"], "minimal", 1)
            if not isinstance(spec, spec_type):
                raise TypeError("Candidate callback must return the injected ModelSpec type")
            hp = spec.hyperparameters
            if set(hp) != REQUIRED_PARAMS[algorithm] | OPTIONAL_PARAMS[algorithm]:
                raise ValueError("Protocol requires all explicit tuning and fixed parameters")
            if any(isinstance(v, (int, float)) and (not np.isfinite(v) or v <= 0)
                   for k, v in hp.items() if k not in {"early_stopping", "shuffle"}):
                raise ValueError("Hyperparameters must be finite positive values")
            integer_parameters = {"numTrees", "maxDepth", "maxBins", "minInstancesPerNode", "n_estimators", "max_depth",
                                  "n_jobs", "max_iter", "n_iter_no_change"}
            if any(type(v) is not int for k, v in hp.items() if k in integer_parameters):
                raise ValueError("Count/depth/iteration parameters must be integers")
            if algorithm == "random_forest" and (hp["maxDepth"] > 10 or hp["numTrees"] > 150 or hp["subsamplingRate"] > 1):
                raise ValueError("RF exceeds bounded panel")
            if algorithm == "xgboost" and (hp["tree_method"] != "hist" or hp["n_jobs"] != 2
                    or panel["device"] != "cpu" or not 0 < hp["subsample"] <= 1 or not 0 < hp["colsample_bytree"] <= 1
                    or hp["n_estimators"] > 300 or hp["max_depth"] > 5 or hp["learning_rate"] > 1):
                raise ValueError("XGBoost requires bounded CPU histogram policy")
            if algorithm == "svr" and (hp["kernel"] != "rbf" or hp["cache_size"] != 256 or hp["max_iter"] != 100000 or hp["gamma"] != "scale"):
                raise ValueError("SVR kernel/cache/convergence budget changed")
            if algorithm == "mlp" and (hp["shuffle"] is not False or hp["early_stopping"] is not False
                    or hp["solver"] != "adam" or hp["max_iter"] != 2000
                    or hp["activation"] != "relu" or not hp["hidden_layer_sizes"]
                    or any(type(v) is not int or v <= 0 for v in hp["hidden_layer_sizes"])
                    or sum(hp["hidden_layer_sizes"]) > 96):
                raise ValueError("MLP requires fixed chronological/full-fold convergence policy")
    if protocol["budget"] != dict(cv_preprocessing_states=18, cv_estimator_fits=144, final_train_fits=36,
                                  total_excluding_pilot=180, worst_case_cv_fit_hours_at_timeout=72,
                                  full_budget_runtime_verified=False):
        raise ValueError("Fit budget inconsistent")
    pilot = protocol["pilot"]
    if (pilot["fold"] != "fold_1" or pilot["feature_set"] != "minimal" or pilot["horizon"] != 1
            or pilot["fit_prefix_rows_max"] != 2048 or pilot["tune_prefix_rows_max"] != 1024
            or pilot["estimator_fits"] != 8 or pilot["preprocessing_fit_on_prefix_only"] is not True
            or pilot["scores_eligible_for_selection"] is not False):
        raise ValueError("Pilot must retain the bounded, non-ranking eight-fit contract")
    if (protocol["final_training"]["train_plus_validation_refit"] != "prohibited_pending_separate_locked_protocol"
            or protocol["final_training"]["test_2025"] != "locked"):
        raise ValueError("Refit/Test policy cannot be unlocked by tuning")
    return protocol


def load_tabular_protocol(project_root, *, validator):
    """Read one YAML mapping and require the supplied validator to approve it."""
    if not callable(validator):
        raise TypeError("Explicit protocol validator callback is required")
    path = Path(project_root) / "ml/config/tabular_protocol.yaml"
    protocol = yaml.safe_load(path.read_text(encoding="utf-8"))
    if validator(protocol) is not protocol:
        raise ValueError("Protocol validator must return the same validated protocol")
    return protocol
