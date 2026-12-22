"""Read-only Validation 2024 evaluation for published Final V1 models.

Only an explicitly requested Validation horizon is opened. Test paths are not
resolved or enumerated. This module never fits, writes predictions, or changes
checkpoint/model/preprocessing artifacts.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
import sqlite3

import numpy as np
import pandas as pd

from ml.final_v1 import final_preprocessing_runner as prep
from ml.final_v1 import final_training_runner as final
from ml.final_v1.policy import ContractError, HISTORICAL_ITEMS, canonical_json
import evaluate_models as evaluation

TRAINING_RUN_ID = "final_v1_train_001"
SPLIT_SHA256 = dict(HISTORICAL_ITEMS)["split_manifest_sha256"]


def require(condition, message):
    if not condition:
        raise ContractError(message)


def _validation_contract(root, horizon):
    require(type(horizon) is int and horizon in (1, 3, 6), "Validation supports horizons 1/3/6 only")
    source = prep.prep
    contract = source.resolve_preprocessing_contract(root, feature_set="extended", horizon=horizon)
    require(contract.split_manifest_sha256 == SPLIT_SHA256, "Authenticated split manifest changed")
    # This API hashes and checks only the explicitly requested Validation split.
    path = source.verify_split_integrity(contract, "validation")
    expected = (Path(root).resolve() / "ml/data/splits" / source.EXPERIMENT_ID /
                "validation" / f"horizon_{horizon}h")
    require(path.resolve() == expected.resolve() and path.is_relative_to(expected.parent),
            "Validation path escaped its exact horizon namespace")
    return contract, path


def _read_validation(root, horizon):
    contract, path = _validation_contract(root, horizon)
    # Explicit projection from the Validation directory only; no Train or Test read.
    frame = pd.read_parquet(path, columns=list(contract.columns))
    source = prep.prep
    count = source.validate_preprocessing_frame(frame, contract, "validation")
    relative = path.relative_to(contract.project_root / "ml/data/splits").as_posix()
    expected = contract.split_manifest["datasets"][relative]["rows"]
    require(count == expected and len(frame) == expected, "Validation row count differs from authenticated manifest")
    return frame, contract


def _checkpoint_plan(root, run_id):
    require(run_id == TRAINING_RUN_ID, "Only the authenticated Final V1 training run is supported")
    root = Path(root).resolve()
    if os.name != "nt":
        require(root == Path("/opt/project"), "Canonical Docker project root required")
    checkpoint = Path(root) / "ml/models/final_runs" / run_id / "checkpoint.sqlite3"
    status = _checkpoint_status(checkpoint)  # read-only; verifies plan, operator history and all artifacts
    require(status["counts"] == {"SUCCESS": 36}, "Checkpoint must contain 36 verified SUCCESS fits")
    # Reuse the authenticated plan stored in the verified Final checkpoint.
    # production_plan() reopens the historical CV preflight, which hashes all
    # six split datasets; that would access the locked Test partition.
    db = final.sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True, isolation_level=None)
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        meta = dict(db.execute("SELECT key,value FROM meta"))
    finally:
        db.close()
    require(meta.get("plan_sha") == status["plan_sha256"], "Checkpoint plan digest differs from verified status")
    plan = final.TrainingPlan(meta["plan"].encode("utf-8"))
    plan.validate()
    require(plan.sha256 == status["plan_sha256"], "Checkpoint and authenticated frozen plan differ")
    return checkpoint, status, plan


def _portable_operator_history(raw, plan, checkpoint, host_project_root, *, mounted_root=Path("/opt/project")):
    """Validate Windows operator evidence against its exact Linux bind-mount root.

    Training stored its canonical Windows root in operator evidence. On Linux,
    pathlib correctly treats that string as relative, so the historical scope
    validator rejects it before checking the rest of the claim. This adapter
    verifies the original root binding, reconstructs the unchanged scope at the
    exact mounted root, and compares every other claim field byte-for-byte.
    """
    from ml.final_v1 import local_training_execution as local

    require(type(host_project_root) is str and host_project_root,
            "Canonical host project root binding is missing")
    win_root = PureWindowsPath(host_project_root)
    require(win_root.is_absolute() and ".." not in win_root.parts
            and str(win_root) == host_project_root,
            "Canonical Windows project root binding is invalid")
    require(isinstance(mounted_root, PurePosixPath) and mounted_root.is_absolute()
            and ".." not in mounted_root.parts and mounted_root.as_posix() == "/opt/project",
            "Canonical Docker project root required")
    require(type(raw) is str, "Invalid local confirmation history")
    history = json.loads(raw)
    require(type(history) is list and history and final.canonical_json(history) == raw,
            "Invalid local confirmation history")
    previous = "0" * 64
    nonces = set()
    for entry in history:
        require(type(entry) is dict and set(entry) == {"previous_sha256", "evidence", "sha256"},
                "Invalid confirmation envelope")
        evidence = entry["evidence"]
        claim = evidence.get("scope") if type(evidence) is dict else None
        require(type(claim) is dict and claim.get("root") == host_project_root,
                "Operator evidence is bound to a different host project root")
        require(entry["previous_sha256"] == previous
                and entry["sha256"] == final.digest(dict(previous_sha256=previous, evidence=evidence)),
                "Local confirmation chain checksum mismatch")

        claims = claim.get("claims")
        require(type(claims) is list and claims and all(type(c) is dict for c in claims),
                "Invalid operator checkpoint claims")
        relative = claims[0].get("checkpoint_destination")
        relpath = PurePosixPath(relative) if type(relative) is str else None
        require(relpath is not None and not relpath.is_absolute() and ".." not in relpath.parts,
                "Invalid operator checkpoint destination")
        require(mounted_root.joinpath(*relpath.parts) == checkpoint,
                "Operator confirmation is bound to a different checkpoint")
        normalized = dict(claim, root=str(mounted_root))
        expected = local.scope(mounted_root, plan, checkpoint.parent.name,
            only=claim.get("only"), resume=claim.get("resume"),
            ack_interrupted=claim.get("ack_interrupted"),
            max_new_fits=claim.get("max_new_fits"), task_ids=claim.get("task_ids"))
        require(normalized == expected, "Operator confirmation scope differs from authenticated Final plan")

        require(set(evidence) == {"scope", "scope_sha256", "operator", "pid", "session_nonce",
                "confirmed_at", "confirmations", "evidence_kind"}, "Invalid confirmation evidence schema")
        nonce = evidence["session_nonce"]
        require(evidence["scope_sha256"] == final.digest(claim) and type(nonce) is str
                and len(nonce) == 32 and nonce not in nonces and type(evidence["pid"]) is int
                and evidence["pid"] > 0 and type(evidence["operator"]) is str and evidence["operator"]
                and evidence["evidence_kind"] == "LOCAL_CONSOLE_CONFIRMATION_NOT_DIGITAL_SIGNATURE",
                "Invalid/replayed operator evidence")
        try:
            require(datetime.fromisoformat(evidence["confirmed_at"]).tzinfo is not None,
                    "Missing approval timezone")
        except (TypeError, ValueError) as exc:
            raise ContractError("Invalid operator confirmation timestamp") from exc
        answers = evidence["confirmations"]
        require(type(answers) is list and len(answers) == 2 and all(type(x) is str for x in answers),
                "Invalid operator confirmation answers")
        expected_answers = local._answers(claim, iter(answers).__next__, lambda text: None)
        require(answers == expected_answers, "Wrong stored operator confirmations")
        nonces.add(nonce)
        previous = entry["sha256"]
    return history


def _checkpoint_status(checkpoint):
    """Read-only checkpoint verifier with a narrow Windows-to-Docker root adapter."""
    checkpoint = Path(checkpoint).absolute()
    require(checkpoint.is_file() and not checkpoint.is_symlink(), "Missing/linked checkpoint")
    relocated = os.environ.get("TLCN_INFERENCE_RELOCATION") == "1"

    if os.name == "nt" and not relocated:
        return final.checkpoint_status(checkpoint)

    historical_root = r"D:\TLCN"
    relocated_root = r"C:\Users\User\Downloads\TLCN_1\TLCN"
    relocation_relative = "ml/models/final_runs/final_v1_train_001/checkpoint.sqlite3"

    if relocated:
        import hashlib

        expected_checkpoint = (
            Path(relocated_root if os.name == "nt" else "/opt/project")
            / relocation_relative
        )

        require(checkpoint == expected_checkpoint,
                "Relocation checkpoint destination mismatch")
        require(checkpoint.resolve(strict=True) == checkpoint,
                "Relocation checkpoint path redirection")
        require(not checkpoint.is_junction(),
                "Linked relocation checkpoint")

        require(
            hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            == "9e3d2044bfdcb16592b4418016eea302bef6c8993c7da2864df094b57ab5e6c4",
            "Relocation checkpoint fingerprint mismatch"
        )

        if os.name == "nt":
            require(Path(__file__).resolve().parents[2] == Path(relocated_root),
                    "Relocation module root mismatch")

    host_root = (
        relocated_root if os.name == "nt"
        else os.environ.get("TLCN_VALIDATION_HOST_PROJECT_ROOT")
    )

    require(host_root is not None,
            "Canonical host project root binding missing")

    if relocated:
        require(host_root == relocated_root,
                "Relocation host root mismatch")
    db = sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True, isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "Final checkpoint corruption")
        objects = db.execute("SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
        require({r["name"]: r["sql"] for r in objects if r["type"] == "table"} == final.DDL
                and all(r["type"] == "table" for r in objects), "Unexpected Final checkpoint schema")
        meta = dict(db.execute("SELECT key,value FROM meta"))
        plan = final.TrainingPlan(meta["plan"].encode("utf-8"))
        plan.validate()
        only = json.loads(meta["only"])
        base_meta = dict(schema="1", plan=plan.raw.decode("utf-8"), plan_sha=plan.sha256,
                         only=final.canonical_json(only))
        confirmations_raw = meta.pop("local_confirmations", None)
        require(meta == base_meta and plan.body["final_run_id"] == final.RUN
                and plan.sha256 == db.execute("SELECT value FROM meta WHERE key='plan_sha'").fetchone()[0],
                "Checkpoint plan/source/config scope changed")
        if relocated:
            require(only is None and confirmations_raw is not None,
                    "Relocation requires official confirmed training run")

            require(
                plan.sha256 == "166dfd8806ca2838dc37a91751ebb4c41ad6aa849dc572456888259cf47f10d6",
                "Relocation training plan fingerprint mismatch"
            )

            if os.name == "nt":
                from ml.final_v1 import local_training_execution as local

                # Validate unchanged historical evidence using
                # its original logical checkpoint destination.
                # Physical checkpoint and artifacts remain local.
                history = local.validate_confirmation_history(
                    confirmations_raw,
                    plan,
                    Path(historical_root) / relocation_relative,
                    only
                )
            else:
                history = _portable_operator_history(
                    confirmations_raw,
                    plan,
                    checkpoint,
                    historical_root
                )
        else:
            history = _portable_operator_history(
                confirmations_raw, plan, checkpoint, host_root
            ) if confirmations_raw else None
        rows = [dict(r) for r in db.execute("SELECT * FROM records ORDER BY ordinal")]
        require(len(rows) == 36, "Checkpoint must retain all 36 cells")
        for index, (row, task) in enumerate(zip(rows, plan.body["tasks"])):
            require(row["id"] == task["id"] and row["ordinal"] == index
                    and row["task"] == final.canonical_json(task), "Task identity changed")
            if row["status"] == "PENDING":
                require(all(row[k] is None for k in ("attempt", "started", "finished", "payload", "payload_sha")),
                        "Unexpected pending attempt")
            else:
                require(row["attempt"] is not None and row["started"] is not None, "Missing attempt/start")
                if row["status"] == "RUNNING":
                    require(row["finished"] is None and row["payload"] is None and row["payload_sha"] is None,
                            "Invalid running record")
                else:
                    payload = json.loads(row["payload"])
                    require(row["finished"] is not None and row["payload_sha"] == final.digest(payload)
                            and payload["task"] == task and payload["status"] == row["status"]
                            and payload["attempt"] == row["attempt"], "Terminal record checksum/binding mismatch")
                    if history is not None:
                        require(any(item["sha256"] == payload.get("local_confirmation_sha256")
                            and any(c["task"] == task for c in item["evidence"]["scope"]["claims"])
                            for item in history), "Terminal fit missing exact operator confirmation binding")
        proofs = {}
        for row in rows:
            if row["status"] == "SUCCESS":
                payload = json.loads(row["payload"])
                proofs[row["id"]] = final.verify_artifact(
                    final._model_path(checkpoint.parent, json.loads(row["task"])),
                    json.loads(row["task"]), payload["details"]["metadata_sha256"])
        return dict(counts=dict(__import__("collections").Counter(r["status"] for r in rows)),
                    records=rows, verified_artifacts=proofs, local_confirmations=history or [],
                    only=only, plan_sha256=plan.sha256)
    finally:
        db.close()


def _load_state(root, plan, feature_set, horizon):
    binding = plan.body["states"][feature_set + "/" + str(horizon)]
    directory = Path(root) / "ml/models/final_runs" / plan.body["final_run_id"] / "preprocessing" / feature_set / f"horizon_{horizon}h"
    raw = final.read(directory / prep.STATE_NAME)
    manifest_raw = final.read(directory / prep.META_NAME)
    manifest = final.contracts.decode(manifest_raw)
    body = dict(manifest); self_sha = body.pop("manifest_sha256", None)
    require(self_sha == final.digest(body), "Preprocessing manifest checksum mismatch")
    require(prep.sha(manifest_raw) == binding["manifest_file_sha256"], "Preprocessing manifest differs from frozen plan")
    require(manifest["state_sha256"] == binding["sha256"] and manifest["readback"] == "PASS",
            "Preprocessing state identity/read-back mismatch")
    context = prep.FitContext(canonical_json(binding["context"]).encode())
    state = prep.load_state_bytes(raw, context=context, expected_sha256=binding["sha256"])
    require(manifest["context"] == context.payload and context.payload["fit_split"] == "train",
            "Preprocessing state is not the frozen Train-only state")
    return state


def _frozen_preprocessing_config(root):
    """Load the authenticated Final-only preprocessing config from its true API."""
    root = Path(root).resolve(strict=True)
    feature_raw = final.read(root / "ml/reports/feature_selection/selected_features.yaml")
    protocol_raw = final.read(root / "ml/config/tabular_protocol.yaml")
    return prep.FrozenPreprocessing.from_bytes(feature_raw, protocol_raw)


def _load_model(root, checkpoint, status, plan, task, spark):
    row = next((r for r in status["records"] if r["id"] == task["id"]), None)
    require(row is not None and row["status"] == "SUCCESS", "Requested model is not SUCCESS")
    record = json.loads(row["payload"])
    path = final._model_path(checkpoint.parent, task)
    proof = final.verify_artifact(path, task, record["details"]["metadata_sha256"])
    require(status["verified_artifacts"].get(task["id"]) == proof, "Artifact is not in verified checkpoint inventory")
    metadata_raw = final.read(path / "metadata.json")
    metadata = final.contracts.decode(metadata_raw)
    state_binding = plan.body["states"][task["feature_set"] + "/" + str(task["horizon"])]
    require(metadata["task"] == task and metadata["fit_split"] == "train"
            and metadata["validation_evaluated"] is False and metadata["test_accessed"] is False,
            "Model metadata identity/split mismatch")
    require(metadata["preprocessing_ref"] == state_binding
            and metadata["feature_order"] == state_binding["transformed_feature_order"],
            "Model preprocessing binding mismatch")
    require(metadata["final_implementation"] == plan.body["implementation"]
            and metadata["fit_rows"] == state_binding["context"]["fit_rows"],
            "Model implementation or cohort provenance mismatch")
    protocol = final.protocol()
    spec = final.trainer.protocol_spec(protocol, task["algorithm"], task["candidate_id"], task["feature_set"], task["horizon"])
    require(task["spec"] == json.loads(canonical_json(spec.__dict__)), "Frozen model parameters/seed mismatch")
    serialization = {"random_forest": "spark_ml", "xgboost": "xgboost_ubj", "svr": "joblib", "mlp": "joblib"}[task["algorithm"]]
    require(metadata["serialization"] == serialization, "Unexpected model serialization")
    if task["algorithm"] == "random_forest":
        require(spark is not None, "Random Forest Validation requires the pinned Spark runtime")
        from pyspark.ml.regression import RandomForestRegressionModel
        model = RandomForestRegressionModel.load(str(path / "model"))
        require(isinstance(model, RandomForestRegressionModel)
                and model.numFeatures == len(state_binding["transformed_feature_order"]), "RF model class/dimension mismatch")
        actual = {k: model.getOrDefault(k) for k in spec.hyperparameters}
        require(final.canonical_json(actual) == final.canonical_json(spec.hyperparameters)
                and model.getSeed() == spec.seed, "RF estimator identity/seed mismatch")
    elif task["algorithm"] == "xgboost":
        model = final.trainer.make_estimator(spec); model.load_model(path / "model.ubj")
        final._diagnostics(model, spec, [], len(state_binding["transformed_feature_order"]))
    else:
        import joblib
        model = joblib.load(path / "model.joblib")  # only after metadata and inventory SHA verification
        final._diagnostics(model, spec, [], len(state_binding["transformed_feature_order"]))
    return model, metadata


def evaluate_one(root, *, training_run_id, algorithm, feature_set, horizon, spark=None,
                 run_validation=False):
    """Fail closed; frozen-state transformation and inference use two runtimes."""
    raise ContractError("Single-runtime evaluate_one is disabled; use the two-stage Validation runner")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read-only single-model Validation 2024 evaluation; never opens Test.")
    parser.add_argument("--training-run-id", required=True)
    parser.add_argument("--algorithm", choices=("random_forest", "xgboost", "svr", "mlp"), required=True)
    parser.add_argument("--feature-set", choices=("minimal", "core", "extended"), required=True)
    parser.add_argument("--horizon", type=int, choices=(1, 3, 6), required=True)
    parser.add_argument("--run-validation", action="store_true")
    args = parser.parse_args(argv)
    if not args.run_validation:
        parser.error("Explicit --run-validation opt-in required")
    require(args.training_run_id == TRAINING_RUN_ID, "Only the authenticated Final V1 training run is supported")
    from ml.validation_v1.two_stage_validation import main as two_stage_main
    return two_stage_main(["--algorithm", args.algorithm, "--feature-set", args.feature_set,
                           "--horizon", str(args.horizon)])


if __name__ == "__main__":
    raise SystemExit(main())
