"""Two-runtime, one-cell Final V1 Validation using an in-memory Arrow handoff.

Stage A authenticates Validation and transforms it with the exact frozen-state
runtime. Stage B receives only the transformed Validation batch on stdin and
performs frozen-model inference in the pinned Training image. No handoff file
is created; Test data is never mounted or opened.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa

from ml.final_v1 import final_preprocessing_runner as prep
from ml.final_v1 import final_training_runner as final
from ml.final_v1 import cohort
from ml.final_v1.policy import ContractError, HISTORICAL_ITEMS, canonical_json
from ml.validation_v1 import docker_validation_runner as docker
from ml.validation_v1 import final_validation_runner as validation

MAGIC = b"TLCNVAL1"
MAX_HEADER = 128 * 1024
MAX_HANDOFF = 32 * 1024 * 1024
IMAGE_ID = docker.IMAGE_ID
TRAINING_RUN_ID = validation.TRAINING_RUN_ID
COHORT_RUN_ID = docker.COHORT_RUN_ID
ROOT = Path(__file__).resolve().parents[2]
CPU_LIMIT = 2
MEMORY_BYTES = 2 * 1024**3
HOST_RESERVE_BYTES = 2 * 1024**3
WORKER_SECONDS = 1800
STAGE_A_PYTHON = "3.12.10"
STAGE_A_NUMPY = "2.5.4"
STAGE_A_SKLEARN = "1.9.1"
STAGE_A_PANDAS = "3.1.0"
STAGE_A_PYARROW = "26.0.0"
SPLIT_SHA256 = dict(HISTORICAL_ITEMS)["split_manifest_sha256"]
FROZEN_SELECTION_SHA256 = dict(HISTORICAL_ITEMS)["frozen_selection_sha256"]


def require(condition, message):
    if not condition:
        raise ContractError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _timestamp_text(value):
    require(isinstance(value, (datetime, pd.Timestamp)) and value.tzinfo is None,
            "Handoff timestamps must be naive business wall-clock values")
    return value.isoformat(sep="T", timespec="seconds")


def _wall_clock_ns(frame):
    """Represent naive timestamps as ns without changing any clock value."""
    out = frame.copy()
    for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
        source = out[name]
        require(pd.api.types.is_datetime64_any_dtype(source.dtype)
                and getattr(source.dt, "tz", None) is None and not source.isna().any(),
                "Null, malformed, or timezone-aware Validation timestamp")
        converted = source.astype("datetime64[ns]")
        require(source.equals(converted.astype(source.dtype)),
                "Timestamp unit conversion would change a published clock value")
        require((converted.dt.minute == 0).all() and (converted.dt.second == 0).all()
                and (converted.dt.microsecond == 0).all() and (converted.dt.nanosecond == 0).all(),
                "Published Validation timestamps must remain exact hourly wall-clock values")
        out[name] = converted
    return out


def _boundary_rows(frame, horizon):
    rows = []
    for row in frame[prep.prep.SAMPLE_COLUMNS].itertuples(index=False, name=None):
        values = dict(zip(prep.prep.SAMPLE_COLUMNS, row))
        def plain_datetime(value):
            if isinstance(value, pd.Timestamp):
                value = value.to_pydatetime()
            require(type(value) is datetime and value.tzinfo is None,
                    "Validation membership timestamps must be naive Python datetimes")
            return value
        rows.append(cohort.BoundaryRow(
            location_id=values["location_id"],
            forecast_origin=plain_datetime(values["forecast_origin"]),
            horizon_hours=int(values["horizon_hours"]),
            target_time=plain_datetime(values["target_time"]),
            feature_cutoff_time=plain_datetime(values["feature_cutoff_time"]),
            target_is_valid=values["target_is_valid"],
            target_usable=values["target_usable"],
            split=values["split"], experiment_id=values["experiment_id"]))
    require(all(r.horizon_hours == horizon and r.split == "validation"
                and r.target_is_valid is True and r.target_usable is True
                for r in rows), "Only valid requested-horizon Validation rows may be handed off")
    return tuple(rows)


def _ordered_key_digest(frame):
    rows = []
    for location, origin, horizon, target in frame[
            ["location_id", "forecast_origin", "horizon_hours", "target_time"]].itertuples(index=False, name=None):
        rows.append([location, _timestamp_text(origin), int(horizon), _timestamp_text(target)])
    return final.digest(dict(schema_name="tlcn.validation_ordered_keys", schema_version=1, rows=rows))


def _schema_payload(schema):
    return [dict(name=f.name, type=str(f.type), nullable=f.nullable) for f in schema]


def _encode(header, table):
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table, max_chunksize=4096)
    ipc = sink.getvalue().to_pybytes()
    body = dict(header, ipc_sha256=_sha(ipc), ipc_bytes=len(ipc),
                arrow_schema=_schema_payload(table.schema),
                arrow_schema_sha256=final.digest(_schema_payload(table.schema)))
    body["header_sha256"] = final.digest(body)
    raw_header = canonical_json(body).encode("utf-8")
    require(len(raw_header) <= MAX_HEADER and len(ipc) <= MAX_HANDOFF,
            "Validation handoff exceeds the bounded in-memory envelope")
    return MAGIC + struct.pack(">Q", len(raw_header)) + raw_header + ipc


def _decode_envelope(raw):
    require(type(raw) is bytes and len(raw) <= MAX_HANDOFF + MAX_HEADER + 16
            and raw.startswith(MAGIC) and len(raw) >= 16, "Invalid Validation handoff envelope")
    header_size = struct.unpack(">Q", raw[8:16])[0]
    require(0 < header_size <= MAX_HEADER and len(raw) >= 16 + header_size,
            "Invalid Validation handoff header length")
    header_bytes = raw[16:16 + header_size]
    try:
        header = json.loads(header_bytes, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as exc:
        raise ContractError("Malformed Validation handoff header") from exc
    require(type(header) is dict and canonical_json(header).encode("utf-8") == header_bytes,
            "Noncanonical Validation handoff header")
    body = dict(header)
    checksum = body.pop("header_sha256", None)
    require(checksum == final.digest(body), "Validation handoff header checksum mismatch")
    ipc = raw[16 + header_size:]
    require(len(ipc) == header.get("ipc_bytes") and _sha(ipc) == header.get("ipc_sha256"),
            "Validation handoff Arrow payload checksum/length mismatch")
    return header, ipc


def _decode(raw):
    header, ipc = _decode_envelope(raw)
    try:
        table = pa.ipc.open_stream(pa.BufferReader(ipc)).read_all().combine_chunks()
    except (pa.ArrowException, OSError, ValueError) as exc:
        raise ContractError("Cannot decode Validation Arrow handoff") from exc
    schema = _schema_payload(table.schema)
    require(schema == header.get("arrow_schema")
            and final.digest(schema) == header.get("arrow_schema_sha256"),
            "Validation handoff schema binding mismatch")
    return header, table


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate Validation handoff JSON key")
        result[key] = value
    return result


def prepare_handoff(root, *, algorithm, feature_set, horizon):
    """Authenticate source/state and transform one requested Validation horizon."""
    require(Path(root).resolve(strict=True) == prep.ROOT.resolve(strict=True),
            "Canonical Windows project root required for Stage A")
    require(algorithm in final.trainer.ALGORITHMS and feature_set in prep.FEATURE_SETS
            and type(horizon) is int and horizon in (1, 3, 6), "Unsupported frozen model cell")

    checkpoint, status, plan = validation._checkpoint_plan(root, TRAINING_RUN_ID)
    task = next((t for t in plan.body["tasks"] if
                 (t["algorithm"], t["feature_set"], t["horizon"]) ==
                 (algorithm, feature_set, horizon)), None)
    require(task is not None, "No matching frozen selection")
    state = validation._load_state(root, plan, feature_set, horizon)
    state_payload = state.validate()
    runtime = prep._runtime()
    require(runtime == state_payload["runtime"],
            "Host Stage A runtime does not match the frozen preprocessing state")
    preprocessing_config = validation._frozen_preprocessing_config(root)
    require(preprocessing_config.sha256 == state.context.payload["config_sha256"],
            "Frozen preprocessing config differs from state context")

    # This is the first Validation row read. Its source function hashes/footer-checks
    # only the exact Validation horizon; it never opens Train or Test.
    frame, contract = validation._read_validation(root, horizon)
    frame = _wall_clock_ns(frame)
    require(contract.split_manifest_sha256 == plan.body["historical"]["split_manifest_sha256"]
            == SPLIT_SHA256, "Validation split manifest differs from frozen plan")
    require(len(frame) == state.context.payload["validation_rows"],
            "Validation cohort count differs from frozen state")
    source_ordered_keys_sha = _ordered_key_digest(frame)
    table = prep.pa.Table.from_pandas(frame, preserve_index=False)
    batch = state.transform(table, preprocessing_config, model=algorithm, split="validation")
    view = _wall_clock_ns(batch.frame)
    feature_order = list(state_payload["transformed_feature_order"])
    require(batch.predictor_order == tuple(feature_order), "Frozen transformed feature order changed")
    view.insert(0, "_row_order", np.arange(len(view), dtype=np.int64))
    ordered_columns = ["_row_order"] + list(prep.prep.SAMPLE_COLUMNS) + feature_order
    view = view[ordered_columns]
    require(_ordered_key_digest(view) == source_ordered_keys_sha,
            "Frozen transform changed Validation row order or keys")
    handoff_table = pa.Table.from_pandas(view, preserve_index=False)
    expected_membership = state.context.payload["validation_membership_sha256"]
    rows = _boundary_rows(view, horizon)
    actual_membership = cohort.membership_digest(rows)
    require(actual_membership == expected_membership, "Transformed Validation membership differs from frozen state")
    require(len(set((r.location_id, r.forecast_origin, r.horizon_hours) for r in rows)) == len(rows),
            "Duplicate Validation membership keys")

    # Manifest output paths are relative to the split output root, not to the
    # repository-relative ml/data/splits directory.
    relative = (Path(prep.prep.EXPERIMENT_ID) / "validation" /
                f"horizon_{horizon}h").as_posix()
    source_files = sorted(
        (dict(path=k, sha256=v) for k, v in contract.split_manifest["output_sha256"].items()
         if PurePosixPath(k).parent.as_posix() == relative and k.endswith(".parquet")),
        key=lambda item: item["path"])
    require(bool(source_files), "Authenticated Validation source-file roster is empty")
    state_binding = plan.body["states"][feature_set + "/" + str(horizon)]
    model_proof = status["verified_artifacts"].get(task["id"])
    require(type(model_proof) is dict, "Frozen model artifact is absent from verified checkpoint inventory")
    checkpoint_sha = _sha(checkpoint.read_bytes())
    header = dict(
        schema_name="tlcn.final_validation_arrow_handoff", schema_version=1,
        training_run_id=TRAINING_RUN_ID, final_run_id=state.context.payload["final_run_id"],
        task_id=task["id"], candidate_id=task["candidate_id"], algorithm=algorithm,
        feature_set=feature_set, horizon=horizon, location="CAN_THO_URBAN_CENTER",
        plan_sha256=plan.sha256, checkpoint_sha256=checkpoint_sha,
        frozen_selection_sha256=FROZEN_SELECTION_SHA256,
        historical_references=plan.body["historical"],
        final_implementation=plan.body["implementation"],
        split_manifest_sha256=contract.split_manifest_sha256,
        validation_source_files=source_files,
        validation_membership_sha256=expected_membership,
        source_ordered_row_keys_sha256=source_ordered_keys_sha,
        ordered_row_keys_sha256=_ordered_key_digest(view), row_count=len(view),
        sample_columns=list(prep.prep.SAMPLE_COLUMNS), feature_order=feature_order,
        feature_set_features=list(state.context.payload["feature_names"]),
        preprocessing_state_sha256=state_binding["sha256"],
        preprocessing_manifest_sha256=state_binding["manifest_file_sha256"],
        preprocessing_runtime=state_payload["runtime"],
        cohort_content_sha256=state.context.payload["cohort_content_sha256"],
        cohort_manifest_sha256=state.context.payload["cohort_manifest_sha256"],
        model_metadata_sha256=model_proof["metadata_sha256"], model_artifact_proof=model_proof,
        transformed_view="standardized" if state_payload["policy"]["model_scaling"][algorithm] else "unscaled",
        split="validation", target_interval=["2024-01-01T00:00:00", "2025-01-01T00:00:00"],
        pyarrow_writer_version=pa.__version__,
    )
    return _encode(header, handoff_table)


def _validate_handoff(header, table, *, plan, status, checkpoint, task):
    expected_keys = {
        "schema_name", "schema_version", "training_run_id", "final_run_id", "task_id",
        "candidate_id", "algorithm", "feature_set", "horizon", "location", "plan_sha256",
        "checkpoint_sha256", "frozen_selection_sha256", "historical_references", "final_implementation",
        "split_manifest_sha256", "validation_source_files", "validation_membership_sha256",
        "source_ordered_row_keys_sha256", "ordered_row_keys_sha256", "row_count", "sample_columns", "feature_order",
        "feature_set_features", "preprocessing_state_sha256", "preprocessing_manifest_sha256",
        "preprocessing_runtime", "cohort_content_sha256", "cohort_manifest_sha256",
        "model_metadata_sha256", "model_artifact_proof", "transformed_view", "split",
        "target_interval", "pyarrow_writer_version", "ipc_sha256", "ipc_bytes", "arrow_schema",
        "arrow_schema_sha256", "header_sha256",
    }
    require(set(header) == expected_keys and header["schema_name"] == "tlcn.final_validation_arrow_handoff"
            and header["schema_version"] == 1, "Unsupported handoff schema")
    h, feature_set, algorithm = task["horizon"], task["feature_set"], task["algorithm"]
    state_binding = plan.body["states"][feature_set + "/" + str(h)]
    c = state_binding["context"]
    require(header["training_run_id"] == TRAINING_RUN_ID and header["final_run_id"] == c["final_run_id"]
            and header["task_id"] == task["id"] and header["candidate_id"] == task["candidate_id"]
            and header["algorithm"] == algorithm and header["feature_set"] == feature_set
            and header["horizon"] == h and header["location"] == "CAN_THO_URBAN_CENTER"
            and header["plan_sha256"] == plan.sha256 and header["checkpoint_sha256"] == _sha(checkpoint.read_bytes())
            and header["frozen_selection_sha256"] == FROZEN_SELECTION_SHA256
            and header["historical_references"] == plan.body["historical"]
            and header["final_implementation"] == plan.body["implementation"],
            "Handoff Final run/task/checkpoint/frozen identity mismatch")
    require(header["split_manifest_sha256"] == SPLIT_SHA256
            and header["validation_membership_sha256"] == c["validation_membership_sha256"]
            and header["row_count"] == c["validation_rows"]
            and header["preprocessing_state_sha256"] == state_binding["sha256"]
            and header["preprocessing_manifest_sha256"] == state_binding["manifest_file_sha256"]
            and header["preprocessing_runtime"] == {"python": "3.12.10", "numpy": "2.5.4", "sklearn": "1.9.1"}
            and header["pyarrow_writer_version"] == STAGE_A_PYARROW
            and header["cohort_content_sha256"] == c["cohort_content_sha256"]
            and header["cohort_manifest_sha256"] == c["cohort_manifest_sha256"],
            "Handoff split/state/cohort binding mismatch")
    require(header["sample_columns"] == prep.prep.SAMPLE_COLUMNS
            and header["feature_order"] == state_binding["transformed_feature_order"]
            and header["feature_set_features"] == c["feature_names"]
            and header["transformed_view"] in ("unscaled", "standardized")
            and header["transformed_view"] == ("standardized" if algorithm in ("svr", "mlp") else "unscaled"),
            "Handoff preprocessing view/feature order mismatch")
    expected_files = sorted(
        (dict(path=k, sha256=v) for k, v in _projected_validation_roster(h).items()),
        key=lambda x: x["path"])
    require(header["validation_source_files"] == expected_files and bool(expected_files),
            "Handoff Validation source roster differs from authenticated manifest")
    require(header["split"] == "validation"
            and header["target_interval"] == ["2024-01-01T00:00:00", "2025-01-01T00:00:00"],
            "Handoff split interval is not Validation 2024")
    worker_proof = status["verified_artifacts"].get(task["id"])
    require(_validate_portable_model_proof(header["model_artifact_proof"], worker_proof,
                                           task=task, checkpoint=checkpoint)
            and header["model_metadata_sha256"] == header["model_artifact_proof"].get("metadata_sha256"),
            "Handoff model artifact inventory mismatch")

    names = ["_row_order"] + prep.prep.SAMPLE_COLUMNS + state_binding["transformed_feature_order"]
    require(table.column_names == names and table.num_rows == header["row_count"],
            "Handoff row count or ordered columns mismatch")
    require(pa.types.is_int64(table.schema.field("_row_order").type), "Invalid handoff row-order type")
    require(all(pa.types.is_timestamp(table.schema.field(name).type)
                and table.schema.field(name).type.unit == "ns" and table.schema.field(name).type.tz is None
                for name in ("forecast_origin", "feature_cutoff_time", "target_time")),
            "Handoff timestamps must remain naive timestamp[ns]")
    require(all(pa.types.is_floating(table.schema.field(name).type)
                for name in state_binding["transformed_feature_order"]),
            "Handoff transformed features must be floating point")
    require(all(pa.types.is_string(table.schema.field(name).type)
                or pa.types.is_large_string(table.schema.field(name).type)
                for name in ("location_id", "split", "experiment_id"))
            and pa.types.is_integer(table.schema.field("horizon_hours").type)
            and pa.types.is_boolean(table.schema.field("target_usable").type)
            and pa.types.is_boolean(table.schema.field("target_is_valid").type)
            and (pa.types.is_floating(table.schema.field("target_water_level").type)
                 or pa.types.is_integer(table.schema.field("target_water_level").type)),
            "Handoff sample/target schema mismatch")
    frame = table.to_pandas()
    require(frame["_row_order"].tolist() == list(range(len(frame))), "Handoff row order was changed or duplicated")
    require(frame["location_id"].eq("CAN_THO_URBAN_CENTER").all()
            and frame["horizon_hours"].eq(h).all() and frame["split"].eq("validation").all()
            and frame["experiment_id"].eq(cohort.EXPERIMENT).all()
            and frame["target_is_valid"].eq(True).all() and frame["target_usable"].eq(True).all(),
            "Handoff row scope/flags mismatch")
    origin = pd.to_datetime(frame["forecast_origin"])
    target = pd.to_datetime(frame["target_time"])
    cutoff = pd.to_datetime(frame["feature_cutoff_time"])
    require(((target >= pd.Timestamp("2024-01-01")) & (target < pd.Timestamp("2025-01-01"))).all()
            and (target == origin + pd.Timedelta(hours=h)).all()
            and (cutoff == origin - pd.Timedelta(hours=1)).all(),
            "Handoff contains rows outside exact Validation 2024 temporal semantics")
    key_columns = ["location_id", "forecast_origin", "horizon_hours"]
    require(not frame[key_columns].isna().any().any() and not frame.duplicated(key_columns).any(),
            "Handoff has null/duplicate sample keys")
    require(_ordered_key_digest(frame) == header["ordered_row_keys_sha256"],
            "Handoff ordered row-key digest mismatch")
    require(header["source_ordered_row_keys_sha256"] == header["ordered_row_keys_sha256"],
            "Source-to-transformed Validation row ordering mismatch")
    rows = _boundary_rows(frame, h)
    require(cohort.membership_digest(rows) == header["validation_membership_sha256"],
            "Handoff Validation membership digest mismatch")
    X = frame[state_binding["transformed_feature_order"]].to_numpy(dtype=float)
    y = frame["target_water_level"].to_numpy(dtype=float)
    require(np.isfinite(X).all() and np.isfinite(y).all(), "Handoff contains nonfinite predictor/target values")
    return frame


def _projected_validation_roster(horizon):
    path = ROOT / "ml/data/splits/_split_manifest.json"
    raw = path.read_bytes()
    require(_sha(raw) == SPLIT_SHA256, "Projected split manifest checksum mismatch")
    manifest = json.loads(raw)
    require(manifest.get("schema_version") == 1 and manifest.get("experiment_id") == cohort.EXPERIMENT
            and manifest.get("test_included") is False and manifest.get("validation_status") == "PASS",
            "Projected split manifest is not the authenticated Validation-only contract")
    rel = f"{cohort.EXPERIMENT}/validation/horizon_{horizon}h"
    result = {k: v for k, v in manifest["output_sha256"].items()
              if PurePosixPath(k).parent.as_posix() == rel and k.endswith(".parquet")}
    require(result and all(type(v) is str and len(v) == 64
                           and all(c in "0123456789abcdef" for c in v) for v in result.values()),
            "No valid Validation source roster in projected split manifest")
    return result


def _validate_portable_model_proof(header_proof, worker_proof, *, task, checkpoint):
    """Compare stable artifact identities and independently bind both runtime paths."""
    expected_fields = {"directory", "metadata_sha256", "model_inventory_sha256"}
    require(type(header_proof) is dict and type(worker_proof) is dict
            and set(header_proof) == expected_fields and set(worker_proof) == expected_fields,
            "Invalid model artifact proof schema")
    for field in ("metadata_sha256", "model_inventory_sha256"):
        require(type(header_proof[field]) is str and len(header_proof[field]) == 64
                and header_proof[field] == worker_proof[field],
                "Model artifact content/inventory identity mismatch")
    # Stage A binds the Windows proof to the attested host root; Stage B binds
    # its own proof to the exact model path beneath the read-only checkpoint.
    host_root_raw = os.environ.get("TLCN_VALIDATION_HOST_PROJECT_ROOT")
    require(type(host_root_raw) is str and host_root_raw,
            "Missing authenticated Windows artifact root")
    host_root = PureWindowsPath(host_root_raw)
    require(host_root.is_absolute() and ".." not in host_root.parts
            and str(host_root) == host_root_raw,
            "Invalid authenticated Windows artifact root")
    suffix = PureWindowsPath("ml", "models", "final_runs", TRAINING_RUN_ID,
        "models", task["algorithm"], task["feature_set"], f"horizon_{task['horizon']}h")
    require(PureWindowsPath(header_proof["directory"]) == host_root / suffix,
            "Handoff model proof is outside the exact frozen host artifact path")
    expected_worker_path = final._model_path(checkpoint.parent, task)
    require(Path(worker_proof["directory"]).absolute() == expected_worker_path.absolute(),
            "Worker model proof is outside the exact read-only artifact path")
    return True


def _plain_json_value(value):
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _cgroup_evidence():
    evidence = {}
    for name in ("memory.peak", "memory.events", "cpu.stat"):
        try:
            evidence[name] = (Path("/sys/fs/cgroup") / name).read_text(encoding="ascii").strip()
        except OSError:
            evidence[name] = "NOT_AVAILABLE"
    return evidence


def worker_evaluate(raw, *, algorithm, feature_set, horizon, include_predictions=False):
    """Docker-side inference over stdin; no Validation/Test data path is opened."""
    header, table = _decode(raw)
    checkpoint, status, plan = validation._checkpoint_plan(ROOT, TRAINING_RUN_ID)
    task = next((t for t in plan.body["tasks"] if
                 (t["algorithm"], t["feature_set"], t["horizon"]) ==
                 (algorithm, feature_set, horizon)), None)
    require(task is not None, "No matching frozen model task")
    frame = _validate_handoff(header, table, plan=plan, status=status, checkpoint=checkpoint, task=task)
    spark = None
    try:
        if algorithm == "random_forest":
            from pyspark.sql import SparkSession
            spark = (SparkSession.builder.master("local[2]").appName("TLCN-Final-Validation-2024")
                     .config("spark.sql.session.timeZone", "UTC").config("spark.ui.enabled", "false").getOrCreate())
            spark.sparkContext.setLogLevel("ERROR")
        model, metadata = validation._load_model(ROOT, checkpoint, status, plan, task, spark)
        features = plan.body["states"][feature_set + "/" + str(horizon)]["transformed_feature_order"]
        if algorithm == "random_forest":
            from pyspark.ml.linalg import Vectors
            rows = [(i, Vectors.dense(row)) for i, row in enumerate(frame[features].to_numpy(dtype=float))]
            scored = (model.transform(spark.createDataFrame(rows, ["_row", "features"]))
                      .select("_row", "prediction").toPandas().sort_values("_row"))
            require(scored["_row"].tolist() == list(range(len(frame))), "RF output row alignment changed")
            predictions = scored["prediction"].to_numpy(dtype=float)
        else:
            predictions = np.asarray(model.predict(frame[features].to_numpy(dtype=float)), dtype=float)
        require(predictions.shape == (len(frame),) and np.isfinite(predictions).all(),
                "Invalid frozen-model Validation predictions")
        keyed = frame[prep.prep.SAMPLE_COLUMNS].copy()
        keyed["prediction"] = predictions
        metrics = validation.evaluation.regression_metrics(keyed, horizon=horizon, n_eligible=len(frame))
        require(metrics["n_evaluated"] == len(frame), "Validation rows were dropped")
        result = dict(training_run_id=TRAINING_RUN_ID, task_id=task["id"], candidate_id=task["candidate_id"],
                    horizon=horizon, feature_set=feature_set, algorithm=algorithm,
                    plan_sha256=plan.sha256, checkpoint_sha256=header["checkpoint_sha256"],
                    frozen_selection_sha256=header["frozen_selection_sha256"],
                    # Bind to the SHA-256 of the complete metadata.json file
                    # verified by verify_artifact(), not its internal self-hash.
                    model_metadata_sha256=status["verified_artifacts"][task["id"]]["metadata_sha256"],
                    preprocessing_sha256=header["preprocessing_state_sha256"],
                    split_manifest_sha256=header["split_manifest_sha256"],
                    transformed_payload_sha256=header["ipc_sha256"], row_count=len(frame), split="validation_2024",
                    metrics=metrics, predictions_written=False, train_or_validation_refit=False,
                    test_accessed=False, validation_membership_sha256=header["validation_membership_sha256"],
                    ordered_row_keys_sha256=header["ordered_row_keys_sha256"],
                    validation_source_files=header["validation_source_files"],
                    docker_evidence=_cgroup_evidence())
        if include_predictions:
            values = frame[prep.prep.SAMPLE_COLUMNS].copy()
            values["prediction"] = predictions
            result["prediction_rows"] = [
                {name: _plain_json_value(value) for name, value in row.items()}
                for row in values.to_dict(orient="records")]
        return result
    finally:
        if spark is not None:
            spark.stop()


def _inference_mounts(root, projection):
    """Exact inference-only mounts; no split data or fitted state is exposed."""
    mounts = [(Path(projection).resolve(strict=True) / "ml", "/opt/project/ml")]
    for relative, target in (
        ("ml/src", "/opt/project/ml/src"),
        ("ml/final_v1", "/opt/project/ml/final_v1"),
        ("ml/validation_v1", "/opt/project/ml/validation_v1"),
        (f"ml/models/final_runs/{TRAINING_RUN_ID}",
         f"/opt/project/ml/models/final_runs/{TRAINING_RUN_ID}"),
    ):
        mounts.append((docker._source(root, relative, directory=True), target))
    allowed = {"/opt/project/ml", "/opt/project/ml/src", "/opt/project/ml/final_v1",
               "/opt/project/ml/validation_v1", f"/opt/project/ml/models/final_runs/{TRAINING_RUN_ID}"}
    targets = {target for _, target in mounts}
    require(targets == allowed and not any("/test/" in x.lower() for x in targets)
            and not any("/data/splits/" in x for x in targets),
            "Inference mount set includes a forbidden data path")
    return tuple(mounts)


def _docker_inference_command(root, projection, *, algorithm, feature_set, horizon,
                              include_predictions=False):
    mounts = _inference_mounts(root, projection)
    code = (
        "import importlib.metadata as md,os,platform,sys; "
        "sys.path.insert(0,'/opt/project/ml/src'); import pyspark,train_models; "
        "runtime=train_models.library_versions('xgboost'); runtime['scipy']=md.version('scipy'); "
        "from ml.validation_v1.docker_validation_runner import verify_pinned_runtime; "
        "verify_pinned_runtime(runtime,python_executable=sys.executable,python_version=platform.python_version(),"
        "image_id=os.environ.get('TLCN_VALIDATION_IMAGE_ID'),pyspark_version=pyspark.__version__); "
        "import xgboost; assert not xgboost.build_info()['USE_CUDA']; "
        "from ml.validation_v1.two_stage_validation import worker_main; raise SystemExit(worker_main(" 
        f"{algorithm!r},{feature_set!r},{horizon!r},include_predictions={bool(include_predictions)!r}))"
    )
    args = ["docker", "run", "-i", "--pull=never", "--rm", "--network=none", "--read-only",
            f"--cpus={CPU_LIMIT}", "--memory=2g", "--memory-swap=2g", "--hostname=localhost",
            "--workdir=/opt/project", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            # Spark ML loads its verified Snappy JNI library from java.io.tmpdir;
            # noexec prevents the JVM from mapping that native library.
            "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=256m", "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--env", "CUDA_VISIBLE_DEVICES=", "--env", "OMP_NUM_THREADS=2",
            "--env", "OPENBLAS_NUM_THREADS=2", "--env", "MKL_NUM_THREADS=2",
            "--env", "TLCN_VALIDATION_IMAGE_ID=" + IMAGE_ID,
            "--env", "TLCN_VALIDATION_HOST_PROJECT_ROOT=" + str(Path(root).resolve())]
    for source, target in mounts:
        args.extend(("--mount", f"type=bind,source={source},target={target},readonly"))
    args.extend(("--entrypoint", "/usr/bin/timeout", IMAGE_ID, "--signal=TERM", "--kill-after=30s",
                 str(WORKER_SECONDS), "/opt/ml-venv/bin/python", "-B", "-u", "-c", code))
    return args


def run_one(*, algorithm, feature_set, horizon, runner=subprocess.run,
            include_predictions=False, return_output=False):
    # Stage A verifies the state runtime before any Validation values are opened.
    require(prep._runtime() == {"python": STAGE_A_PYTHON, "numpy": STAGE_A_NUMPY,
                                "sklearn": STAGE_A_SKLEARN}
            and pd.__version__ == STAGE_A_PANDAS and pa.__version__ == STAGE_A_PYARROW,
            "Windows Stage A Python/NumPy/scikit-learn runtime mismatch")
    available = docker._windows_available_memory()
    require(available >= MEMORY_BYTES + HOST_RESERVE_BYTES,
            f"BLOCKED_RAM: {available // (1024**2)} MiB available; 4096 MiB required")
    daemon_memory = int(docker._docker_value(["docker", "info", "--format", "{{.MemTotal}}"], runner))
    require(daemon_memory >= MEMORY_BYTES, "Docker daemon memory limit is below 2 GiB")
    image = docker._docker_value(["docker", "image", "inspect", IMAGE_ID, "--format", "{{.Id}}"], runner)
    require(image == IMAGE_ID, "Pinned Docker image is absent or mismatched; no pull/build")

    handoff = prepare_handoff(ROOT, algorithm=algorithm, feature_set=feature_set, horizon=horizon)
    with tempfile.TemporaryDirectory(prefix="tlcn-validation-inference-view-") as temporary:
        projection = Path(temporary)
        docker._copy_authenticated_metadata(ROOT, projection)
        args = _docker_inference_command(ROOT, projection, algorithm=algorithm,
                                         feature_set=feature_set, horizon=horizon,
                                         include_predictions=include_predictions)
        result = runner(args, input=handoff, capture_output=True, text=False, check=False,
                        timeout=WORKER_SECONDS + 60)
    if result.stdout and result.returncode != 0:
        print(result.stdout.decode("utf-8", "replace"), end="", file=sys.stderr)
    if result.stderr:
        print(result.stderr.decode("utf-8", "replace"), end="", file=sys.stderr)
    require(result.returncode == 0, "Pinned Docker Validation inference worker failed; see stderr above")
    lines = [line[len(b"TLCN_VALIDATION_RESULT:"):]
             for line in result.stdout.splitlines() if line.startswith(b"TLCN_VALIDATION_RESULT:")]
    require(len(lines) == 1, "Docker worker did not return exactly one authenticated result record")
    try:
        output = json.loads(lines[0])
    except (ValueError, UnicodeError) as exc:
        raise ContractError("Malformed Docker Validation result") from exc
    handoff_header, _ = _decode_envelope(handoff)
    metrics = output.get("metrics", {})
    checks = {
        "algorithm": output.get("algorithm") == algorithm,
        "feature_set": output.get("feature_set") == feature_set,
        "horizon": output.get("horizon") == horizon,
        "split": output.get("split") == "validation_2024",
        "training_run_id": output.get("training_run_id") == TRAINING_RUN_ID,
        "plan_sha256": output.get("plan_sha256") == handoff_header["plan_sha256"],
        "checkpoint_sha256": output.get("checkpoint_sha256") == handoff_header["checkpoint_sha256"],
        "frozen_selection_sha256": output.get("frozen_selection_sha256") == handoff_header["frozen_selection_sha256"],
        "model_metadata_sha256": output.get("model_metadata_sha256") == handoff_header["model_metadata_sha256"],
        "preprocessing_sha256": output.get("preprocessing_sha256") == handoff_header["preprocessing_state_sha256"],
        "split_manifest_sha256": output.get("split_manifest_sha256") == handoff_header["split_manifest_sha256"],
        "transformed_payload_sha256": output.get("transformed_payload_sha256") == handoff_header["ipc_sha256"],
        "row_count": output.get("row_count") == handoff_header["row_count"],
        "predictions_written": output.get("predictions_written") is False,
        "no_refit": output.get("train_or_validation_refit") is False,
        "test_accessed": output.get("test_accessed") is False,
        "sample_counts": output.get("row_count") == metrics.get("n_evaluated") == metrics.get("n_eligible"),
        "coverage": metrics.get("coverage") == 1.0,
    }
    mismatches = [name for name, ok in checks.items() if not ok]
    require(not mismatches, "Docker Validation result scope/coverage mismatch: " + ",".join(mismatches))
    if include_predictions:
        rows = output.get("prediction_rows")
        require(type(rows) is list and len(rows) == output["row_count"],
                "Docker Validation prediction payload is incomplete")
        frame = pd.DataFrame(rows)
        expected_columns = prep.prep.SAMPLE_COLUMNS + ["prediction"]
        require(set(frame.columns) == set(expected_columns) and len(frame.columns) == len(expected_columns),
                "Docker Validation prediction payload schema/order mismatch")
        frame = frame[expected_columns]
        for name in ("forecast_origin", "feature_cutoff_time", "target_time"):
            frame[name] = pd.to_datetime(frame[name], errors="raise")
        require(_ordered_key_digest(frame) == output["ordered_row_keys_sha256"],
                "Docker Validation prediction key order/digest mismatch")
        recomputed = validation.evaluation.regression_metrics(
            frame, horizon=horizon, n_eligible=output["row_count"])
        for name in ("mae", "rmse", "r2", "coverage"):
            left, right = recomputed.get(name), metrics.get(name)
            require((left is None and right is None) or
                    (left is not None and right is not None and
                     np.isclose(left, right, rtol=1e-12, atol=1e-12)),
                    "Docker Validation metrics differ from returned keyed predictions")
        require(recomputed["n_evaluated"] == metrics["n_evaluated"]
                and recomputed["n_eligible"] == metrics["n_eligible"],
                "Docker Validation sample counts differ from keyed predictions")
    if return_output:
        return output
    print(canonical_json(output))
    return 0


def worker_main(algorithm, feature_set, horizon, include_predictions=False):
    try:
        raw = sys.stdin.buffer.read(MAX_HANDOFF + MAX_HEADER + 17)
        require(len(raw) <= MAX_HANDOFF + MAX_HEADER + 16, "Validation handoff exceeds size limit")
        result = worker_evaluate(raw, algorithm=algorithm, feature_set=feature_set, horizon=horizon,
                                 include_predictions=include_predictions)
        print("TLCN_VALIDATION_RESULT:" + canonical_json(result))
        return 0
    except Exception as exc:
        print("BLOCKED: " + type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Two-stage Final V1 Validation; transforms in frozen runtime, predicts in pinned Docker")
    parser.add_argument("--algorithm", choices=("random_forest", "xgboost", "svr", "mlp"), required=True)
    parser.add_argument("--feature-set", choices=("minimal", "core", "extended"), required=True)
    parser.add_argument("--horizon", type=int, choices=(1, 3, 6), required=True)
    args = parser.parse_args(argv)
    try:
        return run_one(algorithm=args.algorithm, feature_set=args.feature_set, horizon=args.horizon)
    except (ContractError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print("BLOCKED: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
