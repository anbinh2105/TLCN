"""Docker-side frozen model loader for one transformed inference row on stdin."""
from __future__ import annotations

import json
import sys

import numpy as np

from ml.final_v1 import final_training_runner as final
from ml.final_v1.policy import ContractError
from ml.validation_v1 import final_validation_runner as validation


def worker_main() -> int:
    from pathlib import Path
    root = Path("/opt/project")
    request = json.loads(sys.stdin.buffer.readline())
    checkpoint, status, plan = validation._checkpoint_plan(root, "final_v1_train_001")
    task_id = f"{request['algorithm']}__{request['feature_set']}__{request['horizon']}"
    task = next((t for t in plan.body["tasks"] if t["id"] == task_id), None)
    if task is None:
        raise ContractError("Requested inference task is absent from authenticated plan")
    binding = plan.body["states"][task["feature_set"] + "/" + str(task["horizon"])]
    if request["state_sha256"] != binding["sha256"] or request["features"] != binding["transformed_feature_order"]:
        raise ContractError("Inference state or transformed feature order mismatch")
    values = np.asarray(request["values"], dtype=float)
    if values.shape != (len(binding["transformed_feature_order"]),) or not np.isfinite(values).all():
        raise ContractError("Invalid transformed inference vector")
    model, metadata = validation._load_model(root, checkpoint, status, plan, task, spark=None)
    proof = status["verified_artifacts"][task_id]
    if proof["metadata_sha256"] != request["metadata_sha256"]:
        raise ContractError("Frozen model metadata checksum mismatch")
    prediction = np.asarray(model.predict(values.reshape(1, -1)), dtype=float)
    if prediction.shape != (1,) or not np.isfinite(prediction).all():
        raise ContractError("Model returned invalid output shape/value")
    print("TLCN_INFERENCE_RESULT:" + json.dumps(dict(task_id=task_id, prediction=float(prediction[0]),
        state_sha256=binding["sha256"], model_metadata_sha256=request["metadata_sha256"]),
        allow_nan=False, separators=(",", ":")), flush=True)
    return 0
