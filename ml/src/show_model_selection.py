"""Print the frozen Final V1 Validation 2024 model selection to the terminal.

This utility is read-only. It verifies the saved Training/Validation evidence
and the frozen selection manifest before printing any results. It does not
open Train or Test data, run inference, or write output files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.final_v1.policy import ContractError, digest  # noqa: E402
from ml.validation_v1 import final_validation_runner as validation  # noqa: E402
from ml.validation_v1 import two_stage_validation as two_stage  # noqa: E402
from ml.validation_v1 import validation_batch  # noqa: E402


TRAINING_RUN_ID = "final_v1_train_001"
VALIDATION_RUN_ID = "final_v1_validation_2024_001"
SELECTION_ID = "final_v1_model_selection_2024_001"
MANIFEST_RELATIVE = Path(
    "ml/models/model_selections/final_v1_model_selection_2024_001/model_selection_manifest.json"
)
EXPECTED_TASK_IDS = {
    f"{algorithm}__{feature_set}__{horizon}"
    for algorithm in ("random_forest", "xgboost", "svr", "mlp")
    for feature_set in ("minimal", "core", "extended")
    for horizon in (1, 3, 6)
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_manifest(path: Path) -> tuple[dict, str]:
    _require(path.is_file() and not path.is_symlink(), f"Missing/unsafe frozen selection manifest: {path}")
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("Cannot read frozen selection manifest") from exc
    _require(type(envelope) is dict and set(envelope) == {"payload", "sha256"}
             and type(envelope["payload"]) is dict,
             "Frozen selection manifest envelope is invalid")
    payload = envelope["payload"]
    _require(envelope["sha256"] == digest(payload), "Frozen selection manifest checksum mismatch")
    _require(payload.get("schema_name") == "tlcn.final_v1_model_selection_manifest"
             and payload.get("schema_version") == 1
             and payload.get("manifest_version") == "1.0.0"
             and payload.get("selection_id") == SELECTION_ID
             and payload.get("status") == "FROZEN",
             "Unsupported or non-frozen Model Selection manifest")
    return payload, envelope["sha256"]


def _validate_manifest_bindings(payload: dict, plan, training_sha: str,
                                validation_state: dict, validation_checkpoint_sha: str) -> None:
    evidence = payload.get("evidence")
    rule = payload.get("selection_rule")
    _require(type(evidence) is dict and type(rule) is dict, "Manifest evidence/rule is missing")
    _require(payload.get("training_run_id") == TRAINING_RUN_ID
             and payload.get("validation_run_id") == VALIDATION_RUN_ID
             and payload.get("experiment_id") == "ml_v1_tide_2021_2025",
             "Manifest run identity mismatch")
    _require(evidence.get("training_checkpoint_sha256") == training_sha
             and evidence.get("training_plan_sha256") == plan.sha256
             and evidence.get("frozen_selection_sha256") == validation_state["frozen_selection_sha256"]
             and evidence.get("validation_checkpoint_sha256") == validation_checkpoint_sha
             and evidence.get("validation_split") == "validation_2024"
             and evidence.get("validation_test_accessed") is False
             and payload.get("test_2025_accessed") is False,
             "Manifest provenance binding mismatch")
    _require(rule.get("primary_metric") == "RMSE ascending at full stored precision"
             and rule.get("secondary_metric") == "MAE ascending only for exact RMSE ties at full precision"
             and rule.get("supporting_metric") == "R2; not a tie-breaker",
             "Manifest metric rule mismatch")
    _require(len(evidence.get("all_36_ranked_metrics", [])) == 36,
             "Manifest does not bind all 36 ranked configurations")


def load_and_verify() -> tuple[dict, str, list[dict]]:
    """Verify all frozen evidence and return the three independently ranked winners."""
    manifest_path = ROOT / MANIFEST_RELATIVE
    manifest, manifest_sha = _load_manifest(manifest_path)

    training_checkpoint, training_status, plan = validation._checkpoint_plan(
        ROOT, TRAINING_RUN_ID
    )
    training_sha = _sha256(training_checkpoint)
    _require(training_status.get("counts") == {"SUCCESS": 36}
             and len(training_status.get("verified_artifacts", {})) == 36,
             "Training checkpoint/artifact verification is not 36/36")

    validation_checkpoint = (
        ROOT / "ml/models/validation_runs" / VALIDATION_RUN_ID / "validation_checkpoint.json"
    )
    validation_checkpoint_sha = _sha256(validation_checkpoint)
    state = validation_batch._load_checkpoint(validation_checkpoint)
    validation_batch._validate_state_against_plan(
        state, plan, training_sha, training_status["verified_artifacts"]
    )
    _require(state.get("validation_run_id") == VALIDATION_RUN_ID
             and state.get("split") == "validation_2024"
             and state.get("test_accessed") is False
             and len(state.get("cells", {})) == 36,
             "Validation checkpoint identity/split/lock mismatch")
    _validate_manifest_bindings(
        manifest, plan, training_sha, state, validation_checkpoint_sha
    )

    tasks = plan.body.get("tasks", [])
    _require(len(tasks) == 36 and {task.get("id") for task in tasks} == EXPECTED_TASK_IDS,
             "Training Plan does not contain exactly the expected 36 unique cells")
    _require(all(cell.get("status") == "SUCCESS" for cell in state["cells"].values()),
             "Not all Validation cells are SUCCESS")

    by_horizon: dict[int, list[dict]] = {1: [], 3: [], 6: []}
    paired_keys: dict[int, list[dict]] = {}
    for task in tasks:
        task_id = task["id"]
        cell = state["cells"].get(task_id)
        _require(type(cell) is dict and cell.get("binding", {}).get("task_id") == task_id,
                 f"Missing/mismatched checkpoint cell: {task_id}")
        cell_dir = validation_checkpoint.parent / "cells" / task_id
        recovered = validation_batch._read_cell_artifacts(
            cell_dir, task, cell, plan.sha256, training_sha
        )
        _require(recovered is not None, f"Missing or invalid saved Validation output: {task_id}")
        predictions_path, metrics_path, predictions, metrics_body = recovered
        _require(cell.get("result_sha256") == _sha256(metrics_path),
                 f"Checkpoint result checksum mismatch: {task_id}")
        _require(metrics_body.get("n_evaluated") == 8512
                 and metrics_body.get("n_eligible") == 8512,
                 f"Expected 8,512 samples: {task_id}")
        _require(predictions.get("training_checkpoint_sha256") == training_sha
                 and predictions.get("training_plan_sha256") == plan.sha256
                 and predictions.get("validation_run_id") == VALIDATION_RUN_ID,
                 f"Prediction provenance mismatch: {task_id}")
        state_ref = plan.body["states"][task["feature_set"] + "/" + str(task["horizon"])]
        _require(predictions.get("validation_membership_sha256")
                 == state_ref["context"]["validation_membership_sha256"],
                 f"Validation membership mismatch: {task_id}")

        rows = predictions.get("rows")
        _require(type(rows) is list and len(rows) == 8512,
                 f"Invalid prediction row inventory: {task_id}")
        import pandas as pd

        frame = pd.DataFrame(rows)
        for column in ("forecast_origin", "feature_cutoff_time", "target_time"):
            frame[column] = pd.to_datetime(frame[column], errors="raise")
        _require(set(frame["split"]) == {"validation"}
                 and set(frame["target_time"].dt.year) == {2024},
                 f"Non-Validation-2024 prediction row found: {task_id}")
        _require(len(frame[two_stage.prep.prep.SAMPLE_COLUMNS].drop_duplicates()) == 8512,
                 f"Duplicate Validation sample keys: {task_id}")
        keys = frame[two_stage.prep.prep.SAMPLE_COLUMNS]
        previous = paired_keys.setdefault(task["horizon"], keys.to_dict(orient="records"))
        _require(keys.to_dict(orient="records") == previous,
                 f"Paired Validation keys/targets differ at horizon {task['horizon']}")

        record = {
            "task_id": task_id,
            "algorithm": task["algorithm"],
            "feature_set": task["feature_set"],
            "horizon": task["horizon"],
            "samples": metrics_body["n_evaluated"],
            "metrics": metrics_body["metrics"],
            "predictions_sha256": _sha256(predictions_path),
            "metrics_sha256": _sha256(metrics_path),
            "row_key_sha256": predictions["ordered_row_keys_sha256"],
        }
        by_horizon[task["horizon"]].append(record)

    # Rank using unrounded stored values. MAE is used only as an exact-RMSE tie-breaker.
    ranked: dict[int, list[dict]] = {}
    for horizon, cells in by_horizon.items():
        ranked[horizon] = sorted(
            cells,
            key=lambda cell: (cell["metrics"]["rmse"], cell["metrics"]["mae"]),
        )

    manifest_ranking = manifest["evidence"]["all_36_ranked_metrics"]
    for horizon in (1, 3, 6):
        actual_ids = [cell["task_id"] for cell in ranked[horizon]]
        frozen_ids = [
            item["task_id"]
            for item in manifest_ranking
            if item.get("horizon") == horizon
        ]
        _require(actual_ids == frozen_ids,
                 f"Current Validation ranking differs from frozen manifest at +{horizon}h")
        horizon_offset = {1: 0, 3: 12, 6: 24}[horizon]
        for rank, cell in enumerate(ranked[horizon], start=1):
            frozen = manifest_ranking[horizon_offset + rank - 1]
            _require(frozen.get("rank_by_rmse") == rank
                     and frozen.get("task_id") == cell["task_id"]
                     and frozen.get("mae") == cell["metrics"]["mae"]
                     and frozen.get("rmse") == cell["metrics"]["rmse"]
                     and frozen.get("r2") == cell["metrics"]["r2"]
                     and frozen.get("n_samples") == cell["samples"]
                     and frozen.get("predictions_sha256") == cell["predictions_sha256"]
                     and frozen.get("metrics_sha256") == cell["metrics_sha256"],
                     f"Frozen ranking evidence mismatch: {cell['task_id']}")

    selected_manifest = manifest.get("approved_selection")
    _require(type(selected_manifest) is list and len(selected_manifest) == 3,
             "Frozen manifest must contain exactly three selected models")
    expected_ids = {1: "xgboost__core__1", 3: "svr__core__3", 6: "svr__core__6"}
    selected = []
    for horizon in (1, 3, 6):
        winner = ranked[horizon][0]
        frozen = next((item for item in selected_manifest if item.get("horizon") == horizon), None)
        _require(winner["task_id"] == expected_ids[horizon]
                 and type(frozen) is dict
                 and frozen.get("task_id") == winner["task_id"]
                 and frozen.get("validation_metrics") == winner["metrics"]
                 and frozen.get("n_samples") == 8512,
                 f"Frozen selection does not match verified RMSE winner at +{horizon}h")
        selected.append(winner)

    return {"manifest": manifest, "manifest_sha256": manifest_sha,
            "training_checkpoint_sha256": training_sha,
            "validation_checkpoint_sha256": validation_checkpoint_sha,
            "ranked": ranked, "selected": selected}


def _algorithm_label(value: str) -> str:
    return {"random_forest": "Random Forest", "xgboost": "XGBoost",
            "svr": "SVR", "mlp": "MLP"}[value]


def print_results(result: dict) -> None:
    for horizon in (1, 3, 6):
        print(f"\nPHAN {horizon}: HORIZON +{horizon}h")
        print(f"{'Rank':>4}  {'Algorithm':<16} {'Feature Set':<12} {'Samples':>7}  {'MAE':>12}  {'RMSE':>12}  {'R2':>12}")
        for rank, cell in enumerate(result["ranked"][horizon], start=1):
            metrics = cell["metrics"]
            print(f"{rank:>4}  {_algorithm_label(cell['algorithm']):<16} "
                  f"{cell['feature_set'].title():<12} {cell['samples']:>7}  "
                  f"{metrics['mae']:>12.8f}  {metrics['rmse']:>12.8f}  {metrics['r2']:>12.8f}")

    print("\nPHAN 4 - FINAL SELECTED MODELS")
    print(f"{'Horizon':<9} {'Algorithm':<16} {'Feature Set':<12} {'Samples':>7}  {'MAE':>12}  {'RMSE':>12}  {'R2':>12}")
    for cell in result["selected"]:
        metrics = cell["metrics"]
        print(f"+{cell['horizon']}h{'':<6} {_algorithm_label(cell['algorithm']):<16} "
              f"{cell['feature_set'].title():<12} {cell['samples']:>7}  "
              f"{metrics['mae']:>12.8f}  {metrics['rmse']:>12.8f}  {metrics['r2']:>12.8f}")
    print(f"FROZEN SELECTION MATCH: PASS (manifest SHA-256 {result['manifest_sha256']})")
    print("TOTAL_RESULTS_PRINTED: 36/36")
    print("TEST_2025_ACCESSED: NO")


def main() -> int:
    try:
        verified = load_and_verify()
        print_results(verified)
        return 0
    except Exception as exc:
        print(f"MODEL_SELECTION_DISPLAY_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
