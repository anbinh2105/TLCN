"""Fail-closed Test 2025 contract and local interactive access guard."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
from typing import Any
import uuid

from ml.final_v1.policy import ContractError, canonical_json, digest


CONTRACT_SCHEMA = "tlcn.final_test_execution_contract"
CONTRACT_VERSION = 1
APPROVAL_SCHEMA = "tlcn.final_test_access_approval"
APPROVAL_VERSION = 1
EXPERIMENT_ID = "ml_v1_tide_2021_2025"
TRAINING_RUN_ID = "final_v1_train_001"
TEST_RUN_ID = "final_v1_test_2025_001"
NEW_TEST_RUN_ID = "final_v1_test_2025_002"
PREVIOUS_TEST_RUN_ID = TEST_RUN_ID
PREVIOUS_TEST_RUN_STATUS = "FAILED_BEFORE_INFERENCE_SOURCE_METADATA_ONLY"
SUPPORTED_TEST_RUN_IDS = (TEST_RUN_ID, NEW_TEST_RUN_ID)
SELECTION_ID = "final_v1_model_selection_2024_001"
SELECTION_PAYLOAD_SHA256 = "29603b636a57720cb4465731d08ea7947e03e960d535675204d792805c570aee"
TEST_YEAR = 2025
HORIZONS = (1, 3, 6)
EXPECTED_TASKS = (
    ("xgboost", "core", 1, "xgboost__core__1"),
    ("svr", "core", 3, "svr__core__3"),
    ("svr", "core", 6, "svr__core__6"),
)
SELECTION_PATH = Path(
    "ml/models/model_selections/final_v1_model_selection_2024_001/model_selection_manifest.json"
)
CONTRACT_PATH = Path("ml/config/final_test_execution_contract.json")
APPROVAL_PATH = Path("ml/config/final_test_access_approval.json")
PRODUCTION_APPROVAL_PROVIDER_STATUS = "NOT_PROVISIONED"
_GRANT_TOKEN = object()
_SESSION_TOKEN = object()
TEST_SOURCE_ROOT = Path("ml/data/gold/ml_hourly_parquet")
APPROVAL_EVIDENCE_PATH = Path(
    "ml/models/final_test_runs/final_v1_test_2025_001/test_access_approval.json")
APPROVAL_PHRASE_1 = "APPROVE TEST 2025 final_v1_test_2025_001"
APPROVAL_PHRASE_2 = "EVALUATE XGBOOST/CORE +1H, SVR/CORE +3H, SVR/CORE +6H ONLY"
RESUME_PHRASE = "RESUME PRE-TEST final_v1_test_2025_001"


def require_supported_test_run_id(run_id: str) -> str:
    require(type(run_id) is str and run_id in SUPPORTED_TEST_RUN_IDS,
            "Unsupported Test run ID")
    return run_id


def approval_evidence_path(run_id: str) -> Path:
    require_supported_test_run_id(run_id)
    return Path("ml/models/final_test_runs") / run_id / "test_access_approval.json"


def approval_phrase_1(run_id: str) -> str:
    require_supported_test_run_id(run_id)
    return f"APPROVE TEST 2025 {run_id}"


def resume_phrase(run_id: str) -> str:
    require_supported_test_run_id(run_id)
    return f"RESUME PRE-TEST {run_id}"


def recovery_confirmation_phrases(run_id: str, dataset_manifest_sha256: str) -> tuple[str, str]:
    require(run_id == NEW_TEST_RUN_ID and _is_sha256(dataset_manifest_sha256),
            "Materialized Test recovery scope is invalid")
    return (f"RECOVER MATERIALIZED TEST {run_id}",
            f"INFER ONLY FROM DATASET MANIFEST SHA256 {dataset_manifest_sha256}")


def recovery_cell_confirmation_phrases(run_id: str, task_id: str,
                                       dataset_manifest_sha256: str) -> tuple[str, str]:
    require(run_id == NEW_TEST_RUN_ID and task_id in [x[3] for x in EXPECTED_TASKS]
            and _is_sha256(dataset_manifest_sha256),
            "Single-cell recovery confirmation scope is invalid")
    return (f"CONTINUE TEST RECOVERY {run_id}",
            f"INFER ONLY {task_id} FROM CANONICAL DATASET SHA256 {dataset_manifest_sha256}")


def _canonical_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def new_run_phrase(run_id: str) -> str:
    require(run_id == NEW_TEST_RUN_ID,
            "Explicit new-run confirmation is required only for the designated fresh run")
    return f"OPEN NEW TEST RUN {run_id}"


def valid_run_history_binding(scope: Any) -> bool:
    if type(scope) is not dict:
        return False
    if scope.get("test_run_id") == NEW_TEST_RUN_ID:
        return (scope.get("previous_test_run_id") == PREVIOUS_TEST_RUN_ID
                and scope.get("previous_test_run_status") == PREVIOUS_TEST_RUN_STATUS)
    return scope.get("test_run_id") == TEST_RUN_ID


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _is_sha256(value: Any) -> bool:
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _selection_items(selection: dict) -> list[dict]:
    require(type(selection) is dict, "Selection manifest payload must be an object")
    items = selection.get("approved_selection")
    require(type(items) is list and len(items) == 3,
            "Frozen selection must contain exactly three approved cells")
    actual = tuple((item.get("algorithm"), item.get("feature_set"),
                    item.get("horizon"), item.get("task_id"))
                   for item in items if type(item) is dict)
    require(len(actual) == 3 and set(actual) == set(EXPECTED_TASKS),
            "Frozen selection differs from the approved three-cell scope")
    return sorted(items, key=lambda item: item["horizon"])


def validate_selection_envelope(envelope: Any) -> tuple[dict, str]:
    """Validate the frozen selection bytes after the caller has read that file."""
    require(type(envelope) is dict and set(envelope) == {"payload", "sha256"}
            and type(envelope.get("payload")) is dict,
            "Invalid Model Selection manifest envelope")
    payload = envelope["payload"]
    require(envelope["sha256"] == digest(payload), "Model Selection manifest checksum mismatch")
    require(envelope["sha256"] == SELECTION_PAYLOAD_SHA256,
            "Model Selection manifest is not the approved frozen version")
    require(payload.get("schema_name") == "tlcn.final_v1_model_selection_manifest"
            and payload.get("schema_version") == 1
            and payload.get("selection_id") == SELECTION_ID
            and payload.get("status") == "FROZEN"
            and payload.get("experiment_id") == EXPERIMENT_ID
            and payload.get("training_run_id") == TRAINING_RUN_ID
            and payload.get("test_2025_accessed") is False,
            "Model Selection identity/status mismatch")
    evidence = payload.get("evidence")
    require(type(evidence) is dict
            and evidence.get("validation_split") == "validation_2024"
            and evidence.get("validation_test_accessed") is False
            and all(_is_sha256(evidence.get(key)) for key in (
                "training_checkpoint_sha256", "training_plan_sha256",
                "frozen_selection_sha256", "validation_checkpoint_sha256",
                "split_manifest_sha256")),
            "Model Selection provenance is incomplete")
    rule = payload.get("selection_rule")
    require(type(rule) is dict and rule.get("sample_scope")
            == "all 8512 paired Validation 2024 samples per horizon",
            "Selection is not bound to the frozen Validation-only sample scope")
    return payload, envelope["sha256"]


def verify_frozen_bindings(project_root: Path) -> dict:
    """Read-only verification of selection, Training checkpoint, models and states.

    This routine is deliberately limited to frozen ML artifacts. It does not
    resolve or inspect any split dataset path.
    """
    root = Path(project_root).resolve(strict=True)
    manifest_path = root / SELECTION_PATH
    require(not manifest_path.is_symlink() and manifest_path.is_file(),
            "Frozen Model Selection manifest is missing/unsafe")
    try:
        envelope = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("Cannot read frozen Model Selection manifest") from exc
    selection, selection_sha = validate_selection_envelope(envelope)

    from ml.validation_v1 import final_validation_runner as validation
    from ml.final_v1 import final_preprocessing_runner as preprocessing

    checkpoint, status, plan = validation._checkpoint_plan(root, TRAINING_RUN_ID)
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    evidence = selection["evidence"]
    require(checkpoint_sha == evidence["training_checkpoint_sha256"]
            and plan.sha256 == evidence["training_plan_sha256"]
            and status.get("counts") == {"SUCCESS": 36}
            and len(status.get("verified_artifacts", {})) == 36,
            "Training checkpoint/plan/artifact verification mismatch")

    verified = []
    for item in _selection_items(selection):
        task_id = item["task_id"]
        task = next((candidate for candidate in plan.body["tasks"]
                     if candidate.get("id") == task_id), None)
        require(type(task) is dict and (task["algorithm"], task["feature_set"], task["horizon"])
                == (item["algorithm"], item["feature_set"], item["horizon"])
                and task.get("candidate_id") == item.get("candidate_id")
                and digest(task) == item.get("frozen_task_sha256"),
                "Selected task differs from authenticated Training Plan")
        proof = status["verified_artifacts"].get(task_id)
        require(proof == item.get("model_artifact_proof"),
                "Selected model artifact proof differs from Training checkpoint")
        state_ref = plan.body["states"][task["feature_set"] + "/" + str(task["horizon"])]
        require(state_ref["sha256"] == item.get("preprocessing_state_sha256")
                and state_ref["manifest_file_sha256"] == item.get("preprocessing_manifest_file_sha256"),
                "Selected preprocessing state differs from Training Plan")
        state_dir = (root / "ml/models/final_runs/final_v1_cohorts_002/preprocessing"
                     / task["feature_set"] / f"horizon_{task['horizon']}h")
        state_path = state_dir / preprocessing.STATE_NAME
        state_manifest_path = state_dir / preprocessing.META_NAME
        require(state_path.is_file() and not state_path.is_symlink()
                and state_manifest_path.is_file() and not state_manifest_path.is_symlink(),
                "Selected frozen preprocessing artifact is missing/unsafe")
        state_raw = state_path.read_bytes()
        manifest_raw = state_manifest_path.read_bytes()
        require(hashlib.sha256(state_raw).hexdigest() == state_ref["sha256"]
                and hashlib.sha256(manifest_raw).hexdigest() == state_ref["manifest_file_sha256"],
                "Selected preprocessing artifact checksum mismatch")
        state_manifest = json.loads(manifest_raw)
        state_manifest_body = dict(state_manifest)
        state_manifest_sha = state_manifest_body.pop("manifest_sha256", None)
        require(state_manifest_sha == digest(state_manifest_body)
                and state_manifest.get("state_sha256") == state_ref["sha256"]
                and state_manifest.get("context") == state_ref["context"],
                "Selected preprocessing manifest binding mismatch")
        context = preprocessing.FitContext(
            canonical_json(state_ref["context"]).encode("utf-8"))
        loaded = preprocessing.load_state_bytes(
            state_raw, context=context, expected_sha256=state_ref["sha256"])
        state_payload = loaded.validate()
        require(state_payload.get("fit_split") == "train"
                and state_payload.get("fit_rows") == state_ref["context"].get("fit_rows")
                and state_payload.get("transformed_feature_order")
                == state_ref.get("transformed_feature_order"),
                "Selected preprocessing state is not the frozen Train-only state")
        verified.append(dict(task_id=task_id, model_artifact_proof=proof,
                             preprocessing_state_sha256=state_ref["sha256"],
                             preprocessing_state_manifest_sha256=state_ref["manifest_file_sha256"]))
    return dict(selection_payload=selection, selection_sha256=selection_sha,
                training_checkpoint_sha256=checkpoint_sha,
                training_plan_sha256=plan.sha256, verified_selected=verified)


def _validate_roster(roster: Any) -> tuple[list[dict], str]:
    require(type(roster) is list and roster, "Test source roster is not provisioned")
    normalized = []
    seen = set()
    for entry in roster:
        require(type(entry) is dict and set(entry) == {"path", "sha256", "size_bytes"},
                "Invalid Test source roster entry")
        path = entry["path"]
        require(type(path) is str and "\\" not in path and ":" not in path,
                "Test source path must be canonical project-relative POSIX syntax")
        rel = PurePosixPath(path)
        require(not rel.is_absolute() and ".." not in rel.parts and rel.as_posix() == path,
                "Unsafe Test source path")
        require(len(rel.parts) >= 5
                and rel.parts[:4] == ("ml", "data", "gold", "ml_hourly_parquet"),
                "Test roster path escapes the approved Gold source namespace")
        require(_is_sha256(entry["sha256"])
                and type(entry["size_bytes"]) is int and entry["size_bytes"] > 0,
                "Invalid Test source checksum/size")
        require(path not in seen, "Duplicate Test source roster path")
        seen.add(path)
        normalized.append(dict(entry))
    normalized.sort(key=lambda item: item["path"])
    return normalized, digest(normalized)


def build_contract(*, selection_payload: dict, selection_sha256: str,
                   training_checkpoint_sha256: str, training_plan_sha256: str,
                   preprocessing_bindings: list[dict], test_source_roster: list[dict] | None,
                   test_membership_sha256_by_horizon: dict | None,
                   test_rows_by_horizon: dict | None,
                   test_source_manifest_sha256: str | None = None,
                   test_run_id: str = TEST_RUN_ID) -> dict:
    """Build a contract instance from separately authenticated evidence.

    `None` source arguments represent the current design-only state. No attempt
    is made here to discover actual Test files or membership.
    """
    require_supported_test_run_id(test_run_id)
    require(selection_sha256 == digest(selection_payload),
            "Selection payload digest does not match its bytes")
    require(selection_sha256 == SELECTION_PAYLOAD_SHA256,
            "Wrong frozen Model Selection digest")
    items = _selection_items(selection_payload)
    evidence = selection_payload["evidence"]
    require(evidence["training_checkpoint_sha256"] == training_checkpoint_sha256
            and evidence["training_plan_sha256"] == training_plan_sha256,
            "Training checkpoint/plan differ from frozen selection evidence")
    require(_is_sha256(training_checkpoint_sha256) and _is_sha256(training_plan_sha256),
            "Missing authenticated Training checkpoint/plan identities")
    require(type(preprocessing_bindings) is list and len(preprocessing_bindings) == 3,
            "Three preprocessing bindings are required")
    by_task = {item.get("task_id"): item for item in preprocessing_bindings if type(item) is dict}
    require(set(by_task) == {task[3] for task in EXPECTED_TASKS},
            "Preprocessing bindings do not match the selected task IDs")
    for selected in items:
        bound = by_task[selected["task_id"]]
        require(_is_sha256(bound.get("state_sha256"))
                and _is_sha256(bound.get("state_manifest_sha256"))
                and bound.get("state_sha256") == selected.get("preprocessing_state_sha256")
                and bound.get("state_manifest_sha256") == selected.get("preprocessing_manifest_file_sha256"),
                "Preprocessing state binding mismatch")
        proof = selected.get("model_artifact_proof")
        require(_is_sha256(selected.get("frozen_task_sha256"))
                and type(proof) is dict
                and _is_sha256(proof.get("metadata_sha256"))
                and _is_sha256(proof.get("model_inventory_sha256")),
                "Selected model artifact proof is incomplete")
    source_ready = (test_source_roster is not None
                    and test_membership_sha256_by_horizon is not None
                    and test_rows_by_horizon is not None
                    and test_source_manifest_sha256 is not None)
    if source_ready:
        roster, roster_sha = _validate_roster(test_source_roster)
        require(set(test_membership_sha256_by_horizon) == {"1", "3", "6"}
                and all(_is_sha256(value) for value in test_membership_sha256_by_horizon.values()),
                "Test membership digests are incomplete/invalid")
        require(set(test_rows_by_horizon) == {"1", "3", "6"}
                and all(type(value) is int and value > 0 for value in test_rows_by_horizon.values()),
                "Test row counts are incomplete/invalid")
        require(_is_sha256(test_source_manifest_sha256), "Invalid Test source manifest identity")
        source = dict(status="SOURCE_EVIDENCE_CLAIMS_UNVERIFIED",
                      roster=roster, roster_sha256=roster_sha,
                      source_manifest_sha256=test_source_manifest_sha256,
                      membership_sha256_by_horizon=dict(test_membership_sha256_by_horizon),
                      rows_by_horizon=dict(test_rows_by_horizon))
    else:
        require(test_source_roster is None and test_membership_sha256_by_horizon is None
                and test_rows_by_horizon is None and test_source_manifest_sha256 is None,
                "Partial Test source evidence is not accepted")
        source = dict(status="NOT_PROVISIONED", roster=None, roster_sha256=None,
                      source_manifest_sha256=None,
                      membership_sha256_by_horizon=None, rows_by_horizon=None)
    payload = dict(
        schema_name=CONTRACT_SCHEMA, schema_version=CONTRACT_VERSION,
        contract_version="1.0.0", experiment_id=EXPERIMENT_ID,
        test_run_id=test_run_id, split="test", target_year=TEST_YEAR,
        selection_id=SELECTION_ID, selection_manifest_sha256=selection_sha256,
        selected_cells=[dict(algorithm=a, feature_set=f, horizon=h, task_id=tid,
                             candidate_id=next(x["candidate_id"] for x in items if x["task_id"] == tid),
                             frozen_task_sha256=next(x["frozen_task_sha256"] for x in items if x["task_id"] == tid),
                             model_artifact_proof=next(x["model_artifact_proof"] for x in items if x["task_id"] == tid),
                             preprocessing_state_sha256=by_task[tid]["state_sha256"],
                             preprocessing_state_manifest_sha256=by_task[tid]["state_manifest_sha256"])
                        for a, f, h, tid in EXPECTED_TASKS],
        training_run_id=TRAINING_RUN_ID,
        training_checkpoint_sha256=training_checkpoint_sha256,
        training_plan_sha256=training_plan_sha256,
        test_source=source,
        access_approval=dict(required=True, approval_schema=APPROVAL_SCHEMA,
                             approval_version=APPROVAL_VERSION,
                             approval_manifest_path=APPROVAL_PATH.as_posix(),
                             status="NOT_PROVISIONED",
                             trusted_provider_status=PRODUCTION_APPROVAL_PROVIDER_STATUS),
        test_participates_in_model_selection=False,
        tuning_allowed=False,
    )
    validate_contract_payload(payload)
    return {"payload": payload, "sha256": digest(payload)}


def validate_contract_payload(payload: Any) -> dict:
    require(type(payload) is dict and payload.get("schema_name") == CONTRACT_SCHEMA
            and payload.get("schema_version") == CONTRACT_VERSION
            and payload.get("contract_version") == "1.0.0",
            "Unsupported Test contract schema/version")
    require(payload.get("experiment_id") == EXPERIMENT_ID
            and payload.get("test_run_id") in SUPPORTED_TEST_RUN_IDS
            and payload.get("split") == "test" and payload.get("target_year") == TEST_YEAR,
            "Test contract experiment/run/split/year mismatch")
    require(payload.get("selection_id") == SELECTION_ID
            and payload.get("selection_manifest_sha256") == SELECTION_PAYLOAD_SHA256,
            "Test contract is not bound to the frozen Model Selection")
    selected = payload.get("selected_cells")
    require(type(selected) is list and len(selected) == 3
            and {(x.get("algorithm"), x.get("feature_set"), x.get("horizon"), x.get("task_id"))
                 for x in selected if type(x) is dict} == set(EXPECTED_TASKS),
            "Test contract selected cells are not the exact frozen three")
    require(payload.get("test_participates_in_model_selection") is False
            and payload.get("tuning_allowed") is False,
            "Test cannot participate in Model Selection or tuning")
    source = payload.get("test_source")
    require(type(source) is dict, "Test source evidence section is missing")
    if source.get("status") == "NOT_PROVISIONED":
        require(source.get("roster") is None and source.get("roster_sha256") is None
                and source.get("source_manifest_sha256") is None
                and source.get("membership_sha256_by_horizon") is None
                and source.get("rows_by_horizon") is None,
                "Unprovisioned Test source section contains purported evidence")
    else:
        roster, roster_sha = _validate_roster(source.get("roster"))
        require(source.get("status") == "SOURCE_EVIDENCE_CLAIMS_UNVERIFIED"
                and source.get("roster") == roster and source.get("roster_sha256") == roster_sha
                and _is_sha256(source.get("source_manifest_sha256"))
                and set(source.get("membership_sha256_by_horizon", {})) == {"1", "3", "6"}
                and all(_is_sha256(x) for x in source["membership_sha256_by_horizon"].values())
                and set(source.get("rows_by_horizon", {})) == {"1", "3", "6"}
                and all(type(x) is int and x > 0 for x in source["rows_by_horizon"].values()),
                "Test source roster/membership evidence is invalid")
    approval = payload.get("access_approval")
    require(type(approval) is dict and approval.get("required") is True
            and approval.get("approval_schema") == APPROVAL_SCHEMA
            and approval.get("approval_version") == APPROVAL_VERSION
            and approval.get("status") == "NOT_PROVISIONED"
            and approval.get("trusted_provider_status") == PRODUCTION_APPROVAL_PROVIDER_STATUS,
            "Test approval must remain unprovisioned in this step")
    return payload


def validate_approval_bindings(approval: Any, contract: dict) -> dict:
    """Check a synthetic/future approval's claims; this is not authentication."""
    payload = validate_contract_payload(contract)
    require(type(approval) is dict and approval.get("schema_name") == APPROVAL_SCHEMA
            and approval.get("schema_version") == APPROVAL_VERSION
            and approval.get("status") == "APPROVED",
            "Missing/invalid Test approval manifest")
    scope = approval.get("scope")
    require(type(scope) is dict
            and scope.get("experiment_id") == EXPERIMENT_ID
            and scope.get("test_run_id") == payload["test_run_id"]
            and scope.get("split") == "test"
            and scope.get("target_year") == TEST_YEAR
            and scope.get("selection_manifest_sha256") == payload["selection_manifest_sha256"]
            and scope.get("training_run_id") == TRAINING_RUN_ID
            and scope.get("training_checkpoint_sha256") == payload["training_checkpoint_sha256"]
            and scope.get("training_plan_sha256") == payload["training_plan_sha256"]
            and scope.get("source_root") == TEST_SOURCE_ROOT.as_posix()
            and scope.get("selected_task_ids") == [task[3] for task in EXPECTED_TASKS],
            "Test approval scope does not match the frozen pre-I/O scope")
    require(_is_sha256(approval.get("evidence_sha256"))
            and type(approval.get("provider_id")) is str and approval["provider_id"].strip()
            and type(approval.get("approval_id")) is str and approval["approval_id"].strip(),
            "Test approval authentication identity is incomplete")
    return approval


@dataclass(frozen=True)
class _TestAccessGrant:
    run_id: str
    selection_sha256: str
    source_scope_sha256: str
    pid: int
    _token: object


class LocalTestApprovalSession:
    """Process-bound capability minted only by exact interactive confirmation."""
    def __init__(self, *args, **kwargs):
        raise ContractError("Use the interactive Final Test runner; no caller-issued approval")

    @classmethod
    def _create(cls, project_root: Path, scope: dict, *, reader=None, writer=None):
        root = Path(project_root).resolve(strict=True)
        require(root == Path(__file__).resolve().parents[2],
                "Test operator scope must bind the canonical project root")
        require(type(scope) is dict and valid_run_history_binding(scope)
                and scope.get("experiment_id") == EXPERIMENT_ID
                and scope.get("test_run_id") in SUPPORTED_TEST_RUN_IDS
                and scope.get("split") == "test" and scope.get("target_year") == TEST_YEAR
                and scope.get("selection_manifest_sha256") == SELECTION_PAYLOAD_SHA256
                and scope.get("selected_task_ids") == [x[3] for x in EXPECTED_TASKS]
                and scope.get("source_root") == TEST_SOURCE_ROOT.as_posix()
                and type(scope.get("training_checkpoint_sha256")) is str
                and type(scope.get("training_plan_sha256")) is str
                and _is_sha256(scope.get("training_checkpoint_sha256"))
                and _is_sha256(scope.get("training_plan_sha256"))
                and type(scope.get("artifact_bindings")) is list
                and len(scope["artifact_bindings"]) == 3
                and [x.get("task_id") for x in scope["artifact_bindings"] if type(x) is dict]
                == [x[3] for x in EXPECTED_TASKS]
                and all(type(x) is dict
                        and set(x) == {"task_id", "frozen_task_sha256", "model_artifact_proof",
                                       "preprocessing_state_sha256",
                                       "preprocessing_state_manifest_sha256"}
                        and _is_sha256(x.get("frozen_task_sha256"))
                        and _is_sha256(x.get("preprocessing_state_sha256"))
                        and _is_sha256(x.get("preprocessing_state_manifest_sha256"))
                        and type(x.get("model_artifact_proof")) is dict
                        and _is_sha256(x["model_artifact_proof"].get("metadata_sha256"))
                        and _is_sha256(x["model_artifact_proof"].get("model_inventory_sha256"))
                        for x in scope["artifact_bindings"]),
                "Incomplete or out-of-scope local Test approval request")
        _require_interactive_console()
        reader = reader or sys.__stdin__.readline
        writer = writer or (lambda value: (sys.__stdout__.write(value), sys.__stdout__.flush()))
        writer("Review the exact frozen Test scope and source namespace:\n")
        writer(json.dumps(scope, ensure_ascii=True, sort_keys=True, indent=2) + "\n")
        phrase1 = approval_phrase_1(scope["test_run_id"])
        writer("Type exactly " + phrase1 + ": ")
        require(reader().rstrip("\r\n") == phrase1,
                "Operator did not approve the exact Test run")
        writer("Type exactly " + APPROVAL_PHRASE_2 + ": ")
        require(reader().rstrip("\r\n") == APPROVAL_PHRASE_2,
                "Operator did not approve the exact three frozen configurations")
        confirmations = [phrase1, APPROVAL_PHRASE_2]
        if scope["test_run_id"] == NEW_TEST_RUN_ID:
            phrase3 = new_run_phrase(scope["test_run_id"])
            writer("Type exactly " + phrase3 + ": ")
            require(reader().rstrip("\r\n") == phrase3,
                    "Operator did not explicitly confirm opening a new Test run")
            confirmations.append(phrase3)

        scope_sha = digest(scope)
        evidence = dict(schema_name="tlcn.local_test_access_approval",
                        schema_version=1, status="APPROVED_FOR_SINGLE_PROCESS_EXECUTION",
                        scope=scope, scope_sha256=scope_sha, operator=getpass.getuser(),
                        pid=os.getpid(), session_nonce=uuid.uuid4().hex,
                        confirmed_at=datetime.now(timezone.utc).isoformat(),
                        confirmations=confirmations,
                        evidence_kind="LOCAL_INTERACTIVE_CONFIRMATION_NOT_DIGITAL_SIGNATURE")
        evidence_path = root / approval_evidence_path(scope["test_run_id"])
        require(not os.path.lexists(evidence_path.parent)
                and not os.path.lexists(evidence_path),
                "Test approval namespace already exists; no replay or overwrite")
        evidence_path.parent.mkdir(parents=True, exist_ok=False)
        raw = canonical_json(evidence).encode("utf-8")
        fd = os.open(evidence_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_BINARY, 0o600)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            raise
        instance = object.__new__(cls)
        instance._token = _SESSION_TOKEN
        instance._root = root
        instance._scope = scope
        instance._scope_sha256 = scope_sha
        instance._evidence_path = evidence_path
        instance._evidence_sha256 = hashlib.sha256(raw).hexdigest()
        instance._pid = os.getpid()
        instance._nonce = evidence["session_nonce"]
        instance._operator = evidence["operator"]
        instance._resumed = False
        instance._closed = False
        return instance

    @classmethod
    def _resume(cls, project_root: Path, scope: dict, *, reader=None, writer=None):
        """Restore only an approval-only run after live operator reconfirmation.

        This does not alter the original approval evidence. The caller must
        first prove that the run namespace contains no start marker or output.
        """
        root = Path(project_root).resolve(strict=True)
        require(root == Path(__file__).resolve().parents[2],
                "Test operator scope must bind the canonical project root")
        require_supported_test_run_id(scope.get("test_run_id"))
        path = root / approval_evidence_path(scope["test_run_id"])
        require(not path.is_symlink() and path.is_file(),
                "Existing Test approval evidence is missing or unsafe")
        raw = path.read_bytes()
        try:
            evidence = json.loads(raw)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ContractError("Existing Test approval evidence is malformed") from exc
        validate_local_approval_evidence(evidence, scope, operator=getpass.getuser())

        _require_interactive_console()
        reader = reader or sys.__stdin__.readline
        writer = writer or (lambda value: (sys.__stdout__.write(value), sys.__stdout__.flush()))
        writer("Resume the existing pre-Test run; original approval evidence will be preserved.\n")
        writer(json.dumps(scope, ensure_ascii=True, sort_keys=True, indent=2) + "\n")
        phrase1 = approval_phrase_1(scope["test_run_id"])
        writer("Type exactly " + phrase1 + ": ")
        require(reader().rstrip("\r\n") == phrase1,
                "Operator did not reconfirm the exact Test run")
        writer("Type exactly " + APPROVAL_PHRASE_2 + ": ")
        require(reader().rstrip("\r\n") == APPROVAL_PHRASE_2,
                "Operator did not reconfirm the exact three configurations")
        if scope["test_run_id"] == NEW_TEST_RUN_ID:
            phrase3 = new_run_phrase(scope["test_run_id"])
            writer("Type exactly " + phrase3 + ": ")
            require(reader().rstrip("\r\n") == phrase3,
                    "Operator did not reconfirm opening the new Test run")
        phrase_resume = resume_phrase(scope["test_run_id"])
        writer("Type exactly " + phrase_resume + ": ")
        require(reader().rstrip("\r\n") == phrase_resume,
                "Operator did not confirm the pre-Test resume")
        require(hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(raw).digest(),
                "Existing Test approval evidence changed during resume confirmation")

        instance = object.__new__(cls)
        instance._token = _SESSION_TOKEN
        instance._root = root
        instance._scope = scope
        instance._scope_sha256 = digest(scope)
        instance._evidence_path = path
        instance._evidence_sha256 = hashlib.sha256(raw).hexdigest()
        instance._pid = os.getpid()
        instance._nonce = evidence["session_nonce"]
        instance._operator = evidence["operator"]
        instance._resumed = True
        instance._closed = False
        return instance

    @classmethod
    def _recover_materialized(cls, project_root: Path, scope: dict,
                              recovery_scope: dict, *, reader=None, writer=None):
        """Mint a one-process grant for run 002 from its already-published dataset.

        This capability is distinct from a fresh Test approval and requires a
        second live confirmation bound to the exact persisted manifest digest.
        """
        root = Path(project_root).resolve(strict=True)
        require(root == _canonical_project_root(),
                "Test recovery scope must bind the canonical project root")
        require(type(scope) is dict and scope.get("test_run_id") == NEW_TEST_RUN_ID
                and valid_run_history_binding(scope)
                and scope.get("selection_manifest_sha256") == SELECTION_PAYLOAD_SHA256,
                "Only the frozen run 002 Test scope can be recovered")
        required = {
            "schema_name", "recovery_id", "test_run_id", "test_year",
            "selected_task_ids", "selection_manifest_sha256",
            "training_checkpoint_sha256", "training_plan_sha256",
            "original_approval_sha256", "source_start_marker_sha256",
            "failed_result_sha256", "source_dataset_manifest_file_sha256",
            "source_dataset_manifest_payload_sha256",
            "canonical_test_split_manifest_file_sha256",
            "content_sha256_by_horizon", "membership_sha256_by_horizon",
            "rows_by_horizon", "eligible_rows_by_horizon",
        }
        require(type(recovery_scope) is dict and set(recovery_scope) == required
                and recovery_scope.get("schema_name") == "tlcn.materialized_test_recovery_scope"
                and recovery_scope.get("recovery_id") == "recovery_001"
                and recovery_scope.get("test_run_id") == NEW_TEST_RUN_ID
                and recovery_scope.get("test_year") == TEST_YEAR
                and recovery_scope.get("selected_task_ids") == [x[3] for x in EXPECTED_TASKS]
                and recovery_scope.get("selection_manifest_sha256") == scope.get("selection_manifest_sha256")
                and recovery_scope.get("training_checkpoint_sha256") == scope.get("training_checkpoint_sha256")
                and recovery_scope.get("training_plan_sha256") == scope.get("training_plan_sha256")
                and all(_is_sha256(recovery_scope.get(key)) for key in (
                    "original_approval_sha256", "source_start_marker_sha256",
                    "failed_result_sha256", "source_dataset_manifest_file_sha256",
                    "source_dataset_manifest_payload_sha256",
                    "canonical_test_split_manifest_file_sha256"))
                and all(type(recovery_scope.get(key)) is dict
                        and set(recovery_scope[key]) == {"1", "3", "6"}
                        for key in ("content_sha256_by_horizon",
                                    "membership_sha256_by_horizon",
                                    "rows_by_horizon", "eligible_rows_by_horizon"))
                and all(_is_sha256(value) for key in (
                    "content_sha256_by_horizon", "membership_sha256_by_horizon")
                    for value in recovery_scope[key].values())
                and all(type(value) is int and value > 0 for key in (
                    "rows_by_horizon", "eligible_rows_by_horizon")
                    for value in recovery_scope[key].values()),
                "Materialized Test recovery scope is incomplete or out of bounds")
        approval_path = root / approval_evidence_path(NEW_TEST_RUN_ID)
        require(approval_path.is_file() and not approval_path.is_symlink(),
                "Original Test approval evidence is missing/unsafe")
        approval_raw = approval_path.read_bytes()
        approval_sha = hashlib.sha256(approval_raw).hexdigest()
        require(approval_sha == recovery_scope["original_approval_sha256"],
                "Original Test approval changed since recovery preflight")
        try:
            approval = json.loads(approval_raw)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ContractError("Original Test approval evidence is malformed") from exc
        validate_local_approval_evidence(approval, scope, operator=getpass.getuser())
        recovery_dir = root / "ml/models/final_test_runs" / NEW_TEST_RUN_ID / "recovery_001"
        require(not os.path.lexists(recovery_dir),
                "Materialized Test recovery already exists; no replay/retry")
        _require_interactive_console()
        reader = reader or sys.__stdin__.readline
        writer = writer or (lambda value: (sys.__stdout__.write(value), sys.__stdout__.flush()))
        writer("Review the exact one-time recovery scope; original run evidence will be preserved:\n")
        writer(json.dumps(recovery_scope, ensure_ascii=True, sort_keys=True, indent=2) + "\n")
        phrase1, phrase2 = recovery_confirmation_phrases(
            NEW_TEST_RUN_ID, recovery_scope["canonical_test_split_manifest_file_sha256"])
        writer("Type exactly " + phrase1 + ": ")
        require(reader().rstrip("\r\n") == phrase1,
                "Operator did not approve recovery of this exact Test run")
        writer("Type exactly " + phrase2 + ": ")
        require(reader().rstrip("\r\n") == phrase2,
                "Operator did not approve inference from the exact persisted dataset")
        recovery_sha = digest(recovery_scope)
        evidence = {
            "schema_name": "tlcn.local_materialized_test_recovery_approval",
            "schema_version": 1,
            "status": "APPROVED_FOR_SINGLE_RECOVERY_PROCESS",
            "recovery_scope": recovery_scope,
            "recovery_scope_sha256": recovery_sha,
            "original_approval_sha256": approval_sha,
            "operator": getpass.getuser(), "pid": os.getpid(),
            "session_nonce": uuid.uuid4().hex,
            "confirmed_at": datetime.now(timezone.utc).isoformat(),
            "confirmations": [phrase1, phrase2],
            "evidence_kind": "LOCAL_INTERACTIVE_RECOVERY_NOT_DIGITAL_SIGNATURE",
        }
        recovery_dir.mkdir(parents=True, exist_ok=False)
        evidence_path = recovery_dir / "recovery_approval.json"
        raw = canonical_json(evidence).encode("utf-8")
        fd = os.open(evidence_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_BINARY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        instance = object.__new__(cls)
        instance._token = _SESSION_TOKEN
        instance._root = root
        instance._scope = scope
        instance._scope_sha256 = digest(scope)
        instance._evidence_path = approval_path
        instance._evidence_sha256 = approval_sha
        instance._pid = os.getpid()
        instance._nonce = approval["session_nonce"]
        instance._operator = approval["operator"]
        instance._resumed = True
        instance._closed = False
        instance._recovery_evidence_path = evidence_path
        instance._recovery_evidence_sha256 = hashlib.sha256(raw).hexdigest()
        instance._recovery_scope_sha256 = recovery_sha
        instance._recovery_nonce = evidence["session_nonce"]
        return instance

    @classmethod
    def _continue_materialized_cell(cls, project_root: Path, scope: dict,
                                    recovery_scope: dict, recovery_approval_path: Path,
                                    task: tuple, attempt_dir: Path, *, reader=None, writer=None):
        """Mint a process-bound grant for one continuation cell and attempt."""
        root = Path(project_root).resolve(strict=True)
        require(root == _canonical_project_root() and type(scope) is dict
                and scope.get("test_run_id") == NEW_TEST_RUN_ID
                and valid_run_history_binding(scope),
                "Single-cell recovery must bind the canonical existing Test run")
        require(type(task) is tuple and task in EXPECTED_TASKS,
                "Single-cell recovery task is outside the frozen three-cell scope")
        require(type(recovery_scope) is dict
                and recovery_scope.get("recovery_id") == "recovery_001"
                and recovery_scope.get("test_run_id") == NEW_TEST_RUN_ID
                and recovery_scope.get("selection_manifest_sha256")
                    == scope.get("selection_manifest_sha256"),
                "Single-cell recovery scope does not match the frozen run")
        expected_recovery_approval = (root / "ml/models/final_test_runs" / NEW_TEST_RUN_ID
                                      / "recovery_001" / "recovery_approval.json")
        require(Path(recovery_approval_path).resolve(strict=True)
                == expected_recovery_approval.resolve(strict=True),
                "Single-cell recovery approval path is not the canonical run evidence")
        require(recovery_approval_path.is_file() and not recovery_approval_path.is_symlink(),
                "Existing recovery approval is missing or unsafe")
        recovery_raw = recovery_approval_path.read_bytes()
        recovery_sha = hashlib.sha256(recovery_raw).hexdigest()
        recovery_evidence = json.loads(recovery_raw)
        require(recovery_evidence.get("schema_name")
                    == "tlcn.local_materialized_test_recovery_approval"
                and recovery_evidence.get("status") == "APPROVED_FOR_SINGLE_RECOVERY_PROCESS"
                and recovery_evidence.get("recovery_scope") == recovery_scope
                and recovery_evidence.get("recovery_scope_sha256") == digest(recovery_scope)
                and recovery_evidence.get("original_approval_sha256")
                    == recovery_scope.get("original_approval_sha256"),
                "Existing recovery approval is invalid for this cell")
        original_path = root / approval_evidence_path(NEW_TEST_RUN_ID)
        require(original_path.is_file() and not original_path.is_symlink(),
                "Original Test approval evidence is missing or unsafe")
        original_raw = original_path.read_bytes()
        original_sha = hashlib.sha256(original_raw).hexdigest()
        require(original_sha == recovery_scope.get("original_approval_sha256"),
                "Original Test approval changed")
        original = json.loads(original_raw)
        validate_local_approval_evidence(original, scope, operator=getpass.getuser())

        expected_parent = root / "ml/models/final_test_runs" / NEW_TEST_RUN_ID / "recovery_001" / "cells" / task[3]
        attempt_dir = Path(attempt_dir)
        require(attempt_dir.parent.resolve(strict=False) == expected_parent.resolve(strict=False)
                and attempt_dir.name.startswith("attempt_")
                and not os.path.lexists(attempt_dir),
                "Single-cell recovery attempt namespace is unsafe or already used")
        cell_scope = {
            "schema_name": "tlcn.materialized_test_recovery_cell_scope",
            "test_run_id": NEW_TEST_RUN_ID, "recovery_id": "recovery_001",
            "task_id": task[3], "algorithm": task[0], "feature_set": task[1],
            "horizon": task[2], "attempt_id": attempt_dir.name,
            "selection_manifest_sha256": scope["selection_manifest_sha256"],
            "training_checkpoint_sha256": scope["training_checkpoint_sha256"],
            "training_plan_sha256": scope["training_plan_sha256"],
            "recovery_scope_sha256": digest(recovery_scope),
            "canonical_test_split_manifest_file_sha256":
                recovery_scope["canonical_test_split_manifest_file_sha256"],
            "content_sha256": recovery_scope["content_sha256_by_horizon"][str(task[2])],
            "membership_sha256": recovery_scope["membership_sha256_by_horizon"][str(task[2])],
        }
        _require_interactive_console()
        reader = reader or sys.__stdin__.readline
        writer = writer or (lambda value: (sys.__stdout__.write(value), sys.__stdout__.flush()))
        writer("Review the exact single-cell recovery scope; prior cell evidence is preserved:\n")
        writer(json.dumps(cell_scope, ensure_ascii=True, sort_keys=True, indent=2) + "\n")
        phrase1, phrase2 = recovery_cell_confirmation_phrases(
            NEW_TEST_RUN_ID, task[3], cell_scope["canonical_test_split_manifest_file_sha256"])
        writer("Type exactly " + phrase1 + ": ")
        require(reader().rstrip("\r\n") == phrase1,
                "Operator did not confirm this Test recovery invocation")
        writer("Type exactly " + phrase2 + ": ")
        require(reader().rstrip("\r\n") == phrase2,
                "Operator did not confirm this exact model and dataset")
        require(hashlib.sha256(original_path.read_bytes()).hexdigest() == original_sha
                and hashlib.sha256(recovery_approval_path.read_bytes()).hexdigest()
                    == recovery_sha,
                "Existing approval evidence changed during confirmation")
        attempt_dir.parent.mkdir(parents=True, exist_ok=True)
        attempt_dir.mkdir(exist_ok=False)
        evidence = {
            "schema_name": "tlcn.local_materialized_test_recovery_cell_approval",
            "schema_version": 1, "status": "APPROVED_FOR_SINGLE_CELL_ATTEMPT",
            "cell_scope": cell_scope, "cell_scope_sha256": digest(cell_scope),
            "original_approval_sha256": original_sha,
            "recovery_approval_sha256": recovery_sha,
            "operator": getpass.getuser(), "pid": os.getpid(),
            "session_nonce": uuid.uuid4().hex,
            "confirmed_at": datetime.now(timezone.utc).isoformat(),
            "confirmations": [phrase1, phrase2],
            "evidence_kind": "LOCAL_INTERACTIVE_SINGLE_CELL_RECOVERY_NOT_DIGITAL_SIGNATURE",
        }
        evidence_path = attempt_dir / "cell_approval.json"
        raw = canonical_json(evidence).encode("utf-8")
        fd = os.open(evidence_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_BINARY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        instance = object.__new__(cls)
        instance._token = _SESSION_TOKEN; instance._root = root
        instance._scope = scope; instance._scope_sha256 = digest(scope)
        instance._evidence_path = original_path; instance._evidence_sha256 = original_sha
        instance._pid = os.getpid(); instance._nonce = original["session_nonce"]
        instance._operator = original["operator"]
        instance._resumed = True; instance._closed = False
        instance._recovery_evidence_path = recovery_approval_path
        instance._recovery_evidence_sha256 = recovery_sha
        instance._recovery_scope_sha256 = digest(recovery_scope)
        instance._recovery_nonce = recovery_evidence["session_nonce"]
        instance._cell_evidence_path = evidence_path
        instance._cell_evidence_sha256 = hashlib.sha256(raw).hexdigest()
        instance._cell_scope_sha256 = digest(cell_scope)
        instance._cell_nonce = evidence["session_nonce"]
        return instance

    def grant(self, *, run_id: str, selection_sha256: str,
              source_scope_sha256: str) -> _TestAccessGrant:
        require(self._token is _SESSION_TOKEN and self._pid == os.getpid()
                and not self._closed and self._root == _canonical_project_root(),
                "Unowned/restarted local Test approval session")
        require(run_id == self._scope["test_run_id"]
                and run_id in SUPPORTED_TEST_RUN_IDS
                and selection_sha256 == self._scope["selection_manifest_sha256"]
                and _is_sha256(source_scope_sha256)
                and source_scope_sha256 == self._scope_sha256
                and self._scope["source_root"] == TEST_SOURCE_ROOT.as_posix(),
                "Local Test approval scope mismatch")
        raw = self._evidence_path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == self._evidence_sha256,
                "Local Test approval evidence changed")
        evidence = json.loads(raw)
        validate_local_approval_evidence(evidence, self._scope, operator=self._operator)
        require(evidence.get("scope_sha256") == self._scope_sha256
                and evidence.get("session_nonce") == self._nonce
                and (self._resumed or evidence.get("pid") == self._pid),
                "Local Test approval evidence binding mismatch")
        recovery_path = getattr(self, "_recovery_evidence_path", None)
        if recovery_path is not None:
            require(recovery_path.is_file() and not recovery_path.is_symlink(),
                    "Materialized Test recovery evidence is missing/unsafe")
            recovery_raw = recovery_path.read_bytes()
            require(hashlib.sha256(recovery_raw).hexdigest()
                    == self._recovery_evidence_sha256,
                    "Materialized Test recovery evidence changed")
            recovery = json.loads(recovery_raw)
            require(recovery.get("schema_name") == "tlcn.local_materialized_test_recovery_approval"
                    and recovery.get("status") == "APPROVED_FOR_SINGLE_RECOVERY_PROCESS"
                    and recovery.get("recovery_scope_sha256") == self._recovery_scope_sha256
                    and recovery.get("operator") == self._operator
                    and recovery.get("session_nonce") == self._recovery_nonce
                    and recovery.get("original_approval_sha256") == self._evidence_sha256,
                    "Materialized Test recovery approval binding mismatch")
        cell_path = getattr(self, "_cell_evidence_path", None)
        if cell_path is not None:
            require(cell_path.is_file() and not cell_path.is_symlink(),
                    "Single-cell recovery approval is missing/unsafe")
            cell_raw = cell_path.read_bytes()
            require(hashlib.sha256(cell_raw).hexdigest() == self._cell_evidence_sha256,
                    "Single-cell recovery approval changed")
            cell = json.loads(cell_raw)
            cell_scope = cell.get("cell_scope")
            require(cell.get("schema_name")
                        == "tlcn.local_materialized_test_recovery_cell_approval"
                    and cell.get("status") == "APPROVED_FOR_SINGLE_CELL_ATTEMPT"
                    and cell.get("cell_scope_sha256") == self._cell_scope_sha256
                    and type(cell_scope) is dict
                    and cell_scope.get("test_run_id") == run_id
                    and cell_scope.get("selection_manifest_sha256") == selection_sha256
                    and cell.get("operator") == self._operator
                    and cell.get("session_nonce") == self._cell_nonce
                    and cell.get("original_approval_sha256") == self._evidence_sha256
                    and cell.get("recovery_approval_sha256")
                        == self._recovery_evidence_sha256,
                    "Single-cell recovery approval binding mismatch")
        return _TestAccessGrant(run_id, selection_sha256, source_scope_sha256,
                                self._pid, _GRANT_TOKEN)


def validate_local_approval_evidence(evidence: Any, scope: dict, *, operator: str) -> dict:
    """Validate the preserved local approval document against current frozen scope."""
    require(type(evidence) is dict
            and evidence.get("schema_name") == "tlcn.local_test_access_approval"
            and evidence.get("schema_version") == 1
            and evidence.get("status") == "APPROVED_FOR_SINGLE_PROCESS_EXECUTION"
            and evidence.get("evidence_kind") == "LOCAL_INTERACTIVE_CONFIRMATION_NOT_DIGITAL_SIGNATURE"
            and evidence.get("scope") == scope
            and evidence.get("scope_sha256") == digest(scope)
            and evidence.get("confirmations") == (
                [approval_phrase_1(scope["test_run_id"]), APPROVAL_PHRASE_2]
                + ([new_run_phrase(scope["test_run_id"])]
                   if scope["test_run_id"] == NEW_TEST_RUN_ID else []))
            and evidence.get("operator") == operator
            and type(evidence.get("pid")) is int and evidence["pid"] > 0
            and type(evidence.get("session_nonce")) is str
            and len(evidence["session_nonce"]) == 32
            and type(evidence.get("confirmed_at")) is str,
            "Existing local Test approval does not match this frozen scope/operator")
    return evidence


def _require_interactive_console():
    require(os.name == "nt" and sys.stdin is sys.__stdin__ and sys.stdout is sys.__stdout__
            and sys.stdin.isatty() and sys.stdout.isatty(),
            "Actual interactive Windows Terminal required; redirected input denied")
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel.GetStdHandle.restype = wintypes.HANDLE
    kernel.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    for handle_id in (-10, -11):
        mode = wintypes.DWORD()
        require(kernel.GetConsoleMode(kernel.GetStdHandle(handle_id & 0xffffffff),
                                      ctypes.byref(mode)),
                "Real Windows console handles required; no pipe/mock approval")
    _token: object


def authorize_test_access(*, project_root: Path, approval_provider=None,
                          operator_session: LocalTestApprovalSession | None = None,
                          source_scope_sha256: str | None = None) -> _TestAccessGrant:
    """Authorize only this process after an exact local-console approval.

    A JSON approval alone is never authority. The session capability is minted
    only by the interactive CLI and is bound to this process and project root.
    """
    require(approval_provider is None,
            "TEST_ACCESS_PROVIDER_INTEGRATION_NOT_IMPLEMENTED; external providers are not configured in the local single-operator flow")
    require(type(operator_session) is LocalTestApprovalSession,
            "TRUSTED_TEST_APPROVAL_PROVIDER_NOT_PROVISIONED; local interactive session required")
    require(Path(project_root).resolve(strict=True) == operator_session._root,
            "Wrong project root for local Test approval")
    require(_is_sha256(source_scope_sha256),
            "Test source namespace scope must be bound before source I/O")
    return operator_session.grant(run_id=operator_session._scope["test_run_id"],
                                  selection_sha256=SELECTION_PAYLOAD_SHA256,
                                  source_scope_sha256=source_scope_sha256)


def require_test_access_grant(grant: Any, *, run_id: str,
                              selection_sha256: str, source_roster_sha256: str) -> None:
    require(type(grant) is _TestAccessGrant and grant._token is _GRANT_TOKEN,
            "A verified Test access grant is required before source I/O")
    require(grant.run_id == run_id and run_id in SUPPORTED_TEST_RUN_IDS
            and grant.selection_sha256 == selection_sha256 == SELECTION_PAYLOAD_SHA256
            and grant.source_scope_sha256 == source_roster_sha256
            and grant.pid == os.getpid(),
            "Test access grant scope mismatch")


def canonical_contract_sha256(envelope: dict) -> str:
    """Recompute a contract envelope checksum without writing any artifact."""
    require(type(envelope) is dict and type(envelope.get("payload")) is dict,
            "Invalid Test contract envelope")
    require(envelope.get("sha256") == digest(envelope["payload"]),
            "Test contract checksum mismatch")
    validate_contract_payload(envelope["payload"])
    return envelope["sha256"]

