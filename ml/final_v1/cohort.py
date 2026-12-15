"""Final cohort contract và pure metadata planner; không có file/training APIs.

Trust boundary: caller phải xác thực source files và expected identities trước.
Planner chỉ kiểm tra consistency với evidence truyền vào; SHA do caller đưa vào
không tự chứng minh đã đọc/authenticate một file. Output luôn là PLAN_ONLY.
"""
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import PurePosixPath
import re

from .policy import (ContractError, EXPERIMENT, HISTORICAL_ITEMS, LOCATION,
                     FinalBoundaryPolicy, digest, canonical_json)


ORIGINAL = "ORIGINAL_PUBLISHED_SPLIT"
PLAN_ONLY = "PLAN_ONLY"
UNASSIGNED = "UNASSIGNED"
CANONICAL_VERSION = "python_json_hourly_wall_clock_v1"


def require(condition, message):
    if not condition:
        raise ContractError(message)


def sha_value(value, field):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            f"Missing/invalid SHA-256: {field}")


def wall_time(value):
    """Không gán timezone, convert hoặc cắt phần lẻ; V1 chỉ nhận giờ tròn."""
    if type(value) is str:
        require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}", value)
                is not None, "Malformed timestamp; require YYYY-MM-DDTHH:MM:SS without timezone")
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ContractError("Malformed timestamp") from exc
    require(type(value) is datetime, "Null/unsupported timestamp")
    require(value.tzinfo is None, "Timezone-aware timestamp is prohibited")
    require(value.minute == value.second == value.microsecond == 0,
            "Timestamp must be an exact hourly wall-clock value; no rounding")
    return value


def timestamp(value):
    return wall_time(value).isoformat(timespec="seconds")


@dataclass(frozen=True)
class ClockContract:
    business_timezone: str
    representation: str
    frequency_hours: int

    def payload(self):
        return dict(business_timezone=self.business_timezone,
                    representation=self.representation, frequency_hours=self.frequency_hours)


CLOCK_V1 = ClockContract("Asia/Ho_Chi_Minh", "published_business_wall_clock_naive", 1)


@dataclass(frozen=True)
class HistoricalReferences:
    items: tuple

    def validate(self):
        require(type(self.items) is tuple and self.items == HISTORICAL_ITEMS,
                "Historical/source manifest/frozen selection identity mismatch")

    def payload(self):
        self.validate()
        return dict(self.items)


@dataclass(frozen=True)
class FileIdentity:
    path: str
    sha256: str

    def validate(self):
        require(type(self.path) is str and self.path != "", "Missing source-file path")
        p = PurePosixPath(self.path)
        require(not p.is_absolute() and ".." not in p.parts and "\\" not in self.path
                and p.as_posix() == self.path, "Source-file path must be canonical relative POSIX")
        sha_value(self.sha256, "source-file identity")

    def payload(self):
        self.validate()
        return dict(path=self.path, sha256=self.sha256)


@dataclass(frozen=True)
class BoundaryRow:
    location_id: str
    forecast_origin: datetime | str
    horizon_hours: int
    target_time: datetime | str
    feature_cutoff_time: datetime | str
    target_is_valid: bool
    target_usable: bool
    split: str
    experiment_id: str

    def payload(self):
        return dict(location_id=self.location_id, forecast_origin=timestamp(self.forecast_origin),
                    horizon_hours=self.horizon_hours, target_time=timestamp(self.target_time),
                    feature_cutoff_time=timestamp(self.feature_cutoff_time),
                    target_is_valid=self.target_is_valid, target_usable=self.target_usable,
                    split=self.split, experiment_id=self.experiment_id)


def ordered_rows(rows):
    require(type(rows) in (tuple, list), "Rows must be an explicit in-memory tuple/list")
    require(all(type(x) is BoundaryRow for x in rows), "Only BoundaryRow metadata is accepted")
    for x in rows:
        require(type(x.location_id) is str and bool(x.location_id), "Null/invalid location key")
        require(type(x.horizon_hours) is int and x.horizon_hours > 0, "Invalid row horizon type")
        require(type(x.split) is str and type(x.experiment_id) is str, "Missing split/experiment identity")
    normalized = [replace(x, forecast_origin=wall_time(x.forecast_origin),
                          target_time=wall_time(x.target_time),
                          feature_cutoff_time=wall_time(x.feature_cutoff_time)) for x in rows]
    return tuple(sorted(normalized, key=lambda x: (x.location_id, x.forecast_origin, x.horizon_hours)))


def membership_digest(rows):
    return digest(dict(schema_name="tlcn.final_membership", schema_version=1,
                       canonicalization=CANONICAL_VERSION,
                       rows=[x.payload() for x in ordered_rows(rows)]))


@dataclass(frozen=True)
class SourceCohortIdentity:
    split: str
    horizon: int
    expected_rows: int
    membership_sha256: str
    source_manifest_sha256: str
    source_files: tuple
    source_binding_sha256: str
    kind: str = ORIGINAL

    def binding_payload(self):
        return dict(schema_name="tlcn.original_cohort_source_binding", schema_version=1,
                    split=self.split, horizon=self.horizon, expected_rows=self.expected_rows,
                    membership_sha256=self.membership_sha256,
                    source_manifest_sha256=self.source_manifest_sha256,
                    source_files=[x.payload() for x in sorted(self.source_files, key=lambda x: x.path)],
                    kind=self.kind)

    def validate(self, split, horizon):
        require(type(self) is SourceCohortIdentity and self.kind == ORIGINAL,
                "Input must be original published membership, never an already-purged cohort")
        require(self.split == split and type(self.horizon) is int and self.horizon == horizon,
                "Source split/horizon identity mismatch")
        require(type(self.expected_rows) is int and self.expected_rows > 0,
                "Original expected count must be positive")
        sha_value(self.membership_sha256, "original membership evidence")
        require(self.source_manifest_sha256 == dict(HISTORICAL_ITEMS)["split_manifest_sha256"],
                "Source manifest mismatch")
        require(type(self.source_files) is tuple and len(self.source_files) > 0,
                "Missing original source-file evidence")
        require(all(type(x) is FileIdentity for x in self.source_files), "Invalid source-file evidence")
        prefix = f"ml/data/splits/{EXPERIMENT}/{split}/horizon_{horizon}h/"
        for f in self.source_files:
            f.validate()
            require(f.path.startswith(prefix) and PurePosixPath(f.path).parent.as_posix() == prefix[:-1]
                    and f.path.endswith(".parquet"), "Source file outside approved Train/Validation dataset")
        require(len({x.path for x in self.source_files}) == len(self.source_files), "Duplicate source file")
        sha_value(self.source_binding_sha256, "original content/source binding")
        require(self.source_binding_sha256 == digest(self.binding_payload()), "Original source binding mismatch")

    def payload(self):
        return {**self.binding_payload(), "source_binding_sha256": self.source_binding_sha256}


@dataclass(frozen=True)
class CohortMetadata:
    identity: SourceCohortIdentity
    rows: tuple | list
    clock: ClockContract | None
    stage: str = ORIGINAL


@dataclass(frozen=True)
class FinalCohortContract:
    experiment_id: str
    final_run_id: str
    horizon: int
    location_scope: tuple
    historical: HistoricalReferences
    policy_id: str
    policy_version: int
    policy_sha256: str
    approval_reference: str
    clock: ClockContract | None
    train: SourceCohortIdentity
    validation: SourceCohortIdentity
    final_implementation_files: tuple
    final_implementation_sha256: str
    schema_name: str = "tlcn.final_cohort_contract"
    schema_version: int = 1

    def implementation_payload(self):
        return dict(schema_name="tlcn.final_implementation", schema_version=1,
                    files=[x.payload() for x in sorted(self.final_implementation_files, key=lambda x: x.path)])

    def validate(self, policy):
        require(type(policy) is FinalBoundaryPolicy, "Final-only policy is required")
        policy.validate()
        require(type(self) is FinalCohortContract and self.schema_name == "tlcn.final_cohort_contract"
                and type(self.schema_version) is int and self.schema_version == 1, "Final contract schema mismatch")
        require(self.experiment_id == EXPERIMENT, "Experiment mismatch")
        require(type(self.final_run_id) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", self.final_run_id)
                and self.final_run_id != "tabular_cv_v1", "Explicit new Final run ID or UNASSIGNED placeholder required")
        require(type(self.horizon) is int and self.horizon in (1, 3, 6), "Unsupported horizon")
        require(type(self.location_scope) is tuple and self.location_scope == (LOCATION,),
                "V1 requires exactly one approved location; no per-location fallback")
        require(type(self.historical) is HistoricalReferences, "Historical references are required")
        self.historical.validate()
        require((self.policy_id, self.policy_version, self.policy_sha256, self.approval_reference)
                == (policy.policy_id, policy.policy_version, policy.sha256, policy.approval_reference)
                and type(self.policy_version) is int, "Policy/version/digest/approval mismatch")
        require(type(self.clock) is ClockContract and self.clock == CLOCK_V1
                and type(self.clock.frequency_hours) is int, "Explicit published naive clock contract required")
        require(type(self.train) is SourceCohortIdentity and type(self.validation) is SourceCohortIdentity,
                "Original Train/Validation evidence required")
        self.train.validate("train", self.horizon)
        self.validation.validate("validation", self.horizon)
        require(type(self.final_implementation_files) is tuple and len(self.final_implementation_files) > 0,
                "Final implementation roster is required")
        for f in self.final_implementation_files:
            require(type(f) is FileIdentity, "Invalid Final implementation file")
            f.validate()
            require(f.path.startswith("ml/final_v1/") and f.path.endswith(".py"),
                    "Final implementation must have a separate namespace")
        require(len({x.path for x in self.final_implementation_files}) == len(self.final_implementation_files),
                "Duplicate Final implementation file")
        sha_value(self.final_implementation_sha256, "Final implementation")
        require(self.final_implementation_sha256 == digest(self.implementation_payload()),
                "Final implementation identity mismatch")

    def payload(self):
        return dict(schema_name=self.schema_name, schema_version=self.schema_version,
                    experiment_id=self.experiment_id, final_run_id=self.final_run_id,
                    horizon=self.horizon, location_scope=list(self.location_scope),
                    historical=self.historical.payload(), policy_id=self.policy_id,
                    policy_version=self.policy_version, policy_sha256=self.policy_sha256,
                    approval_reference=self.approval_reference, clock=self.clock.payload(),
                    train=self.train.payload(), validation=self.validation.payload(),
                    final_implementation=self.implementation_payload(),
                    final_implementation_sha256=self.final_implementation_sha256)


def validate_metadata(metadata, expected, contract):
    require(type(metadata) is CohortMetadata and metadata.stage == ORIGINAL,
            "Already-purged/non-original input is prohibited; never re-purge")
    require(type(metadata.identity) is SourceCohortIdentity,
            "Original membership/source evidence differs from contract")
    # File roster là một tập có thứ tự canonical, không phụ thuộc input order.
    metadata.identity.validate(expected.split, contract.horizon)
    require(metadata.identity.payload() == expected.payload(),
            "Original membership/source evidence differs from contract")
    require(type(metadata.clock) is ClockContract and metadata.clock == contract.clock,
            "Missing or inconsistent published clock contract")
    rows = ordered_rows(metadata.rows)
    require(bool(rows), "Train/Validation cannot be empty")
    keys, targets = set(), set()
    start = datetime(2021, 1, 1) if expected.split == "train" else datetime(2024, 1, 1)
    end = datetime(2024, 1, 1) if expected.split == "train" else datetime(2025, 1, 1)
    for x in rows:
        require(type(x.location_id) is str and x.location_id == LOCATION, "Wrong/multiple location is prohibited")
        require(x.experiment_id == EXPERIMENT and x.split == expected.split,
                "Train/Validation split or experiment membership mismatch; Test is prohibited")
        require(type(x.horizon_hours) is int and x.horizon_hours == contract.horizon, "Row horizon mismatch")
        require(type(x.target_is_valid) is bool and type(x.target_usable) is bool
                and x.target_is_valid and x.target_usable, "Target-valid/usable flags must both be true booleans")
        require(start <= x.target_time < end, "Target timestamp outside approved split interval")
        require(x.target_time - x.forecast_origin == timedelta(hours=contract.horizon)
                and x.forecast_origin - x.feature_cutoff_time == timedelta(hours=1), "Temporal alignment mismatch")
        key = (x.location_id, x.forecast_origin, x.horizon_hours)
        target = (x.location_id, x.target_time, x.horizon_hours)
        require(key not in keys and target not in targets, "Duplicate sample/target keys")
        keys.add(key); targets.add(target)
    require(len(rows) == expected.expected_rows, "Original row count mismatch; missing/already-purged input")
    require(membership_digest(rows) == expected.membership_sha256, "Tampered original membership")
    return rows


@dataclass(frozen=True)
class FinalCohortPlan:
    contract: FinalCohortContract
    policy: FinalBoundaryPolicy
    retained_membership: tuple
    excluded_membership: tuple
    validation_membership: tuple
    original_train_count: int
    retained_count: int
    excluded_count: int
    validation_count: int
    original_membership_sha256: str
    retained_membership_sha256: str
    excluded_membership_sha256: str
    validation_membership_sha256: str
    earliest_validation_cutoff: datetime
    original_latest_train_target: datetime
    effective_latest_train_target: datetime
    plan_sha256: str
    status: str = PLAN_ONLY
    effective_content_status: str = "NOT_MATERIALIZED"
    effective_content_sha256: None = None
    preprocessing: str = "FINAL_ONLY_REFIT_REQUIRED_NO_V2_FALLBACK"

    def payload(self, *, include_checksum=True):
        # Trả dict mới; thay dict này không thể thay immutable plan.
        value = dict(schema_name="tlcn.final_cohort_plan", schema_version=1,
                     status=self.status, contract=self.contract.payload(), policy=self.policy.payload(),
                     counts=dict(original_train=self.original_train_count, retained=self.retained_count,
                                 excluded=self.excluded_count, validation=self.validation_count),
                     original_membership_sha256=self.original_membership_sha256,
                     retained_membership_sha256=self.retained_membership_sha256,
                     excluded_membership_sha256=self.excluded_membership_sha256,
                     validation_membership_sha256=self.validation_membership_sha256,
                     retained_membership=[x.payload() for x in self.retained_membership],
                     excluded_membership=[x.payload() for x in self.excluded_membership],
                     validation_membership=[x.payload() for x in self.validation_membership],
                     original_source_binding_sha256=self.contract.train.source_binding_sha256,
                     validation_source_binding_sha256=self.contract.validation.source_binding_sha256,
                     effective_content_status=self.effective_content_status,
                     effective_content_sha256=self.effective_content_sha256,
                     boundary=dict(cutoff=timestamp(self.earliest_validation_cutoff),
                                   original_latest_train_target=timestamp(self.original_latest_train_target),
                                   effective_latest_train_target=timestamp(self.effective_latest_train_target),
                                   predicate="max(retained.target_time) <= cutoff", result="SATISFIED_IN_PLAN"),
                     clock=self.contract.clock.payload(), preprocessing=self.preprocessing,
                     canonicalization=CANONICAL_VERSION, checksum_algorithm="sha256",
                     source_authentication="CALLER_EVIDENCE_CONSISTENCY_ONLY_NOT_FILE_AUTHENTICATION",
                     materialized=False, approved_for_execution=False)
        if include_checksum:
            value["plan_sha256"] = self.plan_sha256
        return value

    def canonical(self):
        return canonical_json(self.payload())


def plan_cohort(contract, original_train, validation, *, policy):
    """Hàm thuần: chỉ phân hoạch metadata; không tạo dataset/state/model/receipt."""
    require(type(contract) is FinalCohortContract, "FinalCohortContract required")
    contract.validate(policy)
    train = validate_metadata(original_train, contract.train, contract)
    val = validate_metadata(validation, contract.validation, contract)
    train_keys = {(x.location_id, x.forecast_origin, x.horizon_hours) for x in train}
    val_keys = {(x.location_id, x.forecast_origin, x.horizon_hours) for x in val}
    require(not train_keys & val_keys, "Train/Validation keys overlap")
    cutoff = min(x.feature_cutoff_time for x in val)
    retained = tuple(x for x in train if x.target_time <= cutoff)
    excluded = tuple(x for x in train if x.target_time > cutoff)
    require(bool(retained), "Boundary cannot be satisfied: no retained Train rows")
    require(len(retained) + len(excluded) == len(train)
            and set(retained).isdisjoint(excluded) and set(retained) | set(excluded) == set(train),
            "Retained/excluded partition must equal original membership")
    latest = max(x.target_time for x in retained)
    require(latest <= cutoff, "Final boundary failed; no automatic repair")
    plan = FinalCohortPlan(
        contract, policy, retained, excluded, val, len(train), len(retained), len(excluded), len(val),
        membership_digest(train), membership_digest(retained), membership_digest(excluded),
        membership_digest(val), cutoff, max(x.target_time for x in train), latest, "")
    return replace(plan, plan_sha256=digest(plan.payload(include_checksum=False)))


def validate_plan(plan):
    """Kiểm tra cả checksum và semantics, kể cả khi ai đó tính lại hash sau sửa."""
    require(type(plan) is FinalCohortPlan and plan.status == PLAN_ONLY,
            "Only PLAN_ONLY is supported; no materialization/execution certification")
    require(type(plan.contract) is FinalCohortContract, "FinalCohortContract required")
    plan.contract.validate(plan.policy)
    require(plan.effective_content_status == "NOT_MATERIALIZED" and plan.effective_content_sha256 is None,
            "Effective content has not been materialized/authenticated by this planner")
    require(all(type(x) is tuple for x in (plan.retained_membership, plan.excluded_membership,
                                          plan.validation_membership)), "Plan membership must be immutable tuples")
    require(all(type(x) is int and x >= 0 for x in (plan.original_train_count, plan.retained_count,
                                                 plan.excluded_count, plan.validation_count)),
            "Plan counts must be nonnegative integers")
    sha_value(plan.plan_sha256, "Final cohort plan")
    require(plan.plan_sha256 == digest(plan.payload(include_checksum=False)), "Plan checksum mismatch")
    c = plan.contract
    rebuilt = plan_cohort(c, CohortMetadata(c.train, plan.retained_membership + plan.excluded_membership, c.clock),
                          CohortMetadata(c.validation, plan.validation_membership, c.clock), policy=plan.policy)
    require(plan == rebuilt, "Plan counts/membership/boundary/provenance mismatch")
    return None
