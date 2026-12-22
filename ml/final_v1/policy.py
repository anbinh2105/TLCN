"""Policy Final-only V1; chỉ phê duyệt thiết kế/planner, không cấp quyền fitting.

Module không đọc config, dữ liệu, checkpoint hoặc Docker. Các SHA dưới đây là
references lịch sử đã được người dùng chốt, không phải checksum mới của CV.
"""
from dataclasses import dataclass
import hashlib
import json


EXPERIMENT = "ml_v1_tide_2021_2025"
LOCATION = "CAN_THO_URBAN_CENTER"
POLICY_ID = "final_only_train_purge_v1"
APPROVAL_REFERENCE = "TLCN ML V1 STEP 9F.7c user approval"
APPROVAL_SCOPE = "DESIGN_POLICY_PURE_PLANNER_SYNTHETIC_TESTS_ONLY"

# Chỉ hai điều khoản Final được thay thế; không sửa YAML lịch sử.
SUPERSESSIONS = (
    ("final_training.estimator_fit", "full_train_2021_2023",
     "authenticated_train_2021_2023_after_approved_final_boundary_purge"),
    ("final_training.preprocessing", "existing_official_v2_correct_feature_set_horizon",
     "new_final_only_states_fit_on_exact_effective_train_cohort"),
)

HISTORICAL_ITEMS = (
    ("cv_run_id", "tabular_cv_v1"),
    ("cv_checkpoint_sha256", "1e2f6699019036f3ba5f587465855e9605a318ab0d2d50f52e8e21aeac583d3e"),
    ("frozen_selection_sha256", "f89a829b714ec40fab0f4c64aa6a9ba210e06cdca184e0ae07a326282da536a8"),
    ("source_identity_sha256", "ea130653dc2e38a34f5674c0880c2e9b5202859dd6a86e87c91f1edb8a9f14de"),
    ("historical_protocol_sha256", "f94bedb1eca2e6197773b3f4c274bbeec6c41332bf06a93ee9de8adc05e83115"),
    ("feature_manifest_sha256", "3796ad81aca342abf03d7912d7b4a3bdb027f4283e92567a0e976f2b6ca3bbb2"),
    ("split_manifest_sha256", "9ea34b2fdc6b32437585859c81ad6db5bbd6df6dab5381f5e65c213508d32cf0"),
    ("image_id", "sha256:e58aa0a0ffe771fb8d6d0e030ec2bffc4a9033b1a82f2c54cc6b96a5aedacecc"),
)


class ContractError(ValueError):
    """Fail-closed: dữ liệu/identity không đáp ứng contract đã khai báo."""


def canonical_json(value):
    """UTF-8 khi encode, không newline, không timestamp hoặc làm tròn số."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FinalBoundaryPolicy:
    policy_id: str = POLICY_ID
    policy_version: int = 1
    approval_reference: str = APPROVAL_REFERENCE
    approval_scope: str = APPROVAL_SCOPE
    supersessions: tuple = SUPERSESSIONS
    materialization_authorized: bool = False
    preprocessing_fit_authorized: bool = False
    training_authorized: bool = False
    evaluation_authorized: bool = False

    def validate(self):
        if type(self) is not FinalBoundaryPolicy or self != FinalBoundaryPolicy():
            raise ContractError("Policy/version/approval scope mismatch; execution is not authorized")
        if type(self.policy_version) is not int or any(type(x) is not bool for x in (
                self.materialization_authorized, self.preprocessing_fit_authorized,
                self.training_authorized, self.evaluation_authorized)):
            raise ContractError("Policy field types must match V1 exactly")

    def payload(self):
        self.validate()
        return dict(
            schema_name="tlcn.final_boundary_policy", schema_version=1,
            policy_id=self.policy_id, policy_version=self.policy_version,
            experiment_id=EXPERIMENT, scope="FINAL_TRAINING_V1_ONLY",
            location_scope=[LOCATION], horizons=[1, 3, 6],
            original_train_interval=["2021-01-01T00:00:00", "2024-01-01T00:00:00"],
            validation_interval=["2024-01-01T00:00:00", "2025-01-01T00:00:00"],
            cutoff="actual_min_authenticated_validation_feature_cutoff_time",
            retained="original_train.target_time <= cutoff",
            excluded="original_train.target_time > cutoff",
            boundary="max(retained.target_time) <= cutoff",
            validation="unchanged_complete_target_valid_cohort",
            clock="published_business_wall_clock_Asia/Ho_Chi_Minh_naive",
            preprocessing="FINAL_ONLY_REFIT_REQUIRED_NO_V2_FALLBACK",
            supersessions=[dict(path=x, historical=y, final_only=z)
                           for x, y, z in self.supersessions],
            approval=dict(reference=self.approval_reference, scope=self.approval_scope,
                          materialization=False, preprocessing_fit=False,
                          training=False, evaluation=False),
            historical_cv="unchanged", test_2025="LOCKED",
        )

    @property
    def sha256(self):
        return digest(self.payload())
