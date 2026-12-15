"""Operational Step 5B manifest contracts; no dataset scans or analysis output."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))
import build_features as builder
import common


class FeatureManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((ROOT / "ml/config/experiment.yaml").read_text(encoding="utf-8-sig"))
        cls.manifest = yaml.safe_load((ROOT / "ml/reports/feature_selection/selected_features.yaml").read_text(encoding="utf-8-sig"))
        cls.sets = cls.manifest["feature_sets"]
        cls.definitions, cls.candidates, _ = builder._make_feature_metadata()
        cls.provenance = cls.manifest["provenance"]
        cls.proposal = json.loads((ROOT / cls.provenance["proposal_path"]).read_text(encoding="utf-8"))

    def test_single_experiment_and_exact_set_contract(self):
        self.assertEqual(self.manifest["artifact_version"], 2)
        self.assertEqual(self.manifest["experiment_id"], self.config["experiment_id"])
        self.assertEqual(self.manifest["status"], "confirmed_for_ml_v1_comparison")
        self.assertEqual(set(self.sets), {"minimal", "core", "extended"})
        self.assertEqual({k: len(v["columns"]) for k, v in self.sets.items()},
                         {"minimal": 9, "core": 19, "extended": 26})

    def test_approved_proposal_membership_becomes_canonical_order(self):
        for name, entry in self.sets.items():
            self.assertEqual(entry["columns"], self.proposal["proposal"]["sets"][name])
            self.assertEqual(entry["count"], len(entry["columns"]))
            self.assertEqual(entry["count"], len(set(entry["columns"])))
        self.assertEqual(self.manifest["feature_order"]["authoritative_field"], "feature_sets.<set>.columns")
        self.assertTrue(self.manifest["shared_across_horizons"])
        self.assertEqual(self.manifest["horizons_hours"], [1, 3, 6])

    def test_strict_nesting_and_ordered_parent_prefix(self):
        for parent, child in [("minimal", "core"), ("core", "extended")]:
            a, b = self.sets[parent]["columns"], self.sets[child]["columns"]
            self.assertLess(set(a), set(b))
            self.assertEqual(b[:len(a)], a)
            self.assertEqual(self.sets[child]["inherits"], parent)

    def test_real_candidates_only_using_schema_metadata_not_records(self):
        schema_path = ROOT / self.provenance["candidate_schema_path"]
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(len(self.candidates), 223)
        # Builder enumeration order is not the selected model input order.
        self.assertEqual(len(schema["candidate_columns"]), len(self.candidates))
        self.assertEqual(set(schema["candidate_columns"]), set(self.candidates))
        for part in schema_path.parent.glob("*.parquet"):
            # Footer/schema access only; never read Train/Validation records.
            names = set(pq.ParquetFile(part).schema_arrow.names)
            self.assertTrue(set(self.candidates) <= names)
        for entry in self.sets.values():
            self.assertTrue(set(entry["columns"]) <= set(self.candidates))
            self.assertFalse(set(entry["columns"]) & common.FORBIDDEN_PREDICTORS)
            self.assertTrue(all("provenance" not in n and "source_date" not in n for n in entry["columns"]))

    def test_groups_and_observation_cutoff(self):
        groups = lambda names: {self.definitions[n]["group"] for n in names}
        minimal, core, extended = (self.sets[n]["columns"] for n in ["minimal", "core", "extended"])
        self.assertEqual(groups(minimal), {"water_level", "time"})
        self.assertTrue({"rainfall", "discharge", "weather", "tide"} <= groups(core))
        self.assertEqual(groups(set(extended)-set(core)), {"water_level", "tide"})
        for name in extended:
            definition = self.definitions[name]
            offset = definition["latest_source_offset_hours"]
            self.assertTrue(definition["known_at_origin"] if offset is None else offset <= -1)

    def test_train_only_definition_scope_and_split_contract(self):
        scope = self.manifest["selection_scope"]
        self.assertEqual(scope["target_years"], [2021, 2022, 2023])
        self.assertEqual(scope["assignment_column"], "target_time")
        self.assertEqual(scope["business_timezone"], "Asia/Ho_Chi_Minh")
        self.assertFalse(scope["validation_used"] or scope["test_used"])
        self.assertFalse(self.proposal["validation_used"] or self.proposal["test_used"])
        experiment = self.config["experiments"][self.manifest["experiment_id"]]
        self.assertEqual(experiment["train_target_years"], [2021, 2022, 2023])
        self.assertEqual(experiment["validation_target_years"], [2024])
        self.assertEqual(experiment["test_target_years"], [2025])

    def test_config_points_to_canonical_manifest_without_enabling_pipeline(self):
        features = self.config["features"]
        self.assertEqual(features["manifest"], "ml/reports/feature_selection/selected_features.yaml")
        self.assertEqual(features["final_manifest_status"], self.manifest["status"])
        for name, entry in self.sets.items():
            self.assertEqual(features["sets"][name]["count"], entry["count"])
            self.assertEqual(features["sets"][name]["manifest_key"], name)
            self.assertEqual(features["sets"][name]["status"], "confirmed")
        self.assertIs(self.config["migration"]["execution_ready"], False)
        self.assertIs(self.manifest["execution"]["pipeline_ready"], False)
        self.assertEqual(set(self.config["experiments"]), {self.manifest["experiment_id"]})

    def test_provenance_and_legacy_bytes_are_verifiable(self):
        for prefix in ["proposal", "candidate_schema", "legacy_manifest"]:
            data = (ROOT / self.provenance[prefix+"_path"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), self.provenance[prefix+"_sha256"])
        self.assertEqual(self.config["features"]["legacy_manifest"], self.provenance["legacy_manifest_path"])
        legacy = yaml.safe_load((ROOT / self.provenance["legacy_manifest_path"]).read_text(encoding="utf-8-sig"))
        self.assertNotEqual(legacy.get("experiment_id"), self.manifest["experiment_id"])

    def test_confirming_features_does_not_unlock_test(self):
        self.assertFalse((ROOT / "ml/config/test_lock.json").exists())
        with self.assertRaises(PermissionError):
            common.require_split_access("test", purpose="evaluation", project_root=ROOT)
        self.assertEqual(self.manifest["feature_order"]["lstm_tensor_mapping"], "pending_sequence_static_input_contract")
        self.assertTrue(self.config["evaluation"]["test_access"]["evaluation_requires_verified_lock"])


if __name__ == "__main__":
    unittest.main()
