import ast
import re
import unittest
from pathlib import Path


DAG_PATH = Path(__file__).parents[1] / "airflow" / "dags" / "lakehouse_silver_incremental_test.py"


def load_pure_helpers():
    tree = ast.parse(DAG_PATH.read_text(encoding="utf-8"))
    helper_names = {"_validate_batch_id", "_source_counts", "_require_pilot_sources"}
    helper_nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in helper_names
    ]
    namespace = {
        "re": re,
        "BATCH_ID_PATTERN": re.compile(r"^\d{8}_\d{6}$"),
    }
    exec(compile(ast.Module(body=helper_nodes, type_ignores=[]), str(DAG_PATH), "exec"), namespace)
    return namespace


class SilverIncrementalTestDagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = DAG_PATH.read_text(encoding="utf-8")
        cls.module = load_pure_helpers()

    def test_batch_id_validation(self):
        self.assertEqual(self.module["_validate_batch_id"]("20261001_223615"), "20261001_223615")
        for value in (None, "bad", "20261001_223615_backfill"):
            with self.assertRaises(ValueError):
                self.module["_validate_batch_id"](value)

    def test_empty_manifest_and_missing_sources_fail(self):
        with self.assertRaises(ValueError):
            self.module["_source_counts"]({})
        with self.assertRaises(ValueError):
            self.module["_require_pilot_sources"]({
                "batch_id": "20261001_223615",
                "counts": {"weather": 1, "water_level": 0},
            })
        with self.assertRaises(ValueError):
            self.module["_require_pilot_sources"]({
                "batch_id": "20261001_223615",
                "counts": {"weather": 0, "water_level": 1},
            })

    def test_both_sources_are_required_and_accepted(self):
        result = self.module["_require_pilot_sources"]({
            "batch_id": "20261001_223615",
            "counts": {"weather": 1, "water_level": 2},
        })
        self.assertEqual(result["status"], "SOURCES_VALIDATED")
        self.assertEqual(result["counts"], {"weather": 1, "water_level": 2})

    def test_dag_contract_and_lazy_safety(self):
        tree = ast.parse(self.source)
        top_level_imports = [
            node
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        imported_names = ast.unparse(top_level_imports)
        self.assertNotIn("ingestion.batch", imported_names)
        self.assertNotIn("transformation.silver", imported_names)
        self.assertNotIn("SparkSubmitOperator", self.source)
        self.assertNotIn("spark-submit", self.source)
        self.assertNotIn("MERGE", self.source)
        self.assertNotIn("subprocess", self.source)
        self.assertIn('dag_id="lakehouse_silver_incremental_test"', self.source)
        self.assertIn("schedule=None", self.source)
        self.assertIn("catchup=False", self.source)
        self.assertIn("max_active_runs=1", self.source)
        self.assertIn('"retries": 0', self.source)

    def test_dag_parse_imports_do_not_include_spark_or_minio(self):
        tree = ast.parse(self.source)
        imported_names = ast.unparse([
            node for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ])
        self.assertNotIn("pyspark", imported_names)
        self.assertNotIn("minio", imported_names)
        self.assertNotIn("ingestion", imported_names)
        self.assertNotIn("transformation", imported_names)

    def test_prechecks_reference_existing_path_validators_only(self):
        self.assertIn("validate_weather_manifest_records", self.source)
        self.assertIn("validate_manifest_water_level_records", self.source)
        self.assertIn("load_batch_manifest", self.source)
        self.assertNotIn("read_water_level_xlsx", self.source)
        self.assertNotIn("read_weather_bronze", self.source)


if __name__ == "__main__":
    unittest.main()
