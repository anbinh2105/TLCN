import json
from pathlib import Path

import pytest

from transformation.silver.weather_environment import (
    PRODUCTION,
    TEST,
    PRODUCTION_BRONZE_ROOT,
    PRODUCTION_MANIFEST_PATH,
    PRODUCTION_TARGET,
    TEST_BRONZE_ROOT,
    TEST_MANIFEST_PATH,
    TEST_TARGET,
    manifest_object_uri,
    resolve_environment,
    validate_manifest_schema,
    validate_object_uri,
)


def test_production_resolves_complete_triple():
    env = resolve_environment("production", mode="dry-run")
    assert (env.manifest_path, env.bronze_root, env.target_table) == (
        PRODUCTION_MANIFEST_PATH,
        PRODUCTION_BRONZE_ROOT,
        PRODUCTION_TARGET,
    )


def test_test_resolves_complete_triple():
    env = resolve_environment(
        "test", mode="merge-test", bronze_path=TEST_BRONZE_ROOT + "case.csv"
    )
    assert (env.manifest_path, env.bronze_root, env.target_table) == (
        TEST_MANIFEST_PATH,
        TEST_BRONZE_ROOT,
        TEST_TARGET,
    )


def test_legacy_production_window_defaults_only_when_unambiguous():
    assert resolve_environment(None, mode="dry-run").name == PRODUCTION


@pytest.mark.parametrize("kwargs", [
    {"mode": "merge-test"},
    {"mode": "dry-run", "batch_id": "20261109_010203"},
    {"mode": "merge-test", "bronze_path": TEST_BRONZE_ROOT + "x.csv"},
])
def test_legacy_ambiguous_invocations_fail_closed(kwargs):
    with pytest.raises(ValueError, match="environment"):
        resolve_environment(None, **kwargs)


def test_invalid_environment_rejected():
    with pytest.raises(ValueError, match="Invalid Weather environment"):
        resolve_environment("qa", mode="dry-run")


@pytest.mark.parametrize("environment,target", [
    (TEST, PRODUCTION_TARGET),
    (PRODUCTION, TEST_TARGET),
])
def test_cross_environment_target_rejected(environment, target):
    with pytest.raises(ValueError, match="not allowed"):
        resolve_environment(environment, mode="dry-run", requested_target=target)


@pytest.mark.parametrize("environment,manifest_path", [
    (TEST, PRODUCTION_MANIFEST_PATH),
    (PRODUCTION, TEST_MANIFEST_PATH),
])
def test_cross_environment_manifest_rejected(environment, manifest_path):
    with pytest.raises(ValueError, match="Manifest path"):
        resolve_environment(
            environment,
            mode="dry-run",
            requested_manifest_path=manifest_path,
        )


def test_test_environment_requires_explicit_input():
    with pytest.raises(ValueError, match="requires --batch-id"):
        resolve_environment(TEST, mode="dry-run")


def test_test_environment_rejects_production_bronze():
    with pytest.raises(ValueError, match="outside|environment"):
        resolve_environment(
            TEST,
            mode="merge-test",
            bronze_path=PRODUCTION_BRONZE_ROOT + "x.csv",
        )


def test_production_rejects_bronze_override():
    with pytest.raises(ValueError, match="Production environment"):
        resolve_environment(
            PRODUCTION,
            mode="merge-test",
            bronze_path=TEST_BRONZE_ROOT + "x.csv",
        )


@pytest.mark.parametrize("uri", [
    "s3a://flood-lakehouse/bronze/weather/x.csv",
    "s3a://flood-lakehouse/bronze-test/weather-evil/x.csv",
    "s3a://flood-lakehouse/bronze-test/weather/a/../x.csv",
    "s3a://flood-lakehouse/bronze-test/weather/*.csv",
    "s3a://other/bronze-test/weather/x.csv",
    "file:///tmp/x.csv",
])
def test_uri_guard_rejects_outside_or_unsafe_paths(uri):
    with pytest.raises(ValueError):
        validate_object_uri(uri, allowed_root=TEST_BRONZE_ROOT)


def test_uri_guard_accepts_exact_test_object():
    uri = TEST_BRONZE_ROOT + "a2-fixtures/20261109_010203/insert.csv"
    assert validate_object_uri(uri, allowed_root=TEST_BRONZE_ROOT) == uri


def test_manifest_object_uri_is_environment_bound():
    env = resolve_environment(TEST, mode="merge-test", bronze_path=TEST_BRONZE_ROOT + "x.csv")
    assert manifest_object_uri(
        "bronze-test/weather/a2-fixtures/20261109_010203/insert.csv",
        environment=env,
    ) == TEST_BRONZE_ROOT + "a2-fixtures/20261109_010203/insert.csv"


def test_manifest_object_uri_rejects_production_prefix_in_test():
    env = resolve_environment(TEST, mode="merge-test", bronze_path=TEST_BRONZE_ROOT + "x.csv")
    with pytest.raises(ValueError):
        manifest_object_uri("bronze/weather/a.csv", environment=env)


def test_manifest_schema_rejects_invalid_record():
    env = resolve_environment(TEST, mode="merge-test", bronze_path=TEST_BRONZE_ROOT + "x.csv")
    with pytest.raises(ValueError, match="schema|checksum"):
        validate_manifest_schema(
            "20261109_010203",
            {"weather": [{"batch_id": "20261109_010203"}]},
            environment=env,
        )


def test_manifest_schema_rejects_duplicate_object_records():
    env = resolve_environment(TEST, mode="merge-test", bronze_path=TEST_BRONZE_ROOT + "x.csv")
    record = {
        "batch_id": "20261109_010203",
        "source": "weather",
        "source_file": "a.csv",
        "object_path": "bronze-test/weather/a2/20261109_010203/a.csv",
        "ingestion_timestamp": "2026-11-09T01:02:03+00:00",
        "file_size": 1,
        "checksum": "a" * 64,
        "record_count": 1,
        "status": "SUCCESS",
    }
    with pytest.raises(ValueError, match="duplicate"):
        validate_manifest_schema(
            "20261109_010203",
            {"weather": [record, dict(record)]},
            environment=env,
        )


def test_silver_rules_weather_key_is_synced_without_other_source_changes():
    import yaml

    config = yaml.safe_load(Path("config/silver_rules.yaml").read_text(encoding="utf-8"))
    assert config["silver"]["weather"]["business_key"] == [
        "timestamp", "latitude", "longitude"
    ]
    assert config["silver"]["river_discharge"]["business_key"] == [
        "station", "timestamp"
    ]


def test_no_external_io_in_resolver(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("external IO must not be called")

    monkeypatch.setattr("pathlib.Path.exists", fail)
    env = resolve_environment(TEST, mode="merge-test", bronze_path=TEST_BRONZE_ROOT + "x.csv")
    assert env.target_table == TEST_TARGET
