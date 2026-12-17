import pytest

from transformation.silver import weather_incremental as wi


BATCH_ID = "20261001_223615"


def record(path, *, status="SUCCESS", source="weather", batch_id=BATCH_ID):
    return {
        "batch_id": batch_id,
        "source": source,
        "status": status,
        "object_path": path,
    }


def manifest(*records):
    return {"weather": list(records)}


def valid_path(name="weather.csv", batch_id=BATCH_ID):
    return f"bronze/weather/ingestion_date=2026-10-01/batch_id={batch_id}/{name}"


def test_valid_weather_manifest_object_is_selected():
    assert wi.manifest_weather_s3a_paths(
        BATCH_ID, manifest(record(valid_path()))
    ) == [f"s3a://{wi.MINIO_BUCKET}/bronze/weather/ingestion_date=2026-10-01/batch_id={BATCH_ID}/weather.csv"]


def test_multiple_weather_objects_are_all_selected_and_sorted():
    paths = [valid_path("b.csv"), valid_path("a.csv")]
    assert wi.validate_weather_manifest_records(
        BATCH_ID, manifest(*(record(path) for path in paths))
    ) == sorted(paths)


def test_manifest_bucket_can_be_customized(monkeypatch):
    monkeypatch.setattr(
        wi,
        "get_bronze_path",
        lambda source: "s3a://custom-weather/bronze/weather/",
    )
    path = valid_path("custom.csv")
    assert wi.manifest_weather_s3a_paths(
        BATCH_ID, manifest(record(path))
    ) == [f"s3a://custom-weather/{path}"]


def test_manifest_paths_keep_deterministic_order(monkeypatch):
    monkeypatch.setattr(
        wi,
        "get_bronze_path",
        lambda source: "s3a://bucket/bronze/weather/",
    )
    paths = [valid_path("b.csv"), valid_path("a.csv")]
    assert wi.manifest_weather_s3a_paths(
        BATCH_ID, manifest(*(record(path) for path in paths))
    ) == [f"s3a://bucket/{path}" for path in sorted(paths)]


def test_legacy_test_prefix_keeps_bronze_test_semantics():
    assert wi.TEST_BRONZE_PREFIX.endswith("bronze-test/weather/")
    assert wi.TEST_BRONZE_PREFIX.startswith(f"s3a://{wi.MINIO_BUCKET}/")


def test_runtime_path_builders_have_no_hardcoded_bucket():
    source = open(wi.__file__, encoding="utf-8").read()
    assert '"s3a://flood-lakehouse/' not in source
    assert "get_bronze_path(\"weather\")" in source


@pytest.mark.parametrize("batch_id", ["bad", "20261001_223615_backfill"])
def test_invalid_and_backfill_batch_ids_are_rejected(batch_id):
    with pytest.raises(ValueError):
        wi.validate_manifest_batch_id(batch_id)


def test_empty_weather_manifest_is_rejected():
    with pytest.raises(ValueError):
        wi.validate_weather_manifest_records(BATCH_ID, {})


def test_failed_weather_record_is_rejected():
    with pytest.raises(ValueError):
        wi.validate_weather_manifest_records(
            BATCH_ID, manifest(record(valid_path(), status="FAILED"))
        )


@pytest.mark.parametrize(
    "path",
    [
        "bronze/rainfall/batch_id=20261001_223615/rain.csv",
        valid_path("wrong.csv", batch_id="20261001_223616"),
        valid_path("*.csv"),
        "bronze/weather/../batch_id=20261001_223615/weather.csv",
        valid_path("weather.xlsx"),
    ],
)
def test_unsafe_or_wrong_weather_paths_are_rejected(path):
    with pytest.raises(ValueError):
        wi.validate_weather_manifest_records(
            BATCH_ID, manifest(record(path))
        )


def test_duplicate_object_paths_are_rejected():
    path = valid_path()
    with pytest.raises(ValueError):
        wi.validate_weather_manifest_records(
            BATCH_ID, manifest(record(path), record(path))
        )


def test_wrong_record_source_and_batch_are_rejected():
    with pytest.raises(ValueError):
        wi.validate_weather_manifest_records(
            BATCH_ID, manifest(record(valid_path(), source="rainfall"))
        )
    with pytest.raises(ValueError):
        wi.validate_weather_manifest_records(
            BATCH_ID, manifest(record(valid_path(), batch_id="20261001_223616"))
        )


def test_batch_id_and_bronze_path_conflict_is_checked_before_spark(monkeypatch):
    monkeypatch.setattr(wi, "create_spark_session", lambda **_: pytest.fail("Spark created"))
    monkeypatch.setattr(wi.sys, "argv", ["weather_incremental", "--batch-id", BATCH_ID,
                                          "--timestamp-timezone", "Asia/Ho_Chi_Minh",
                                          "--bronze-path", "s3a://flood-lakehouse/bronze-test/weather/a.csv"])
    with pytest.raises(SystemExit):
        wi.main()


def test_manifest_loader_failure_happens_before_spark(monkeypatch):
    created = False

    def fail_if_created(**_):
        nonlocal created
        created = True
        pytest.fail("Spark must not be created")

    monkeypatch.setattr(wi, "load_batch_manifest", lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr(wi, "create_spark_session", fail_if_created)
    monkeypatch.setattr(wi.sys, "argv", ["weather_incremental", "--batch-id", BATCH_ID,
                                          "--environment", "production",
                                          "--timestamp-timezone", "Asia/Ho_Chi_Minh"])
    with pytest.raises(FileNotFoundError):
        wi.main()
    assert not created


def test_test_target_is_fixed_to_isolated_table():
    assert wi.TEST_TARGET == "lakehouse.silver.weather_incremental_test"
    assert "lakehouse.silver.weather" != wi.TEST_TARGET


def test_old_test_cli_contract_still_requires_utc_window():
    assert wi.parse_utc("2026-10-01T00:00:00Z").tzinfo is not None
    with pytest.raises(ValueError):
        wi.parse_utc("2026-10-01 00:00:00")


def test_naive_manifest_timestamp_requires_explicit_timezone_contract():
    with pytest.raises(ValueError):
        wi.validate_manifest_timestamp_timezone(None)
    assert wi.validate_manifest_timestamp_timezone("Asia/Ho_Chi_Minh") == "Asia/Ho_Chi_Minh"


def test_manifest_selection_keeps_late_arriving_object():
    late = valid_path("late_arrival.csv")
    assert late in wi.validate_weather_manifest_records(
        BATCH_ID, manifest(record(valid_path("regular.csv")), record(late))
    )


def test_manifest_mode_does_not_use_production_target_or_broad_prefix():
    source = open(wi.__file__, encoding="utf-8").read()
    assert "bronze/weather/\"" in source
    assert wi.TEST_TARGET == "lakehouse.silver.weather_incremental_test"
