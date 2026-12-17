"""Pure-Python environment routing for Weather incremental execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from urllib.parse import urlsplit


PRODUCTION = "production"
TEST = "test"
PRODUCTION_MANIFEST_PATH = "data/metadata/ingestion_log.jsonl"
TEST_MANIFEST_PATH = "data/metadata/testing/weather_ingestion_log.jsonl"
TEST_PER_BATCH_MANIFEST_ROOT = "/opt/weather-a2-test-manifests"
PRODUCTION_BRONZE_ROOT = "s3a://flood-lakehouse/bronze/weather/"
TEST_BRONZE_ROOT = "s3a://flood-lakehouse/bronze-test/weather/"
PRODUCTION_MANIFEST_PREFIX = "bronze/weather/"
TEST_MANIFEST_PREFIX = "bronze-test/weather/"
PRODUCTION_TARGET = "lakehouse.silver.weather"
TEST_TARGET = "lakehouse.silver.weather_incremental_test"


@dataclass(frozen=True)
class WeatherEnvironment:
    name: str
    manifest_path: str
    bronze_root: str
    manifest_prefix: str
    target_table: str


def resolve_environment(
    name: str | None,
    *,
    mode: str,
    batch_id: str | None = None,
    bronze_path: str | None = None,
    requested_manifest_path: str | None = None,
    requested_test_manifest_path: str | None = None,
    requested_target: str | None = None,
) -> WeatherEnvironment:
    """Resolve Manifest, Bronze root, and target as one immutable triple."""
    if name is None:
        if batch_id is not None or bronze_path is not None or mode == "merge-test":
            raise ValueError(
                "--environment is required for --batch-id, --bronze-path, "
                "and merge-test; refusing ambiguous routing."
            )
        name = PRODUCTION

    if name == PRODUCTION:
        env = WeatherEnvironment(
            PRODUCTION,
            PRODUCTION_MANIFEST_PATH,
            PRODUCTION_BRONZE_ROOT,
            PRODUCTION_MANIFEST_PREFIX,
            PRODUCTION_TARGET,
        )
    elif name == TEST:
        manifest_path = TEST_MANIFEST_PATH
        if requested_test_manifest_path is not None:
            if batch_id is None:
                raise ValueError("Per-batch TEST Manifest override requires --batch-id.")
            manifest_path = validate_test_manifest_path(
                requested_test_manifest_path,
                batch_id=batch_id,
            )
        env = WeatherEnvironment(
            TEST,
            manifest_path,
            TEST_BRONZE_ROOT,
            TEST_MANIFEST_PREFIX,
            TEST_TARGET,
        )
    else:
        raise ValueError(
            f"Invalid Weather environment: {name!r}; expected production or test."
        )

    if name == PRODUCTION and requested_test_manifest_path is not None:
        raise ValueError("TEST Manifest override is forbidden in production environment.")

    if requested_target is not None and requested_target != env.target_table:
        raise ValueError(
            f"Target {requested_target!r} is not allowed in {env.name} environment; "
            f"expected {env.target_table!r}."
        )
    if requested_manifest_path is not None and requested_manifest_path != env.manifest_path:
        raise ValueError(
            f"Manifest path {requested_manifest_path!r} is not allowed in {env.name} environment; "
            f"expected {env.manifest_path!r}."
        )
    if env.name == TEST and batch_id is None and bronze_path is None:
        raise ValueError("Test environment requires --batch-id or --bronze-path.")
    if env.name == PRODUCTION and bronze_path is not None:
        raise ValueError("Production environment does not accept --bronze-path.")
    if bronze_path is not None:
        validate_object_uri(bronze_path, allowed_root=env.bronze_root)
    return env


def validate_test_manifest_path(path: str, *, batch_id: str) -> str:
    """Allow one per-batch JSONL file only under the dedicated TEST root."""
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("TEST Manifest override must be an absolute path.")
    if not re.fullmatch(r"\d{8}_\d{6}", batch_id):
        raise ValueError("Invalid batch_id for TEST Manifest override.")
    candidate = Path(path)
    root = Path(TEST_PER_BATCH_MANIFEST_ROOT)
    try:
        resolved_root = root.resolve(strict=False)
        resolved_candidate = candidate.resolve(strict=False)
        resolved_candidate.relative_to(resolved_root)
    except (OSError, ValueError) as exc:
        raise ValueError("TEST Manifest path escapes the dedicated TEST directory.") from exc
    if resolved_candidate.parent != resolved_root:
        raise ValueError("Only a direct per-batch TEST Manifest file is allowed.")
    if candidate.name != f"{batch_id}.jsonl":
        raise ValueError("TEST Manifest filename must equal <batch_id>.jsonl.")
    if any(part in ("", ".", "..") for part in candidate.parts):
        raise ValueError("TEST Manifest path contains unsafe components.")
    if any(char in path for char in ("*", "?", "[", "]")):
        raise ValueError("TEST Manifest path cannot contain wildcards.")
    return str(resolved_candidate)


def validate_object_uri(uri: str, *, allowed_root: str) -> str:
    """Validate exact S3A scheme, bucket, prefix, and object path."""
    if not isinstance(uri, str) or not uri:
        raise ValueError("Object URI must be a non-empty string.")
    root = urlsplit(allowed_root)
    parsed = urlsplit(uri)
    if parsed.scheme != root.scheme or parsed.netloc != root.netloc:
        raise ValueError("Object URI scheme/bucket does not match environment root.")
    if parsed.query or parsed.fragment:
        raise ValueError("Object URI must not contain query or fragment.")
    root_key = root.path.lstrip("/")
    object_key = parsed.path.lstrip("/")
    if not root_key.endswith("/") or not object_key.startswith(root_key):
        raise ValueError("Object URI is outside the environment Bronze root.")
    relative = object_key[len(root_key):]
    if not relative or any(part in ("", ".", "..") for part in relative.split("/")):
        raise ValueError("Object URI is not a safe single object path.")
    if any(char in uri for char in ("*", "?", "[", "]")):
        raise ValueError("Object URI cannot contain wildcards.")
    if not object_key.lower().endswith(".csv"):
        raise ValueError("Weather object must be a CSV file.")
    return uri


def manifest_object_uri(object_path: str, *, environment: WeatherEnvironment) -> str:
    if not isinstance(object_path, str) or not object_path.startswith(environment.manifest_prefix):
        raise ValueError("Manifest object path is outside the environment prefix.")
    if any(part in ("", ".", "..") for part in object_path.split("/")):
        raise ValueError("Manifest object path is unsafe.")
    relative = object_path[len(environment.manifest_prefix):]
    return validate_object_uri(
        environment.bronze_root + relative,
        allowed_root=environment.bronze_root,
    )


def validate_target(environment: WeatherEnvironment, target_table: str) -> str:
    if target_table != environment.target_table:
        raise ValueError(
            f"Target {target_table!r} is not allowed in {environment.name} environment."
        )
    return target_table


def validate_manifest_schema(
    batch_id: str,
    manifest: dict,
    *,
    environment: WeatherEnvironment,
) -> None:
    """Validate the environment-neutral Manifest record contract offline."""
    records = manifest.get("weather") if isinstance(manifest, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("Weather Manifest has no usable records.")

    required = {
        "batch_id", "source", "source_file", "object_path",
        "ingestion_timestamp", "file_size", "checksum", "record_count", "status",
    }
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError("Weather Manifest record schema is invalid.")
        if record["batch_id"] != batch_id or record["source"] != "weather":
            raise ValueError("Weather Manifest record identity is invalid.")
        if record["status"] != "SUCCESS":
            raise ValueError("Weather Manifest record is not SUCCESS.")
        if not isinstance(record["source_file"], str) or not record["source_file"]:
            raise ValueError("Weather Manifest source_file is invalid.")
        if not isinstance(record["ingestion_timestamp"], str) or not record["ingestion_timestamp"]:
            raise ValueError("Weather Manifest ingestion_timestamp is invalid.")
        if isinstance(record["file_size"], bool) or not isinstance(record["file_size"], int) or record["file_size"] < 0:
            raise ValueError("Weather Manifest file_size is invalid.")
        if not isinstance(record["checksum"], str) or not re.fullmatch(r"[0-9a-fA-F]{64}", record["checksum"]):
            raise ValueError("Weather Manifest checksum must be SHA-256 hex.")
        if isinstance(record["record_count"], bool) or not isinstance(record["record_count"], int) or record["record_count"] < 0:
            raise ValueError("Weather Manifest record_count is invalid.")
        object_path = record["object_path"]
        manifest_object_uri(object_path, environment=environment)
        if object_path in seen:
            raise ValueError("Weather Manifest contains duplicate object records.")
        seen.add(object_path)
