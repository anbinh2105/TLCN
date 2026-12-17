[CmdletBinding()]
param(
    [switch]$Start,
    [switch]$Collect
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (($Start.IsPresent -and $Collect.IsPresent) -or (-not $Start.IsPresent -and -not $Collect.IsPresent)) {
    throw 'Specify exactly one mode: -Start or -Collect.'
}

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Image = 'tlcn-spark:4.1.1-py312-test'
$TestMasterEndpoint = 'spark://weather-a2-spark-master-test:7077'
$TestSparkNetwork = 'weather_a2_spark_test_net'
$RuntimeNetwork = 'tlcn_default'
$ContainerName = 'tlcn-weather-a2-noop-spark-2910191'
$EvidenceDirectory = Join-Path $ProjectRoot 'diagnostics\weather\a2_no_op_spark_runtime_2910191'
$ManifestHostPath = Join-Path $ProjectRoot 'diagnostics\weather\a2_test_manifests'
$ManifestPath = '/opt/weather-a2-test-manifests/20261111_160000.jsonl'
$ReceiptPath = '/opt/weather-a2-test-manifests/receipts/20261111_160000.json'
$CredentialVolume = 'weather_a2_minio_credentials_test'
$CredentialContainerPath = '/run/secrets/minio_weather_a2.json'
if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) { throw 'LOCALAPPDATA_UNAVAILABLE' }
$CredentialFilePath = Join-Path $env:LOCALAPPDATA 'TLCN-Secrets\minio_weather_a2.json'
$ProviderJarHostPath = Join-Path $ProjectRoot 'diagnostics\weather\a2_s3a_provider_build_2910194\weather_a2_s3a_provider_test.jar'
$ProviderJarContainerPath = '/opt/weather-a2/provider/weather_a2_s3a_provider_test.jar'
$ProviderJarSha256 = '50e1ae3e34605e9ef3a0204f6619cb5fbb680d1f0e4c601844dc975947610e90'
$DriverHostname = 'weather-a2-noop-driver-2910191'
$DriverUser = '185:185'
$DriverRpcPort = 39000
$DriverBlockManagerPort = 39001
$DriverNetworks = @($TestSparkNetwork, $RuntimeNetwork)
$CredentialVolumeMount = "${CredentialVolume}:/run/secrets:ro"
$ProviderJarMount = "${ProviderJarHostPath}:${ProviderJarContainerPath}:ro"
$DriverCredentialVolumeMount = $CredentialVolumeMount
$DriverProviderJarMount = $ProviderJarMount
$ManifestMount = "${ManifestHostPath}:/opt/weather-a2-test-manifests:ro"
$SourceMounts = @(
    "$(Join-Path $ProjectRoot 'transformation'):/opt/project/transformation:ro",
    "$(Join-Path $ProjectRoot 'ingestion'):/opt/project/ingestion:ro"
)
$ManifestContainerMount = '/opt/weather-a2-test-manifests:ro'
$ReceiptContainerPath = '/opt/weather-a2-test-manifests/receipts/20261111_160000.json'

$TargetTable = 'lakehouse.silver.weather_incremental_test'
$BatchId = '20261111_160000'
$Scenario = 'no_op'
$ExpectedSnapshot = '2824074750191566235'
$Entrypoint = '/opt/project/transformation/silver/weather_incremental.py'
$SparkArguments = @(
    '--environment', 'test',
    '--target-table', 'lakehouse.silver.weather_incremental_test',
    '--batch-id', '20261111_160000',
    '--test-manifest-path', '/opt/weather-a2-test-manifests/20261111_160000.jsonl',
    '--timestamp-timezone', 'Asia/Ho_Chi_Minh',
    '--mode', 'merge-test',
    '--test-merge-scenario', 'no_op',
    '--expected-test-snapshot-id', '2824074750191566235'
)
$SparkConfArguments = @(
    '--conf', "spark.master=$TestMasterEndpoint",
    '--conf', "spark.driver.host=$DriverHostname",
    '--conf', 'spark.driver.bindAddress=0.0.0.0',
    '--conf', "spark.driver.port=$DriverRpcPort",
    '--conf', "spark.blockManager.port=$DriverBlockManagerPort",
    '--conf', "spark.jars=$ProviderJarContainerPath",
    '--conf', "spark.driver.extraClassPath=$ProviderJarContainerPath",
    '--conf', "spark.executor.extraClassPath=$ProviderJarContainerPath",
    '--conf', 'spark.hadoop.fs.s3a.aws.credentials.provider=weather.a2.s3a.WeatherA2FileCredentialsProvider',
    '--conf', "spark.hadoop.fs.s3a.weather.a2.credentials.file=$CredentialContainerPath"
)
$NonSensitiveEnvironment = @(
    'SPARK_MODE=docker',
    'MINIO_ENDPOINT=minio:9000',
    'MINIO_BUCKET=flood-lakehouse',
    'MINIO_SECURE=false',
    'HIVE_METASTORE_URI=thrift://hive-metastore:9083',
    'ICEBERG_CATALOG=lakehouse',
    'PYTHONDONTWRITEBYTECODE=1',
    'PYTHONPATH=/opt/project',
    'MINIO_CREDENTIAL_FILE=/run/secrets/minio_weather_a2.json'
)

function Assert-TestContract {
    if ($TargetTable -ne 'lakehouse.silver.weather_incremental_test') { throw 'TARGET_GUARD_FAILED' }
    if ($BatchId -ne '20261111_160000') { throw 'BATCH_GUARD_FAILED' }
    if ($Scenario -ne 'no_op') { throw 'SCENARIO_GUARD_FAILED' }
    if ($ExpectedSnapshot -ne '2824074750191566235') { throw 'SNAPSHOT_GUARD_FAILED' }
    if ($Entrypoint -ne '/opt/project/transformation/silver/weather_incremental.py') { throw 'ENTRYPOINT_GUARD_FAILED' }
    if ($ManifestContainerMount -ne '/opt/weather-a2-test-manifests:ro') { throw 'MANIFEST_MOUNT_GUARD_FAILED' }
    if ($ReceiptContainerPath -ne '/opt/weather-a2-test-manifests/receipts/20261111_160000.json') { throw 'RECEIPT_PATH_GUARD_FAILED' }
    if ($TestMasterEndpoint -ne 'spark://weather-a2-spark-master-test:7077') { throw 'MASTER_ENDPOINT_GUARD_FAILED' }
    if ($CredentialVolume -ne 'weather_a2_minio_credentials_test') { throw 'CREDENTIAL_VOLUME_GUARD_FAILED' }
    if ($CredentialContainerPath -ne '/run/secrets/minio_weather_a2.json') { throw 'CREDENTIAL_PATH_GUARD_FAILED' }
    if ($DriverCredentialVolumeMount -ne 'weather_a2_minio_credentials_test:/run/secrets:ro') { throw 'DRIVER_CREDENTIAL_MOUNT_GUARD_FAILED' }
    if ($DriverProviderJarMount -ne $ProviderJarMount) { throw 'DRIVER_PROVIDER_MOUNT_GUARD_FAILED' }
    if ($SparkConfArguments -notcontains 'spark.hadoop.fs.s3a.aws.credentials.provider=weather.a2.s3a.WeatherA2FileCredentialsProvider') { throw 'CREDENTIAL_PROVIDER_CONF_GUARD_FAILED' }
    if ($SparkConfArguments -notcontains "spark.hadoop.fs.s3a.weather.a2.credentials.file=$CredentialContainerPath") { throw 'CREDENTIAL_FILE_CONF_GUARD_FAILED' }
    if (-not (Test-Path -LiteralPath $ProviderJarHostPath -PathType Leaf)) { throw 'PROVIDER_JAR_MISSING' }
    if ((Get-FileHash -LiteralPath $ProviderJarHostPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $ProviderJarSha256) { throw 'PROVIDER_JAR_HASH_MISMATCH' }
    if ($SourceMounts -join ' ' -match '\\.env|LOCALAPPDATA.*TLCN-Secrets') { throw 'SECRET_BIND_MOUNT_FORBIDDEN' }
    if ($NonSensitiveEnvironment -match 'MINIO_ACCESS_KEY|MINIO_SECRET_KEY') { throw 'SECRET_ENV_FORBIDDEN' }
    if (-not (Test-Path -LiteralPath $ManifestHostPath -PathType Container)) { throw 'TEST_MANIFEST_DIRECTORY_MISSING' }
    if (-not (Test-Path -LiteralPath (Join-Path $ManifestHostPath '20261111_160000.jsonl') -PathType Leaf)) { throw 'TEST_MANIFEST_MISSING' }
    if (-not (Test-Path -LiteralPath (Join-Path $ManifestHostPath 'receipts\20261111_160000.json') -PathType Leaf)) { throw 'TEST_RECEIPT_MISSING' }
    if (-not (Test-Path -LiteralPath $CredentialFilePath -PathType Leaf)) { throw 'MINIO_CREDENTIAL_FILE_MISSING' }
    if (-not (docker image inspect $Image 2>$null)) { throw 'SPARK_IMAGE_MISSING' }
    if (-not (docker network inspect $TestSparkNetwork 2>$null)) { throw 'TEST_SPARK_NETWORK_MISSING' }
    if (-not (docker network inspect $RuntimeNetwork 2>$null)) { throw 'RUNTIME_NETWORK_MISSING' }
}

if ($Start) {
    Assert-TestContract
    if (Test-Path -LiteralPath $EvidenceDirectory) { throw 'EVIDENCE_COLLISION_REFUSING_OVERWRITE' }
    if (docker ps -a --filter "name=^$ContainerName$" -q) { throw 'CONTAINER_COLLISION_REFUSING_OVERWRITE' }

    # Fail closed until the remaining TEST-only runtime gates are separately
    # implemented and reviewed. The Driver contract now includes the same
    # read-only credential volume and Provider JAR mounts as the Worker, while
    # both receive only the provider class and non-sensitive container path.
    throw 'BLOCKED: TEST-only before/after verifier and network-isolation gates remain; refusing Spark launch.'
}

throw 'COLLECT_BLOCKED: no Spark container was launched by this fail-closed launcher.'
