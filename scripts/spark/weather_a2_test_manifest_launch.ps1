# Weather A2 TEST-only Manifest mount proposal.
# This file emits a reviewed Spark-driver command; it never invokes Docker.

[CmdletBinding()]
param(
    [switch]$TestOnly,
    [switch]$EmitSparkDriverCommand
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$ManifestHostDirectory = Join-Path $ProjectRoot 'data\testing\weather_a2_manifests'
$ManifestContainerDirectory = '/opt/weather-a2-test-manifests'
$ManifestContainerPath = "$ManifestContainerDirectory/20261110_010000.jsonl"
$TestTable = 'lakehouse.silver.weather_incremental_test'
$BatchId = '20261110_010000'
$Image = 'tlcn-spark:4.1.1'
$ContainerName = 'tlcn-weather-a2-test-manifest-driver'

if (-not $TestOnly -or -not $EmitSparkDriverCommand) {
    throw 'Refusing execution: use -TestOnly -EmitSparkDriverCommand to emit a proposal.'
}

if ($BatchId -ne '20261110_010000' -or $TestTable -ne 'lakehouse.silver.weather_incremental_test') {
    throw 'TEST allowlist validation failed.'
}

$writerMount = "$ManifestHostDirectory`:$ManifestContainerDirectory`:rw"
$sparkDriverMount = "$ManifestHostDirectory`:$ManifestContainerDirectory`:ro"
$projectMount = "$ProjectRoot`:/opt/project`:ro"

Write-Output "WRITER_MOUNT=$writerMount"
Write-Output "SPARK_DRIVER_MOUNT=$sparkDriverMount"
Write-Output "PROJECT_MOUNT=$projectMount"
Write-Output 'WRITER_RUNTIME=NOT_DEFINED_BY_EXISTING_REPOSITORY_PATTERN'
Write-Output 'WRITER_MOUNT_COMMAND=REQUIRES_SEPARATE_OWNER_APPROVED_WRITER_LAUNCH'
Write-Output "SPARK_DRIVER_COMMAND= docker run --rm --name tlcn-weather-a2-test-manifest-driver --network tlcn_default --network-alias tlcn-weather-a2-test-manifest-driver --user root --env-file .env -e SPARK_MODE=docker -e MINIO_ENDPOINT=minio:9000 -e HIVE_METASTORE_URI=thrift://hive-metastore:9083 -v $projectMount -v $sparkDriverMount --entrypoint /opt/spark/bin/spark-submit $Image --master spark://spark-master:7077 --deploy-mode client --conf spark.driver.host=tlcn-weather-a2-test-manifest-driver --conf spark.driver.bindAddress=0.0.0.0 --conf spark.driver.port=37077 --conf spark.blockManager.port=37078 --conf spark.executor.memory=1g --conf spark.executor.cores=1 --conf spark.cores.max=1 /opt/project/transformation/silver/weather_incremental.py --environment test --batch-id 20261110_010000 --test-manifest-path /opt/weather-a2-test-manifests/20261110_010000.jsonl --mode dry-run"
