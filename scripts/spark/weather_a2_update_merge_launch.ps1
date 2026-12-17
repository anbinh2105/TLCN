[CmdletBinding()]
param(
    [switch]$Start,
    [switch]$Collect,
    [switch]$Follow
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (($Start.IsPresent -and $Collect.IsPresent) -or (-not $Start.IsPresent -and -not $Collect.IsPresent)) {
    throw 'Specify exactly one mode: -Start or -Collect.'
}

if ($Follow -and -not $Collect) {
    throw '-Follow is valid only with -Collect.'
}

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$EvidenceDirectory = Join-Path $ProjectRoot 'diagnostics\weather\a2_update_merge_runtime_2910149'
$ContainerName = 'tlcn-weather-a2-update-merge-2910149'
$Image = 'tlcn-spark:4.1.1-py312-test'
$Network = 'tlcn_default'
$DriverHost = 'tlcn-weather-a2-update-merge-2910149'
$DriverLog = Join-Path $EvidenceDirectory 'driver.log'
$ContainerInspect = Join-Path $EvidenceDirectory 'container_inspect.json'
$ExitCodeFile = Join-Path $EvidenceDirectory 'container_exit_code.txt'
$LaunchMetadata = Join-Path $EvidenceDirectory 'launch_metadata.json'
$PythonPath = '/opt/project:/opt/spark/python:/opt/spark/python/lib/pyspark.zip:/opt/spark/python/lib/py4j-0.10.9.9-src.zip'

$TargetTable = 'lakehouse.silver.weather_incremental_test'
$BatchId = '20261110_020000'
$ManifestPath = '/opt/weather-a2-test-manifests/20261110_020000.jsonl'
$ExpectedSnapshot = '169154910686170398'

if ($Start) {
    if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot '.env') -PathType Leaf)) {
        throw 'Missing project .env; no runtime launch performed.'
    }

    $existing = docker ps -a --filter "name=^$ContainerName$" --format '{{.Names}}'
    if ($existing -eq $ContainerName) {
        throw "Container already exists; refusing overwrite or cleanup: $ContainerName"
    }

    New-Item -ItemType Directory -Force -Path $EvidenceDirectory | Out-Null
    $projectMount = "$ProjectRoot`:/opt/project`:ro"
    $manifestHostPath = Join-Path $ProjectRoot 'diagnostics\weather\a2_test_manifests'
    if (-not (Test-Path -LiteralPath $manifestHostPath -PathType Container)) {
        throw "Missing TEST manifest directory: $manifestHostPath"
    }
    $manifestMount = "$manifestHostPath`:/opt/weather-a2-test-manifests`:ro"

    docker run -d `
        --name $ContainerName `
        --network $Network `
        --network-alias $DriverHost `
        --read-only `
        --tmpfs /tmp:rw,exec,nosuid,nodev,size=512m `
        --user root `
        --env-file (Join-Path $ProjectRoot '.env') `
        -e SPARK_MODE=docker `
        -e MINIO_ENDPOINT=minio:9000 `
        -e HIVE_METASTORE_URI=thrift://hive-metastore:9083 `
        -e PYSPARK_PYTHON=/usr/local/bin/python3 `
        -e PYSPARK_DRIVER_PYTHON=/usr/local/bin/python3 `
        -e SPARK_LOCAL_IP=$DriverHost `
        -e SPARK_LOCAL_HOSTNAME=$DriverHost `
        -e PYTHONPATH=$PythonPath `
        -v $projectMount `
        -v $manifestMount `
        --entrypoint /opt/spark/bin/spark-submit `
        $Image `
        --master spark://spark-master:7077 `
        --deploy-mode client `
        --conf spark.driver.host=$DriverHost `
        --conf spark.driver.bindAddress=0.0.0.0 `
        --conf spark.driver.port=37177 `
        --conf spark.blockManager.port=37178 `
        --conf spark.executor.memory=1g `
        --conf spark.executor.cores=1 `
        --conf spark.cores.max=1 `
        --conf spark.pyspark.python=/usr/local/bin/python3 `
        --conf spark.sql.extensions=org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions `
        --conf spark.sql.catalog.lakehouse=org.apache.iceberg.spark.SparkCatalog `
        --conf spark.sql.catalog.lakehouse.type=hive `
        --conf spark.sql.catalog.lakehouse.uri=thrift://hive-metastore:9083 `
        --conf spark.sql.catalog.lakehouse.warehouse=s3a://flood-lakehouse/warehouse `
        --conf spark.hadoop.fs.s3a.endpoint=http://minio:9000 `
        --conf spark.hadoop.fs.s3a.aws.credentials.provider=org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider `
        --conf spark.hadoop.fs.s3a.path.style.access=true `
        --conf spark.hadoop.fs.s3a.connection.ssl.enabled=false `
        --conf spark.hadoop.fs.s3a.impl=org.apache.hadoop.fs.s3a.S3AFileSystem `
        --conf spark.sql.session.timeZone=Asia/Ho_Chi_Minh `
        /opt/project/transformation/silver/weather_incremental.py `
        --environment test `
        --target-table $TargetTable `
        --batch-id $BatchId `
        --test-manifest-path $ManifestPath `
        --timestamp-timezone Asia/Ho_Chi_Minh `
        --mode merge-test `
        --test-merge-scenario update `
        --expected-test-snapshot-id $ExpectedSnapshot

    if ($LASTEXITCODE -ne 0) {
        throw "Detached container launch failed with exit code $LASTEXITCODE"
    }

    docker inspect $ContainerName | Set-Content -LiteralPath $LaunchMetadata -Encoding utf8
    Write-Output "CONTAINER_STARTED=$ContainerName"
    Write-Output "LAUNCH_METADATA=$LaunchMetadata"
    Write-Output 'COLLECTION=run this launcher later with -Collect; no automatic timeout or cleanup is performed.'
    exit 0
}

if (-not (Test-Path -LiteralPath $EvidenceDirectory -PathType Container)) {
    throw "Evidence directory does not exist: $EvidenceDirectory"
}

$state = docker inspect --format '{{.State.Status}}' $ContainerName 2>$null
if (-not $state) {
    throw "Container not found: $ContainerName"
}

if ($Follow) {
    docker logs -f $ContainerName 2>&1 | Tee-Object -FilePath $DriverLog
} else {
    $logCommand = "docker logs $ContainerName > `"$DriverLog`" 2>&1"
    cmd.exe /d /c $logCommand
    if ($LASTEXITCODE -ne 0) {
        throw "Docker log collection failed with exit code $LASTEXITCODE"
    }
}

docker inspect $ContainerName | Set-Content -LiteralPath $ContainerInspect -Encoding utf8
$exitCode = docker inspect --format '{{.State.ExitCode}}' $ContainerName
$exitCode | Set-Content -LiteralPath $ExitCodeFile -Encoding ascii

Write-Output "CONTAINER_STATE=$state"
Write-Output "CONTAINER_EXIT_CODE=$exitCode"
Write-Output "DRIVER_LOG=$DriverLog"
Write-Output "CONTAINER_INSPECT=$ContainerInspect"
Write-Output "EXIT_CODE_FILE=$ExitCodeFile"
