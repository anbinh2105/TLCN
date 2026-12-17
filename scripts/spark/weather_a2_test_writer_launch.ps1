# Weather A2 TEST-only writer launcher proposal.
# This file never invokes Docker, uploads objects, or creates a Manifest.

[CmdletBinding()]
param(
    [switch]$TestOnly,
    [switch]$EmitWriterProposal
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$ManifestHostDirectory = Join-Path $ProjectRoot 'data\testing\weather_a2_manifests'
$ManifestContainerDirectory = '/opt/weather-a2-test-manifests'
$ManifestPath = '/opt/weather-a2-test-manifests/20261110_010000.jsonl'
$ReceiptPath = '/opt/weather-a2-test-manifests/receipts/20261110_010000.json'
$Entrypoint = '/opt/project/scripts/spark/weather_a2_test_writer_entrypoint.py'
$Bucket = 'flood-lakehouse'
$ObjectKey = 'bronze-test/weather/run_id=WX_A2_RUN_PROPOSAL_20261110_01/scenario=INSERT/batch_id=20261110_010000/weather_insert_02.csv'
$BatchId = '20261110_010000'
$Image = 'tlcn-spark:4.1.1-weather-a2-test'
$PythonPath = '/opt/project:/opt/project/scripts/spark'

if (-not $TestOnly -or -not $EmitWriterProposal) {
    throw 'Refusing execution: use -TestOnly -EmitWriterProposal to display the TEST-only proposal.'
}

if ($BatchId -ne '20261110_010000' -or $Bucket -ne 'flood-lakehouse') {
    throw 'TEST allowlist validation failed.'
}

if ([string]::IsNullOrWhiteSpace($env:WEATHER_A2_RECEIPT_HMAC_SECRET)) {
    throw 'WEATHER_A2_RECEIPT_HMAC_SECRET must be supplied by the owner-controlled environment.'
}

$writerMount = "$ManifestHostDirectory`:$ManifestContainerDirectory`:rw"
$projectMount = "$ProjectRoot`:/opt/project`:ro"

Write-Output "WRITER_IMAGE=$Image"
Write-Output 'PYTHON_EXECUTABLE=python3 (verified TEST image entrypoint)'
Write-Output "PYTHONPATH=$PythonPath"
Write-Output 'PYTHON_DEPENDENCIES=boto3==1.43.126; botocore==1.43.126'
Write-Output "TEST_MANIFEST_RW_MOUNT=$writerMount"
Write-Output "PROJECT_RO_MOUNT=$projectMount"
Write-Output "TEST_MANIFEST_PATH=$ManifestPath"
Write-Output "TEST_RECEIPT_PATH=$ReceiptPath"
Write-Output 'HMAC_SECRET_SOURCE=WEATHER_A2_RECEIPT_HMAC_SECRET from controlled runtime environment'
Write-Output "TEST_BUCKET=$Bucket"
Write-Output "TEST_OBJECT_KEY=$ObjectKey"
Write-Output "WRITER_ENTRYPOINT=$Entrypoint"
Write-Output 'UPLOAD_RECEIPT_HANDOFF=IN_PROCESS_ONLY; NOT_PERSISTENT_ACROSS_RUNS'
Write-Output "PHASE_B_COMMAND= docker run --rm --name tlcn-weather-a2-writer-upload --network tlcn_default --read-only --tmpfs /tmp:rw,nosuid,nodev,size=512m --env-file .env -e PYTHONPATH=$PythonPath -e WEATHER_A2_RECEIPT_HMAC_SECRET -v $projectMount -v $writerMount --entrypoint python3 $Image /opt/project/scripts/spark/weather_a2_test_writer_entrypoint.py --phase upload --batch-id 20261110_010000 --authorize-test-phase"
Write-Output "PHASE_C_COMMAND= docker run --rm --name tlcn-weather-a2-writer-manifest --network tlcn_default --read-only --tmpfs /tmp:rw,nosuid,nodev,size=512m --env-file .env -e PYTHONPATH=$PythonPath -e WEATHER_A2_RECEIPT_HMAC_SECRET -v $projectMount -v $writerMount --entrypoint python3 $Image /opt/project/scripts/spark/weather_a2_test_writer_entrypoint.py --phase manifest --batch-id 20261110_010000 --authorize-test-phase"
Write-Output 'RUNTIME_AUTHORIZATION_GUARD=PROPOSAL_ONLY; NO_RUNTIME_EXECUTION'
Write-Output 'REMOTE_CALLS=0'
Write-Output 'RUNTIME_MANIFEST_CREATION=0'
