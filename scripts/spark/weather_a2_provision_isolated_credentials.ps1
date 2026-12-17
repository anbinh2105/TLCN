[CmdletBinding()]
param([switch]$Provision)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$CredentialVolume = 'weather_a2_minio_credentials_isolated_test'
$ScopeLabel = 'weather-a2-isolated-test'
$HelperImage = 'tlcn-spark@sha256:3dbd6650cc435b867bec6e608e4ef75bdb91374433d026833dcfc2d75cf048a0'
$WriterCommand = @'
set -eu
umask 077
while IFS='|' read -r name value; do
  case "$name" in
    minio_root_user|minio_root_password|hive_postgres_password|minio_weather_a2.json)
      printf '%s' "$value" > "/run/secrets/$name"
      ;;
    *) exit 41 ;;
  esac
done
chmod 0444 /run/secrets/minio_root_user /run/secrets/minio_root_password /run/secrets/hive_postgres_password /run/secrets/minio_weather_a2.json
test -s /run/secrets/minio_root_user
test -s /run/secrets/minio_root_password
test -s /run/secrets/hive_postgres_password
test -s /run/secrets/minio_weather_a2.json
'@

function Assert-TestOnlyScope {
    if ($CredentialVolume -ne 'weather_a2_minio_credentials_isolated_test') { throw 'CREDENTIAL_VOLUME_ALLOWLIST_FAILED' }
    if ($CredentialVolume -match 'prod|production|default|tlcn') { throw 'PRODUCTION_RESOURCE_NAME_FORBIDDEN' }
    if ($HelperImage -notmatch '^tlcn-spark@sha256:[0-9a-f]{64}$') { throw 'HELPER_IMAGE_NOT_PINNED' }
    $existing = @(docker volume ls --format '{{.Name}}' 2>$null | Where-Object { $_ -eq $CredentialVolume })
    if ($existing.Count -gt 0) { throw 'VOLUME_ALREADY_EXISTS_REFUSING_OVERWRITE' }
}

function New-RandomHex([int]$Bytes = 32) {
    $buffer = New-Object byte[] $Bytes
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($buffer) } finally { $rng.Dispose() }
    return ([BitConverter]::ToString($buffer).Replace('-', '')).ToLowerInvariant()
}

Assert-TestOnlyScope

if (-not $Provision) {
    Write-Output 'PREPARE_ONLY=PASS'
    Write-Output 'PROVISION_EXECUTED=0'
    Write-Output 'REAL_CREDENTIALS_CREATED=0'
    Write-Output 'DOCKER_VOLUME_CREATED=0'
    exit 0
}

# Secrets stay in memory and are delivered on stdin only. They are never
# command-line arguments, environment variables, repository files, or output.
$minioUser = New-RandomHex 16
$minioPassword = New-RandomHex 32
$postgresPassword = New-RandomHex 32
$credentialJson = '{"access_key":"' + $minioUser + '","secret_key":"' + $minioPassword + '"}'
$payload = @(
    "minio_root_user|$minioUser"
    "minio_root_password|$minioPassword"
    "hive_postgres_password|$postgresPassword"
    "minio_weather_a2.json|$credentialJson"
) -join "`n"

$created = $false
try {
    docker volume create --label "tlcn.scope=$ScopeLabel" --label 'tlcn.owner=codex-test-only' $CredentialVolume | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'VOLUME_CREATE_FAILED' }
    $created = $true
    # Root is used only inside this short-lived, network-disabled writer so it
    # can initialize the Docker-managed volume directory. The resulting files
    # are mode 0444 and the volume is never mounted writable by Spark.
    $payload | docker run --rm -i --network none --read-only --tmpfs /tmp:rw,nosuid,nodev,size=16m --cap-drop ALL --security-opt no-new-privileges --user 0:0 --mount "type=volume,src=$CredentialVolume,dst=/run/secrets" --entrypoint /bin/sh $HelperImage -c $WriterCommand | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'CREDENTIAL_WRITE_FAILED' }
}
catch {
    if ($created) { docker volume rm $CredentialVolume | Out-Null }
    throw
}
finally {
    Remove-Variable minioUser,minioPassword,postgresPassword,credentialJson,payload -ErrorAction SilentlyContinue
}

Write-Output 'PROVISION_EXECUTED=1'
Write-Output 'REAL_CREDENTIALS_CREATED=1'
Write-Output 'SECRET_VALUES_PRINTED=0'
Write-Output 'DOCKER_VOLUME_CREATED=1'
