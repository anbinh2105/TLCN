param([string]$ImageTag = 'tlcn-ml-xgboost-v1:latest')
$ErrorActionPreference = 'Stop'
$baseId = 'sha256:5a30ba61edc78b9955e7d131afc6c21403ad9a0c5329b372408701379c2a92a9'
$baseAlias = 'tlcn-ml-base:sha256-5a30ba61edc78b9955e7d131afc6c21403ad9a0c5329b372408701379c2a92a9'
if ($ImageTag -notmatch '^tlcn-ml-xgboost-(v1|cpu):[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$') {
    throw 'Use a separate tlcn-ml-xgboost-v1 or cpu tag; never replace serving images.'
}
$actualBase = docker image inspect --format '{{.Id}}' $baseId
if ($LASTEXITCODE -ne 0 -or $actualBase -ne $baseId) {
    throw 'Pinned local base is missing. Restore that exact image; do not substitute or commit a running container.'
}
$existing = docker image ls --no-trunc --filter "reference=$ImageTag" --format '{{.ID}}'
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect target image roster.' }
if ($existing) { throw "Refuse to overwrite existing image tag $ImageTag" }
$aliasId = docker image ls --no-trunc --filter "reference=$baseAlias" --format '{{.ID}}'
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect base alias roster.' }
if ($aliasId) {
    if ($aliasId -ne $baseId) { throw 'Local base alias identity mismatch.' }
} else {
    docker image tag $baseId $baseAlias
    if ($LASTEXITCODE -ne 0) { throw 'Could not create an isolated verified base alias.' }
}
docker build --pull=false --progress=plain -f (Join-Path $PSScriptRoot 'Dockerfile') -t $ImageTag $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'ML image build failed; serving containers were not changed.' }
