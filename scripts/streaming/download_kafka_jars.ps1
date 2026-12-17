[CmdletBinding()]
param()

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'

$script:AllowedHost = 'repo.maven.apache.org'
$script:AllowedChecksumAlgorithms = @('SHA1', 'SHA256', 'SHA512')
$script:PublishedRecords = New-Object System.Collections.Generic.List[object]
$script:Results = New-Object System.Collections.Generic.List[object]
$script:StagingRoot = $null
$script:LockEntries = @{}
$script:StagingCleanupStatus = 'NOT_RUN'
$script:Destination = $null
$script:FailedStage = 'INITIALIZATION'
$script:FailedArtifact = $null
$script:ArtifactDownloadedCount = 0

$artifacts = @(
    [pscustomobject]@{
        group_id = 'org.apache.spark'
        artifact_id = 'spark-sql-kafka-0-10_2.13'
        version = '4.1.1'
        filename = 'spark-sql-kafka-0-10_2.13-4.1.1.jar'
        upstream_checksum_algorithm = 'SHA1'
        expected_upstream_checksum = 'c50b14bea834ac7f2c8241b05bd40f92d07d1c44'
        upstream_checksum_extension = 'sha1'
        secondary_checksum_algorithm = $null
        expected_secondary_checksum = $null
        secondary_checksum_extension = $null
    },
    [pscustomobject]@{
        group_id = 'org.apache.spark'
        artifact_id = 'spark-token-provider-kafka-0-10_2.13'
        version = '4.1.1'
        filename = 'spark-token-provider-kafka-0-10_2.13-4.1.1.jar'
        upstream_checksum_algorithm = 'SHA1'
        expected_upstream_checksum = '1274a38fc9b913ab15b5d0c22496932a83a2b7ab'
        upstream_checksum_extension = 'sha1'
        secondary_checksum_algorithm = $null
        expected_secondary_checksum = $null
        secondary_checksum_extension = $null
    },
    [pscustomobject]@{
        group_id = 'org.apache.kafka'
        artifact_id = 'kafka-clients'
        version = '3.9.1'
        filename = 'kafka-clients-3.9.1.jar'
        upstream_checksum_algorithm = 'SHA512'
        expected_upstream_checksum = '0b95bb53006888a5409f6fced2d0e03875a4ce19dcccb8b635ba3a67482475236cf8a33c40709641222dd7556fc0ebbff682a046929134383b1a064e78ab12eb'
        upstream_checksum_extension = 'sha512'
        secondary_checksum_algorithm = 'SHA256'
        expected_secondary_checksum = '7568b998572d256f0b7bc0afdc1b7a2588b8b08415c62ce314c864a6851ae9d9'
        secondary_checksum_extension = 'sha256'
    },
    [pscustomobject]@{
        group_id = 'org.apache.commons'
        artifact_id = 'commons-pool2'
        version = '2.12.1'
        filename = 'commons-pool2-2.12.1.jar'
        upstream_checksum_algorithm = 'SHA1'
        expected_upstream_checksum = 'e5c7b6c9f5a4b59be2bba213fbec70b413376fc1'
        upstream_checksum_extension = 'sha1'
        secondary_checksum_algorithm = $null
        expected_secondary_checksum = $null
        secondary_checksum_extension = $null
    }
)

function Resolve-RepositoryRoot {
    $root = [System.IO.DirectoryInfo](Join-Path $PSScriptRoot '..\..')
    $root = $root.FullName

    if (-not (Test-Path -LiteralPath (Join-Path $root '.git') -PathType Container)) {
        throw "Repository root could not be verified from PSScriptRoot: $root"
    }

    if (-not (Test-Path -LiteralPath (Join-Path $root 'streaming') -PathType Container)) {
        throw "Expected streaming directory is missing: $root\streaming"
    }

    return $root
}

function Assert-SafePath {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$RepositoryRoot,
        [Parameter(Mandatory = $true)][string]$ExpectedRelativePath
    )

    $rootFull = [System.IO.Path]::GetFullPath($RepositoryRoot).TrimEnd('\') + '\'
    $pathFull = [System.IO.Path]::GetFullPath($Path)
    $expectedFull = [System.IO.Path]::GetFullPath((Join-Path $RepositoryRoot $ExpectedRelativePath))

    $rootItem = Get-Item -LiteralPath $RepositoryRoot -Force
    if (($rootItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Repository root is a reparse point: $RepositoryRoot"
    }

    if (-not $pathFull.Equals($expectedFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Destination path does not exactly match expected path: $pathFull"
    }

    if (-not $pathFull.StartsWith($rootFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Destination is outside repository root: $pathFull"
    }

    $cursor = $pathFull
    while ($cursor.StartsWith($rootFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        if (Test-Path -LiteralPath $cursor) {
            $item = Get-Item -LiteralPath $cursor -Force
            if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Reparse point is not allowed in destination path: $cursor"
            }
        }

        $parent = [System.IO.Path]::GetDirectoryName($cursor)
        if ([string]::IsNullOrWhiteSpace($parent) -or $parent.Equals($cursor, [System.StringComparison]::OrdinalIgnoreCase)) {
            break
        }
        $cursor = $parent
    }
}

function Assert-AllowedUrl {
    param([Parameter(Mandatory = $true)][string]$Url)

    $uri = [System.Uri]$Url
    if ($uri.Scheme -ne 'https' -or $uri.Host -ne $script:AllowedHost) {
        throw "Only HTTPS Maven Central URLs are allowed: $Url"
    }
}

function Get-MavenUrls {
    param([Parameter(Mandatory = $true)]$Artifact)

    $groupPath = $Artifact.group_id.Replace('.', '/')
    $base = "https://$($script:AllowedHost)/maven2/$groupPath/$($Artifact.artifact_id)/$($Artifact.version)"
    $jarUrl = "$base/$($Artifact.filename)"
    return [pscustomobject]@{
        jar_url = $jarUrl
        checksum_url = "$jarUrl.$($Artifact.upstream_checksum_extension)"
        secondary_checksum_url = if ([string]::IsNullOrWhiteSpace($Artifact.secondary_checksum_extension)) { $null } else { "$jarUrl.$($Artifact.secondary_checksum_extension)" }
    }
}

function Invoke-MavenDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$Destination
    )

    Assert-AllowedUrl -Url $Url
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $Destination -TimeoutSec 60 -MaximumRedirection 0
}

function Get-UpstreamChecksum {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$ExpectedFilename,
        [Parameter(Mandatory = $true)][ValidateSet('SHA1', 'SHA256', 'SHA512')][string]$Algorithm,
        [Parameter(Mandatory = $true)][string]$ExpectedChecksum
    )

    Assert-AllowedUrl -Url $Url
    if ($Algorithm -notin $script:AllowedChecksumAlgorithms) {
        throw "Checksum algorithm is not allowed: $Algorithm"
    }
    $expectedLength = switch ($Algorithm) {
        'SHA1' { 40 }
        'SHA256' { 64 }
        'SHA512' { 128 }
    }
    if ($ExpectedChecksum -notmatch "^[0-9a-fA-F]{$expectedLength}$") {
        throw "Pinned checksum has invalid length for $($Algorithm): $Url"
    }

    $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 30 -MaximumRedirection 0
    if ($response.StatusCode -ne 200) {
        throw "Checksum request failed with HTTP status $($response.StatusCode): $Url"
    }

    $lines = @($response.Content -split "`r?`n" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if ($lines.Count -ne 1) {
        throw "Upstream checksum response must contain exactly one non-empty line: $Url"
    }

    $match = [regex]::Match($lines[0].Trim(), "^(?<hash>[0-9a-fA-F]{$expectedLength})(?:\s+\*?(?<filename>[^\s]+))?$")
    if (-not $match.Success -or
        ($match.Groups['filename'].Success -and $match.Groups['filename'].Value -ne $ExpectedFilename)) {
        throw "Upstream checksum is missing or invalid: $Url"
    }

    $checksum = $match.Groups['hash'].Value.ToLowerInvariant()
    if ($checksum -ne $ExpectedChecksum.ToLowerInvariant()) {
        throw "Upstream checksum does not match pinned checksum: $Url"
    }

    return $checksum
}

function Ensure-ZipAssembly {
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem -ErrorAction Stop
    }
    catch {
        throw "System.IO.Compression.FileSystem is required for ZIP validation: $($_.Exception.Message)"
    }
}

function Test-ZipIntegrity {
    param([Parameter(Mandatory = $true)][string]$Path)

    if ((Get-Item -LiteralPath $Path).Length -le 0) {
        throw "Downloaded file is empty: $Path"
    }

    $archive = $null
    try {
        Ensure-ZipAssembly
        $archive = [System.IO.Compression.ZipFile]::OpenRead($Path)
        foreach ($entry in $archive.Entries) {
            $stream = $null
            try {
                $stream = $entry.Open()
                $buffer = New-Object byte[] 8192
                while ($stream.Read($buffer, 0, $buffer.Length) -gt 0) { }
            }
            finally {
                if ($null -ne $stream) { $stream.Dispose() }
            }
        }
    }
    finally {
        if ($null -ne $archive) { $archive.Dispose() }
    }

    return 'PASS'
}

function Get-EmbeddedMetadataStatus {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)]$Artifact
    )

    $archive = $null
    try {
        Ensure-ZipAssembly
        $archive = [System.IO.Compression.ZipFile]::OpenRead($Path)
        $metadataPath = "META-INF/maven/$($Artifact.group_id)/$($Artifact.artifact_id)/pom.properties"
        $entry = $archive.GetEntry($metadataPath)

        if ($null -eq $entry) { return 'NOT_AVAILABLE' }

        $reader = $null
        try {
            $reader = New-Object System.IO.StreamReader($entry.Open())
            $content = $reader.ReadToEnd()
        }
        finally {
            if ($null -ne $reader) { $reader.Dispose() }
        }

        $nameMatch = [regex]::Match($content, '(?m)^artifactId=(.+)$')
        $groupMatch = [regex]::Match($content, '(?m)^groupId=(.+)$')
        $versionMatch = [regex]::Match($content, '(?m)^version=(.+)$')
        if (-not $groupMatch.Success -or -not $nameMatch.Success -or -not $versionMatch.Success) { return 'NOT_AVAILABLE' }

        if ($groupMatch.Groups[1].Value.Trim() -ne $Artifact.group_id -or
            $nameMatch.Groups[1].Value.Trim() -ne $Artifact.artifact_id -or
            $versionMatch.Groups[1].Value.Trim() -ne $Artifact.version) {
            return 'MISMATCH'
        }

        return 'PASS'
    }
    finally {
        if ($null -ne $archive) { $archive.Dispose() }
    }
}

function Get-Sha256 {
    param([Parameter(Mandatory = $true)][string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-LocalChecksum {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][ValidateSet('SHA1', 'SHA256', 'SHA512')][string]$Algorithm
    )

    return (Get-FileHash -LiteralPath $Path -Algorithm $Algorithm).Hash.ToLowerInvariant()
}

function Read-DependencyLock {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)]$ExpectedArtifacts
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return @{} }

    $lockItem = Get-Item -LiteralPath $Path -Force
    if (($lockItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Dependency lock is a reparse point: $Path"
    }

    try {
        $lock = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    }
    catch {
        throw "Dependency lock is not valid JSON: $Path"
    }

    if ($null -eq $lock.artifacts -or @($lock.artifacts).Count -ne $ExpectedArtifacts.Count) {
        throw "Dependency lock does not contain exactly the expected artifact set: $Path"
    }

    $entries = @{}
    foreach ($artifact in $ExpectedArtifacts) {
        $key = "$($artifact.group_id):$($artifact.artifact_id):$($artifact.version)"
        $entry = @($lock.artifacts | Where-Object {
            $_.group_id -eq $artifact.group_id -and
            $_.artifact_id -eq $artifact.artifact_id -and
            $_.version -eq $artifact.version
        })

        if ($entry.Count -ne 1) { throw "Dependency lock entry is missing or duplicated: $key" }
        $entry = $entry[0]
        if ($entry.filename -ne $artifact.filename) { throw "Dependency lock filename mismatch: $key" }
        if ($entry.upstream_checksum_algorithm -ne $artifact.upstream_checksum_algorithm) { throw "Dependency lock algorithm mismatch: $key" }
        $primaryLength = switch ($artifact.upstream_checksum_algorithm) {
            'SHA1' { 40 }
            'SHA256' { 64 }
            'SHA512' { 128 }
        }
        if ($entry.upstream_checksum -notmatch "^[0-9a-fA-F]{$primaryLength}$" -or
            $entry.upstream_checksum.ToLowerInvariant() -ne $artifact.expected_upstream_checksum) {
            throw "Dependency lock upstream checksum is invalid or not pinned: $key"
        }
        if ($entry.local_checksum_using_upstream_algorithm -notmatch "^[0-9a-fA-F]{$primaryLength}$" -or
            $entry.local_checksum_using_upstream_algorithm.ToLowerInvariant() -ne $entry.upstream_checksum.ToLowerInvariant()) {
            throw "Dependency lock local algorithm checksum is missing or inconsistent: $key"
        }
        if ($entry.local_sha256 -notmatch '^[0-9a-fA-F]{64}$') {
            throw "Dependency lock local SHA256 is invalid: $key"
        }
        if (-not [string]::IsNullOrWhiteSpace($artifact.secondary_checksum_algorithm)) {
            if ($entry.secondary_upstream_checksum_algorithm -ne $artifact.secondary_checksum_algorithm -or
                $entry.secondary_upstream_checksum -notmatch '^[0-9a-fA-F]{64}$' -or
                $entry.secondary_upstream_checksum.ToLowerInvariant() -ne $artifact.expected_secondary_checksum -or
                $entry.secondary_local_checksum -notmatch '^[0-9a-fA-F]{64}$' -or
                $entry.secondary_local_checksum.ToLowerInvariant() -ne $entry.secondary_upstream_checksum.ToLowerInvariant()) {
                throw "Dependency lock secondary checksum is invalid or not pinned: $key"
            }
        }
        $entries[$key] = $entry
    }

    return $entries
}

function Assert-StagingDiskSpace {
    param([Parameter(Mandatory = $true)][string]$Path)

    $driveName = ([System.IO.Path]::GetPathRoot($Path)).TrimEnd('\').TrimEnd(':')
    $drive = Get-PSDrive -Name $driveName -ErrorAction Stop
    if ($drive.Free -lt 100MB) {
        throw "Insufficient free disk space for controlled staging on drive $driveName"
    }
}

function Assert-DestinationDiskSpace {
    param(
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)]$Results
    )

    $totalBytes = [int64]0
    foreach ($result in $Results | Where-Object { -not $_.reused }) {
        $totalBytes += [int64]$result.size_bytes
    }

    $driveName = ([System.IO.Path]::GetPathRoot($Destination)).TrimEnd('\').TrimEnd(':')
    $drive = Get-PSDrive -Name $driveName -ErrorAction Stop
    if ($drive.Free -lt $totalBytes) {
        throw "Destination volume does not have enough free space for new artifacts"
    }
}

function Assert-FinalArtifacts {
    param(
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)]$ExpectedResults
    )

    $expectedNames = @($ExpectedResults | ForEach-Object { $_.filename })
    $actualFiles = @(Get-ChildItem -LiteralPath $Destination -Force -File)
    $unexpected = @($actualFiles | Where-Object { $_.Name -notin $expectedNames })
    if ($unexpected.Count -gt 0 -or $actualFiles.Count -ne $expectedNames.Count) {
        throw "Final destination does not contain exactly the expected artifact set"
    }

    foreach ($result in $ExpectedResults) {
        $path = Join-Path $Destination $result.filename
        $item = Get-Item -LiteralPath $path -Force
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Final artifact is a reparse point: $path"
        }
        if ($item.Length -le 0 -or (Get-Sha256 -Path $path) -ne $result.local_sha256) {
            throw "Final artifact verification failed: $path"
        }
    }
}

function Invoke-SafeRollback {
    param([Parameter(Mandatory = $true)][string]$Destination)

    foreach ($record in $script:PublishedRecords) {
        if (-not $record.published) { continue }
        try {
            $destinationRoot = [System.IO.Path]::GetFullPath($Destination).TrimEnd('\') + '\'
            $path = [System.IO.Path]::GetFullPath($record.destination_path)
            if (-not $path.StartsWith($destinationRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Rollback path is outside dedicated JAR directory"
            }
            if (-not $path.Equals([System.IO.Path]::GetFullPath((Join-Path $Destination $record.filename)), [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Rollback path does not match the recorded artifact"
            }
            if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
                throw "Rollback artifact is missing"
            }
            $item = Get-Item -LiteralPath $path -Force
            if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Rollback artifact is a reparse point"
            }
            if ((Get-Sha256 -Path $path) -ne $record.expected_sha256) {
                throw "Rollback checksum does not match recorded execution artifact"
            }
            Remove-Item -LiteralPath $path -Force
            $record.rollback_status = 'REMOVED'
        }
        catch {
            $record.rollback_status = 'MANUAL_REVIEW_REQUIRED'
        }
    }
}

try {
    $script:FailedStage = 'PATH_VALIDATION'
    $repositoryRoot = Resolve-RepositoryRoot
    $destinationRelative = 'streaming\dependencies\jars'
    $destination = Join-Path $repositoryRoot $destinationRelative
    $script:Destination = $destination
    $lockPath = Join-Path $repositoryRoot 'streaming\dependencies\dependencies.lock.json'

    Assert-SafePath -Path $destination -RepositoryRoot $repositoryRoot -ExpectedRelativePath $destinationRelative
    $script:LockEntries = Read-DependencyLock -Path $lockPath -ExpectedArtifacts $artifacts

    if (-not (Test-Path -LiteralPath $destination -PathType Container)) {
        throw "Dedicated JAR directory is missing. Create it in the approved installation step: $destination"
    }

    $tempRoot = [System.IO.Path]::GetTempPath()
    $script:StagingRoot = Join-Path $tempRoot ("tlcn-kafka-jars-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $script:StagingRoot -Force | Out-Null
    $script:FailedStage = 'STAGING_PREPARATION'
    Assert-StagingDiskSpace -Path $script:StagingRoot

    $checksumEvidence = @{}
    $script:FailedStage = 'CHECKSUM_PREFLIGHT'
    foreach ($artifact in $artifacts) {
        $script:FailedArtifact = $artifact.filename
        $urls = Get-MavenUrls -Artifact $artifact
        $primary = Get-UpstreamChecksum -Url $urls.checksum_url -ExpectedFilename $artifact.filename -Algorithm $artifact.upstream_checksum_algorithm -ExpectedChecksum $artifact.expected_upstream_checksum
        $secondary = $null
        if (-not [string]::IsNullOrWhiteSpace($artifact.secondary_checksum_algorithm)) {
            $secondary = Get-UpstreamChecksum -Url $urls.secondary_checksum_url -ExpectedFilename $artifact.filename -Algorithm $artifact.secondary_checksum_algorithm -ExpectedChecksum $artifact.expected_secondary_checksum
        }
        $key = "$($artifact.group_id):$($artifact.artifact_id):$($artifact.version)"
        $checksumEvidence[$key] = [pscustomobject]@{
            urls = $urls
            upstream_checksum = $primary
            secondary_upstream_checksum = $secondary
            pinned_checksum_match = $true
        }
    }

    $script:FailedStage = 'ARTIFACT_VERIFICATION'
    foreach ($artifact in $artifacts) {
        $script:FailedArtifact = $artifact.filename
        $key = "$($artifact.group_id):$($artifact.artifact_id):$($artifact.version)"
        $evidence = $checksumEvidence[$key]
        $urls = $evidence.urls
        $destinationPath = Join-Path $destination $artifact.filename
        $stagedPath = Join-Path $script:StagingRoot $artifact.filename

        if (Test-Path -LiteralPath $destinationPath) {
            $item = Get-Item -LiteralPath $destinationPath -Force
            if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Existing destination artifact is a reparse point: $destinationPath"
            }
            $localAlgorithmChecksum = Get-LocalChecksum -Path $destinationPath -Algorithm $artifact.upstream_checksum_algorithm
            $localSha256 = Get-Sha256 -Path $destinationPath
            if ($localAlgorithmChecksum -ne $evidence.upstream_checksum) { throw "Existing artifact checksum mismatch: $destinationPath" }
            $secondaryLocal = $null
            if (-not [string]::IsNullOrWhiteSpace($artifact.secondary_checksum_algorithm)) {
                $secondaryLocal = Get-LocalChecksum -Path $destinationPath -Algorithm $artifact.secondary_checksum_algorithm
                if ($secondaryLocal -ne $evidence.secondary_upstream_checksum) { throw "Existing secondary checksum mismatch: $destinationPath" }
            }
            $zipStatus = Test-ZipIntegrity -Path $destinationPath
            $metadataStatus = Get-EmbeddedMetadataStatus -Path $destinationPath -Artifact $artifact
            if ($metadataStatus -eq 'MISMATCH') { throw "Embedded metadata mismatch: $destinationPath" }
            $script:Results.Add([pscustomobject]@{
                group_id = $artifact.group_id; artifact_id = $artifact.artifact_id; version = $artifact.version
                filename = $artifact.filename; source_url = $urls.jar_url; upstream_checksum_url = $urls.checksum_url; secondary_upstream_checksum_url = $urls.secondary_checksum_url
                upstream_checksum_algorithm = $artifact.upstream_checksum_algorithm; expected_upstream_checksum = $artifact.expected_upstream_checksum
                upstream_checksum = $evidence.upstream_checksum; local_checksum_using_upstream_algorithm = $localAlgorithmChecksum
                local_sha256 = $localSha256; upstream_checksum_match = ($localAlgorithmChecksum -eq $evidence.upstream_checksum)
                pinned_checksum_match = $evidence.pinned_checksum_match; secondary_upstream_checksum_algorithm = $artifact.secondary_checksum_algorithm
                secondary_expected_upstream_checksum = $artifact.expected_secondary_checksum; secondary_upstream_checksum = $evidence.secondary_upstream_checksum
                secondary_local_checksum = $secondaryLocal; size_bytes = $item.Length; zip_integrity_status = $zipStatus
                embedded_metadata_status = $metadataStatus; reused = $true; downloaded = $false
                published = $false; verification_status = 'PASS'
            })
            continue
        }

        Invoke-MavenDownload -Url $urls.jar_url -Destination $stagedPath
        $script:ArtifactDownloadedCount++
        $stagedItem = Get-Item -LiteralPath $stagedPath -Force
        if ($stagedItem.Length -le 0) { throw "Downloaded artifact is empty: $($artifact.filename)" }
        $zipStatus = Test-ZipIntegrity -Path $stagedPath
        $metadataStatus = Get-EmbeddedMetadataStatus -Path $stagedPath -Artifact $artifact
        if ($metadataStatus -eq 'MISMATCH') { throw "Embedded metadata mismatch: $($artifact.filename)" }
        $localAlgorithmChecksum = Get-LocalChecksum -Path $stagedPath -Algorithm $artifact.upstream_checksum_algorithm
        $localSha256 = Get-Sha256 -Path $stagedPath
        if ($localAlgorithmChecksum -ne $evidence.upstream_checksum) { throw "Checksum mismatch: $($artifact.filename)" }
        $secondaryLocal = $null
        if (-not [string]::IsNullOrWhiteSpace($artifact.secondary_checksum_algorithm)) {
            $secondaryLocal = Get-LocalChecksum -Path $stagedPath -Algorithm $artifact.secondary_checksum_algorithm
            if ($secondaryLocal -ne $evidence.secondary_upstream_checksum) { throw "Secondary checksum mismatch: $($artifact.filename)" }
        }

        $script:Results.Add([pscustomobject]@{
            group_id = $artifact.group_id; artifact_id = $artifact.artifact_id; version = $artifact.version
            filename = $artifact.filename; source_url = $urls.jar_url; upstream_checksum_url = $urls.checksum_url; secondary_upstream_checksum_url = $urls.secondary_checksum_url
            upstream_checksum_algorithm = $artifact.upstream_checksum_algorithm; expected_upstream_checksum = $artifact.expected_upstream_checksum
            upstream_checksum = $evidence.upstream_checksum; local_checksum_using_upstream_algorithm = $localAlgorithmChecksum
            local_sha256 = $localSha256; upstream_checksum_match = ($localAlgorithmChecksum -eq $evidence.upstream_checksum)
            pinned_checksum_match = $evidence.pinned_checksum_match; secondary_upstream_checksum_algorithm = $artifact.secondary_checksum_algorithm
            secondary_expected_upstream_checksum = $artifact.expected_secondary_checksum; secondary_upstream_checksum = $evidence.secondary_upstream_checksum
            secondary_local_checksum = $secondaryLocal; size_bytes = $stagedItem.Length; zip_integrity_status = $zipStatus
            embedded_metadata_status = $metadataStatus; reused = $false; downloaded = $true
            published = $false; verification_status = 'PASS'
        })
    }

    $script:FailedStage = 'PUBLISH_PREPARATION'
    Assert-DestinationDiskSpace -Destination $destination -Results $script:Results

    $destinationItem = Get-Item -LiteralPath $destination -Force
    if (($destinationItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Destination directory became a reparse point before publish"
    }

    $script:FailedStage = 'PUBLISH'
    foreach ($result in $script:Results) {
        if (-not $result.reused) {
            $source = Join-Path $script:StagingRoot $result.filename
            $target = Join-Path $destination $result.filename
            $sourceVolume = [System.IO.Path]::GetPathRoot($source)
            $destinationVolume = [System.IO.Path]::GetPathRoot($target)
            if (-not $sourceVolume.Equals($destinationVolume, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Staging and destination are on different volumes; refusing non-atomic publish"
            }
            if (Test-Path -LiteralPath $target) {
                throw "Destination appeared during publish; refusing overwrite: $target"
            }
            [System.IO.File]::Move($source, $target)
            $script:PublishedRecords.Add([pscustomobject]@{
                filename = $result.filename
                destination_path = $target
                expected_sha256 = $result.local_sha256
                published = $true
                rollback_status = 'NOT_REQUIRED'
            })
            $result.published = $true
        }
    }

    $script:FailedStage = 'POST_PUBLISH_VERIFICATION'
    Assert-FinalArtifacts -Destination $destination -ExpectedResults $script:Results

    if (Test-Path -LiteralPath $script:StagingRoot) {
        Remove-Item -LiteralPath $script:StagingRoot -Recurse -Force
    }
    $script:StagingCleanupStatus = 'PASS'

    $summary = [pscustomobject]@{
        ARTIFACT_TOTAL = $script:Results.Count
        ARTIFACT_VERIFIED = @($script:Results | Where-Object { $_.verification_status -eq 'PASS' }).Count
        ARTIFACT_DOWNLOADED = $script:ArtifactDownloadedCount
        ARTIFACT_REUSED = @($script:Results | Where-Object { $_.reused }).Count
        ARTIFACT_PUBLISHED = @($script:Results | Where-Object { $_.published }).Count
        ARTIFACT_FAILED = 0
        UPSTREAM_CHECKSUM_MATCH = 'PASS'
        ZIP_INTEGRITY_STATUS = 'PASS'
        INSTALLATION_STATUS = 'PASS'
        STAGING_CLEANUP_STATUS = $script:StagingCleanupStatus
        EXIT_CODE = 0
    }
    $script:Results | ForEach-Object { Write-Output ($_ | ConvertTo-Json -Compress) }
    Write-Output ($summary | ConvertTo-Json -Compress)
}
catch {
    $errorRecord = $_
    $originalError = $errorRecord.Exception.Message
    $invocation = $errorRecord.InvocationInfo
    $errorId = $errorRecord.FullyQualifiedErrorId
    $exceptionType = $errorRecord.Exception.GetType().FullName
    $scriptLineNumber = $invocation.ScriptLineNumber
    $commandName = $invocation.MyCommand.Name
    $scriptStackTrace = $errorRecord.ScriptStackTrace
    $rollbackDestination = $script:Destination
    if ($null -ne $rollbackDestination) {
        Invoke-SafeRollback -Destination $rollbackDestination
    }
    try {
        if ($null -ne $script:StagingRoot -and (Test-Path -LiteralPath $script:StagingRoot)) {
            Remove-Item -LiteralPath $script:StagingRoot -Recurse -Force
        }
        $script:StagingCleanupStatus = 'PASS'
    }
    catch {
        $script:StagingCleanupStatus = 'FAIL'
    }
    $summary = [pscustomobject]@{
        ARTIFACT_TOTAL = $artifacts.Count
        ARTIFACT_VERIFIED = @($script:Results | Where-Object { $_.verification_status -eq 'PASS' }).Count
        ARTIFACT_DOWNLOADED = $script:ArtifactDownloadedCount
        ARTIFACT_REUSED = @($script:Results | Where-Object { $_.reused }).Count
        ARTIFACT_PUBLISHED = 0
        ARTIFACT_FAILED = $artifacts.Count - @($script:Results | Where-Object { $_.verification_status -eq 'PASS' }).Count
        UPSTREAM_CHECKSUM_MATCH = 'FAIL_OR_NOT_COMPLETED'
        ZIP_INTEGRITY_STATUS = 'FAIL_OR_NOT_COMPLETED'
        INSTALLATION_STATUS = 'FAIL'
        STAGING_CLEANUP_STATUS = $script:StagingCleanupStatus
        EXIT_CODE = 1
        ERROR = $originalError
        ERROR_ID = $errorId
        EXCEPTION_TYPE = $exceptionType
        SCRIPT_LINE_NUMBER = $scriptLineNumber
        COMMAND_NAME = $commandName
        SCRIPT_STACK_TRACE = $scriptStackTrace
        FAILED_STAGE = $script:FailedStage
        FAILED_ARTIFACT = $script:FailedArtifact
        ROLLBACK_STATUS = @($script:PublishedRecords | ForEach-Object { $_.rollback_status })
    }
    Write-Output ($summary | ConvertTo-Json -Compress)
    exit 1
}
finally {
    try {
        if ($null -ne $script:StagingRoot -and (Test-Path -LiteralPath $script:StagingRoot)) {
            Remove-Item -LiteralPath $script:StagingRoot -Recurse -Force
        }
    }
    catch {
        $script:StagingCleanupStatus = 'FAIL'
    }
}
