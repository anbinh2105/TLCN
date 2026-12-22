# Read-only Gold quality audit. No Spark, Docker, credentials or ML runner required.
[CmdletBinding()]
param(
    [ValidateSet('train-validation', 'train', 'validation')]
    [string]$Scope = 'train-validation',
    [string]$PythonExecutable = '',
    [string]$OutputDirectory = '',
    [switch]$Help
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$auditScript = Join-Path $PSScriptRoot 'src\audit_gold.py'
if (-not (Test-Path -LiteralPath $auditScript -PathType Leaf)) {
    throw "Audit source not found: $auditScript"
}
if (-not $PythonExecutable) {
    $localPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localPython -PathType Leaf) {
        $PythonExecutable = $localPython
    } else {
        $PythonExecutable = (Get-Command python -ErrorAction Stop).Source
    }
}
$auditArgs = @('-B', '-X', 'utf8', $auditScript, '--project-root', $projectRoot)
if ($Help) {
    $auditArgs += '--help'
} else {
    Write-Output "Gold quality audit scope: $Scope. Mixed source decoding is authorized only for this audit; Test analysis and export are prohibited."
    $auditArgs += @('--scope', $Scope)
    if ($OutputDirectory) {
        # Python verifies this is a new path under ml/outputs/audit and refuses overwrite.
        $auditArgs += @('--output', $OutputDirectory)
    }
}
& $PythonExecutable @auditArgs
if ($LASTEXITCODE -ne 0) {
    throw "Gold quality audit did not PASS (exit $LASTEXITCODE). Inspect BLOCKED/REVIEW evidence; do not widen scope to Test."
}
