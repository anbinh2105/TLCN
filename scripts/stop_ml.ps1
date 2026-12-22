[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
# Load shared helpers only; this does not start services.
. (Join-Path $PSScriptRoot 'start_ml.ps1') -LibraryOnly

function Stop-Managed([string]$Name) {
    $records = @($script:State.Processes | Where-Object { $_.Name -eq $Name })
    foreach ($r in $records) {
        $p = Recorded-Process $r
        if ($null -eq $p) {
            if ((Listener ([int]$r.Port)).Count -gt 0) {
                throw "$Name listener still exists but PID identity cannot be verified. Close its console manually, then rerun stop_ml.ps1. No process was killed."
            }
            continue
        }
        Write-Host "Stopping tracked $Name PID $($p.Id)"
        # Windows console services may not support a clean external stop.
        # Terminate only the verified launcher and its descendants, never all Python processes.
        & taskkill.exe /PID $p.Id /T /F | Out-Host
        if ($LASTEXITCODE -ne 0 -and (Recorded-Process $r)) { throw "Could not stop $Name." }
        Wait-Ready "${Name}_PORT_RELEASED" { (Listener ([int]$r.Port)).Count -eq 0 } 25
    }
    $script:State.Processes = @($script:State.Processes | Where-Object { $_.Name -ne $Name })
    Save-State
}
try {
    Open-State
    $hasAirflow = $script:State.PauseBackup -or @($script:State.AirflowStarted).Count -gt 0
    $hasFastAPI = @($script:State.Processes | Where-Object { $_.Name -eq 'FastAPI' -and (Recorded-Process $_) }).Count -gt 0
    if ($hasAirflow -or $hasFastAPI) {
        if (Docker-Ready) {
            $modelRuns = @(& docker ps --filter "ancestor=$script:ModelImage" --format '{{.ID}}')
            if ($LASTEXITCODE -ne 0) { throw 'Could not check active ML model containers.' }
            if ($modelRuns.Count -gt 0) { throw 'An ML model container is running. Finish inference before stopping.' }
            if (Container-Running $script:Pg) { Require-IdleAirflow }
        } elseif ($hasAirflow) { throw 'Docker is unavailable. Start Docker Desktop before restoring/stopping managed Airflow services.' }
        elseif ($hasFastAPI) { throw 'Docker is unavailable; cannot verify inference is idle. Stop the FastAPI console manually if needed.' }
    }
    if ($script:State.PauseBackup) { Restore-Isolation }
    if (@($script:State.AirflowStarted).Count -gt 0 -and (Container-Running $script:Scheduler)) {
        throw 'Scheduler is running outside the isolated ML session. Shared Airflow services will not be stopped.'
    }
    foreach ($name in @('Streamlit','MLflow','FastAPI')) { Stop-Managed $name }
    foreach ($name in @($script:Scheduler,$script:Processor,$script:Api,$script:Pg)) {
        if ($script:State.AirflowStarted -contains $name) {
            Stop-Container $name
            $script:State.AirflowStarted = @($script:State.AirflowStarted | Where-Object { $_ -ne $name })
            Save-State
        }
    }
    Write-Host 'STOP_ML_COMPLETED=True' -ForegroundColor Green
    Write-Host 'Shared data containers, Docker volumes, models and databases were not deleted or stopped.'
    Write-Host 'Services started manually (outside this launcher) were not stopped.'
} finally {
    if ($script:Lock) { $script:Lock.Dispose() }
}
