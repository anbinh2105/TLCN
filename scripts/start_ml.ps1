[CmdletBinding()]
param(
    [ValidateSet('Inference','MLflow','AirflowUI','AirflowRun')]
    [string]$Mode = 'Inference',
    [switch]$LibraryOnly
)
$ErrorActionPreference = 'Stop'
$script:Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$script:Python = Join-Path $script:Root '.venv-ml\Scripts\python.exe'
$script:MLflow = Join-Path $script:Root '.venv-ml\Scripts\mlflow.exe'
$script:DemoDir = Join-Path $env:LOCALAPPDATA 'TLCN-Backups\MLflow-Demo-20261217-164450'
$script:Runtime = Join-Path $env:LOCALAPPDATA 'TLCN-ML-Launcher'
$script:StatePath = Join-Path $script:Runtime 'state.json'
$script:DagId = 'ml_final_v1_gold_inference'
$script:Pg = 'tlcn-airflow-postgres-1'
$script:Api = 'tlcn-airflow-apiserver-1'
$script:Processor = 'tlcn-airflow-dag-processor-1'
$script:Scheduler = 'tlcn-airflow-scheduler-1'
$script:DataContainers = @('cantho-flood-minio','cantho-flood-postgres','cantho-flood-hive-metastore','cantho-flood-trino')
$script:ModelImage = 'sha256:e58aa0a0ffe771fb8d6d0e030ec2bffc4a9033b1a82f2c54cc6b96a5aedacecc'

function Open-State {
    New-Item -ItemType Directory -Path $script:Runtime -Force | Out-Null
    $script:Lock = [IO.File]::Open((Join-Path $script:Runtime 'launcher.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    if (Test-Path -LiteralPath $script:StatePath) {
        $script:State = Get-Content -LiteralPath $script:StatePath -Raw | ConvertFrom-Json
        if ($script:State.Root -ne $script:Root) { throw 'Launcher state belongs to a different project.' }
    } else {
        $script:State = [pscustomobject]@{ Root=$script:Root; Processes=@(); AirflowStarted=@(); PauseBackup=$null }
    }
}
function Save-State {
    $tmp = $script:StatePath + '.tmp'
    [IO.File]::WriteAllText($tmp, ($script:State | ConvertTo-Json -Depth 8), [Text.Encoding]::UTF8)
    if (Test-Path -LiteralPath $script:StatePath) { [IO.File]::Replace($tmp,$script:StatePath,($script:StatePath + '.bak')) }
    else { [IO.File]::Move($tmp,$script:StatePath) }
}
function Ram-Free { (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB }
function Require-Ram([double]$Minimum) {
    $free = Ram-Free
    Write-Host ('AVAILABLE_RAM_GIB={0:N2}' -f $free)
    if ($free -lt $Minimum) { throw "Insufficient RAM (need $Minimum GiB available). Close unused apps and retry." }
}
function Wait-Ready([string]$Name,[scriptblock]$Probe,[int]$Seconds=90) {
    $until = (Get-Date).AddSeconds($Seconds)
    do {
        try { if (& $Probe) { Write-Host "$Name=READY"; return } } catch { }
        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $until)
    throw "$Name did not become ready. Inspect its console/logs; do not start duplicate processes."
}
function Docker-Ready {
    try { $null = & docker info --format '{{.ServerVersion}}' 2>$null; return ($LASTEXITCODE -eq 0) } catch { return $false }
}
function Ensure-Docker {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker CLI not found.' }
    if (-not (Docker-Ready)) {
        $desktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
        if (-not (Test-Path $desktop)) { throw 'Start Docker Desktop manually, then run this script again.' }
        Start-Process -FilePath $desktop
        Wait-Ready 'DOCKER' { Docker-Ready } 120
    }
}
function Container-Running([string]$Name) {
    $v = & docker inspect --format '{{.State.Running}}' $Name
    if ($LASTEXITCODE -ne 0) { throw "Cannot inspect container $Name" }
    return ($v -eq 'true')
}
function Start-Container([string]$Name,[switch]$OwnAirflow) {
    if (-not (Container-Running $Name)) {
        if ($OwnAirflow -and $script:State.AirflowStarted -notcontains $Name) {
            $script:State.AirflowStarted = @($script:State.AirflowStarted) + @($Name)
            Save-State
        }
        & docker start $Name | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Could not start $Name" }
    } else { Write-Host "$Name already running" }
}
function Stop-Container([string]$Name) {
    if (Container-Running $Name) {
        & docker stop $Name | Out-Host
        if ($LASTEXITCODE -ne 0 -or (Container-Running $Name)) { throw "Could not stop $Name" }
    }
}
function Start-Data {
    foreach ($name in $script:DataContainers) {
        Start-Container $name
        if ($name -eq 'cantho-flood-postgres') {
            Wait-Ready 'LAKEHOUSE_POSTGRES' {
                $null = & docker exec cantho-flood-postgres pg_isready -q 2>$null
                $LASTEXITCODE -eq 0
            } 90
        }
    }
    Wait-Ready 'TRINO_HTTP' {
        $r = Invoke-RestMethod 'http://127.0.0.1:8080/v1/info' -TimeoutSec 5
        $r.coordinator -eq $true
    } 120
}
function Listener([int]$Port) {
    return @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
}
function Recorded-Process($Record) {
    try {
        $p = Get-Process -Id ([int]$Record.Pid) -ErrorAction Stop
        if ($p.StartTime.ToUniversalTime().Ticks.ToString() -eq [string]$Record.Ticks -and
            $p.Path -eq [string]$Record.Path) { return $p }
    } catch { }
    return $null
}
function Start-Managed([string]$Name,[int]$Port,[string]$Exe,[string]$Arguments,[string]$WorkingDir) {
    $records = @($script:State.Processes | Where-Object { $_.Name -eq $Name })
    foreach ($r in $records) {
        if (Recorded-Process $r) {
            Write-Host "$Name already managed; reusing."
            return
        }
    }
    $script:State.Processes = @($script:State.Processes | Where-Object { $_.Name -ne $Name })
    Save-State
    if ((Listener $Port).Count -gt 0) {
        throw "Port $Port is already occupied by an unmanaged process. Stop its original console with Ctrl+C first."
    }
    if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) { throw "Missing executable: $Exe" }
    $p = Start-Process -FilePath $Exe -ArgumentList $Arguments -WorkingDirectory $WorkingDir -PassThru
    $record = $null

    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        $p.Refresh()

        if ($p.HasExited) {
            throw "$Name exited during startup. Inspect its console."
        }

        try {
            $fresh = Get-Process -Id $p.Id -ErrorAction Stop
            $exePath = $fresh.Path

            if ($exePath -and -not $p.HasExited -and
                $fresh.StartTime.ToUniversalTime().Ticks -eq
                $p.StartTime.ToUniversalTime().Ticks) {

                $record = [pscustomobject]@{
                    Name = $Name
                    Port = $Port
                    Pid = $fresh.Id
                    Ticks = $fresh.StartTime.ToUniversalTime().Ticks.ToString()
                    Path = $exePath
                }

                break
            }
        } catch {
        }

        Start-Sleep -Milliseconds 250
    }

    if ($null -eq $record) {
        throw "$Name started but executable identity remains unavailable. Stop its console manually."
    }
    $script:State.Processes = @($script:State.Processes) + @($record)
    Save-State
    Write-Host "$Name started (PID $($p.Id)). Keep its console open."
}
function Start-FastAPI {
    $env:TLCN_INFERENCE_RELOCATION = '1'
    $env:TLCN_GOLD_SOURCE = 'trino'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:OMP_NUM_THREADS = '2'
    $env:OPENBLAS_NUM_THREADS = '2'
    $env:MKL_NUM_THREADS = '2'
    Remove-Item Env:TLCN_GOLD_PARQUET -ErrorAction SilentlyContinue
    Start-Managed 'FastAPI' 8000 $script:Python '-B -m uvicorn ml.inference_v1.app:app --host 127.0.0.1 --port 8000 --workers 1' $script:Root
    Wait-Ready 'FASTAPI_TRINO' {
        $h = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 10
        $h.status -eq 'ok' -and $h.source_type -eq 'trino' -and $h.source_available -eq $true
    } 120
}
function Read-AirflowDb([string]$Sql) {
    $out = $Sql | & docker exec -i $script:Pg sh -c 'exec psql -X -At -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
    if ($LASTEXITCODE -ne 0) { throw 'Airflow metadata query failed.' }
    return (($out -join "`n").Trim())
}
function Require-IdleAirflow {
    $r = Read-AirflowDb "SELECT COUNT(*) FROM dag_run WHERE state IN ('queued','running');"
    $t = Read-AirflowDb "SELECT COUNT(*) FROM task_instance WHERE state IN ('queued','running','scheduled','restarting','up_for_retry','up_for_reschedule','deferred');"
    if ([int]$r -ne 0 -or [int]$t -ne 0) { throw 'Active Airflow runs/tasks exist. Finish them before changing the scheduler or pause state.' }
}
function Dag-States { return @((Read-AirflowDb 'SELECT dag_id,is_paused FROM dag ORDER BY dag_id;') -split '\r?\n') }
function Set-DagPause([string]$Dag,[bool]$Paused) {
    if ($Dag -notmatch '^[A-Za-z0-9_.-]+$') { throw 'Invalid DAG ID.' }
    $action = if ($Paused) { 'pause' } else { 'unpause' }
    & docker exec $script:Api airflow dags $action $Dag -y | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Could not $action $Dag" }
}
function Start-AirflowUI {
    Start-Container $script:Pg -OwnAirflow
    Wait-Ready 'AIRFLOW_POSTGRES' {
        $null = & docker exec $script:Pg pg_isready -q 2>$null
        $LASTEXITCODE -eq 0
    } 90
    Start-Container $script:Api -OwnAirflow
    Start-Container $script:Processor -OwnAirflow
    Wait-Ready 'AIRFLOW_UI' {
        $r = Invoke-WebRequest 'http://127.0.0.1:8089/' -UseBasicParsing -TimeoutSec 8
        $r.StatusCode -eq 200
    } 120
    Wait-Ready 'ML_DAG_REGISTERED' {
        (Read-AirflowDb "SELECT COUNT(*) FROM dag WHERE dag_id='$script:DagId';") -eq '1'
    } 120
}
function Restore-Isolation {
    if (-not $script:State.PauseBackup) { return }
    $backup = [string]$script:State.PauseBackup
    if (-not (Test-Path -LiteralPath $backup -PathType Leaf)) { throw "Pause-state backup missing: $backup" }
    # Recover after a shutdown if the metadata DB/API are not yet running.
    Start-AirflowUI
    Require-IdleAirflow
    if (Container-Running $script:Scheduler) {
        $others = Read-AirflowDb "SELECT COUNT(*) FROM dag WHERE dag_id <> '$script:DagId' AND is_paused=false;"
        if ([int]$others -ne 0) { throw 'Unexpected unpaused DE DAGs. Review Airflow manually before stopping the scheduler.' }
        Stop-Container $script:Scheduler
    }
    $expected = @(Get-Content -LiteralPath $backup)
    $current = @(Dag-States)
    $expectedIds = @($expected | ForEach-Object { ($_ -split '\|')[0] })
    $currentIds = @($current | ForEach-Object { ($_ -split '\|')[0] })
    if (@(Compare-Object $expectedIds $currentIds).Count -ne 0) { throw 'DAG inventory changed; pause-state restoration requires manual review.' }
    foreach ($line in $expected) {
        $parts = $line -split '\|'
        if ($parts.Count -ne 2 -or $parts[1] -notin @('t','f')) { throw 'Invalid pause-state backup.' }
        if ($current -notcontains $line) { Set-DagPause $parts[0] ($parts[1] -eq 't') }
    }
    if (@(Compare-Object $expected @(Dag-States)).Count -ne 0) { throw 'Pause-state restoration did not match backup.' }
    $script:State.PauseBackup = $null
    $script:State.AirflowStarted = @($script:State.AirflowStarted | Where-Object { $_ -ne $script:Scheduler })
    Save-State
    Write-Host 'ORIGINAL_DAG_STATES_RESTORED=True'
}
function Start-AirflowRun {
    if ($script:State.PauseBackup) { throw 'An isolated Airflow session is already recorded. Run stop_ml.ps1 first to restore its pause states.' }
    if (Container-Running $script:Scheduler) { throw 'Scheduler is already running outside this ML session. Do not interrupt DE; stop it safely first.' }
    Require-IdleAirflow
    $states = @(Dag-States)
    if ($states -notcontains "$script:DagId|t" -and $states -notcontains "$script:DagId|f") { throw 'ML DAG not registered.' }
    Require-Ram 4.5
    $backup = Join-Path $script:Runtime ('pause-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff') + '.txt')
    $states | Set-Content -LiteralPath $backup -Encoding ASCII
    $script:State.PauseBackup = $backup
    Save-State
    try {
        foreach ($line in $states) {
            $parts = $line -split '\|'
            if ($parts[1] -eq 'f') { Set-DagPause $parts[0] $true }
        }
        if ((Read-AirflowDb 'SELECT COUNT(*) FROM dag WHERE is_paused=false;') -ne '0') { throw 'Not all DAGs are paused.' }
        Start-Container $script:Scheduler -OwnAirflow
        Start-Sleep -Seconds 10
        if (-not (Container-Running $script:Scheduler)) { throw 'Scheduler exited.' }
        Require-Ram 4.5
        Set-DagPause $script:DagId $false
        $others = Read-AirflowDb "SELECT COUNT(*) FROM dag WHERE dag_id <> '$script:DagId' AND is_paused=false;"
        if ([int]$others -ne 0 -or (Dag-States) -notcontains "$script:DagId|f") { throw 'DAG isolation check failed.' }
        Write-Host 'ML_DAG_READY_FOR_MANUAL_TRIGGER=True'
        Write-Host 'Other DAGs temporarily paused. Run stop_ml.ps1 after inference to restore their original states.'
    } catch {
        $failure = $_
        try { Restore-Isolation } catch { Write-Warning "Restore incomplete. Backup retained: $backup. $($_.Exception.Message)" }
        throw $failure
    }
}

if ($LibraryOnly) { return }
try {
    if (-not (Test-Path -LiteralPath (Join-Path $script:Root 'ml\inference_v1\app.py'))) { throw 'Place both scripts inside TLCN\scripts.' }
    Open-State
    Write-Host "TLCN ML mode: $Mode"
    if ($script:State.PauseBackup) { throw 'Airflow isolation session recorded. Run stop_ml.ps1 before starting another ML mode.' }
    switch ($Mode) {
        'Inference' {
            Require-Ram 2.5
            Ensure-Docker
            Start-Data
            Start-FastAPI
            $env:TLCN_API_URL = 'http://127.0.0.1:8000'
            $env:TLCN_GOLD_SOURCE = 'trino'
            $env:TLCN_API_TIMEOUT_SECONDS = '1800'
            $env:PYTHONPATH = $script:Root
            Start-Managed 'Streamlit' 8501 $script:Python '-B -m streamlit run ml/inference_v1/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false' $script:Root
            Wait-Ready 'STREAMLIT' { (Invoke-WebRequest 'http://127.0.0.1:8501/_stcore/health' -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200 } 90
            Write-Host 'Streamlit: http://127.0.0.1:8501'
            Write-Host 'FastAPI:   http://127.0.0.1:8000/docs'
            if ((Ram-Free) -lt 4.5) { Write-Warning 'UI ready, but free RAM is low. Free at least 4.5 GiB before clicking Predict (engine checks 4 GiB).'}
        }
        'MLflow' {
            Require-Ram 1.5
            $db = Join-Path $script:DemoDir 'mlflow.db'
            if (-not (Test-Path -LiteralPath $db -PathType Leaf)) { throw 'Verified MLflow demo DB not found. Do not create an empty database or use the original DB.' }
            $backend = 'sqlite:///' + ($db -replace '\\','/')
            $argsLine = 'server --backend-store-uri "' + $backend + '" --host 127.0.0.1 --port 5000 --workers 1 --no-serve-artifacts'
            $env:PYTHONDONTWRITEBYTECODE = '1'
            Start-Managed 'MLflow' 5000 $script:MLflow $argsLine $script:DemoDir
            Wait-Ready 'MLFLOW' { (Invoke-WebRequest 'http://127.0.0.1:5000/' -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200 } 120
            Write-Host 'MLflow: http://127.0.0.1:5000'
        }
        'AirflowUI' {
            Require-Ram 2.5
            Ensure-Docker
            Start-AirflowUI
            Write-Host 'Airflow: http://127.0.0.1:8089'
            Write-Host 'Scheduler is not started by this mode. View DAGs/history only.'
        }
        'AirflowRun' {
            Require-Ram 4.5
            Ensure-Docker
            if (Container-Running $script:Scheduler) { throw 'Existing scheduler is running. Do not interrupt DE.' }
            Start-Data
            Start-FastAPI
            Start-AirflowUI
            Start-AirflowRun
            Write-Host 'Airflow: http://127.0.0.1:8089'
            Write-Host 'Trigger the ML DAG manually with a historical forecast_origin. No DAG was triggered by this script.'
        }
    }
    Write-Host 'START_ML_COMPLETED=True' -ForegroundColor Green
} finally {
    if ($script:Lock) { $script:Lock.Dispose() }
}
