$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$venvPath = Join-Path $projectRoot "venv"
$frontendNodeModules = Join-Path $projectRoot "frontend\node_modules"

if (-not (Test-Path $venvPath)) {
    throw "Missing Python virtual environment at: $venvPath"
}

if (-not (Test-Path $frontendNodeModules)) {
    throw "Missing frontend dependencies at: $frontendNodeModules. Run: cd frontend; npm install"
}

$backendCommand = "cd '$projectRoot'; .\venv\Scripts\Activate.ps1; uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000"
$liveCommand = "cd '$projectRoot'; .\venv\Scripts\Activate.ps1; python backend/live_ingestion.py"
$frontendCommand = "cd '$projectRoot\frontend'; npm run dev"

$backendTitle = "PitWall AI - Backend API"
$liveTitle = "PitWall AI - Live Telemetry"
$frontendTitle = "PitWall AI - Frontend UI"

Start-Process powershell -ArgumentList "-NoExit", "-Title", "$backendTitle", "-Command", $backendCommand
Start-Process powershell -ArgumentList "-NoExit", "-Title", "$liveTitle", "-Command", $liveCommand
Start-Process powershell -ArgumentList "-NoExit", "-Title", "$frontendTitle", "-Command", $frontendCommand

Write-Host "Started backend, live telemetry, and frontend services."
Write-Host "Waiting 3 seconds for services to boot..."
Start-Sleep -Seconds 3

$browserUrl = "http://localhost:3000"
$browserCandidates = @(
    "cmd /c start \"\" \"$browserUrl\"",
    "explorer.exe \"$browserUrl\"",
    "Start-Process \"$browserUrl\""
)

foreach ($browserCommand in $browserCandidates) {
    try {
        if ($browserCommand.StartsWith("cmd /c start")) {
            Invoke-Expression $browserCommand | Out-Null
        } elseif ($browserCommand.StartsWith("explorer.exe")) {
            Invoke-Expression $browserCommand | Out-Null
        } else {
            Invoke-Expression $browserCommand | Out-Null
        }
        Write-Host "Opened browser to $browserUrl"
        break
    } catch {
        continue
    }
}

Write-Host "Open http://localhost:3000 in your browser."
Write-Host "Use Ctrl+C in each terminal window to stop the services."
