# Build + run the futures-monitor container locally.
# Run from repo root:
#   pwsh ./scripts/build_futures_monitor_image.ps1

$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$envFile = 'docker/futures-monitor/.env'
if (-not (Test-Path $envFile)) {
    Write-Host "No $envFile found — copy .env.example first:" -ForegroundColor Yellow
    Write-Host "  cp docker/futures-monitor/.env.example $envFile"
    exit 1
}

$dataDir = Join-Path $PWD 'docker/futures-monitor/data'
New-Item -ItemType Directory -Force -Path $dataDir | Out-Null

docker build -f docker/futures-monitor/Dockerfile -t futures-monitor:local .
docker run --rm --name futures-monitor-local `
    --env-file $envFile `
    -v "${dataDir}:/app/data" `
    futures-monitor:local
