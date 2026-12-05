# 1-Click Startup Script for VNTS-DIP Web Demo & Dashcam Simulator
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "Virtual environment .venv not found. Create it and run pip install -r requirements.txt."
    exit 1
}

Write-Host "Starting VNTS-DIP Studio at http://127.0.0.1:8000 (Swagger API: http://127.0.0.1:8000/docs)" -ForegroundColor Cyan
& $python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
