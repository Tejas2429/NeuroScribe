$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = (Get-Command python).Source
if (-not (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath $python -ArgumentList '-m','uvicorn','api:app','--host','127.0.0.1','--port','8000' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden
} else { Write-Host 'Port 8000 is already in use; reusing the existing service.' }
if (-not (Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath $python -ArgumentList '-m','streamlit','run','app.py','--server.address','127.0.0.1','--server.port','8501','--server.headless','true' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden
} else { Write-Host 'Port 8501 is already in use; reusing the existing service.' }
Write-Host 'API: http://127.0.0.1:8000/docs'
Write-Host 'Dashboard: http://127.0.0.1:8501'
& (Join-Path $PSScriptRoot 'start-n8n.ps1')
