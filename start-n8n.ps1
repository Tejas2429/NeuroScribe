$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
docker info --format '{{.ServerVersion}}' 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    $desktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
    if (-not (Test-Path $desktop)) { throw 'Docker Desktop is required. Install and start it before running this script.' }
    Start-Process -FilePath $desktop -WindowStyle Hidden
    Write-Host 'Waiting for Docker Desktop...'
    $ready = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        Start-Sleep -Seconds 2
        docker info --format '{{.ServerVersion}}' 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $ready = $true; break }
    }
    if (-not $ready) { throw 'Docker Desktop did not start. Open Docker Desktop and check its status.' }
}
docker compose up -d
if ($LASTEXITCODE -ne 0) { throw 'Failed to start n8n. Check Docker Desktop and run docker compose logs n8n.' }
Write-Host 'n8n: http://localhost:5678'
