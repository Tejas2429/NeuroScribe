$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python -m pip install -r requirements-handwriting.txt
if ($LASTEXITCODE -ne 0) { throw 'Handwriting package installation failed.' }
python tools/setup_handwriting.py
if ($LASTEXITCODE -ne 0) { throw 'Handwriting model setup failed; check the message above and retry.' }
