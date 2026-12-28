$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python -m pip install -r requirements-word-ocr.txt
if ($LASTEXITCODE -ne 0) { throw 'Single-word OCR package installation failed.' }
python tools/setup_word_evaluation.py
if ($LASTEXITCODE -ne 0) { throw 'Single-word model setup failed; check your internet connection and retry.' }
Write-Host 'The single-word model is ready. Restart the NeuroScribe API and dashboard.'
