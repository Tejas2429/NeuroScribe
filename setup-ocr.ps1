$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python -m pip install -r requirements-ocr.txt
if ($LASTEXITCODE -ne 0) { throw 'OCR package installation failed.' }
python -c "from pathlib import Path; import easyocr; root=Path('data/ocr-models').resolve(); root.mkdir(parents=True,exist_ok=True); easyocr.Reader(['en'],gpu=False,model_storage_directory=str(root),download_enabled=True,verbose=False); print('English OCR models are ready.')"
if ($LASTEXITCODE -ne 0) { throw 'OCR model download or initialization failed. Check your internet connection and retry.' }
