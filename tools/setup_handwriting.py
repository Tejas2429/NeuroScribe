"""Download a pinned TrOCR checkpoint and verify its SHA-256."""
import hashlib
from pathlib import Path
from huggingface_hub import snapshot_download
from packaging.version import Version
import torch

if Version(torch.__version__.split('+')[0]) < Version('2.6'):
    raise SystemExit('TrOCR requires PyTorch 2.6 or newer to safely load this checkpoint. Update PyTorch and torchvision together, then retry.')

root=Path(__file__).resolve().parents[1]/'data'/'trocr'
snapshot_download(repo_id='microsoft/trocr-small-handwritten',
                  revision='b4648cfa171985a6745f37ddd637e98c0da958ac',
                  local_dir=str(root),
                  allow_patterns=['config.json','preprocessor_config.json','sentencepiece.bpe.model',
                                  'special_tokens_map.json','tokenizer_config.json','pytorch_model.bin'])
with (root/'pytorch_model.bin').open('rb') as checkpoint:
    digest=hashlib.file_digest(checkpoint,'sha256').hexdigest()
if digest != '1b83102cbc1520dee1c3937ac334da83da18cf4683d46ebd1bd4e93ebe584dd7':
    raise SystemExit('Handwriting model checksum failed; do not use the downloaded file.')
print('Handwriting model downloaded and verified.')
