"""Fetch the MIT-licensed SimpleHTR evaluation model at a pinned revision."""
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

root=Path(__file__).resolve().parents[1]/'data'/'simple-htr'
root.mkdir(parents=True,exist_ok=True)
repo='https://huggingface.co/PellelNitram/xournalpp-htr-simple-htr/resolve/cfcf130462184ddf0a31d414d3f55fd428a12f70/'
hashes={'config.json':'078b04d5d1b5471470f934544f5dcf9b8bb6fe767b0d1d5d9b9be8fb8baf7951',
        'model.onnx':'9dd7990130954fd4190ab14cfdb58455485e4843f8b829f4598a00b54023ced0'}
for name,expected in hashes.items():
    destination=root/name
    if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest()==expected:
        continue
    temporary=root/(name+'.download')
    with urlopen(repo+name,timeout=120) as response, temporary.open('wb') as output:
        while block:=response.read(1024*1024): output.write(block)
    if hashlib.sha256(temporary.read_bytes()).hexdigest()!=expected:
        temporary.unlink(missing_ok=True)
        raise SystemExit('Checksum mismatch for '+name)
    os.replace(temporary,destination)
    print('Verified',name)
