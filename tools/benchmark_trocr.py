"""Compare local TrOCR against the baseline cases from benchmark_ocr.py."""
import json
import time
from pathlib import Path
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from benchmark_ocr import cases, DATA
import text_ocr

torch.set_num_threads(min(4,torch.get_num_threads()))
model_dir = str(DATA.parent/'trocr')
processor=TrOCRProcessor.from_pretrained(model_dir,use_fast=False,local_files_only=True)
model=VisionEncoderDecoderModel.from_pretrained(model_dir,local_files_only=True,use_safetensors=False).eval()
baseline=json.loads((DATA/'results.json').read_text(encoding='utf-8'))
results=[]
started=time.monotonic()
for i,(category,label,image) in enumerate(cases()):
    pixels=processor(images=text_ocr.prepare_canvas(image),return_tensors='pt').pixel_values
    with torch.inference_mode(): ids=model.generate(pixels,max_new_tokens=50)
    pred=processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
    item={**baseline[i],'trocr':pred}
    results.append(item)
    print(f"{i+1}: {category} {label!r} -> {pred!r}",flush=True)
(DATA/'trocr-results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
for cat in sorted({x['category'] for x in results}):
    group=[x for x in results if x['category']==cat]
    print(cat, len(group),*(sum(x[key]==x['label'] for x in group) for key in ('baseline','candidate','trocr')))
print('seconds',round(time.monotonic()-started,1))
