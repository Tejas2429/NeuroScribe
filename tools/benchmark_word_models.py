"""Evaluate the word-level model against the existing TrOCR baseline.

Data: ClozeFormHandwriting, Shrey0900, CC BY 4.0; see OCR_BENCHMARK.md.
"""
import csv
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import text_ocr
from benchmark_ocr import DATA, fetch


def word_model():
    return text_ocr.get_word_model()


def recognize_word(image,session,chars):
    return text_ocr.recognize_word(image,session,chars)


def selected_rows():
    rows=list(csv.DictReader(fetch('log_test.txt').read_text(encoding='utf-8-sig').splitlines()))
    oldrng=random.Random(734)
    newrng=random.Random(87123)
    result=[]
    for writer in range(1,7):
        choices=[r for r in rows if r['file_name'].startswith(f'test/{writer}_') and r['text'].isalpha()]
        old=oldrng.sample(choices,4)
        oldpaths={r['file_name'] for r in old}
        fresh=newrng.sample([r for r in choices if r['file_name'] not in oldpaths],10)
        result.extend([dict(r,group='prior') for r in old]+[dict(r,group='new') for r in fresh])
    return result


def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    rows=selected_rows()
    with ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(lambda row: fetch(row['file_name']),rows))
    session,chars=word_model()
    processor,model=text_ocr.get_handwriting_model()
    results=[]
    start=time.monotonic()
    for i,row in enumerate(rows,1):
        image=Image.open(fetch(row['file_name'])).convert('RGB')
        pixel=processor(images=text_ocr.prepare_canvas(image),return_tensors='pt').pixel_values
        with torch.inference_mode(): tokens=model.generate(pixel,max_new_tokens=50)
        old=processor.batch_decode(tokens,skip_special_tokens=True)[0].strip()
        new=recognize_word(image,session,chars)
        result={**row,'trocr':old,'word_model':new}
        results.append(result)
        print(f"{i}: {row['group']} {row['text']!r} => {old!r} / {new!r}",flush=True)
    (DATA/'word-model-comparison.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    for group in ('prior','new'):
        samples=[r for r in results if r['group']==group]
        print(group,len(samples),*(sum(r[k]==r['text'] for r in samples) for k in ('trocr','word_model')))
    print('seconds',round(time.monotonic()-start,1))


if __name__=='__main__': main()
