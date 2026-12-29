"""Evaluate frozen models on all 600 official Cloze test images."""
import csv,json,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from PIL import Image
from transformers import TrOCRProcessor,VisionEncoderDecoderModel
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import text_ocr
from benchmark_ocr import DATA,fetch

def distance(a,b):
    row=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        out=[i]
        for j,cb in enumerate(b,1):out.append(min(out[-1]+1,row[j]+1,row[j-1]+(ca!=cb)))
        row=out
    return row[-1]

def main():
    torch.set_num_threads(4)
    rows=list(csv.DictReader(fetch('log_test.txt').read_text(encoding='utf-8-sig').splitlines()))
    def download(r):
        for attempt in range(3):
            try:return fetch(r['file_name'])
            except Exception:
                if attempt==2:raise
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(download,rows))
    resultpath=DATA/'finetuned-test.json'
    results=json.loads(resultpath.read_text()) if resultpath.exists() else rows
    for engine,directory in [('trocr',text_ocr.HANDWRITING_DIR),('finetuned',DATA.parent/'trocr-finetuned')]:
        params={'max_new_tokens':50}
        if engine=='finetuned' and (directory/'decoding.json').exists():
            params=json.loads((directory/'decoding.json').read_text())['generation']
            engine='finetuned_validated'
        if engine.startswith('finetuned') and '--baseline-only' in sys.argv:return
        processor=TrOCRProcessor.from_pretrained(str(directory),local_files_only=True,use_fast=False)
        model=VisionEncoderDecoderModel.from_pretrained(str(directory),local_files_only=True).eval()
        if engine.startswith('finetuned'):
            model.generation_config.decoder_start_token_id=model.config.decoder_start_token_id
        for i,r in enumerate(results,1):
            if engine in r:continue
            image=text_ocr.prepare_canvas(Image.open(fetch(r['file_name'])).convert('RGB'))
            pixels=processor(images=image,return_tensors='pt').pixel_values
            with torch.inference_mode():ids=model.generate(pixels,**params)
            r[engine]=processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
            if engine=='finetuned_validated' and json.loads((directory/'decoding.json').read_text()).get('postprocess')=='first_word':
                r[engine]=r[engine].split()[0] if r[engine].split() else ''
            if i%25==0:resultpath.write_text(json.dumps(results,indent=2));print(engine,i,flush=True)
        resultpath.write_text(json.dumps(results,indent=2));del model
    session,chars=text_ocr.get_word_model()
    for r in results:
        r['simplehtr']=text_ocr.recognize_word(Image.open(fetch(r['file_name'])).convert('RGB'),session,chars)
    resultpath.write_text(json.dumps(results,indent=2))
    summary={}
    for engine in ('trocr','simplehtr','finetuned')+ (('finetuned_validated',) if 'finetuned_validated' in results[0] else ()):
        summary[engine]={'exact':sum(r[engine]==r['text'] for r in results),'total':len(results),'cer':sum(distance(r['text'],r[engine]) for r in results)/sum(len(r['text']) for r in results)}
    (DATA/'finetuned-summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)

if __name__=='__main__':main()
