"""Compare TrOCR base and small on the same labeled handwritten words."""
import json
import sys
import time
from pathlib import Path
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_ocr import DATA, fetch
import text_ocr


def distance(a,b):
    row=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        nextrow=[i]
        for j,cb in enumerate(b,1):
            nextrow.append(min(nextrow[-1]+1,row[j]+1,row[j-1]+(ca!=cb)))
        row=nextrow
    return row[-1]


def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    root=DATA.parent/'trocr-base'
    processor=TrOCRProcessor.from_pretrained(str(root),local_files_only=True)
    model=VisionEncoderDecoderModel.from_pretrained(str(root),local_files_only=True,use_safetensors=True).eval()
    rows=json.loads((DATA/'word-model-comparison.json').read_text(encoding='utf-8'))
    start=time.monotonic()
    for i,row in enumerate(rows,1):
        image=Image.open(fetch(row['file_name'])).convert('RGB')
        pixels=processor(images=text_ocr.prepare_canvas(image),return_tensors='pt').pixel_values
        with torch.inference_mode(): ids=model.generate(pixels,max_new_tokens=50)
        row['trocr_base']=processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
        print(i,row['group'],row['text'],repr(row['trocr']),repr(row['trocr_base']),flush=True)
    (DATA/'trocr-base-comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    for group in ('prior','new'):
        subset=[r for r in rows if r['group']==group]
        for model_name in ('trocr','word_model','trocr_base'):
            exact=sum(r[model_name]==r['text'] for r in subset)
            cer=sum(distance(r['text'],r[model_name]) for r in subset)/sum(len(r['text']) for r in subset)
            print(group,model_name,'exact',exact,'/',len(subset),'CER',round(cer,4),flush=True)
    print('seconds',round(time.monotonic()-start,1))


if __name__=='__main__': main()
