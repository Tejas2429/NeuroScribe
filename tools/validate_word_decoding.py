"""Choose decoding on validation images only; never select on test metrics."""
import json,sys
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_ocr import DATA,fetch
from evaluate_finetuned_words import distance
import text_ocr

torch.set_num_threads(4)
processor,model=text_ocr.get_finetuned_model()
rows=json.loads((text_ocr.FINETUNED_DIR/'split.json').read_text())['validation']
options={'bounded_beam':{'max_new_tokens':24,'num_beams':4,'no_repeat_ngram_size':3,'early_stopping':True}}
for i,r in enumerate(rows,1):
    pixels=processor(images=text_ocr.prepare_canvas(Image.open(fetch(r['file_name'])).convert('RGB')),return_tensors='pt').pixel_values
    for name,params in options.items():
        with torch.inference_mode():ids=model.generate(pixels,**params)
        r[name]=processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
    r['single_word']=r['bounded_beam'].split()[0] if r['bounded_beam'].split() else ''
    if i%25==0:print('validation',i,flush=True)
metrics={name:{'exact':sum(r[name]==r['text'] for r in rows),'total':len(rows),'cer':sum(distance(r['text'],r[name]) for r in rows)/sum(len(r['text']) for r in rows)} for name in ('bounded_beam','single_word')}
best=max(metrics,key=lambda name:(metrics[name]['exact'],-metrics[name]['cer']))
record={'selection':'maximum validation whole-word matches; CER breaks ties','metrics':metrics,'chosen':best,'generation':options['bounded_beam'],'postprocess':'first_word' if best=='single_word' else 'none'}
(text_ocr.FINETUNED_DIR/'validation-predictions.json').write_text(json.dumps(rows,indent=2))
(text_ocr.FINETUNED_DIR/'decoding.json').write_text(json.dumps(record,indent=2));print(record,flush=True)
