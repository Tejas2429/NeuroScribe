"""CPU word fine-tuning inspired by Shrey0900/structural-supervision-htr.

Adaptation uses frozen encoder features, official train/test separation and
validation labels disjoint from training. See third_party attribution.
"""
import csv,json,random,sys,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from PIL import Image
from transformers.modeling_outputs import BaseModelOutput
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import text_ocr
from benchmark_ocr import DATA,fetch

OUT=DATA.parent/'trocr-finetuned'

def main():
    torch.set_num_threads(4)
    torch.manual_seed(2027);random.seed(2027)
    rows=list(csv.DictReader(fetch('log_train.txt').read_text(encoding='utf-8-sig').splitlines()))
    test=list(csv.DictReader(fetch('log_test.txt').read_text(encoding='utf-8-sig').splitlines()))
    assert not ({r['file_name'] for r in rows}&{r['file_name'] for r in test})
    labels=sorted(set(r['text'] for r in rows));random.shuffle(labels)
    valwords=set(labels[:max(1,len(labels)//10)])
    train=[i for i,r in enumerate(rows) if r['text'] not in valwords]
    val=[i for i,r in enumerate(rows) if r['text'] in valwords]
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'split.json').write_text(json.dumps({'train':[rows[i] for i in train],'validation':[rows[i] for i in val],'test':test},indent=2))
    print('Downloading',len(rows),'training/validation images',flush=True)
    def download(row):
        for attempt in range(3):
            try: return fetch(row['file_name'])
            except Exception:
                if attempt==2: raise
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i,_ in enumerate(pool.map(download,rows),1):
            if i%100==0: print('download',i,flush=True)
    trainhash={hashlib.sha256(fetch(rows[i]['file_name']).read_bytes()).hexdigest() for i in train}
    valhash={hashlib.sha256(fetch(rows[i]['file_name']).read_bytes()).hexdigest() for i in val}
    assert not trainhash & valhash, 'Duplicate images across training and validation'
    processor,model=text_ocr.get_handwriting_model()
    for p in model.encoder.parameters():p.requires_grad=False
    model.config.decoder_start_token_id=processor.tokenizer.cls_token_id
    model.config.pad_token_id=processor.tokenizer.pad_token_id
    model.config.eos_token_id=processor.tokenizer.sep_token_id
    model.generation_config.decoder_start_token_id=model.config.decoder_start_token_id
    model.generation_config.pad_token_id=model.config.pad_token_id
    model.generation_config.eos_token_id=model.config.eos_token_id
    model.eval()
    cachepath=OUT/'encoder.npy'
    # Cache identity includes ordered manifest and the fixed preprocessing pipeline.
    manifest=json.dumps(rows,sort_keys=True)
    valid=cachepath.exists() and (OUT/'cache-manifest.json').exists() and (OUT/'cache-manifest.json').read_text()==manifest
    if not valid:
        cache=None
        for start in range(0,len(rows),4):
            images=[text_ocr.prepare_canvas(Image.open(fetch(r['file_name'])).convert('RGB')) for r in rows[start:start+4]]
            pixels=processor(images=images,return_tensors='pt').pixel_values
            with torch.inference_mode(): features=model.encoder(pixels).last_hidden_state.numpy()
            if cache is None:cache=np.lib.format.open_memmap(cachepath,mode='w+',dtype='float16',shape=(len(rows),*features.shape[1:]))
            cache[start:start+len(images)]=features
            if start%100==0: print('encode',start,'/',len(rows),flush=True)
        cache.flush();(OUT/'cache-manifest.json').write_text(manifest)
    cache=np.load(cachepath,mmap_mode='r')
    encoded=processor.tokenizer([r['text'] for r in rows],padding=True,truncation=True,max_length=40,return_tensors='pt').input_ids
    encoded[encoded==processor.tokenizer.pad_token_id]=-100
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-5)
    best=float('inf');history=[]
    for epoch in range(1,4):
        model.decoder.train();random.shuffle(train);total=0
        for step,start in enumerate(range(0,len(train),4),1):
            ids=train[start:start+4]
            features=torch.from_numpy(np.array(cache[ids],dtype=np.float32))
            optimizer.zero_grad(set_to_none=True)
            loss=model(encoder_outputs=BaseModelOutput(last_hidden_state=features),labels=encoded[ids]).loss
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();total+=loss.item()*len(ids)
            if step%50==0:print('epoch',epoch,'step',step,'loss',round(loss.item(),4),flush=True)
        model.eval();vloss=0
        with torch.inference_mode():
            for start in range(0,len(val),4):
                ids=val[start:start+4];features=torch.from_numpy(np.array(cache[ids],dtype=np.float32))
                vloss+=model(encoder_outputs=BaseModelOutput(last_hidden_state=features),labels=encoded[ids]).loss.item()*len(ids)
        record={'epoch':epoch,'train_loss':total/len(train),'validation_loss':vloss/len(val)};history.append(record)
        print(record,flush=True)
        if record['validation_loss']<best:
            best=record['validation_loss'];model.save_pretrained(OUT,safe_serialization=True);processor.save_pretrained(OUT)
        (OUT/'training.json').write_text(json.dumps({'seed':2027,'frozen_encoder':True,'history':history,'selection':'minimum validation loss'},indent=2))
    print('TRAINING COMPLETE',flush=True)

if __name__=='__main__':main()
