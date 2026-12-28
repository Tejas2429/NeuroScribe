"""Explore TrOCR preprocessing on the original development sample only."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import text_ocr
from benchmark_word_models import selected_rows, fetch, DATA


def variant(image, mode):
    base=text_ocr.prepare_canvas(image)
    if mode=='baseline' or mode=='beam': return base
    if mode=='tight': return base.crop((24,24,base.width-24,base.height-24))
    if mode=='square':
        side=max(base.size)
        canvas=Image.new('RGB',(side,side),'white')
        canvas.paste(base,((side-base.width)//2,(side-base.height)//2))
        return canvas
    if mode=='contrast': return ImageEnhance.Contrast(base.convert('L')).enhance(2).convert('RGB')
    if mode=='sharpen': return base.filter(ImageFilter.UnsharpMask(radius=2,percent=150,threshold=3))
    raise ValueError(mode)


def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    processor,model=text_ocr.get_handwriting_model()
    rows=[r for r in selected_rows() if r['group']=='prior']
    records=[]
    for i,row in enumerate(rows,1):
        image=Image.open(fetch(row['file_name'])).convert('RGB')
        result=dict(row)
        for mode in ('baseline','tight','square','contrast','sharpen','beam'):
            pixels=processor(images=variant(image,mode),return_tensors='pt').pixel_values
            with torch.inference_mode():
                ids=model.generate(pixels,max_new_tokens=50,**({'num_beams':4} if mode=='beam' else {}))
            result[mode]=processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
        records.append(result)
        print(i,row['text'],{mode:result[mode] for mode in ('baseline','tight','square','contrast','sharpen','beam')},flush=True)
    for mode in ('baseline','tight','square','contrast','sharpen','beam'):
        print(mode,sum(r[mode]==r['text'] for r in records),'of',len(records),flush=True)
    (DATA/'preprocess-dev.json').write_text(json.dumps(records,indent=2),encoding='utf-8')


if __name__=='__main__': main()
