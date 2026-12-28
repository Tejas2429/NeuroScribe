"""Evaluate canvas preprocessing on transformed MNIST validation images (not human drawings)."""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
import core


def run(ids, count=200):
    _,_,val_x,val_y,_,_ = core.dataset_parts({'dataset':'mnist','train_limit':6000})
    indices,_ = train_test_split(np.arange(len(val_y)),train_size=count,random_state=123,stratify=val_y.numpy())
    rng = np.random.default_rng(123)
    images = {'legacy':[], 'center_mass_v1':[]}
    for idx in indices:
        source = Image.fromarray(np.uint8(val_x[idx,0].numpy()*255))
        # Resizing and placement mimic the canvas input path, not a human drawing.
        rendered = source.resize((200,200),Image.Resampling.BILINEAR)
        canvas = Image.new('L',(280,280),0)
        canvas.paste(rendered,(int(rng.integers(5,76)),int(rng.integers(5,76))))
        buf = io.BytesIO(); canvas.save(buf,format='PNG')
        encoded = base64.b64encode(buf.getvalue()).decode()
        for mode in images:
            images[mode].append(core.preprocess_drawing(encoded,28,mode))
    labels = val_y[indices]
    result = {'description':'Synthetic canvas renderings of MNIST validation images; not real user drawings.',
              'sample_count':count,'seed':123,'models':{}}
    for run_id in ids:
        model = core.load_model(run_id)
        row = {}
        for mode,values in images.items():
            tensor = torch.from_numpy(np.stack(values)).unsqueeze(1)
            pred = core.predict_batch(model,tensor).argmax(1)
            correct = int((pred==labels).sum())
            row[mode] = {'correct':correct,'accuracy':correct/count}
        result['models'][run_id] = row
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_ids',nargs='+')
    parser.add_argument('--count',type=int,default=200,choices=range(10,1001))
    args = parser.parse_args()
    print(json.dumps(run(args.run_ids,args.count),indent=2))
