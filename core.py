import json
import sqlite3
import time
import traceback
import uuid
import base64
import binascii
import io
import shutil
from functools import lru_cache
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support
from PIL import Image

DATA = Path(__file__).resolve().parent / 'data'
DATA.mkdir(exist_ok=True)
DB = DATA / 'experiments.sqlite3'
BUNDLED_MODEL = Path(__file__).resolve().parent / 'assets' / 'mnist-cnn.pt'
BUNDLED_METADATA = Path(__file__).resolve().parent / 'assets' / 'mnist-cnn.json'
torch.set_num_threads(2)

@contextmanager
def db():
    con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        with con:
            yield con
    finally:
        con.close()

def init():
    with db() as con:
        con.execute('CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, status TEXT NOT NULL, config TEXT NOT NULL, metrics TEXT, history TEXT, error TEXT, created REAL NOT NULL)')
        con.execute('CREATE TABLE IF NOT EXISTS drawings (id TEXT PRIMARY KEY, run_id TEXT NOT NULL, label INTEGER NOT NULL, prediction INTEGER NOT NULL, confidence REAL NOT NULL, image BLOB NOT NULL, created REAL NOT NULL)')
        con.execute('CREATE TABLE IF NOT EXISTS comparisons (id TEXT PRIMARY KEY, status TEXT NOT NULL, run_ids TEXT NOT NULL, report TEXT, error TEXT, created REAL NOT NULL)')
        con.execute("UPDATE runs SET status='failed', error='Interrupted before completion' WHERE status IN ('queued','running')")
        con.execute("UPDATE comparisons SET status='failed', error='Interrupted before completion' WHERE status IN ('queued','running')")
        # Populate a fresh install with the public-data-trained demonstration model.
        # Never replace a user's existing runs or model files.
        if not con.execute('SELECT 1 FROM runs LIMIT 1').fetchone() and BUNDLED_MODEL.is_file() and BUNDLED_METADATA.is_file():
            metadata = json.loads(BUNDLED_METADATA.read_text(encoding='utf-8'))
            target = DATA / 'bundled-mnist-cnn.pt'
            if target.exists() and target.read_bytes() != BUNDLED_MODEL.read_bytes():
                raise RuntimeError('The bundled model destination already exists with different contents')
            if not target.exists(): shutil.copyfile(BUNDLED_MODEL,target)
            con.execute('INSERT INTO runs(id,status,config,metrics,history,created) VALUES(?,?,?,?,?,?)',
                        ('bundled-mnist-cnn','completed',json.dumps(metadata['config']),json.dumps(metadata['metrics']),json.dumps(metadata['history']),time.time()))

def create(config):
    run_id = uuid.uuid4().hex[:12]
    with db() as con:
        con.execute('INSERT INTO runs(id,status,config,created) VALUES(?,?,?,?)', (run_id, 'queued', json.dumps(config), time.time()))
    return run_id

def update(run_id, **fields):
    assert set(fields) <= {'status', 'metrics', 'history', 'error'}
    with db() as con:
        con.execute('UPDATE runs SET ' + ', '.join(k+'=?' for k in fields) + ' WHERE id=?', (*[json.dumps(v) if k in ('metrics','history') else v for k,v in fields.items()], run_id))

def get_runs():
    with db() as con:
        rows = con.execute('SELECT * FROM runs ORDER BY created DESC').fetchall()
    result = []
    for row in rows:
        item = dict(row)
        for key in ('config','metrics','history'):
            if item[key] is not None: item[key] = json.loads(item[key])
        result.append(item)
    return result

def model_for(kind, dataset='digits'):
    if dataset == 'mnist':
        if kind == 'mlp':
            return nn.Sequential(nn.Flatten(), nn.Linear(784,128), nn.ReLU(), nn.Linear(128,10))
        return nn.Sequential(nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32*7*7,10))
    if kind == 'mlp':
        return nn.Sequential(nn.Flatten(), nn.Linear(64,64), nn.ReLU(), nn.Linear(64,10))
    return nn.Sequential(nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(256,10))

def load_model(run_id):
    run = next((r for r in get_runs() if r['id'] == run_id), None)
    if not run or run['status'] != 'completed':
        raise ValueError('Completed run not found')
    checkpoint = torch.load(DATA/(run_id+'.pt'), map_location='cpu', weights_only=True)
    model = model_for(checkpoint['model'], checkpoint.get('dataset','digits'))
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model

def test_indices(digits):
    _, indices = train_test_split(np.arange(len(digits.target)), test_size=0.2, random_state=42, stratify=digits.target)
    return indices

@lru_cache(maxsize=1)
def mnist_data():
    from torchvision.datasets import MNIST
    train_data = MNIST(DATA/'datasets',train=True,download=True)
    test_data = MNIST(DATA/'datasets',train=False,download=True)
    return train_data, test_data

def dataset_parts(config):
    if config.get('dataset','digits') == 'mnist':
        train_data, test_data = mnist_data()
        y = train_data.targets.numpy()
        indices = np.arange(len(y))
        train_idx, val_idx = train_test_split(indices,test_size=1000,random_state=42,stratify=y)
        limit = min(config.get('train_limit',6000),len(train_idx))
        if limit < len(train_idx):
            train_idx, _ = train_test_split(train_idx,train_size=limit,random_state=42,stratify=y[train_idx])
        x = train_data.data.unsqueeze(1).float() / 255
        tx = test_data.data.unsqueeze(1).float() / 255
        return x[train_idx],train_data.targets[train_idx],x[val_idx],train_data.targets[val_idx],tx,test_data.targets
    digits = load_digits()
    x = torch.from_numpy(digits.images.astype('float32')[:,None,:,:] / 16)
    y = torch.from_numpy(digits.target.astype('int64'))
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices,test_size=0.2,random_state=42,stratify=y.numpy())
    train_idx, val_idx = train_test_split(train_idx,test_size=0.25,random_state=42,stratify=y.numpy()[train_idx])
    return x[train_idx],y[train_idx],x[val_idx],y[val_idx],x[test_idx],y[test_idx]

def predict_batch(model, data):
    with torch.no_grad():
        return torch.cat([model(batch).softmax(1) for batch in data.split(256)])

def evaluate(run_id):
    model = load_model(run_id)
    run = next(r for r in get_runs() if r['id']==run_id)
    _,_,_,_,x,y = dataset_parts(run.get('config',{}))
    probabilities = predict_batch(model,x)
    predictions = probabilities.argmax(1).numpy()
    actual = y.numpy()
    precision, recall, f1, support = precision_recall_fscore_support(actual, predictions, labels=list(range(10)), zero_division=0)
    return {'confusion_matrix': confusion_matrix(actual, predictions, labels=list(range(10))).tolist(),
            'per_class': [{'digit':i, 'precision':float(precision[i]), 'recall':float(recall[i]), 'f1':float(f1[i]), 'support':int(support[i])} for i in range(10)],
            'errors': [{'index':int(i),'actual':int(actual[i]),'prediction':int(predictions[i]),'confidence':float(probabilities[i].max()),'image':x[i,0].tolist()} for i in np.flatnonzero(actual != predictions)[:30]],
            'error_count':int((actual != predictions).sum())}

def preprocess_drawing(encoded, size, mode='legacy'):
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > 1_000_000: raise ValueError('Drawing is too large')
        image = Image.open(io.BytesIO(raw))
        if image.width > 1024 or image.height > 1024: raise ValueError('Drawing dimensions are too large')
        image = image.convert('L')
        ink = np.asarray(image)
        rows, cols = np.where(ink > 20)
        if len(rows) < 10: raise ValueError('Draw a digit before predicting')
        crop = image.crop((int(cols.min()),int(rows.min()),int(cols.max())+1,int(rows.max())+1))
        inner = 20 if size == 28 else 6
        crop.thumbnail((inner,inner), Image.Resampling.LANCZOS)
        canvas = Image.new('L',(size,size),0)
        canvas.paste(crop,((size-crop.width)//2,(size-crop.height)//2))
        pixels = np.asarray(canvas, dtype=np.float32) / 255.0
        if mode == 'center_mass_v1':
            mass = pixels.sum()
            if mass <= 0:
                raise ValueError('Drawing is too faint to process')
            y, x = np.indices(pixels.shape)
            dy = int(round((size-1)/2 - (y*pixels).sum()/mass))
            dx = int(round((size-1)/2 - (x*pixels).sum()/mass))
            shifted = np.zeros_like(pixels)
            y0, y1 = max(0,dy), min(size,size+dy)
            x0, x1 = max(0,dx), min(size,size+dx)
            shifted[y0:y1,x0:x1] = pixels[y0-dy:y1-dy,x0-dx:x1-dx]
            pixels = shifted
        elif mode != 'legacy':
            raise ValueError('Unknown drawing preprocessing mode')
    except (binascii.Error, OSError, Image.DecompressionBombError) as e:
        raise ValueError('Invalid drawing image') from e
    return pixels.copy()

def predict_drawing(run_id, encoded, _model=None):
    run = next((r for r in get_runs() if r['id']==run_id and r['status']=='completed'),None)
    if not run: raise ValueError('Completed run not found')
    config = run.get('config',{})
    size = 28 if config.get('dataset','digits') == 'mnist' else 8
    pixels = preprocess_drawing(encoded,size,config.get('drawing_preprocess','legacy'))
    model = _model if _model is not None else load_model(run_id)
    with torch.no_grad(): probs = torch.softmax(model(torch.from_numpy(pixels).reshape(1,1,size,size)),dim=1)[0]
    return {'prediction':int(probs.argmax()),'confidence':float(probs.max()),'probabilities':probs.tolist(),'processed_image':(pixels*16).tolist()}

def augment_mnist(batch, generator):
    """Independent mild rotation, shift and scale per image, for training only."""
    n = len(batch)
    random = torch.rand((n,4),generator=generator,device=batch.device)
    angle = (random[:,0]*2-1) * (12*np.pi/180)
    scale = 0.9 + random[:,1]*0.2
    tx = (random[:,2]*2-1) * (2/14)
    ty = (random[:,3]*2-1) * (2/14)
    cosine, sine = torch.cos(angle)*scale, torch.sin(angle)*scale
    theta = torch.zeros((n,2,3),dtype=batch.dtype,device=batch.device)
    theta[:,0,0],theta[:,0,1],theta[:,1,0],theta[:,1,1] = cosine,-sine,sine,cosine
    theta[:,0,2],theta[:,1,2] = tx,ty
    grid = F.affine_grid(theta,batch.shape,align_corners=False)
    return F.grid_sample(batch,grid,mode='bilinear',padding_mode='zeros',align_corners=False)

def train(run_id, config):
    try:
        update(run_id, status='running')
        torch.manual_seed(config['seed'])
        train_x,train_y,val_x,val_y,test_x,test_y = dataset_parts(config)
        model = model_for(config['model'],config.get('dataset','digits'))
        opt = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
        loss_fn = nn.CrossEntropyLoss()
        generator = torch.Generator().manual_seed(config['seed'])
        augmentation_generator = torch.Generator().manual_seed(config['seed']+1)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(train_x,train_y), batch_size=64, shuffle=True, generator=generator)
        history, best, best_state = [], -1, None
        for epoch in range(config['epochs']):
            model.train()
            total = 0.0
            for xb,yb in loader:
                if config.get('augmentation',False) and config.get('dataset') == 'mnist':
                    xb = augment_mnist(xb,augmentation_generator)
                opt.zero_grad()
                loss = loss_fn(model(xb),yb)
                loss.backward()
                opt.step()
                total += loss.item()*len(xb)
            model.eval()
            with torch.no_grad():
                logits = torch.cat([model(batch) for batch in val_x.split(256)])
                val_loss = loss_fn(logits,val_y).item()
                pred = logits.argmax(1).numpy()
            acc = float(accuracy_score(val_y.numpy(),pred))
            history.append({'epoch':epoch+1,'train_loss':total/len(train_x),'val_loss':val_loss,'val_accuracy':acc})
            if acc > best:
                best = acc
                best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
            update(run_id, history=history)
        model.load_state_dict(best_state)
        model.eval()
        predictions = predict_batch(model,test_x).argmax(1).numpy()
        metrics = {'val_accuracy':best, 'test_accuracy':float(accuracy_score(test_y.numpy(),predictions)), 'test_macro_f1':float(f1_score(test_y.numpy(),predictions,average='macro')), 'train_samples':len(train_x), 'validation_samples':len(val_x), 'test_samples':len(test_x), 'best_epoch':max(history,key=lambda h:h['val_accuracy'])['epoch']}
        torch.save({'model':config['model'],'dataset':config.get('dataset','digits'),'state_dict':best_state}, DATA/(run_id+'.pt'))
        update(run_id, status='completed', metrics=metrics, history=history)
    except Exception:
        update(run_id, status='failed', error=traceback.format_exc())

def predict(run_id, index):
    model = load_model(run_id)
    run = next(r for r in get_runs() if r['id']==run_id)
    _,_,_,_,x,y = dataset_parts(run['config'])
    if index < 0 or index >= len(y): raise ValueError('Test sample index out of range')
    with torch.no_grad(): probs = torch.softmax(model(x[index:index+1]),dim=1)[0]
    return {'prediction':int(probs.argmax()),'actual':int(y[index]),'confidence':float(probs.max()),'image':(x[index,0]*16).tolist(),'probabilities':probs.tolist()}

def save_drawing(run_id, label, encoded):
    result = predict_drawing(run_id,encoded)
    drawing_id = uuid.uuid4().hex[:12]
    image = base64.b64decode(encoded,validate=True)
    with db() as con:
        con.execute('INSERT INTO drawings(id,run_id,label,prediction,confidence,image,created) VALUES(?,?,?,?,?,?,?)',
                    (drawing_id,run_id,label,result['prediction'],result['confidence'],image,time.time()))
    return {'id':drawing_id,'run_id':run_id,'label':label,'prediction':result['prediction'],'confidence':result['confidence']}

def get_drawings(run_id=None):
    with db() as con:
        if run_id:
            rows = con.execute('SELECT * FROM drawings WHERE run_id=? ORDER BY created DESC LIMIT 500',(run_id,)).fetchall()
        else:
            rows = con.execute('SELECT * FROM drawings ORDER BY created DESC LIMIT 500').fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item['image_base64'] = base64.b64encode(item.pop('image')).decode('ascii')
        result.append(item)
    return result

def evaluate_drawings(run_id):
    model = load_model(run_id)
    drawings = get_drawings()
    results = []
    for d in drawings:
        prediction = predict_drawing(run_id,d['image_base64'],_model=model)
        results.append({'id':d['id'],'label':d['label'],'prediction':prediction['prediction'],
                        'confidence':prediction['confidence'],'image_base64':d['image_base64']})
    correct = sum(r['label']==r['prediction'] for r in results)
    return {'count':len(results),'correct':correct,'accuracy':correct/len(results) if results else None,'drawings':results}

def create_comparison(run_ids):
    comparison_id = uuid.uuid4().hex[:12]
    with db() as con:
        con.execute('INSERT INTO comparisons(id,status,run_ids,created) VALUES(?,?,?,?)',
                    (comparison_id,'queued',json.dumps(run_ids),time.time()))
    return comparison_id

def get_comparison(comparison_id):
    with db() as con:
        row = con.execute('SELECT * FROM comparisons WHERE id=?',(comparison_id,)).fetchone()
    if not row: return None
    item = dict(row)
    item['run_ids'] = json.loads(item['run_ids'])
    return item

def get_comparisons():
    with db() as con:
        rows = con.execute('SELECT id FROM comparisons ORDER BY created DESC LIMIT 100').fetchall()
    return [get_comparison(row['id']) for row in rows]

def update_comparison(comparison_id, status, report=None, error=None):
    with db() as con:
        con.execute('UPDATE comparisons SET status=?, report=?, error=? WHERE id=?',(status,report,error,comparison_id))

def finish_comparison(comparison_id, run_ids):
    try:
        runs_by_id = {r['id']:r for r in get_runs()}
        runs = [runs_by_id[i] for i in run_ids]
        failures = [r for r in runs if r['status'] != 'completed']
        if failures:
            raise ValueError('At least one experiment failed: ' + ', '.join(r['id']+' ('+r['status']+')' for r in failures))
        best = max(runs,key=lambda r:r['metrics']['val_accuracy'])
        lines = ['# NeuroScribe comparison', '', f'Comparison ID: {comparison_id}',
                 'Dataset: MNIST; model selection uses the same held-out validation set.',
                 'The MNIST test results are shown for context; do not use them repeatedly to tune models.', '',
                 '| Run | Model | Training samples | Epochs | Augmentation | Drawing preprocessing | Validation accuracy | Test accuracy | Test macro F1 |',
                 '|---|---|---:|---:|---|---|---:|---:|---:|']
        for run in runs:
            c,m = run['config'],run['metrics']
            lines.append(f"| {run['id']} | {c['model'].upper()} | {m['train_samples']} | {c['epochs']} | {c.get('augmentation',False)} | {c.get('drawing_preprocess','legacy')} | {m['val_accuracy']:.4f} | {m['test_accuracy']:.4f} | {m['test_macro_f1']:.4f} |")
        lines += ['',f"Selected by validation accuracy: **{best['config']['model'].upper()}** (run {best['id']}).",'',
                  '### Self-labeled drawing evaluation',
                  'Up to the 500 most recent saved drawings are evaluated independently by both models using each run’s configured preprocessing. Labels are user supplied; small or non-representative sets are not a general accuracy estimate.', '',
                  '| Model | Drawings | Correct | Accuracy |', '|---|---:|---:|---:|']
        for run in runs:
            drawing_eval = evaluate_drawings(run['id'])
            accuracy = f"{drawing_eval['accuracy']:.4f}" if drawing_eval['accuracy'] is not None else 'N/A — no drawings'
            lines.append(f"| {run['config']['model'].upper()} | {drawing_eval['count']} | {drawing_eval['correct']} | {accuracy} |")
        lines += ['', 'Saved drawings are not used for model training.']
        report = '\n'.join(lines)+'\n'
        reports = DATA/'reports'
        reports.mkdir(exist_ok=True)
        path = reports/(comparison_id+'.md')
        path.write_text(report,encoding='utf-8')
        update_comparison(comparison_id,'completed',report=report)
    except Exception:
        update_comparison(comparison_id,'failed',error=traceback.format_exc())
