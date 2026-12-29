from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
import time
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
import core
import text_ocr

pool = ThreadPoolExecutor(max_workers=1)

@asynccontextmanager
async def lifespan(app):
    core.init()
    yield
    pool.shutdown(wait=False)

app = FastAPI(title='NeuroScribe API', lifespan=lifespan)

class Experiment(BaseModel):
    model: Literal['mlp','cnn'] = 'mlp'
    dataset: Literal['digits','mnist'] = 'digits'
    epochs: int = Field(default=10,ge=1,le=50)
    learning_rate: float = Field(default=0.001,ge=0.00001,le=0.1)
    seed: int = Field(default=42,ge=0,le=100000)
    train_limit: int = Field(default=6000,ge=1000,le=59000)
    augmentation: bool = False
    drawing_preprocess: Literal['legacy','center_mass_v1'] = 'legacy'

class Drawing(BaseModel):
    image_base64: str = Field(max_length=1400000)

class LabeledDrawing(Drawing):
    run_id: str
    label: int = Field(ge=0,le=9)

class Comparison(BaseModel):
    epochs: int = Field(default=1,ge=1,le=10)
    train_limit: int = Field(default=6000,ge=1000,le=59000)
    learning_rate: float = Field(default=0.001,ge=0.00001,le=0.1)
    seed: int = Field(default=42,ge=0,le=100000)
    augmentation: bool = False
    drawing_preprocess: Literal['legacy','center_mass_v1'] = 'legacy'

class TextImage(BaseModel):
    image_base64: str = Field(max_length=7_000_000)
    source: Literal['canvas','upload'] = 'canvas'
    character_set: Literal['mixed','letters','numbers'] = 'mixed'
    engine: Literal['easyocr','handwriting','word','finetuned'] = 'easyocr'

@app.get('/health')
def health(): return {'status':'ok'}

@app.get('/ocr/status')
def ocr_status(): return text_ocr.model_status()

@app.post('/ocr/recognize')
def ocr_recognize(image: TextImage):
    status = text_ocr.model_status()
    if image.engine=='finetuned' and not status.get('finetuned_ready'):
        raise HTTPException(503,'The fine-tuned model has not completed training and evaluation.')
    if image.engine == 'easyocr' and (not status['library_installed'] or not status['models_ready']):
        raise HTTPException(503,'English OCR is not installed or its model files are missing. See the README setup instructions.')
    if image.engine == 'handwriting' and not status['handwriting_ready']:
        raise HTTPException(503,'The handwriting model is not installed. See the README setup instructions.')
    if image.engine == 'word' and not status.get('word_model_ready'):
        raise HTTPException(503,'The single-word model is not installed. See the README setup instructions.')
    try: return text_ocr.recognize(image.image_base64,image.source,image.character_set,image.engine)
    except ValueError as exc: raise HTTPException(400,str(exc))
    except (ImportError,RuntimeError,OSError) as exc: raise HTTPException(503,f'The local OCR model could not start: {exc}')

@app.get('/runs')
def runs(): return core.get_runs()

@app.post('/runs',status_code=202)
def start(config: Experiment):
    if config.dataset != 'mnist' and config.augmentation:
        raise HTTPException(422,'Augmentation is currently supported only for MNIST training')
    data = config.model_dump()
    run_id = core.create(data)
    pool.submit(core.train,run_id,data)
    return {'id':run_id,'status':'queued'}

@app.post('/drawings',status_code=201)
def save_drawing(drawing: LabeledDrawing):
    try: return core.save_drawing(drawing.run_id,drawing.label,drawing.image_base64)
    except ValueError as e: raise HTTPException(400,str(e))

@app.get('/drawings')
def drawings(run_id: str | None = None): return core.get_drawings(run_id)

@app.post('/comparisons',status_code=202)
def start_comparison(config: Comparison):
    values = config.model_dump()
    runs = [dict(values,dataset='mnist',model=model) for model in ('mlp','cnn')]
    ids = [core.create(run) for run in runs]
    comparison_id = core.create_comparison(ids)
    pool.submit(core.update_comparison,comparison_id,'running')
    for run_id,run in zip(ids,runs): pool.submit(core.train,run_id,run)
    pool.submit(core.finish_comparison,comparison_id,ids)
    return {'id':comparison_id,'run_ids':ids,'status':'queued'}

@app.get('/comparisons')
def comparisons(): return core.get_comparisons()

@app.get('/comparisons/{comparison_id}')
def comparison(comparison_id: str):
    result = core.get_comparison(comparison_id)
    if not result: raise HTTPException(404,'Comparison not found')
    return result

@app.get('/comparisons/{comparison_id}/monitor')
def monitor_comparison(comparison_id: str, timeout: int = Query(default=300,ge=1,le=900)):
    deadline = time.monotonic()+timeout
    while True:
        result = comparison(comparison_id)
        if result['status']=='completed': return result
        if result['status']=='failed': raise HTTPException(409,detail={'message':'Comparison failed','error':result['error']})
        if time.monotonic()>=deadline: raise HTTPException(504,detail=f'Comparison not finished within {timeout} seconds; it continues in the background')
        time.sleep(min(1,max(0,deadline-time.monotonic())))

@app.get('/runs/{run_id}')
def get_run(run_id: str):
    run = next((r for r in core.get_runs() if r['id'] == run_id), None)
    if not run: raise HTTPException(404,'Run not found')
    return run

@app.get('/runs/{run_id}/monitor')
def monitor(run_id: str, timeout: int = Query(default=120, ge=1, le=1800)):
    deadline = time.monotonic() + timeout
    while True:
        run = get_run(run_id)
        if run['status'] == 'completed': return run
        if run['status'] == 'failed': raise HTTPException(409, detail={'message':'Training failed', 'id':run_id, 'error':run['error']})
        if time.monotonic() >= deadline: raise HTTPException(504, detail=f'Training did not finish within {timeout} seconds; check run {run_id} in the dashboard')
        time.sleep(min(1, max(0, deadline-time.monotonic())))

@app.get('/runs/{run_id}/evaluation')
def evaluation(run_id: str):
    try: return core.evaluate(run_id)
    except ValueError as e: raise HTTPException(404,str(e))

@app.get('/runs/{run_id}/drawing-evaluation')
def drawing_evaluation(run_id: str):
    try: return core.evaluate_drawings(run_id)
    except ValueError as e: raise HTTPException(404,str(e))

@app.post('/runs/{run_id}/predict-drawing')
def predict_drawing(run_id: str, drawing: Drawing):
    try: return core.predict_drawing(run_id, drawing.image_base64)
    except ValueError as e: raise HTTPException(400,str(e))

@app.get('/runs/{run_id}/predict/{index}')
def predict(run_id: str, index: int):
    try: return core.predict(run_id,index)
    except ValueError as e: raise HTTPException(404,str(e))
