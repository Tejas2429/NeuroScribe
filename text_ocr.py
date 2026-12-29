"""Local English OCR for text-line drawings and uploaded images."""
import base64
import binascii
import io
import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_DIR = Path(__file__).resolve().parent / 'data' / 'ocr-models'
MODEL_FILES = ('craft_mlt_25k.pth', 'english_g2.pth')
HANDWRITING_DIR = Path(__file__).resolve().parent / 'data' / 'trocr'
HANDWRITING_FILES = ('config.json','preprocessor_config.json','sentencepiece.bpe.model',
                     'special_tokens_map.json','tokenizer_config.json','pytorch_model.bin')
WORD_MODEL_DIR = Path(__file__).resolve().parent / 'data' / 'simple-htr'
FINETUNED_DIR = Path(__file__).resolve().parent / 'data' / 'trocr-finetuned'
_lock = threading.RLock()


def model_status():
    import importlib.util
    return {'library_installed':importlib.util.find_spec('easyocr') is not None,
            'models_ready':all((MODEL_DIR/name).is_file() for name in MODEL_FILES),
            'device':'cpu','language':'English',
            'handwriting_ready': all((HANDWRITING_DIR/name).is_file() for name in HANDWRITING_FILES)
                and importlib.util.find_spec('transformers') is not None
                and importlib.util.find_spec('sentencepiece') is not None,
            'finetuned_ready': all((FINETUNED_DIR/name).is_file() for name in ('config.json','model.safetensors','evaluated.json')),
            'word_model_ready': all((WORD_MODEL_DIR/name).is_file() for name in ('config.json','model.onnx'))
                and importlib.util.find_spec('onnxruntime') is not None}


@lru_cache(maxsize=1)
def get_reader():
    import easyocr
    return easyocr.Reader(['en'],gpu=False,model_storage_directory=str(MODEL_DIR),
                          download_enabled=False,verbose=False)


@lru_cache(maxsize=1)
def get_handwriting_model():
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    processor = TrOCRProcessor.from_pretrained(str(HANDWRITING_DIR),use_fast=False,local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(str(HANDWRITING_DIR),local_files_only=True,use_safetensors=False)
    model.eval()
    return processor,model


@lru_cache(maxsize=1)
def get_finetuned_model():
    from transformers import TrOCRProcessor,VisionEncoderDecoderModel
    processor=TrOCRProcessor.from_pretrained(str(FINETUNED_DIR),use_fast=False,local_files_only=True)
    model=VisionEncoderDecoderModel.from_pretrained(str(FINETUNED_DIR),local_files_only=True,use_safetensors=True).eval()
    model.generation_config.decoder_start_token_id=model.config.decoder_start_token_id
    return processor,model


@lru_cache(maxsize=1)
def get_word_model():
    import onnxruntime as ort
    config = json.loads((WORD_MODEL_DIR/'config.json').read_text(encoding='utf-8'))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(WORD_MODEL_DIR/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    return session,config['charset']


def recognize_word(image,session,charset):
    image = prepare_canvas(image).convert('L')
    scale = min(128/image.width,32/image.height)
    image = image.resize((max(1,round(image.width*scale)),max(1,round(image.height*scale))),Image.Resampling.LANCZOS)
    canvas = Image.new('L',(128,32),255)
    canvas.paste(image,((128-image.width)//2,(32-image.height)//2))
    pixels = np.asarray(canvas,dtype=np.float32)[None,None,:,:]/255.0-0.5
    indices = session.run(None,{'image':pixels})[0][:,0,:].argmax(axis=1)
    result=[]
    previous=None
    for index in indices:
        index=int(index)
        if index != previous and index < len(charset): result.append(charset[index])
        previous=index
    return ''.join(result)


def read_image(encoded):
    try:
        raw = base64.b64decode(encoded,validate=True)
        if not raw or len(raw)>5_000_000: raise ValueError('Image must be between 1 byte and 5 MB.')
        image = Image.open(io.BytesIO(raw))
        if image.width>4096 or image.height>4096 or image.width*image.height>12_000_000:
            raise ValueError('Image dimensions are too large; use an image up to 4096 pixels per side.')
        image = ImageOps.exif_transpose(image)
        if image.mode in ('RGBA','LA'):
            rgba = image.convert('RGBA')
            background = Image.new('RGBA',rgba.size,'white')
            image = Image.alpha_composite(background,rgba).convert('RGB')
        else: image = image.convert('RGB')
        if np.ptp(np.asarray(image.convert('L'))) < 15: raise ValueError('The image looks blank. Add text before recognizing it.')
        return image
    except (binascii.Error,UnidentifiedImageError,OSError,Image.DecompressionBombError) as exc:
        raise ValueError('Invalid or unsupported image.') from exc


def prepare_canvas(image):
    gray = np.asarray(image.convert('L'))
    rows,cols = np.where(gray<220)
    if len(rows)<20: raise ValueError('Draw some text before recognizing it.')
    crop = image.crop((int(cols.min()),int(rows.min()),int(cols.max())+1,int(rows.max())+1))
    # Maintain the writing aspect ratio; add a white border for the OCR model.
    if crop.height<80:
        factor = min(4,80/crop.height)
        crop = crop.resize((max(1,round(crop.width*factor)),max(1,round(crop.height*factor))),Image.Resampling.LANCZOS)
    canvas = Image.new('RGB',(crop.width+48,crop.height+48),'white')
    canvas.paste(crop,(24,24))
    return canvas


def recognize(encoded, source, character_set='mixed', engine='easyocr'):
    image = read_image(encoded)
    if engine == 'word':
        with _lock:
            session, charset = get_word_model()
            result = recognize_word(image,session,charset)
        return {'text':result,'segments':[],'source':source,'engine':'word'}
    if engine in ('handwriting','finetuned'):
        import torch
        image = prepare_canvas(image)
        with _lock:
            processor, model = get_finetuned_model() if engine=='finetuned' else get_handwriting_model()
            pixels = processor(images=image,return_tensors='pt').pixel_values
            options={'max_new_tokens':50}
            if engine=='finetuned' and (FINETUNED_DIR/'decoding.json').is_file():
                options=json.loads((FINETUNED_DIR/'decoding.json').read_text())['generation']
            with torch.inference_mode():
                ids = model.generate(pixels,**options)
            result = processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
            if engine=='finetuned' and (FINETUNED_DIR/'decoding.json').exists() and json.loads((FINETUNED_DIR/'decoding.json').read_text()).get('postprocess')=='first_word':
                result=result.split()[0] if result.split() else ''
        return {'text':result,'segments':[],'source':source,'engine':engine}
    if source=='canvas': image = prepare_canvas(image)
    allowlists = {'letters':'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ', 'numbers':'0123456789'}
    options = {'allowlist':allowlists[character_set]} if character_set in allowlists else {}
    with _lock:
        reader = get_reader()
        if source=='canvas':
            result = reader.recognize(np.asarray(image),horizontal_list=[[0,image.width,0,image.height]],free_list=[],detail=1,paragraph=False,**options)
        else:
            result = reader.readtext(np.asarray(image),detail=1,paragraph=False,**options)
    segments=[]
    for box,text,confidence in result:
        if str(text).strip():
            segments.append({'text':str(text).strip(),'confidence':float(confidence),
                             'box':[[int(p[0]),int(p[1])] for p in box]})
    # EasyOCR returns detections in reading order for common left-to-right layouts.
    return {'text':' '.join(x['text'] for x in segments),'segments':segments,'source':source}
