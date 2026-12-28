"""Reproducible local OCR comparison; handwriting examples downloaded once.

ClozeFormHandwriting test images/labels: CC BY 4.0, Shrey0900,
https://github.com/Shrey0900/ClozeFormHandwriting. Font examples are synthetic.
"""
import csv
import io
import json
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import text_ocr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'ocr-benchmark'
BASE = 'https://raw.githubusercontent.com/Shrey0900/ClozeFormHandwriting/c3e4798684f4d54a4aa635ba435220f475eecf0c/data/'


def fetch(path):
    target = DATA / path
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE + urllib.parse.quote(path), timeout=60) as response:
            target.write_bytes(response.read())
    return target


def cases():
    rows = list(csv.DictReader(fetch('log_test.txt').read_text(encoding='utf-8-sig').splitlines()))
    rng = random.Random(734)
    samples = []
    for writer in range(1, 7):
        choices = [row for row in rows if row['file_name'].startswith(f'test/{writer}_') and row['text'].isalpha()]
        for row in rng.sample(choices, 4):
            samples.append(('real words', row['text'], Image.open(fetch(row['file_name'])).convert('RGB')))
    fonts = ['Inkfree.ttf', 'segoepr.ttf', 'comic.ttf', 'LHANDW.TTF']
    examples = [('letters', 'A'), ('letters', 'B'), ('letters', 'HI'), ('letters', 'Z'),
                ('names', 'Tejas'), ('names', 'Priya'), ('names', 'Rahul'), ('names', 'Maria'),
                ('numbers', '12345'), ('numbers', '90817'), ('numbers', '2026'), ('numbers', '50139')]
    for font_name in fonts:
        font = ImageFont.truetype(str(Path('C:/Windows/Fonts') / font_name), 60)
        for category, label in examples:
            image = Image.new('RGB', (700, 160), 'white')
            ImageDraw.Draw(image).text((20, 25), label, font=font, fill='black')
            samples.append((category, label, image))
    return samples


def main():
    reader = text_ocr.get_reader()
    outcomes = []
    for index, (category, label, image) in enumerate(cases(), 1):
        image = text_ocr.prepare_canvas(image)
        common = dict(horizontal_list=[[0,image.width,0,image.height]], free_list=[], detail=1, paragraph=False)
        baseline = reader.recognize(np.asarray(image), **common)
        kwargs = {}
        if category == 'numbers': kwargs['allowlist'] = '0123456789'
        elif category in ('letters','names'): kwargs['allowlist'] = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz '
        improved = reader.recognize(np.asarray(image), **common, **kwargs)
        def result(rows): return ' '.join(str(row[1]).strip() for row in rows)
        outcomes.append({'category':category, 'label':label, 'baseline':result(baseline), 'candidate':result(improved)})
        print(f"{index}: {category} {label!r} -> {outcomes[-1]['baseline']!r} / {outcomes[-1]['candidate']!r}", flush=True)
    DATA.mkdir(parents=True,exist_ok=True)
    (DATA/'results.json').write_text(json.dumps(outcomes,indent=2),encoding='utf-8')
    for category in sorted({x['category'] for x in outcomes}):
        group = [x for x in outcomes if x['category']==category]
        print(category, len(group), *(sum(x[k]==x['label'] for x in group) for k in ('baseline','candidate')))


if __name__ == '__main__': main()
