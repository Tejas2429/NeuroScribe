"""Create an honest baseline comparison from saved runs and a drawing proxy."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core
from drawing_proxy_benchmark import run as drawing_proxy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline',required=True)
    parser.add_argument('--improved',required=True)
    parser.add_argument('--augmentation-pair',nargs=2,metavar=('WITH_AUGMENTATION','WITHOUT_AUGMENTATION'))
    args = parser.parse_args()
    runs = {r['id']:r for r in core.get_runs()}
    baseline, improved = runs[args.baseline],runs[args.improved]
    if any(r['status']!='completed' or r['config'].get('dataset')!='mnist' for r in (baseline,improved)):
        raise ValueError('Both runs must be completed MNIST models')
    proxy = drawing_proxy([args.baseline,args.improved],200)
    lines = ['# MNIST training and drawing preprocessing comparison','',
             'Both runs use the same fixed 1,000-image validation split and the official 10,000-image MNIST test set.',
             'The test set has been inspected in previous experiments; this is not a fresh independent test.', '',
             '| Run | Model | Training examples | Epochs | Augmented | Validation accuracy | Test accuracy | Test macro F1 |',
             '|---|---|---:|---:|---|---:|---:|---:|']
    for r in (baseline,improved):
        c,m = r['config'],r['metrics']
        lines.append(f"| {r['id']} | {c['model'].upper()} | {m['train_samples']} | {c['epochs']} | {c.get('augmentation',False)} | {m['val_accuracy']:.4f} | {m['test_accuracy']:.4f} | {m['test_macro_f1']:.4f} |")
    lines += ['',f"Test accuracy difference: {(improved['metrics']['test_accuracy']-baseline['metrics']['test_accuracy'])*100:+.2f} percentage points.",
              'Training examples, number of epochs, and augmentation changed together; this comparison cannot attribute the change to any one factor.', '',
              ]
    if args.augmentation_pair:
        aug, noaug = (runs[i] for i in args.augmentation_pair)
        fields = ('dataset','model','train_limit','epochs','learning_rate','seed')
        if any(aug['config'].get(k)!=noaug['config'].get(k) for k in fields) or not aug['config'].get('augmentation') or noaug['config'].get('augmentation'):
            raise ValueError('Augmentation pair must differ only in augmentation among the core training parameters')
        lines += ['## Matched augmentation comparison',
                  'Same architecture, data split, training sample count, epoch count, learning rate, and seed. One seed only; the test set was previously inspected.', '',
                  '| Run | Augmented | Validation accuracy | Test accuracy |', '|---|---|---:|---:|']
        for r in (aug,noaug):
            lines.append(f"| {r['id']} | {r['config'].get('augmentation',False)} | {r['metrics']['val_accuracy']:.4f} | {r['metrics']['test_accuracy']:.4f} |")
        lines.append('')
    lines += ['## Drawing preprocessing proxy',
              '200 synthetic canvas renderings of labeled MNIST validation images (fixed sample and placement). These are not human drawings and overlap the model-selection validation set; this is a diagnostic, not an independent real-world accuracy estimate.', '',
              '| Run | Legacy preprocessing | Center-of-mass preprocessing |', '|---|---:|---:|']
    for run_id in (args.baseline,args.improved):
        row=proxy['models'][run_id]
        lines.append(f"| {run_id} | {row['legacy']['correct']}/200 ({row['legacy']['accuracy']:.1%}) | {row['center_mass_v1']['correct']}/200 ({row['center_mass_v1']['accuracy']:.1%}) |")
    lines += ['',f"Saved user-labeled drawings available in the most recent 500: {len(core.get_drawings())}. Their accuracy is not estimated here.",
              'The center-of-mass preprocessing is used by newly configured runs; older saved runs retain legacy preprocessing.', '']
    output = core.DATA/'reports'/f"accuracy-{args.baseline}-vs-{args.improved}.md"
    output.parent.mkdir(exist_ok=True)
    output.write_text('\n'.join(lines),encoding='utf-8')
    print(output)
    print(json.dumps(proxy,indent=2))

if __name__ == '__main__': main()
