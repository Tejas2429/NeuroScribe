# Text recognition evaluation

## CPU fine-tuning: full official 600-image test

The local adaptation described in [WORD_TRAINING.md](WORD_TRAINING.md) used
2,151 training images and 249 validation images from the official 2,400-image
training partition. Three CPU training epochs froze the encoder; epoch one
had the lowest validation loss (2.4645 versus 2.6424 and 2.7447). Image hashes
did not overlap across training, validation and test; training and validation
target words were also disjoint. No test image was used for optimization.

| Pipeline | Exact words / 600 | Accuracy | Character error rate |
| --- | ---: | ---: | ---: |
| Original TrOCR small | 123 | 20.5% | 41.01% |
| Original TrOCR, first-word extraction | 132 | 22.0% | 40.24% |
| SimpleHTR | 32 | 5.33% | 41.09% |
| Fine-tuned, validation-selected single-word pipeline | 204 | 34.0% | 33.57% |

The final pipeline uses four-beam search, a 24-token output cap, repeated
trigram blocking and first-word extraction. Validation selected this output
mode (68/249 exact; 39.15% CER) over bounded beam output alone (63/249 exact;
84.66% CER). First-word extraction removes all text after the first whitespace
and therefore cannot preserve phrases or multi-word names. No spelling
dictionary or reference answers are used during inference.

The initial unrestricted fine-tuned decoder had 169/600 exact matches but
434.11% CER because of severe repeated outputs; that version is not served.
The new option is a domain-specific pipeline improvement, not proof that the
raw fine-tuned model is universally better.

**Generalization limit:** among 51 test images whose target words did not
occur in training, the final pipeline matched 14 (27.5%), versus 17 (33.3%)
for original TrOCR and 19 (37.3%) for original TrOCR with first-word
extraction. Improvements were concentrated in familiar vocabulary (190/549
versus 106/549 for original TrOCR). The original default remains available.
These six style groups do not establish independent writers. The prior 84
development examples also belong to this test partition, so this is not an
entirely untouched benchmark. No general accuracy claim is made for names,
numbers, new vocabulary or new writers. No confidence interval was estimated.

All per-image predictions, validation decoding settings, split manifests,
training losses and image-hash audit remain in ignored local data files.
The new checkpoint is exposed only after completed evaluation is recorded
in `data/trocr-finetuned/evaluated.json`. Weights and datasets are not bundled
in Git. This run used local CPU resources and no paid API or cloud account.

The current EasyOCR model is much less reliable on cursive handwriting than on clean, font-rendered text. On this machine, a drawn `HI` was previously read as `H|` with the default mixed-character setting. Optional letter-only and number-only modes constrain the possible output; they do not change or retrain the model.

The exact-match comparison below used `python tools/benchmark_ocr.py` and `python tools/benchmark_trocr.py` on CPU, with EasyOCR 1.7.1 and TrOCR small handwritten. The baseline uses unrestricted EasyOCR decoding. The restricted option uses EasyOCR with output restricted for the generated letter/name and number groups; the real-word group remains unrestricted. TrOCR recognizes the whole image as one line and does not use the restriction. Matches include case and punctuation. Each row is a small convenience sample, not a representative accuracy estimate.

All images were cropped and padded with the drawing-canvas preprocessing and passed as single lines. The EasyOCR upload path uses a separate text detector, so these measurements do not evaluate its uploaded-image detection behavior.

| Input group | Sample | EasyOCR | Restricted EasyOCR | TrOCR |
| --- | --- | ---: | ---: | ---: |
| Handwritten words | 24 images from six writers | 0/24 | 0/24 | 6/24 |
| Generated letters | 16 font-rendered images | 12/16 | 12/16 | 11/16 |
| Generated names | 16 font-rendered images | 14/16 | 14/16 | 15/16 |
| Generated numbers | 16 font-rendered images | 15/16 | 15/16 | 16/16 |

Handwritten samples and their labels come from the test set of [ClozeFormHandwriting](https://github.com/Shrey0900/ClozeFormHandwriting), released under CC BY 4.0. The script selects four alphabetic labels per writer using seed 734 and downloads the images into ignored local data files. This is a convenience selection and has not been independently audited or checked for overlap with EasyOCR training data. The other examples are rendered with four Windows fonts and are not real handwriting. The candidate and baseline outputs are saved locally in `data/ocr-benchmark/results.json` for inspection.

The optional character restrictions are useful only when the input type is known; they can discard valid characters and did not improve aggregate exact matches in this sample. TrOCR improved exact matches on these handwritten words but missed 18 of 24; it can also invent text and was worse on these single-letter examples. These results do not establish performance on unseen handwriting. A larger independent evaluation is needed before making general accuracy claims.

## Expanded real-word comparison

We compared the existing TrOCR small with the MIT-licensed [SimpleHTR word model](https://huggingface.co/PellelNitram/xournalpp-htr-simple-htr) and [TrOCR base](https://huggingface.co/microsoft/trocr-base-handwritten). The same 24 development images were retained, and 60 additional images were sampled (ten per writing style) from the dataset's test list using seed 87123, excluding the original 24 image paths. The data source is pinned to commit `c3e4798684f4d54a4aa635ba435220f475eecf0c`. The 60 additional images share the same six writing styles and may contain repeated words; this is not an independent new-writer test. Labels have not been manually audited, and possible training-data overlap was not established.

Exact matches are case- and punctuation-sensitive. Character error rate (CER) is total Levenshtein substitutions, insertions, and deletions divided by the total number of reference characters; lower is better. OCR text is evaluated as returned, without dictionary correction. All inputs were cropped and padded as single words.

| Samples | Model | Exact words | CER |
| --- | --- | ---: | ---: |
| Original 24 | TrOCR small | 6 / 24 | 45.1% |
| Original 24 | SimpleHTR | 4 / 24 | 35.9% |
| Original 24 | TrOCR base | 2 / 24 | 53.3% |
| Additional 60 | TrOCR small | 11 / 60 | 41.8% |
| Additional 60 | SimpleHTR | 3 / 60 | 38.6% |
| Additional 60 | TrOCR base | 10 / 60 | 45.9% |

The single-word model produced fewer character errors but fewer fully correct words on these samples. TrOCR base did not outperform TrOCR small here and is not integrated. These findings are specific to the samples and do not establish a general accuracy improvement. The model-card validation result for SimpleHTR was measured on another dataset and should not be compared directly with this table.

To reproduce, install the existing OCR and handwriting dependencies, run `./setup-word-ocr.ps1`, then run `python tools/benchmark_word_models.py`. For the base-model comparison, download the pinned `microsoft/trocr-base-handwritten` revision `eaacaf452b06415df8f10bb6fad3a4c11e609406` into `data/trocr-base` with Hugging Face Hub, then run `python tools/benchmark_trocr_base.py`. The base checkpoint is 1.33 GB; its expected SHA-256 is `25a40cddc7e6120140a3d5b9e3dd3878a92ada7b4f312953ab22edc19c2a5acc`. Per-image outputs are saved in ignored `data/ocr-benchmark` JSON files.

The initial 24 samples were also used to explore tighter cropping, square padding, stronger contrast, sharpening, and beam search with TrOCR small. None improved exact-match accuracy over its 6/24 baseline, so no such preprocessing change was adopted. Run `python tools/experiment_handwriting.py` to repeat this exploratory test. These images are development data, not a held-out evaluation.
