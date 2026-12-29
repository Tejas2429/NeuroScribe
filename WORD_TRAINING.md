# Local handwritten-word fine-tuning

Run `python tools/train_word_model.py` after installing the project's OCR and
handwriting requirements and downloading the original TrOCR small weights.
Training uses the full official 2,400-image ClozeFormHandwriting training
partition. Ten percent of its unique target words are reserved for validation;
all other target words are used for training. The 600 official test images
are never used for optimization or checkpoint selection.

The encoder is frozen and its features are cached in an ignored local NumPy
file. The decoder and encoder-to-decoder projection train for three epochs
using AdamW, learning rate 0.00003, batch size four and seed 2027. The
checkpoint with the lowest validation loss is retained. This CPU adaptation
follows the baseline training workflow in the MIT-licensed
[structural-supervision-htr project](https://github.com/Shrey0900/structural-supervision-htr);
its license is retained in `third_party`. It does not implement auxiliary
structural supervision or reproduce the authors' reported experiment.

After training, run `python tools/validate_word_decoding.py` to select bounded
beam decoding and optional first-word extraction on validation data only.
The trained option is specifically a single-word mode. First-word extraction
discards every whitespace-delimited word after the first; it cannot preserve
phrases or multi-word names. Selection settings and validation predictions
are saved with the checkpoint. The initial unrestricted decoder exhibited
severe repetition despite an increase in exact matches, so it was not served.

Run `python tools/evaluate_finetuned_words.py` to compare original TrOCR small,
SimpleHTR and the trained checkpoint on all 600 official test images. Output
is case- and punctuation-sensitive and no dictionary correction is applied.
The report distinguishes raw model output from the validated single-word
pipeline and also evaluates first-word extraction on the original baseline.
Per-image outputs and summary metrics are saved in `data/ocr-benchmark`.
The selected checkpoint lives in `data/trocr-finetuned`.

Dataset images and annotations are provided by
[Shrey0900/ClozeFormHandwriting](https://github.com/Shrey0900/ClozeFormHandwriting)
under CC BY 4.0, pinned to commit
`c3e4798684f4d54a4aa635ba435220f475eecf0c`. The official split contains repeated
target words across handwriting styles; this is a domain adaptation benchmark,
not evidence of accuracy on unseen vocabulary or new writers. Six style groups
do not establish six distinct writers. Annotation quality and any overlap with
pretraining corpora have not been independently established.

The 84 examples previously explored are contained within the official test
partition. They were used for earlier development, so the full test result
should not be described as an entirely untouched benchmark. Neither these
images nor their predictions enter the new training or validation selection.

To enable a completed checkpoint in the dashboard, `evaluated.json` must exist
beside its model files. Create this only after inspecting the comparison and
record the measured metrics and limitations there. The regular handwriting
model remains available for other inputs. No cloud account or paid API is
needed; CPU training can take substantial time.
