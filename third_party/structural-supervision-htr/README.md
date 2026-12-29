Training reference: https://github.com/Shrey0900/structural-supervision-htr

NeuroScribe's word-training script adapts the standard TrOCR cross-entropy
fine-tuning workflow described by this MIT-licensed project. The upstream
license is retained here. It does not implement the project's structural
auxiliary loss and does not claim to reproduce its reported results.

The adaptation freezes the encoder and caches its outputs for CPU training,
uses the official dataset train/test files, and reserves validation words
from the training partition. It does not require WandB or paid APIs.

Dataset: Shrey0900/ClozeFormHandwriting, CC BY 4.0. The images remain local
in ignored data files; cite the upstream dataset when distributing results.
