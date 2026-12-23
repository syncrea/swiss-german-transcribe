# Log

Every experiment with its settings and result, the failed ones too. Newest last.

## 2026-12-23: normalization

A published example (44 % for one sentence pair) and the published per-region numbers (fractions of 99 words for NW, 412
for GL, 512 for FR) show that the other models' "punctuation removed" means *replaced by a space*. Deleting it gives 405
words for GL and 507 for FR. `sgt.text.normalize` matches all three counts.

## 2026-12-23: training inputs

Read in Transformers 5.27.1: `labels` are compared with the logits of the same position (no further shift inside the
model), so labels are the decoder inputs moved by one. Our labels, features and masks equal those of
`CohereAsrV2Processor(..., output_labels=True)`: prompt and padding ignored, the end token learnt. Not done: a loss, an
overfit test, anything on the GPU.

## 2026-12-23: conversion of the unchanged base model

llama.cpp b13558, its `convert_hf_to_gguf.py` in this project's Python environment, `llama-quantize` of the release build.

- Decoder BF16: all 74 tensors equal the published GGUF byte for byte. Encoder (`mmproj`) BF16: 760 tensors, equal but
  for the 48 where BatchNorm is folded in; in the first layer, the only one measured, both files are within 1e-7 of the
  exact value.
- Q4_K_M: the same sizes as the files in use today.
- Transcripts of the 34 clips, ours against the published files: identical in BF16 and in Q4_K_M.

| 34 clips, processor, 4 threads, temperature 0 | WER | Times real time | Peak memory |
| --- | --- | --- | --- |
| BF16, ours | 36.04 % | 28.9 | 1,120 MB |
| BF16, published | 36.04 % | 29.9 | 1,119 MB |
| Q4_K_M, ours | 36.69 % | 49.4 | 578 MB |
| Q4_K_M, published | 36.69 % | 48.0 | 579 MB |

Two things went wrong first:

- **llama-server samples by default** (temperature 0.8). Two runs of the same file differed, and WER moved between 36.0
  and 38.3 %. `sgt.llamacpp` now sends `temperature=0`, and two runs are identical. Earlier numbers measured without it
  (the 36-38 % of the spike) carry this noise.
- **A checkpoint saved by Transformers converts to an empty decoder without an error**: its tensors are named
  `model.encoder...` instead of `encoder...`. `sgt.model.save_model` writes the base model's names, and `sgt.convert`
  stops when the number of tensors is wrong. Base model loaded in FP32, saved so and converted: the same transcripts in
  Q4_K_M as the original.

## 2026-12-23: stopped

The SPC download was stopped at 8 of 40 GB and deleted; the server cannot resume it. No baseline on the full test set, no
training.
