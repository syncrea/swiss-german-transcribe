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
  (36-38 % in an earlier trial) carry this noise.
- **A checkpoint saved by Transformers converts to an empty decoder without an error**: its tensors are named
  `model.encoder...` instead of `encoder...`. `sgt.model.save_model` writes the base model's names, and `sgt.convert`
  stops when the number of tensors is wrong. Base model loaded in FP32, saved so and converted: the same transcripts in
  Q4_K_M as the original.

## 2026-12-23: stopped

The SPC download was stopped at 8 of 40 GB and deleted; the server cannot resume it. No baseline on the full test set, no
training.

## 2026-12-23: CUDA crashed under WSL

The first use of the GPU ended in a segmentation fault in `libnvidia-ptxjitcompiler.so.580.196.07`, a library of Ubuntu's
own `libnvidia-compute-580` package, next to WSL's driver 616.64. `sgt.gpu.use_wsl_driver` loads the libraries of WSL's
driver first; nothing on the system was changed. A script that uses CUDA without `sgt.model.load_model` must call it.

## 2026-12-23: baseline of the unchanged model

`python -m sgt.transcribe models/base runs/base asgdts-34 asgdts-512 asgdts-5238 fleurs`: BF16, greedy, language given,
batches of at most 64 clips.

| Set | WER |
| --- | --- |
| ASGDTS, the 5,238 to report | **34.08 %** |
| ASGDTS, the 512 to watch | 34.53 % |
| ASGDTS, 34 clips | 36.04 %, the same as BF16 in llama.cpp |

No clip ran into the token limit; two of the 5,238 came out empty. By region (5,238): GL 13.1, NW 25.3, SZ 26.7, GR 29.8,
SH 32.3, ZH 32.8, BL 32.9, TG 33.1, AG 33.4, ZG 33.5, LU 33.9, SO 34.6, UR 35.1, SG 35.1, BE 36.0, VS 38.7, FR 41.3.

| FLEURS, 100 clips each | de | en | es | fr | it | nl | pl | pt | ar | el | ko | vi | ja (CER) | zh (CER) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Error rate in % | 3.80 | 4.58 | 3.17 | 5.49 | 1.79 | 4.52 | 5.76 | 3.45 | 12.91 | 8.22 | 11.24 | 6.78 | 4.53 | 9.42 |

Mean loss of the unchanged model on 16 clips of FLEURS `de`: 0.14, so labels and prompt fit the model.

## 2026-12-23: no kernels from the Hub

Transformers 5.27.1 downloads compiled kernels (`kernels-community`: RMSNorm, rotary, activation) from the Hugging Face
Hub by default, unpinned, and runs them. `load_model` now passes `use_kernels=False`. The baseline above was made with
them; repeated without, all transcripts of all 17 sets are the same.

Loss of the base model on 8 clips of very different length, FP32 with BF16 autocast: 72.64 in one padded batch, 73.05 one
by one (sums over all tokens). After a backward pass all trained weights have a gradient.

## 2026-12-23: Swiss Parliaments Corpus prepared

`scripts/prepare_spc.py pack` and `lists`. All 150,702 clips of the official splits are in `data/packed/spc.pcm` (33 GB).

| Step | Clips left | Hours left |
| --- | --- | --- |
| training and test split | 150,702 | 298.59 |
| not an official test clip | 147,370 | 292.57 |
| alignment at least 0.7 | 128,779 | 255.75 |
| 1 to 30 s | 127,679 | 253.83 |
| 1 to 45 characters per second | 127,679 | 253.83 |
| text not in ASGDTS | 127,678 | 253.83 |
| text not in the SPC test set | 127,665 | 253.82 |
| held out: 19 speakers with little audio each | 536 | 1.02 |
| **training** (no held-out speaker or text) | **127,118** | **252.80** |

## 2026-12-23: learning 32 clips by heart

32 clips of `spc-train`, one update per step, 442.5 M trained weights (all but the word timestamp heads), WER measured on
the same clips by free transcription. The unchanged model: 43.05 %, loss 1.457 per token.

| Settings | Steps | WER |
| --- | --- | --- |
| lr 1e-4, 2 % warmup (2 steps) | 50 / 100 | **147 % / 43.6 %**, loss 0.03 |
| lr 1e-4, 30 % warmup | 50 | 0.0 % |
| lr 1e-4, 10 % warmup, encoder frozen | 50 / 100 | 0.0 % / 0.0 % |
| lr 1e-5, 10 % warmup | 50 | 0.0 % |

The first run failed: it wrote training sentences word for word, but those of other clips. Its remaining loss was all in
the first word (0.3 to 2.0 there, about 0 after it). It had learnt the texts and no longer listened. With a longer warmup
that does not happen at the same learning rate. **A low loss does not show that the model listens; the WER does.** The
failed checkpoint converted and gave the same WER in llama.cpp (43.57 % in BF16), so conversion of a trained model works.

Checked on the way: the decoder does not see later tokens, and a clip's loss is the same in a batch and alone.

## 2026-12-23: speed, and the learning rate

`spc-train`, updates of 32 clips in passes of at most 320 s: about 4 updates per second, 19-22 GB of video memory,
**about 17 minutes for one pass over the 252.8 h**.

2,000 updates each (half a pass), 10 % warmup, cosine to zero, all weights but the timestamp heads. WER on the 512 clips
to watch, 34.57 % before (FP32 weights; 34.53 % in BF16):

| Learning rate | 500 | 1,000 | 1,500 | 2,000 |
| --- | --- | --- | --- | --- |
| **1e-5** | 32.14 | 31.98 | 27.75 | **29.48** |
| 5e-5 | 70.09 | 52.47 | 43.53 | 40.51 |
| 2e-4 | 96.66 | 79.53 | 67.96 | 62.43 |

- The end of the 1e-5 run is one clip: it repeated a name until the token limit, 140 errors for 11 words, 2.8 points of
  WER. Counting at most one error per reference word it is at 26.71 % (before: 34.29 %). Checkpoints are now chosen by
  this capped WER; the WER reported stays the usual one.
- Held-out Bern speakers (536 clips): 50.71 % before, 38.60 % after, and 38.69 % with 5e-5, which had ruined ASGDTS. A
  score on Bern alone would not have shown that.
- The early encoder layers have very uneven gradients: per clip, median 15, largest 182, and for some clips FP32 and BF16
  disagree completely (cosine 0.02 in one batch) while the loss is the same. From encoder layer 18 on and in the decoder
  they agree (0.999). Not the cause: the RMSNorms' tiny epsilon; no frame is near zero.
- A saved checkpoint loaded again gives the same WER (27.71 % in BF16), and rounding to BF16 changes nothing.

## 2026-12-23: a gentler encoder

As the learning rate runs above (2,000 updates), capped WER on the 512 clips at the end: 1e-5 for all **26.71 %**; encoder
6e-6 and decoder 3e-5 27.15 %; encoder 1e-5 and decoder 5e-5 29.62 %. No gain: the full run uses 1e-5 for all.

## 2026-12-23: three passes over Bern are worse than half a pass

`runs/bern-1`: `spc-train`, 3 epochs (11,916 updates, about 50 minutes), lr 1e-5, 5 % warmup. Capped WER on the 512 clips:
29.6 % after 1,000 updates, 31.4 % after 4,000, best 28.76 % after 10,000, 28.84 % at the end. The training loss falls in
steps where a pass begins (0.52, 0.34, 0.18): it learns the Bern texts by heart. Clean German suffers too (FLEURS `de` 3.80
to 14.08 %).

## 2026-12-23: averaged weights

Means of the unchanged model and the best checkpoints of `lr-1e-5` (A), `enc6e-6-dec3e-5` (B), `enc1e-5-dec5e-5` and
`bern-1` (C), WER in %. The 512 clips chose between them.

| Mean | 512 clips | Held-out Bern | FLEURS `de` |
| --- | --- | --- | --- |
| unchanged | 34.57 | 50.71 | 3.80 |
| A / B / C alone | 27.69 / 27.35 / 29.10 | 38.10 / 36.50 / 35.36 | 8.32 / 9.01 / 14.08 |
| 3/4 A + 1/4 unchanged | 26.26 | 36.59 | 5.72 |
| 0.6 C + 0.4 unchanged | 25.86 | 34.88 | 5.30 |
| A + C | 24.79 | 33.62 | 8.28 |
| A + B + C | **24.75** | 34.04 | 7.18 |
| A + B + C + unchanged | 25.26 | 34.20 | **5.08** |

Every mean is better than its parts. The last one became the first candidate, for its clean German.

## 2026-12-23: first candidate, `bern-avg`

`python -m sgt.average runs/bern-avg/best models/base=1 runs/lr-1e-5/best=1 runs/enc6e-6-dec3e-5/best=1 runs/bern-1/best=1`,
then `scripts/finish.sh runs/bern-avg`.

- **ASGDTS, the 5,238 clips: 24.74 %** (unchanged 34.08 %). The 512: 25.14 %. The 34: 28.90 % (36.04 %).
- All 17 regions are better than before: BE 23.3, ZH 24.3, AG 24.3, BL 25.0, TG 25.5, LU 25.6, SG 26.8, SO 28.6, VS 30.1.
- Q4_K_M on the processor, 4 threads: 25.4 % on the 512 clips, 48 times real time, peak memory 788 MB (575 MB for the 34).
- **Most other languages are lost**: de 5.2, en 8.2, it 9.7, es 10.6, pt 11.0, fr 15.7, pl 34.1, nl 54.9 %, and ar, el, ja, ko,
  vi, zh useless. As it is, a second model next to the base model, for German only.

## 2026-12-23: the teacher

Cohere Transcribe 2.0 (2.1 B weights, Apache-2.0, revision `e7a14c47621a0b2f905fe22e42f601ac0e218201`), the same
architecture and tokenizer. Trained with LoRA of rank 64 on all linear layers of encoder and decoder (140 M weights, FP32,
on frozen BF16 weights), because a full fine-tune needs more than the card's 32 GB. `spc-train`, 1,000 updates of 32 clips
(a quarter of a pass, 14 minutes), 10 % warmup.

| | 512 clips | Held-out Bern |
| --- | --- | --- |
| unchanged | 24.53 | 43.79 |
| lr 1e-4 | 18.74 | 34.15 |
| lr 3e-5 | 19.20 | 35.28 |
| **mean of the two: the teacher** | **18.64** | **33.91** |

More of Bern was not tried: three passes made the small model worse on other dialects.

## 2026-12-23: Zürich transcribed by the teacher

`python -m sgt.label models/teacher zurich runs/labels/zurich-teacher.jsonl`: 200,312 clips, 544.7 h, 421 times real time.
Read by eye: fluent standard German, also numbers of votes and parliamentary phrases. `scripts/make_mix.py 0.15 1` leaves
169,556 clips with **480.1 h**: out are 16 that never ended, about 10,300 without text, 358 with the same three words three
times, and the least confident ones (mean log probability below -0.313; with the empty ones 15 % of all clips).

## 2026-12-23: other languages, so that they are not forgotten

83 h of Multilingual LibriSpeech (de, en, es, fr, it, nl, pl, pt) and AISHELL-1 (zh). Their human transcripts have neither
capitals nor punctuation, so the unchanged large model transcribed them. It seems to know the audiobooks: it copies their
style too, German has an end mark in 7 % of the clips, English in 84 %. Kept are clips with at most 10 % errors against the
human text, German only with an end mark: 18,262 clips, 55.8 h (German 0.6 h). Arabic, Greek, Japanese, Korean and
Vietnamese have no data.

`data/packed/mix.jsonl`: 314,936 clips, 788.7 h: Bern 252.8 h, Zürich 480.1 h, other languages 55.8 h.

## 2026-12-23: Bern, Zürich and other languages together

`runs/mix-1`: `mix`, 2 epochs (19,682 updates of 32 clips, 90 minutes), lr 1e-5, 5 % warmup, SpecAugment, running average of
the weights (decay 0.999) for evaluation and checkpoints. Capped WER on the 512 clips: 23.34 % after 2,000 updates, best
**23.10 %** after 6,000, 23.55 % at the end. Flat after the first tenth, but without the decline of the Bern runs.

Means of weights, WER in % (`avg` is the first candidate, `bern-avg`):

| Mean | 512 | Held-out Bern | de | en | fr | it | nl |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `avg` | 25.18 | 34.21 | 5.03 | 8.14 | 15.76 | 9.41 | 54.63 |
| `mix-1` | 23.26 | 34.59 | 7.50 | 7.12 | 8.90 | 4.07 | 15.96 |
| 0.7 `mix-1` + 0.3 unchanged | 23.83 | 35.05 | 5.17 | 6.36 | 7.06 | 2.48 | 9.25 |
| 0.7 `mix-1` + 0.3 `bern-1` | 22.72 | 33.72 | 7.09 | 6.76 | 8.67 | 3.63 | 35.55 |
| **0.7 `mix-1` + 0.3 `avg`** | **22.66** | 34.42 | 6.13 | 6.90 | 7.45 | 2.81 | 18.76 |

## 2026-12-23: second candidate, `mix-avg`

`python -m sgt.average runs/mix-avg/best runs/mix-1/best=7 runs/bern-avg/best=3`, then `scripts/finish.sh runs/mix-avg`.

- **ASGDTS, the 5,238 clips: 22.60 %** (unchanged 34.08 %, first candidate 24.74 %). The 512: 22.62 %. The 34: 25.00 %.
- By region: GL 11.8, NW 15.2, GR 16.4, SZ 16.7, UR 21.7, BE 21.8, ZH 21.8, AG 22.1, TG 23.0, BL 23.0, LU 23.2, ZG 23.4,
  SG 23.5, SH 26.0, SO 26.9, VS 30.1, FR 31.4. Better than the first candidate everywhere but SH, FR (worse) and VS (same).
- Q4_K_M on the processor, 4 threads: 22.86 % on the 512 clips, 48 times real time, peak memory 787 MB.
- FLEURS: de 6.1, en 6.9, it 2.8, es 4.6, pt 5.1, fr 7.7, pl 10.8, zh 13.4, nl 18.8 %. Arabic, Greek, Japanese, Korean and
  Vietnamese, without training data, are unusable. French, Italian and Dutch end without a mark in 13 to 18 of 100
  transcripts (before: none), as feared from the audiobook texts.

## 2026-12-23: Bern with the teacher's transcripts, no real gain

The parliament edits its transcripts ("Ich nahm dies sofort auf und sagte zu"), the teacher writes what is said ("Ich habe
das sofort aufgenommen und Ja gesagt"): 26.6 % WER between the two. `mix-teacher`: Bern by the teacher 248.0 h (the longest
1,198 clips have no text: labelling stopped at the first one over 35 s, since fixed), Zürich and other languages as before.

`runs/mix-2`: from `mix-avg`, 6,000 updates, lr 1e-5, otherwise as `mix-1`. The first start ended after 550 updates with
`CUDA error: unknown error`, cause not found, perhaps a reset of the driver; the second ran through.

| WER in % | 512 | Held-out Bern | de | en | fr | it |
| --- | --- | --- | --- | --- | --- | --- |
| `mix-avg` | 22.76 | 34.43 | 6.13 | 6.76 | 7.49 | 2.81 |
| `mix-2` | 23.02 | 34.76 | 7.22 | 8.28 | 10.82 | 3.91 |
| mean of both | 22.22 | 33.70 | 6.36 | 7.61 | 7.96 | 3.14 |

Half a point on 512 clips, paid for with the other languages: `mix-avg` stays. Not measured on the 5,238.

## 2026-12-23: Q8_0 next to Q4_K_M

`sgt.convert` now writes both. `mix-avg` in llama.cpp b13558, processor, 4 threads, temperature 0, the 512 clips:

| | Both files | WER | Times real time | Peak memory |
| --- | --- | --- | --- | --- |
| Q4_K_M | 283 MB | 22.86 % | 47.4 | 787 MB |
| Q8_0 | 473 MB | 22.72 % | 31.4 | 935 MB |
| BF16 | 887 MB | 22.74 % | 29.1 | 1,331 MB |

The differences in WER are too small to mean anything: Q4_K_M loses nothing that can be measured here.

## 2026-12-23: smaller than Q4, and mixed precision

`mix-avg`, both files quantized from BF16 without an importance matrix; WER in %, processor.

| | Both files | 512 clips | FLEURS `de` | Held-out Bern | Peak memory, 34 / 512 clips | Times real time, 34 clips |
| --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | 283 MB | 22.86 | 6.17 | 34.57 | 578 / 787 MB | 48.8-49.3 |
| Q4_K_S | 257 MB | 23.10 | | | - / 768 MB | |
| Q3_K_L | 232 MB | 22.80 | | | - / 711 MB | |
| Q3 mixed | 230 MB | 22.90 | 6.63 | 34.62 | 526 / 736 MB | 48.0-49.2 |
| **Q3_K_M** | **217 MB** | **22.76** | 6.45 | 34.73 | **494 / 706 MB** | 49.5-50.3 |
| Q3_K_S | 200 MB | 22.76 | 6.77 | 34.75 | 469 / 679 MB | 47.4-49.5 |
| Q3_K_S, encoder's feed-forward gate and up in Q2_K | 183 MB | 23.95 | | | - / 662 MB | |
| Q3_K_S, encoder layers 6-17 in Q2_K | 182 MB | 24.59 | | | - / 664 MB | |

"Q3 mixed": `--tensor-type` with Q4_K for the encoder's first and last two layers and all its `ffn_down`, Q6_K for
`a.pre_encode.out`, Q3_K for the rest, decoder Q4_K_M. No better than Q3_K_M. Q2_K as the base type of the encoder makes
llama-quantize stop with a fatal error (`llama-hparams.cpp:55`); as an override it works. Accuracy breaks at Q2.
Not tried: an importance matrix (llama-imatrix reads text; the encoder would need its own statistics).

