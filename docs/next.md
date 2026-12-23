# Where it stands, and what comes next

Written on 2026-12-23, when the first session stopped on purpose at the end of step 2.

## The question

origami, a commercial product, already runs Cohere Transcribe 2.0 Nano in llama.cpp for voice input. It understands
Swiss German badly. The best small Swiss German model (Parakeet, by Flurin17) is CC BY-NC. The owner wants a model of
our own that may be sold and published (code MIT, weights with the base model's Apache-2.0 notices).

**How close to 24-25 % WER on ASGDTS does Nano get with free data, and what happens to its other languages?**

| Result on ASGDTS | Then |
| --- | --- |
| about 25 % or better | go on: the Gemeinderat Zürich audio (1,208 h, no transcripts), transcribed by a larger model whose license allows that |
| near 30 % | stop, and choose between Whisper Turbo Swiss German (MIT) and a commercial license for the Parakeet model |
| between | the owner decides |

**Target to run**: Q4_K_M for both files in llama.cpp b13558, on the processor with 4 threads, about 0.7 GB of memory.
The base model needs 578 MB (server process, 34 short clips).

## Checked

- Normalization and WER equal those of the published models (word counts per region match).
- Labels and features equal those Transformers' own processor builds for training.
- The unchanged base model converts to GGUF and transcribes exactly like the published files, in BF16 and Q4_K_M; so
  does a checkpoint loaded in FP32 and saved with `sgt.model.save_model`.
- ASGDTS is packed: `asgdts-512` (to watch), `asgdts-5238` (to report), `asgdts-34`. FLEURS: 100 clips for each of 14
  languages, `fleurs-<language>`.

## Not checked, not there

- Nothing ran on the GPU: `load_model`, a loss, a training step, memory, throughput.
- No baseline on the 512, the 5,238 or FLEURS. No GPU transcription code, no training script, no finish script.
- SPC is not downloaded. Its layout is known only in part, and no license file was seen (`docs/data.md`).
- `scripts/fetch_base.sh` and `scripts/fetch_data.sh` were not run as they are: the same downloads were made by hand, and
  the llama.cpp build was copied from the spike.
- `models/gguf/published` holds links into the spike.

## Next steps, in order

Commit each one, and write it into `docs/log.md`.

### 1. SPC download

`scripts/fetch_data.sh spc` in the background (40.5 GB, about 25 minutes; not resumable). Look for a license file in the
archive and record it and the checksum in `docs/data.md`. If the license is not what the page says, stop and report.

### 2. Baseline on the GPU

Write `sgt.transcribe`: batches by length, language `de`, greedy, BF16, `prompt_ids` as decoder input, a limit on new
tokens; record clips that hit it (loops) and empty ones. Then WER of the unchanged model on the 512 and the 5,238, per
region, and on FLEURS for all 14 languages (CER for zh and ja, `SCORED_BY_CHARACTER`). Compare the 34 clips with
llama.cpp's 36.0 % (BF16).

### 3. SPC preparation

Read the FLACs straight from the zip, pack them with `write_pack`, and report hours before and after each filter:
the official test clips out, `iou_estimate` at least 0.7 (others used `train_0.7`, 253.8 h after cleaning; the whole set
is described as 293 h), `clean_label`, `has_text`, `length_fits`, `rate_fits`, `not_in(ASGDTS and SPC test)`, `unique`.
Keep a small held-out part of SPC, by speaker if possible. 293 h packed are about 34 GB.

### 4. Training script, overfit test, throughput

The published recipe for Cohere's 2B model to start from: AdamW, lr 1e-5, 2 % warmup, cosine decay, weight decay 0.01,
gradient clipping 1.0, FP32 master weights with BF16 autocast, updates of 32 clips, length-grouped batches, loss as the
mean over all tokens of the update (so splitting it into smaller passes changes nothing), BatchNorm running statistics
frozen (those modules in `eval`), clips of 1-30 s and 1-45 characters per second, labels NFC with ß to ss.

First check the path: the loss of the unchanged model on clean German (FLEURS `de`) must be low, the loss must not
depend on padding, and a few clips must be learnt by heart, through the end token, and come out right in `generate` and
after conversion in llama.cpp. Then measure throughput and memory; leave video memory for the desktop.

### 5. Short comparisons, at most about 2 hours together

About three learning rates (a model of 456M probably wants more than 1e-5; the Parakeet run used 2.5e-4), and the full
fine-tune against decoder only or a lower rate for the encoder if it seems worthwhile. Choose on the 512 clips or on
held-out SPC data, **never on the 5,238**.

### 6. The full run

Estimate its time from the measured throughput. **Over about 12 hours: stop and ask.** Otherwise start it so that it
survives the session: `setsid nohup`, output in `runs/<name>/train.log`, the PID in a file; resumable from checkpoints;
WER on the 512 during training; the best checkpoint kept and old ones deleted (a full checkpoint with optimizer is about
5.5 GB). Prevent an accidental double start, but no automatic restarts. Watch it past its first evaluation.

### 7. Finish script

`scripts/finish.sh`, one command for everything after training: ASGDTS (512, 5,238, per region), the 14 languages,
conversion to Q4_K_M, llama.cpp on the processor with 4 threads over the 34 and the 512 clips, memory and speed, one
results file in Markdown. Try it from end to end on an early checkpoint with a small subset, before the run ends.

### 8. Decide

With the table at the top. If the other languages hardly suffer, one model could serve all of them; otherwise it is a
second model next to the base. Then README, model card with the Apache-2.0 notices, and only with the owner's word
anything public.

If something fundamental fails (data not available, another license, no working training path, no conversion), stop and
report instead of working around it.

## Numbers to compare with

All with the same normalization, on the 5,750 clips of ASGDTS, from the model cards
[Flurin17/cohere-transcribe-swiss-german](https://huggingface.co/Flurin17/cohere-transcribe-swiss-german) and
[Flurin17/parakeet-tdt-0.6b-v3-swiss-german](https://huggingface.co/Flurin17/parakeet-tdt-0.6b-v3-swiss-german) (both CC
BY-NC 4.0: read their cards, use nothing of the models):

| Model | Parameters | WER |
| --- | --- | --- |
| Cohere Transcribe 03-2026, base / fine-tuned on 377 h, one epoch | 2B | 28.0 % / 20.8 % |
| Parakeet TDT v3, base / fine-tuned on about 374 h, two epochs | 0.6B | 36.2 % / 24.0 % |
| the same, plus 1,194 h of Zürich audio transcribed by a 30B model | 0.6B | 22.0 % |
| Whisper large v3 turbo Swiss German (gcoli, MIT) | 0.8B | 25.0 % |

Of the 377 h, 253.8 h are SPC v2 and 121.2 h private data, which we do not have. Of the 5,238 clips not watched, their
models had 20.8 % (Cohere) and 21.9 % (Parakeet); their choice of 512 clips is not ours.

On the 34 clips of the spike, Q4: Nano 36-38 % (36.7 % with temperature 0), Parakeet 27 %, Whisper Turbo Swiss German
30 %. The last two were measured before this repository existed.

## For the application

llama-server samples with temperature 0.8 unless told otherwise. An application that sends no `temperature` gets
transcripts that change from run to run; send `temperature=0`.

## For the Zürich stage

Candidates to transcribe the audio, licenses as their Hugging Face entries gave them on 2026-12-23, terms not read:
`gcoli/whisper-large-v3-swiss-german-mit` (MIT, 22.8 % on ASGDTS by the cards above; what it was trained on must be
checked, broadcast data included), `CohereLabs/cohere-transcribe-2.0` (Apache-2.0),
`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (openmdw-1.1; Flurin17's teacher was a private fine-tune of it).
