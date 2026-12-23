# Where it stands, and what comes next

Written on 2026-12-23, after the first night of training.

## The question, answered

**How close to 24-25 % WER on ASGDTS does Nano get with free data?** To **22.60 %** on the 5,238 clips that no choice was
made on (unchanged: 34.08 %), with Q4_K_M in llama.cpp as fast as before. All 17 regions improved.

**What happens to its other languages?** They suffer: see the README. It is a second model next to the base model.

The best model is **`mix-avg`**: `runs/mix-avg/best` (Transformers, BF16), `models/gguf/mix-avg` (BF16 and Q4_K_M),
`runs/mix-avg/final/report.md` (all measurements and the 34 clips as text). None of this is committed: the folders are only
on this machine.

## The owner decides

1. **More dialects**: STT4SG-350 (343 h, all regions in equal parts) can be licensed for commercial use by asking
   SwissNLP (info@swissnlp.org). Ask in writing whether a model trained on it may be sold and published. The most direct
   help for Valais, Fribourg and eastern Switzerland.
2. **Publishing**: the code (MIT) and the weights (Apache-2.0 with Cohere's notices). Before: a lawyer's look at the chain
   of data and models, and a model card.
3. **Try it in the application**, with real dictation: read sentences are not what people say to an assistant.

## Open work

- **More from the same data is unlikely**: runs differ by about half a point now. The teacher has 18.6 % on the 512 clips,
  so a larger student, or training it longer with a higher rate for the decoder, may still gain something.
- **Other languages**: data with punctuation for French, Italian and Dutch, and any for Arabic, Greek, Japanese, Korean
  and Vietnamese; or keep the model close to the base model on them while training.
- The remaining 660 h of Zürich audio, and all weights of the teacher instead of LoRA.
- A test of real, spontaneous speech, with several people's voices. ASGDTS is read sentences only.
- Word timestamps after training are not checked.
- `scripts/fetch_base.sh` was not run as it is.
- Peak memory is 787 MB on the 512 clips, over the 0.7 GB aimed at; whether the base model needs the same was not measured.

## For whoever continues

- **WER on the 512 clips chooses, the 5,238 only report.** They were measured twice: for `bern-avg` and `mix-avg`.
- A low training loss says nothing: look at the WER on mixed dialects. Bern alone looks good while other dialects break.
- Learning rates above 1e-5 damage the small model. Averages of checkpoints were better than their parts nearly always.
- A run writes its process number to `runs/<name>/pid`; `setsid ... & echo $!` gives the wrong one.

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
