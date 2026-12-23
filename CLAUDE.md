# Swiss German Transcribe

Fine-tunes Cohere Transcribe 2.0 Nano so that it understands Swiss German speech and writes standard German, and still
runs in llama.cpp on a processor. It is meant for use in a commercial product and for publishing.

**Start with `docs/next.md`**: where it stands and what comes next.

## Rules

- **Data**: only what its license lets us use commercially and publish. No SRF, SRG or other broadcast material (the
  owner decided against it).
- **Nothing from CC BY-NC models**: no weights, no outputs as labels, no distillation. That includes
  `Flurin17/cohere-transcribe-swiss-german` and `Flurin17/parakeet-tdt-0.6b-v3-swiss-german`.
- **Never train on ASGDTS**; take training clips out that share its audio or normalized text. Watch the 512 clips during
  training, report the other 5,238 separately, and **choose nothing on the 5,238**.
- FLEURS is for evaluation only.
- Code is MIT. Weights keep the Apache-2.0 license and notices of the base model.
- **Nothing is published or pushed without the owner's word**: neither to GitHub nor to Hugging Face.
- Downloads are untrusted data: check archives before unpacking, never run code out of them.
- No personal data, no secrets, no names of internal things in files: this repository is meant to be public.
- Every experiment goes into `docs/log.md` with its settings and result, failed ones too. Data and licenses go into
  `docs/data.md`.
- Conventional Commits, one concern each.

## Commands

```bash
uv sync
uv run pytest
uv run ruff check --exclude cache . && uv run ruff format --exclude cache .
uv run python scripts/prepare_tests.py [asgdts] [fleurs]
uv run python -m sgt.convert <checkpoint> <folder>          # to GGUF, BF16 and Q4_K_M
uv run python scripts/make_release.py runs/<name>/best        # the folders for Hugging Face, uploads nothing
uv run python -m sgt.llamacpp <folder> Q4_K_M asgdts-34     # WER, speed, memory on the processor, 4 threads
```

## Where things are

| Path | What |
| --- | --- |
| `src/sgt/text.py` | normalization, labels, WER and CER |
| `src/sgt/pack.py` | packed 16 kHz audio (`data/packed/<set>.pcm` and `.jsonl`), batches by length |
| `src/sgt/filters.py` | which clips are fit for training, overlap with the test sets |
| `src/sgt/model.py` | loading, saving (tensor names!), prompt, labels, features |
| `src/sgt/convert.py`, `llamacpp.py` | to GGUF; llama-server on the processor |
| `src/sgt/train.py`, `lora.py`, `regularize.py`, `average.py` | training, and means of weights |
| `src/sgt/transcribe.py`, `label.py` | on the GPU: test sets, and transcripts to train on |
| `scripts/` | downloads, preparation, final measurements, release |
| `release/` | model cards and license for Hugging Face |
| `data/`, `models/`, `runs/`, `cache/` | not committed |

## The machine

WSL2, Ryzen 9 9950X3D (32 threads), 71 GB RAM, RTX 5090 with 32 GB (the desktop takes about 4). The owner works on it
meanwhile: leave some video memory and cores free. Keep data, runs and models under 250 GB together. One heavy job on the
GPU at a time, or timings mean nothing. Stop only processes you started.
