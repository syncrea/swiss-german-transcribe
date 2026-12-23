# Swiss German Transcribe

Fine-tuning [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456M parameters)
so that it understands Swiss German and writes standard German, and still runs in llama.cpp on an ordinary processor.

**Status: a trial. Nothing is trained yet.** The project skeleton, the evaluation sets and the way to llama.cpp work;
`docs/next.md` has the next steps, `docs/log.md` what was tried.

## Repeat it

Linux x64, an NVIDIA GPU for training, [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                                      # Python 3.12 and the pinned packages
scripts/fetch_base.sh                                        # base model, llama.cpp's converter and build
scripts/fetch_data.sh asgdts                                 # test set (1.6 GB)
uv run python scripts/fetch_fleurs.py                        # test set of the 14 languages (5.6 GB)
uv run python scripts/prepare_tests.py                       # packs both into data/packed
uv run pytest
uv run python -m sgt.convert models/base models/gguf/base    # BF16 and Q4_K_M
uv run python -m sgt.llamacpp models/gguf/base Q4_K_M asgdts-34   # WER, speed, memory on the processor
```

## Results so far

The unchanged base model in llama.cpp b13558 (Q4_K_M, processor, 4 threads), on 34 clips, two of each of 17 regions:
36.7 % WER, 49 times real time (on a Ryzen 9 9950X3D), 578 MB of memory. 34 clips are far too few to compare models.

WER is over the corpus, after NFC, lower case, ß to ss, punctuation to spaces and collapsed whitespace; numbers are not
expanded. It counts a correct rewording as errors: the speakers read a standard German sentence and say it in their own
words.

## Limits

- The base model takes at most 35 s of audio at once.
- Fine-tuning the encoder may spoil the base model's word timestamps, whose heads read the encoder's inner layers. llama.cpp
  does not use them.

## Data and licenses

- The code is under the MIT License.
- The weights derive from Cohere Transcribe 2.0 Nano, which is under the **Apache License 2.0**. Any weights made here
  must be passed on with that license, its notices, and a statement that they were changed.
- Data: Swiss Parliaments Corpus v2 for training (planned), the All Swiss German Dialects Test Set for evaluation (both
  FHNW i4Ds, listed as MIT), FLEURS (CC BY 4.0) for evaluation only. `docs/data.md` has sources, versions and checksums.
