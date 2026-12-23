# Swiss German Transcribe

Fine-tuning [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456M parameters)
so that it understands Swiss German and writes standard German, and still runs in llama.cpp on an ordinary processor.

The model is on Hugging Face:

- [syncrea/swiss-german-transcribe-GGUF](https://huggingface.co/syncrea/swiss-german-transcribe-GGUF) for llama.cpp:
  `llama-server -hf syncrea/swiss-german-transcribe-GGUF:Q4_K_M -np 1`
- [syncrea/swiss-german-transcribe](https://huggingface.co/syncrea/swiss-german-transcribe) for Transformers

This repository has the code and the notes: `docs/log.md` every experiment, `docs/data.md` the data and its licenses,
`docs/next.md` what is open. It is not made or endorsed by Cohere.

## Results

Word error rate (WER) on the 5,238 clips of the All Swiss German Dialects Test Set (ASGDTS) that no choice was made on:

| Model | WER |
| --- | --- |
| Nano, unchanged | 34.08 % |
| **Nano, this project (`mix-avg`)** | **22.60 %** |

In llama.cpp (Q4_K_M, processor, 4 threads of a Ryzen 9 9950X3D): 48 times real time, 580 to 790 MB of memory.

By region: GL 11.8, NW 15.2, GR 16.4, SZ 16.7, UR 21.7, BE 21.8, ZH 21.8, AG 22.1, TG 23.0, BL 23.0, LU 23.2, ZG 23.4,
SG 23.5, SH 26.0, SO 26.9, VS 30.1, FR 31.4 %. NW, SH, GL and FR have 10 to 50 clips each: rough numbers.

WER is over the corpus, after NFC, lower case, ß to ss, punctuation to spaces and collapsed whitespace; numbers are not
expanded. It counts a correct rewording as errors: the speakers read a standard German sentence and say it in their own
words.

## Limits

- **Other languages get worse** (FLEURS, 100 clips each, before and after): German 3.8 to 6.1 %, English 4.6 to 6.9 %,
  French 5.5 to 7.7 %, Italian 1.8 to 2.8 %, Dutch 4.5 to 18.8 %. Arabic, Greek, Japanese, Korean and Vietnamese are
  unusable. Use it next to the base model, not in its place.
- Training speech is from the parliaments of the canton of Bern and the city of Zürich. Other dialects improve through
  them, Valais and Fribourg least.
- It writes what is said, in standard German; it does not mark dialect words. Swiss spelling: ss, no ß.
- The base model takes at most 35 s of audio at once. Its word timestamps were not checked after training.
- llama-server samples with temperature 0.8 unless told otherwise. The released files set it to 0; files made with
  `sgt.convert` alone do not: send `temperature=0`.

## Repeat it

Linux x64, an NVIDIA GPU with 32 GB, about 250 GB of disk, [uv](https://docs.astral.sh/uv/).

```bash
uv sync
scripts/fetch_base.sh                                        # base model, llama.cpp's converter and build
scripts/fetch_data.sh asgdts && scripts/fetch_data.sh spc && scripts/fetch_data.sh zurich
uv run python scripts/fetch_fleurs.py && uv run python scripts/fetch_other.py
uv run python scripts/prepare_tests.py
uv run python scripts/prepare_spc.py pack && uv run python scripts/prepare_spc.py lists
uv run python scripts/prepare_zurich.py 550
uv run --with pyarrow==22.0.0 python scripts/prepare_other.py
uv run python -m sgt.transcribe models/base runs/base asgdts-34 asgdts-512 asgdts-5238 fleurs   # the baseline
```

Then, with the settings in `docs/log.md`: the first models on Bern alone and their mean (`sgt.train`, `sgt.average`); the
teacher, Cohere Transcribe 2.0 with LoRA; its transcripts of Zürich (`sgt.label`); all sources in one list
(`scripts/make_mix.py`); training on it; the mean; `scripts/finish.sh runs/<name>` for all measurements;
`scripts/make_release.py runs/<name>/best` for the folders on Hugging Face (texts in `release/`).

## Data and licenses

- The code is under the MIT License.
- The weights derive from Cohere Transcribe 2.0 Nano, which is under the **Apache License 2.0**. Any weights made here
  must be passed on with that license, its notices, and a statement that they were changed.
- Training: Swiss Parliaments Corpus v2 and Gemeinderat Zürich Audio Corpus (both FHNW i4Ds, listed as MIT), with
  transcripts of our own teacher (from Cohere Transcribe 2.0, Apache-2.0); Multilingual LibriSpeech (CC BY 4.0) and
  AISHELL-1 (Apache-2.0).
- Evaluation only: ASGDTS (MIT), FLEURS (CC BY 4.0).
- `docs/data.md` has sources, versions, checksums, and what was left out because of its license.
