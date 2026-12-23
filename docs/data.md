# Data and licenses, as found on 2026-12-23

| What | Used for | License as found | Where it says so |
| --- | --- | --- | --- |
| [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), revision `d99838e261282b5198596c33d7a106ca66230ff0` | base model | Apache-2.0 | model card; ungated |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), revision `e7a14c47621a0b2f905fe22e42f601ac0e218201` | the teacher | Apache-2.0 | model card; ungated |
| [Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech), revision `2e83e61823b4c47dcbcb1980bb88601274127609`; English from [mls_eng_10k](https://huggingface.co/datasets/parler-tts/mls_eng_10k), revision `22ad0ad7a3f32d8ec26c6b670ba7091200a5a1f8` | training, other languages | CC BY 4.0 | the cards' metadata |
| [AISHELL-1](https://huggingface.co/datasets/AISHELL/AISHELL-1), revision `bbe295d530192a4cd41644b711c9aecd087df653` | training, Mandarin | Apache-2.0 | the card's metadata, from the publisher |
| [Swiss Parliaments Corpus](https://www.cs.technik.fhnw.ch/i4ds-datasets) version 2, 2020-08-25 | training (planned) | MIT | the data set page, and `SPC_2024710/README.txt` in the archive: "License: MIT". No full license text or copyright line in it |
| [All Swiss German Dialects Test Set](https://www.cs.technik.fhnw.ch/i4ds-datasets) version 1, 2021-03-10 | evaluation only | MIT | the data set page, and `README.txt` in the archive: "License: MIT". No full license text or copyright line in it |
| [Gemeinderat Zürich Audio Corpus](https://www.cs.technik.fhnw.ch/i4ds-datasets) version 1, 2021-03-10 | training, with transcripts made by a model of ours (planned) | MIT | the data set page: "License: MIT". The `README.txt` in the archive names the source and the hours, **no license** |
| [FLEURS](https://huggingface.co/datasets/google/fleurs), revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` | evaluation only | CC BY 4.0 | data set card: "licensed under the Creative Commons license (CC-BY)"; the version 4.0 is from the card's metadata and to be checked again before publishing |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b13558, `f8437be4f0ae6876793ad85440acee0e4cdc2bf0` | conversion, running | MIT | its `LICENSE` |

The FHNW page is by the FHNW Institute for Data Science (i4Ds). It says of the corpus "Dataset based on Swiss German
parliament debates and their Standard German transcripts. Parliament: Grosser Rat Kanton Bern", and of the test set
"Text data is from the German Common Voice project."

## Files

| File in `data/raw` | Bytes | SHA-256 |
| --- | --- | --- |
| `asgdts_v1.zip` | 1,603,017,371 | `7ca2492143b6d418ca42d6407f939ce8d2c53f66999e05906931ccefe6ff3148` |
| `spc_v2.zip` | 40,491,117,141 | `9cb3cb789bb3e5287a3e78f96f9bb2fd1dd907371ca7a577d6c34a2a4e137eff` |
| `zurich_v1.zip` | 69,466,553,143 | `4ceba648dfd798b311e644631a0dd9231e593660f453c0253ffdf1b6477e97e1` |

FLEURS is fixed by its revision (`scripts/fetch_fleurs.py`).

## What is in them

**ASGDTS**: 5,750 clips, 12.72 h, FLAC at 44.1 kHz, 56,082 words after normalization, 17 regions (Basel-Stadt counts as
`BL`). Use the `accent` column of `all.tsv`: `dialect_region` in `public.csv` differs from it for at least one clip.

**SPC v2**: one `clips.tar` (40.4 GB of FLAC) and tables. The published version is `SPC_2024710/`: `train_all.tsv` with
147,370 clips (292.56 h, 198 speakers by its README), `train_0.7.tsv` with 128,779 (255.74 h), `train_0.9.tsv` with 90,324
(176.43 h), and `test.tsv` with 3,332 (6.02 h), which shares no clip with `train_all.tsv`. `private/all.tsv` lists 2,167
clips more, in neither split; they are not used. `iou_estimate` estimates how well text and audio were aligned.

The sentences are the parliament's own transcripts. By the README, Amazon Transcribe served to align them with the audio
and to estimate the quality of that; its text is not in the labels.

**Gemeinderat Zürich**: `zurich_unlabeled.tar` inside the zip, one MP3 for each speech, in a folder for each meeting, 1,208 h
by its README. No transcripts. The files' tags name the speakers; the names are not kept. `scripts/prepare_zurich.py` takes
speeches by hash and cuts them into clips of 3 to 16 s at the quietest moments.

## Not used, and why

- **SPC_R** (`i4ds/spc_r`, CC BY 4.0, 555 h): its transcripts were corrected with GPT-4o, whose terms forbid using its
  output for competing models.
- **STT4SG-350** (343 h, all dialect regions in equal parts) and **SDS-200** (200 h): research only and no redistribution,
  signed license. Commercial use can be asked for at SwissNLP; that is up to the owner.
- **Models under CC BY-NC**, also not to make transcripts.
