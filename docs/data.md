# Data and licenses, as found on 2026-12-23

| What | Used for | License as found | Where it says so |
| --- | --- | --- | --- |
| [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), revision `d99838e261282b5198596c33d7a106ca66230ff0` | base model | Apache-2.0 | model card; ungated |
| [Swiss Parliaments Corpus](https://www.cs.technik.fhnw.ch/i4ds-datasets) version 2, 2020-08-25 | training (planned) | MIT | the data set page: "License: MIT". **No license file seen yet**: only the first 8 of 40 GB were looked at |
| [All Swiss German Dialects Test Set](https://www.cs.technik.fhnw.ch/i4ds-datasets) version 1, 2021-03-10 | evaluation only | MIT | the data set page, and `README.txt` in the archive: "License: MIT". No full license text or copyright line in it |
| [Gemeinderat Zürich Audio Corpus](https://www.cs.technik.fhnw.ch/i4ds-datasets) version 1, 2021-03-10 | later stage, not downloaded | MIT | the data set page |
| [FLEURS](https://huggingface.co/datasets/google/fleurs), revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` | evaluation only | CC BY 4.0 | data set card: "licensed under the Creative Commons license (CC-BY)"; the version 4.0 is from the card's metadata and to be checked again before publishing |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b13558, `f8437be4f0ae6876793ad85440acee0e4cdc2bf0` | conversion, running | MIT | its `LICENSE` |

The FHNW page is by the FHNW Institute for Data Science (i4Ds). It says of the corpus "Dataset based on Swiss German
parliament debates and their Standard German transcripts. Parliament: Grosser Rat Kanton Bern", and of the test set
"Text data is from the German Common Voice project."

## Files

| File in `data/raw` | Bytes | SHA-256 |
| --- | --- | --- |
| `asgdts_v1.zip` | 1,603,017,371 | `7ca2492143b6d418ca42d6407f939ce8d2c53f66999e05906931ccefe6ff3148` |
| `spc_v2.zip` | 40,491,117,141 | not downloaded completely yet |

FLEURS is fixed by its revision (`scripts/fetch_fleurs.py`).

## What is in them

**ASGDTS**: 5,750 clips, 12.72 h, FLAC at 44.1 kHz, 56,082 words after normalization, 17 regions (Basel-Stadt counts as
`BL`). Use the `accent` column of `all.tsv`: `dialect_region` in `public.csv` differs from it for at least one clip.

**SPC v2** (from the start of an incomplete download, checked only as far as said here): `private/all.tsv` lists 152,869
clips with the columns `client_id`, `path`, `sentence`, ..., `iou_estimate` (how well text and audio were aligned).
At least 0.7: 133,649 clips; at least 0.8: 120,605; at least 0.9: 93,892. That others' `train_0.7` split means this
threshold is likely, not confirmed. `private/test.tsv` has 3,332 clips, **all of them also in `all.tsv`**: take them out
before training. The folder `SPC_2024710/` has a `test.tsv` that begins with the same rows. The rest of the archive is
not known yet.
