---
license: apache-2.0
language:
- gsw
- de
base_model: syncrea/swiss-german-transcribe
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
tags:
- swiss-german
- schweizerdeutsch
- speech-recognition
- gguf
- llama.cpp
---

# Swiss German Transcribe, GGUF

[Swiss German Transcribe](https://huggingface.co/syncrea/swiss-german-transcribe) for
[llama.cpp](https://github.com/ggml-org/llama.cpp): understands spoken **Swiss German** and writes **standard German**, on
an ordinary processor. Results by region, limits and training are described there.

It is a changed version of [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano),
fine-tuned by [syncrea](https://github.com/syncrea). It is not made, checked or endorsed by Cohere.

## Files

The model needs **two files of the same version**: the text decoder and the audio encoder (`mmproj-`).

| Version | Both files | WER | Peak memory | Times real time |
| --- | --- | --- | --- | --- |
| **Q4_K_M** (recommended) | 283 MB | 22.9 % | 787 MB | 47 |
| Q3_K_M (little memory) | 217 MB | 22.8 % | 706 MB | 50 |
| Q8_0 | 473 MB | 22.7 % | 935 MB | 31 |
| BF16 (not quantized) | 887 MB | 22.7 % | 1,331 MB | 29 |

WER on 512 clips of the All Swiss German Dialects Test Set, on 4 threads of a Ryzen 9 9950X3D; the differences between the
versions are too small to mean anything. The unquantized model has 22.6 % on the 5,238 clips kept for reporting (the base
model: 34.1 %). The speed of Q3_K_M was measured on 34 clips, where Q4_K_M has 49.

## Use

With llama.cpp b13558 or later:

```bash
llama-server -hf syncrea/swiss-german-transcribe-GGUF:Q4_K_M -np 1
```

It fetches both files. `-np 1` is needed: this kind of model takes one request at a time.

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@speech.wav -F language=de -F model=swiss-german-transcribe
```

Always give the language `de`. The files set the temperature to 0, so the same audio gives the same text; do not raise it.
Audio of at most 35 s at once.

## License

Apache License 2.0, like the base model, © Cohere; changes © 2026 syncrea GmbH: fine-tuned weights, converted to GGUF and
quantized.
