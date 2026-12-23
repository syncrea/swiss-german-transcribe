---
license: apache-2.0
language:
- gsw
- de
base_model: CohereLabs/cohere-transcribe-2.0-nano
base_model_relation: finetune
pipeline_tag: automatic-speech-recognition
library_name: transformers
datasets:
- facebook/multilingual_librispeech
- parler-tts/mls_eng_10k
- AISHELL/AISHELL-1
tags:
- swiss-german
- schweizerdeutsch
- audio
- speech-recognition
---

# Swiss German Transcribe

Understands spoken **Swiss German** and writes **standard German**. A small model (450M parameters) that runs many times
faster than real time on an ordinary processor.

It is a changed version of [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano),
fine-tuned by [syncrea](https://github.com/syncrea). It is not made, checked or endorsed by Cohere.

- **For llama.cpp**: [syncrea/swiss-german-transcribe-GGUF](https://huggingface.co/syncrea/swiss-german-transcribe-GGUF)
- **Code, experiments and data notes**: [github.com/syncrea/swiss-german-transcribe](https://github.com/syncrea/swiss-german-transcribe)

## Results

Word error rate (WER, lower is better) on the All Swiss German Dialects Test Set (ASGDTS). The 5,238 clips were not used to
train or to choose anything; 512 others were used to choose between checkpoints.

| Model | WER |
| --- | --- |
| Cohere Transcribe 2.0 Nano | 34.1 % |
| **Swiss German Transcribe** | **22.6 %** |

| Region | Clips | Before | **After** | | Region | Clips | Before | **After** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Glarus | 36 | 13.1 | **11.8** | | Basel | 337 | 32.9 | **23.0** |
| Nidwalden | 10 | 25.3 | **15.2** | | Lucerne | 315 | 33.9 | **23.2** |
| Graubünden | 72 | 29.8 | **16.4** | | Zug | 183 | 33.5 | **23.4** |
| Schwyz | 56 | 26.7 | **16.7** | | St. Gallen | 693 | 35.1 | **23.5** |
| Uri | 94 | 35.1 | **21.7** | | Schaffhausen | 30 | 32.3 | **26.0** |
| Bern | 1,227 | 36.0 | **21.8** | | Solothurn | 225 | 34.6 | **26.9** |
| Zürich | 864 | 32.8 | **21.8** | | Valais | 99 | 38.7 | **30.1** |
| Aargau | 656 | 33.4 | **22.1** | | Fribourg | 45 | 41.3 | **31.4** |
| Thurgau | 296 | 33.1 | **23.0** | | | | | |

Regions with fewer than about 100 clips are rough numbers. WER is over the corpus after NFC, lower case, ß to ss,
punctuation to spaces and collapsed whitespace; numbers are not expanded. A correct rewording counts as errors: the
speakers of the test read a standard German sentence and say it in their dialect.

## Use

```bash
pip install "transformers[torch,audio]>=5.27.0"
```

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "syncrea/swiss-german-transcribe"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")

inputs = processor.apply_transcription_request("speech.wav", language="de").to(
    model.device, dtype=model.dtype
)
outputs = model.generate(**inputs)
print(processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0])
```

Always give the language `de`.

## Limits

- **Other languages got worse.** Use this model for Swiss German and the base model for everything else. Error rates on 100
  clips of FLEURS each, before and after: standard German 3.8 to 6.1 %, English 4.6 to 6.9 %, French 5.5 to 7.7 %, Italian
  1.8 to 2.8 %, Spanish 3.2 to 4.6 %, Portuguese 3.5 to 5.1 %, Polish 5.8 to 10.8 %, Mandarin 9.4 to 13.4 % (characters),
  Dutch 4.5 to 18.8 %. **Arabic, Greek, Japanese, Korean and Vietnamese no longer work.**
- Tested on read sentences only, not on spontaneous talk, several speakers or noise.
- Training speech is from parliaments: formal topics, and mostly the dialects of Bern and Zürich.
- Like all such models it can leave out words, make up words, or repeat itself. Do not use it unchecked where a mistake does
  harm (medicine, law, minutes that count as evidence).
- Swiss spelling (ss, no ß). Dialect words are translated, not marked.
- The base model's word timestamps were not checked after the fine-tune.

## Training

1. The base model was fine-tuned on Swiss German debates with the parliament's own transcripts.
2. Cohere Transcribe 2.0 (2B, Apache-2.0) was fine-tuned on the same data (LoRA) and transcribed 545 h of debates that have
   no transcripts; 480 h were kept.
3. The base model was trained on both together with other languages, 789 h, and the weights of several checkpoints and of the
   base model were averaged.

| Data | Hours | License |
| --- | --- | --- |
| [Swiss Parliaments Corpus v2](https://www.cs.technik.fhnw.ch/i4ds-datasets), Grosser Rat Kanton Bern (FHNW i4Ds) | 252.8 | MIT |
| [Gemeinderat Zürich Audio Corpus](https://www.cs.technik.fhnw.ch/i4ds-datasets) (FHNW i4Ds), our transcripts | 480.1 | MIT |
| [Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech), 8 languages | 46.8 | CC BY 4.0 |
| [AISHELL-1](https://huggingface.co/datasets/AISHELL/AISHELL-1), Mandarin | 9.0 | Apache-2.0 |

No data or model outputs under non-commercial licenses were used, no broadcasts, and no output of proprietary models.
Test sets: ASGDTS (FHNW i4Ds, MIT) and [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0).

## License

Apache License 2.0, like the base model, © Cohere; changes © 2026 syncrea GmbH. **Changed from the original**: all weights
except the word timestamp heads were trained further and averaged, as described above.
