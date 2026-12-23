"""The model: loading it, and turning clips into its inputs and labels."""

from itertools import repeat
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

from sgt.gpu import use_wsl_driver

BASE = Path("models/base")
IGNORE = -100
# What llama-server sends for this model (common/chat.cpp of llama.cpp): the verbatim mode.
MODE = "verbatim"


def load_processor():
    """The base model's feature extractor and tokenizer; a fine-tune does not change them."""
    return AutoProcessor.from_pretrained(BASE)


def published_name(name: str) -> str:
    """A tensor's name as in the base model's file. Transformers saves it with `model.` in front."""
    return name.removeprefix("model.")


def save_model(model, processor, path: Path) -> None:
    """Saves in BF16 under the base model's tensor names. Changes the model's dtype.

    llama.cpp's converter leaves out tensors whose names it does not know, without an error: a checkpoint as
    Transformers saves it becomes an empty decoder.
    """
    model.to(torch.bfloat16).save_pretrained(path)
    processor.save_pretrained(path)
    file = path / "model.safetensors"
    tensors = {published_name(name): tensor for name, tensor in load_file(file).items()}
    save_file(tensors, file, metadata={"format": "pt"})


def load_model(path: Path = BASE, dtype: torch.dtype = torch.float32):
    """The model on the GPU."""
    use_wsl_driver()
    # by default Transformers downloads compiled kernels from the Hub, unpinned, and runs them
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        path, dtype=dtype, attn_implementation="sdpa", use_kernels=False
    )
    if model.use_kernels:
        raise RuntimeError("Transformers uses kernels from the Hub in spite of use_kernels=False")
    return model.to("cuda")


def prompt_ids(tokenizer, language: str | None) -> list[int]:
    """The decoder's prompt: start token, context, transcript, punctuation, mode, language."""
    language_token = f"<|{language or 'unklang'}|>"
    tokens = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", f"<|{MODE}|>", language_token]
    ids = tokenizer.convert_tokens_to_ids(tokens)
    if None in ids or tokenizer.unk_token_id in ids:
        raise ValueError(f"the tokenizer does not know the prompt {tokens}")
    return ids


def target_ids(tokenizer, text: str, language: str) -> tuple[list[int], list[int]]:
    """(decoder inputs, labels) of one transcript.

    The labels are the inputs moved by one: at each position the token that comes next. Only the transcript and its
    end token are learnt; the prompt is given at inference, so its positions are ignored.
    """
    prompt = prompt_ids(tokenizer, language)
    transcript = [*tokenizer.encode(text, add_special_tokens=False), tokenizer.eos_token_id]
    sequence = prompt + transcript
    return sequence[:-1], [IGNORE] * (len(prompt) - 1) + transcript


def features(processor, waveforms: list[np.ndarray]) -> dict[str, torch.Tensor]:
    """Log-mel features and their mask, padded to the longest clip."""
    out = processor.feature_extractor(waveforms, sampling_rate=16_000, return_tensors="pt")
    if len(out["input_features"]) != len(waveforms):
        raise ValueError("a clip is longer than the model takes in one piece")
    return {"input_features": out["input_features"], "attention_mask": out["attention_mask"]}


def pad(sequences: list[list[int]], value: int) -> torch.Tensor:
    """Right-pads to one tensor."""
    longest = max(map(len, sequences))
    return torch.tensor([s + [value] * (longest - len(s)) for s in sequences])


def training_batch(
    processor, waveforms: list[np.ndarray], texts: list[str], language: str | list[str]
) -> dict:
    """Everything `forward` needs for a training step. The language is one for all clips, or one for each."""
    tokenizer = processor.tokenizer
    languages = [language] * len(texts) if isinstance(language, str) else language
    inputs, labels = zip(*map(target_ids, repeat(tokenizer), texts, languages), strict=True)
    return {
        **features(processor, waveforms),
        "decoder_input_ids": pad(list(inputs), tokenizer.pad_token_id),
        "labels": pad(list(labels), IGNORE),
    }
