"""Transcribes audio without transcripts, to train on. Can be interrupted: the same command goes on where it stopped.

    uv run python -m sgt.label models/teacher zurich runs/labels/zurich-teacher.jsonl

Each line: `id`, `hypothesis`, `finished`, and `confidence`, the mean log probability of the transcript's tokens.
"""

import json
import sys
import time
from itertools import batched, groupby
from pathlib import Path

import torch

from sgt.filters import length_fits
from sgt.model import IGNORE, load_model, load_processor, training_batch
from sgt.pack import PACKED, Audio, batches_by_length, hours, read_list
from sgt.transcribe import transcribe

PART = 2048  # clips between two saves


@torch.inference_mode()
def confidences(model, processor, rows: list[dict], audio: Audio, language: str) -> dict[str, float]:
    """The mean log probability the model gives its own transcript (with the end token), by clip."""
    found = {}
    for batch in batches_by_length(rows, 640.0, 64):
        inputs = training_batch(
            processor, [audio.waveform(r) for r in batch], [r["hypothesis"] for r in batch], language
        )
        inputs = {key: value.to("cuda") for key, value in inputs.items()}
        labels = inputs.pop("labels")
        inputs["input_features"] = inputs["input_features"].to(model.dtype)
        logits = model(**inputs, use_cache=False).logits
        losses = torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), labels, ignore_index=IGNORE, reduction="none"
        )
        means = -losses.sum(1) / (labels != IGNORE).sum(1)
        found |= {row["id"]: round(value, 4) for row, value in zip(batch, means.tolist(), strict=True)}
    return found


def label(checkpoint: Path, name: str, out: Path) -> None:
    """Appends the transcripts of the clips of 1 to 30 s that the file does not have yet."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in read_list(out)} if out.exists() else set()
    # longer clips are not trained on, and the model takes no more than 35 s
    rows = [row for row in read_list(PACKED / f"{name}.jsonl") if row["id"] not in done and length_fits(row)]
    # clips of one part are of one language and of similar length
    rows.sort(key=lambda row: (row.get("language", "de"), row["samples"]))
    processor, model, audio = load_processor(), load_model(checkpoint, torch.bfloat16).eval(), Audio(name)
    start, finished_hours, all_hours = time.perf_counter(), 0.0, hours(rows)
    parts = [
        (language, part)
        for language, some in groupby(rows, key=lambda row: row.get("language", "de"))
        for part in batched(some, PART)
    ]
    for language, part in parts:
        result = transcribe(model, processor, list(part), audio, language)
        sure = confidences(model, processor, result, audio, language)
        with out.open("a", encoding="utf-8") as lines:
            for row in result:
                line = {key: row[key] for key in ("id", "hypothesis", "finished")}
                lines.write(json.dumps({**line, "confidence": sure[row["id"]]}, ensure_ascii=False) + "\n")
        finished_hours += hours(part)
        speed = finished_hours * 3600 / (time.perf_counter() - start)
        print(f"{finished_hours:.1f} of {all_hours:.1f} h, {speed:.0f} times real time", flush=True)


if __name__ == "__main__":
    label(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
