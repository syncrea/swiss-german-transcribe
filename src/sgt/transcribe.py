"""Transcribes packed sets on the GPU in batches, greedily and in BF16, and scores them.

    uv run python -m sgt.transcribe models/base runs/base asgdts-34 asgdts-512 asgdts-5238 fleurs

`fleurs` stands for all 14 languages. Writes the transcripts and `results.json` into the output folder.
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

from sgt.languages import FLEURS, SCORED_BY_CHARACTER
from sgt.model import features, load_model, load_processor, prompt_ids
from sgt.pack import PACKED, Audio, batches_by_length, hours, read_list, write_list
from sgt.text import cer, error_rate, normalize, wer, word_errors

MAX_NEW_TOKENS = 400  # 30 s of fast speech stay far below; what reaches it is a loop
BATCH_SECONDS, BATCH_CLIPS = 960.0, 64


def cut_at_end(ids: list[int], end: int) -> tuple[list[int], bool]:
    """(the tokens before the end token, whether there was one)."""
    return (ids[: ids.index(end)], True) if end in ids else (ids, False)


@torch.inference_mode()
def transcribe(model, processor, rows: list[dict], audio: Audio, language: str) -> list[dict]:
    """The rows in their order, each with its `hypothesis` and whether the model `finished` by itself."""
    tokenizer = processor.tokenizer
    prompt = prompt_ids(tokenizer, language)
    was_training = model.training
    model.eval()
    done: dict[str, dict] = {}
    for batch in batches_by_length(rows, BATCH_SECONDS, BATCH_CLIPS):
        inputs = features(processor, [audio.waveform(row) for row in batch])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                input_features=inputs["input_features"].to("cuda", model.dtype),
                attention_mask=inputs["attention_mask"].to("cuda"),
                decoder_input_ids=torch.tensor([prompt] * len(batch), device="cuda"),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
        for row, ids in zip(batch, out[:, len(prompt) :].tolist(), strict=True):
            tokens, finished = cut_at_end(ids, tokenizer.eos_token_id)
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            done[row["id"]] = {**row, "hypothesis": text, "finished": finished}
    model.train(was_training)
    return [done[row["id"]] for row in rows]


def score(rows: list[dict], language: str) -> dict:
    """The error rate, and how many clips came out empty or never ended."""
    by_character = language in SCORED_BY_CHARACTER
    rate = cer if by_character else wer
    counts = [word_errors(r["text"], r["hypothesis"]) for r in rows]
    result = {
        "clips": len(rows),
        "hours": round(hours(rows), 2),
        "metric": "CER" if by_character else "WER",
        "error_rate": round(rate([(r["text"], r["hypothesis"]) for r in rows]), 2),
        # at most one error per reference word: one clip that repeats itself does not decide between two models
        "capped_wer": round(error_rate((min(e, n), n) for e, n in counts), 2),
        "empty": sum(not normalize(r["hypothesis"]) for r in rows),
        "unfinished": sum(not r["finished"] for r in rows),
    }
    regions = defaultdict(list)
    for row in rows:
        if "region" in row:
            regions[row["region"]].append((row["text"], row["hypothesis"]))
    if regions:
        result["regions"] = {name: round(wer(pairs), 2) for name, pairs in sorted(regions.items())}
    return result


def sets_named(names: list[str]) -> list[tuple[str, str, str]]:
    """(set, its packed audio, its language) for each name; `fleurs` is all languages."""
    sets = []
    for name in names:
        if name == "fleurs":
            sets += [(f"fleurs-{language}", f"fleurs-{language}", language) for language in FLEURS]
        elif name.startswith("fleurs-"):
            sets.append((name, name, name.removeprefix("fleurs-")))
        else:
            sets.append((name, name.split("-")[0], "de"))
    return sets


def run(checkpoint: Path, out: Path, names: list[str]) -> dict:
    """Transcribes and scores the sets, and adds them to the folder's results.json."""
    processor, model = load_processor(), load_model(checkpoint, torch.bfloat16)
    file = out / "results.json"
    results = json.loads(file.read_text()) if file.exists() else {}
    for name, packed, language in sets_named(names):
        start = time.perf_counter()
        rows = transcribe(model, processor, read_list(PACKED / f"{name}.jsonl"), Audio(packed), language)
        elapsed = time.perf_counter() - start
        write_list(out / f"{name}.jsonl", rows)
        results[name] = score(rows, language)
        results[name]["times_real_time"] = round(hours(rows) * 3600 / elapsed)
        file.write_text(json.dumps(results, indent=2) + "\n")
        print(name, json.dumps(results[name]), flush=True)
    return results


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
