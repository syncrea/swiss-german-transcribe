"""Fine-tunes the model on packed clips.

    uv run python -m sgt.train runs/<name> --train spc-train --lr 1e-4 --epochs 2

Writes into the run's folder: `config.json`, `metrics.jsonl`, `last.pt` (to resume: the same command again) and `best/`
(the checkpoint with the lowest capped WER on the watched set, in the base model's format).
"""

import argparse
import copy
import fcntl
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sgt.lora import add_lora, merge_lora
from sgt.model import BASE, IGNORE, load_model, load_processor, save_model, training_batch
from sgt.pack import PACKED, Audio, batches_by_length, read_list
from sgt.regularize import RunningAverage, spec_augment
from sgt.text import clean_label
from sgt.transcribe import score, transcribe

GROUP = 50  # updates whose clips are sorted by length together
LANGUAGE = "de"


def parse(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--train", required=True, help="list in data/packed")
    parser.add_argument("--train-audio", default="spc", help="packed audio of rows that name no `pack`")
    parser.add_argument("--watch", default="asgdts-512")
    parser.add_argument("--init", type=Path, default=BASE)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--encoder-lr-scale", type=float, default=1.0, help="0 freezes the encoder")
    parser.add_argument("--lora", type=int, default=0, help="rank; trains only LoRA, on frozen BF16 weights")
    parser.add_argument("--augment", action="store_true", help="SpecAugment")
    parser.add_argument("--average", type=float, default=0.0, help="decay of the weights' running average")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0, help="the whole schedule, instead of --epochs")
    parser.add_argument("--clips", type=int, default=32, help="clips of one update")
    parser.add_argument("--pass-seconds", type=float, default=480.0, help="padded audio of one pass")
    parser.add_argument("--warmup", type=float, default=0.02)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args(arguments)


def learning_rate(step: int, steps: int, warmup: float) -> float:
    """Factor of the learning rate at a step (from 0): linear warmup, then a cosine down to zero."""
    ramp = max(1, round(steps * warmup))
    if step < ramp:
        return (step + 1) / ramp
    return 0.5 * (1 + math.cos(math.pi * (step - ramp) / max(1, steps - ramp)))


def updates_of_epoch(rows: list[dict], clips: int, seed: int) -> list[list[dict]]:
    """The epoch's updates: shuffled, clips of similar length together. The same seed gives the same order."""
    order = random.Random(seed)
    rows = rows.copy()
    order.shuffle(rows)
    updates = []
    for start in range(0, len(rows), GROUP * clips):
        group = sorted(rows[start : start + GROUP * clips], key=lambda r: r["samples"])
        updates += [group[i : i + clips] for i in range(0, len(group), clips)]
    updates = [update for update in updates if len(update) == clips]
    order.shuffle(updates)
    return updates


class Updates(Dataset):
    """Each item is one update: its passes, ready for the model."""

    def __init__(self, updates: list[list[dict]], default_pack: str, pass_seconds: float) -> None:
        self.updates, self.default_pack, self.pass_seconds = updates, default_pack, pass_seconds
        self.packs: dict[str, Audio] = {}
        self.processor = load_processor()

    def __len__(self) -> int:
        return len(self.updates)

    def waveform(self, row: dict) -> np.ndarray:
        """The clip's audio, from the packed file its row names."""
        name = row.get("pack", self.default_pack)
        if name not in self.packs:
            self.packs[name] = Audio(name)
        return self.packs[name].waveform(row)

    def __getitem__(self, index: int) -> list[dict]:
        return [
            training_batch(
                self.processor,
                [self.waveform(row) for row in part],
                [clean_label(row["text"]) for row in part],
                [row.get("language", LANGUAGE) for row in part],
            )
            for part in batches_by_length(self.updates[index], self.pass_seconds, len(self.updates[index]))
        ]


def training_mode(model) -> None:
    """Training mode, but BatchNorm keeps the running statistics of the base model."""
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def loss_sum(model, batch: dict, random: torch.Generator | None = None) -> torch.Tensor:
    """The loss summed over the pass's tokens; divided by the tokens of the whole update it does not depend on how
    the update is split. With a random generator, pieces of the audio are hidden."""
    if random:
        lengths = batch["attention_mask"].sum(1)
        batch = {**batch, "input_features": spec_augment(batch["input_features"], lengths, random)}
    batch = {key: value.to("cuda", non_blocking=True) for key, value in batch.items()}
    labels = batch.pop("labels")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(**batch, use_cache=False).logits
    return torch.nn.functional.cross_entropy(
        logits.float().flatten(0, 1), labels.flatten(), ignore_index=IGNORE, reduction="sum"
    )


def parameter_groups(model, lr: float, encoder_scale: float, weight_decay: float) -> list[dict]:
    """Encoder and the rest, with and without weight decay (none on norms and biases). The heads for word timestamps
    are not trained."""
    groups: dict[tuple[bool, bool], list] = {}
    for name, parameter in model.named_parameters():
        encoder = name.startswith("model.encoder.")
        if name.startswith("alignment_head.") or (encoder and encoder_scale == 0):
            parameter.requires_grad_(False)
        if not parameter.requires_grad:
            continue
        groups.setdefault((encoder, parameter.ndim > 1), []).append(parameter)
    return [
        {
            "params": parameters,
            "lr": lr * (encoder_scale if encoder else 1),
            "weight_decay": weight_decay if decays else 0.0,
        }
        for (encoder, decays), parameters in groups.items()
    ]


def write_whole(path: Path, content: dict) -> None:
    """Saves next to the file and renames, so that an interrupted save leaves the old one."""
    part = path.with_suffix(".part")
    torch.save(content, part)
    part.rename(path)


def train(args: argparse.Namespace) -> None:
    args.run.mkdir(parents=True, exist_ok=True)
    lock = (args.run / "lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a second start of the same run stops here
    (args.run / "pid").write_text(f"{os.getpid()}\n")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config_file = args.run / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise SystemExit(f"{config_file} has other settings: use another folder")
    config_file.write_text(json.dumps(config, indent=2) + "\n")

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    dtype = torch.bfloat16 if args.lora else torch.float32
    processor, model = load_processor(), load_model(args.init, dtype)
    if args.lora:
        add_lora(model, args.lora, ("model.encoder.layers.", "model.decoder.layers."))
    rows = read_list(PACKED / f"{args.train}.jsonl")
    watched, watched_audio = read_list(PACKED / f"{args.watch}.jsonl"), Audio(args.watch.split("-")[0])
    per_epoch = len(updates_of_epoch(rows, args.clips, args.seed))
    if not per_epoch:
        raise SystemExit("fewer clips than one update takes")
    steps = args.max_steps or round(per_epoch * args.epochs)
    groups = parameter_groups(model, args.lr, args.encoder_lr_scale, args.weight_decay)
    parameters = [p for group in groups for p in group["params"]]
    optimizer = torch.optim.AdamW(groups, fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: learning_rate(n, steps, args.warmup))

    average = RunningAverage(parameters, args.average) if args.average else None
    random_pieces = torch.Generator().manual_seed(args.seed) if args.augment else None

    step, best = 0, float("inf")
    last = args.run / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cuda", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        step, best = state["step"], state["best"]
        if average:
            average.values, average.updates = state["average"], step
        del state

    def report(**values) -> None:
        line = json.dumps({"step": step, **values})
        print(line, flush=True)
        with (args.run / "metrics.jsonl").open("a") as out:
            out.write(line + "\n")

    def evaluate() -> None:
        nonlocal best
        scores = score(transcribe(model, processor, watched, watched_audio, LANGUAGE), LANGUAGE)
        report(
            wer=scores["error_rate"],
            capped=scores["capped_wer"],
            empty=scores["empty"],
            unfinished=scores["unfinished"],
        )
        if scores["capped_wer"] < best and step:
            best = scores["capped_wer"]
            result = copy.deepcopy(model)
            merge_lora(result)
            save_model(result, processor, args.run / "best")
        training_mode(model)

    report(steps=steps, per_epoch=per_epoch, clips=len(rows), parameters=sum(p.numel() for p in parameters))
    if step == 0:
        evaluate()
    training_mode(model)
    losses, audio_seconds, start = [], 0.0, time.perf_counter()
    while step < steps:
        epoch = step // per_epoch
        left = updates_of_epoch(rows, args.clips, args.seed + epoch)[step % per_epoch :][: steps - step]
        data = Updates(left, args.train_audio, args.pass_seconds)
        loader = DataLoader(
            data,
            batch_size=None,
            num_workers=args.workers,
            pin_memory=True,
            prefetch_factor=4 if args.workers else None,
        )
        for passes, update in zip(loader, left, strict=True):
            tokens = sum(int((batch["labels"] != IGNORE).sum()) for batch in passes)
            total = torch.zeros((), device="cuda")
            for batch in passes:
                loss = loss_sum(model, batch, random_pieces) / tokens
                loss.backward()
                total += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(parameters, args.clip_norm)
            if not torch.isfinite(norm):
                raise RuntimeError(f"gradient norm {norm.item()} at step {step}")
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            if average:
                average.update()
            step += 1
            losses.append(total)
            audio_seconds += sum(row["samples"] for row in update) / 16_000
            if step % args.log_every == 0 or step == steps:
                elapsed = time.perf_counter() - start
                report(
                    loss=round(torch.stack(losses).mean().item(), 4),
                    norm=round(norm.item(), 2),
                    lr=schedule.get_last_lr()[-1],
                    times_real_time=round(audio_seconds / elapsed),
                    updates_per_second=round(len(losses) / elapsed, 2),
                    memory_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1),
                )
                losses, audio_seconds, start = [], 0.0, time.perf_counter()
            if step % args.eval_every == 0 or step == steps:
                with average.applied() if average else nullcontext():
                    evaluate()
                state = {
                    "average": average.values if average else None,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(),
                }
                write_whole(last, {**state, "step": step, "best": best})
                losses, audio_seconds, start = [], 0.0, time.perf_counter()


if __name__ == "__main__":
    train(parse())
