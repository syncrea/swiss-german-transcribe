"""Builds the two folders for Hugging Face from a checkpoint. Uploads nothing.

    uv run python scripts/make_release.py runs/mix-avg/best

`models/release/swiss-german-transcribe` is for Transformers, `models/release/swiss-german-transcribe-GGUF` for llama.cpp.
"""

import hashlib
import shutil
import sys
from pathlib import Path

from sgt.convert import QUANTIZATIONS, convert
from sgt.model import BASE

NAME = "swiss-german-transcribe"
RELEASE = Path("models/release")
TEXTS = Path("release")
# the original's files: a checkpoint saved by Transformers has them shortened, and the fine-tune does not change them
FROM_BASE = (
    "alignment_tokenizer",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def new_folder(name: str, card: str) -> Path:
    """An empty folder with the card and the license."""
    folder = RELEASE / name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy(TEXTS / card, folder / "README.md")
    shutil.copy(TEXTS / "LICENSE-APACHE-2.0", folder / "LICENSE")
    return folder


def main(checkpoint: Path) -> None:
    folder = new_folder(NAME, "model-card.md")
    for name in FROM_BASE:
        source = BASE / name
        (shutil.copytree if source.is_dir() else shutil.copyfile)(source, folder / name)
    shutil.copyfile(checkpoint / "model.safetensors", folder / "model.safetensors")

    gguf = new_folder(f"{NAME}-GGUF", "gguf-card.md")
    convert(folder, gguf, TEXTS / "metadata.json")
    sums = []
    for quantization in ("BF16", *QUANTIZATIONS):
        for part, prefix in (("decoder", ""), ("mmproj", "mmproj-")):
            # llama.cpp pairs the files of `-hf <repository>:<quantization>` by these names
            file = gguf / f"{prefix}{NAME}-{quantization}.gguf"
            (gguf / f"{part}-{quantization}.gguf").rename(file)
            sums.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.name}")
    (gguf / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
