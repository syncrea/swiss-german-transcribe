"""A checkpoint in Transformers' format to the two GGUF files llama.cpp runs, in BF16, Q8_0, Q4_K_M and Q3_K_M.

    uv run python -m sgt.convert models/base models/gguf/base

The converter is llama.cpp's own at the commit below (scripts/fetch_base.sh clones it), llama-quantize comes from the
release build of the same commit.
"""

import os
import struct
import subprocess
import sys
from pathlib import Path

LLAMA_COMMIT = "f8437be4f0ae6876793ad85440acee0e4cdc2bf0"  # b13558
QUANTIZATIONS = ("Q8_0", "Q4_K_M", "Q3_K_M")
TENSORS = {"decoder": 74, "mmproj": 760}  # of this architecture and size
LLAMA_SOURCE = Path("cache/llama.cpp")
LLAMA_BUILD = Path(os.environ.get("LLAMA_BUILD", "cache/llama-b13558"))


def tensor_count(file: Path) -> int:
    """How many tensors a GGUF file says it has (magic, version, then the count)."""
    with file.open("rb") as data:
        magic, _version, count = struct.unpack("<4sIQ", data.read(16))
    if magic != b"GGUF":
        raise ValueError(f"{file} is not a GGUF file")
    return count


def convert(checkpoint: Path, out: Path, metadata: Path | None = None) -> None:
    """Writes decoder-<type>.gguf and mmproj-<type>.gguf (the encoder) in BF16 and each quantization.

    `metadata` is a JSON file with values for the GGUF header (name, license); without it the folder names the model.
    """
    head = subprocess.check_output(["git", "-C", LLAMA_SOURCE, "rev-parse", "HEAD"], text=True).strip()
    if head != LLAMA_COMMIT:
        raise RuntimeError(f"{LLAMA_SOURCE} is at {head}, expected {LLAMA_COMMIT}")
    out.mkdir(parents=True, exist_ok=True)
    script = LLAMA_SOURCE / "convert_hf_to_gguf.py"
    for part, options in (("decoder", []), ("mmproj", ["--mmproj"])):
        full = out / f"{part}-BF16.gguf"
        convert_command = [
            sys.executable,
            script,
            checkpoint,
            *options,
            *(["--metadata", metadata] if metadata else []),
            "--outtype",
            "bf16",
            "--outfile",
            full,
        ]
        subprocess.run(convert_command, check=True)
        found = tensor_count(full)
        if found != TENSORS[part]:
            raise RuntimeError(
                f"{full} has {found} tensors, expected {TENSORS[part]}: wrong names in the checkpoint?"
            )
        for quantization in QUANTIZATIONS:
            subprocess.run(
                [LLAMA_BUILD / "llama-quantize", full, out / f"{part}-{quantization}.gguf", quantization],
                check=True,
                env={**os.environ, "LD_LIBRARY_PATH": str(LLAMA_BUILD.resolve())},
            )


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
