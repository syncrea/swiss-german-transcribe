"""Downloads a few hours of openly licensed speech in other languages, so that a fine-tune does not forget them.

    uv run python scripts/fetch_other.py

Multilingual LibriSpeech (CC BY 4.0) for eight languages, AISHELL-1 (Apache-2.0) for Mandarin.
"""

from pathlib import Path

from huggingface_hub import snapshot_download

RAW = Path("data/raw/other")
MLS = {
    "de": "german",
    "es": "spanish",
    "fr": "french",
    "it": "italian",
    "nl": "dutch",
    "pl": "polish",
    "pt": "portuguese",
}
SOURCES = {
    "facebook/multilingual_librispeech": (
        "2e83e61823b4c47dcbcb1980bb88601274127609",
        [f"{folder}/9_hours-*.parquet" for folder in MLS.values()],
    ),
    "parler-tts/mls_eng_10k": ("22ad0ad7a3f32d8ec26c6b670ba7091200a5a1f8", ["data/dev-*.parquet"]),
    "AISHELL/AISHELL-1": (
        "bbe295d530192a4cd41644b711c9aecd087df653",
        [
            "data_aishell/transcript/aishell_transcript_v0.8.txt",
            *(f"data_aishell/wav/S{n:04}.tar.gz" for n in range(2, 26)),
        ],
    ),
}

if __name__ == "__main__":
    for name, (revision, files) in SOURCES.items():
        folder = RAW / name.split("/")[1]
        snapshot_download(
            name, repo_type="dataset", revision=revision, allow_patterns=files, local_dir=folder
        )
        size = sum(file.stat().st_size for file in folder.rglob("*") if file.is_file())
        print(f"{name}: {size / 1e9:.2f} GB")
