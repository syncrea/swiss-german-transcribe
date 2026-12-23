"""Downloads the FLEURS test split of the 14 languages (CC BY 4.0, used for evaluation only) into data/raw/fleurs."""

from huggingface_hub import snapshot_download

from sgt.languages import FLEURS, FLEURS_REVISION

patterns = [f"data/{name}/{file}" for name in FLEURS.values() for file in ("test.tsv", "audio/test.tar.gz")]
print(
    snapshot_download(
        "google/fleurs",
        repo_type="dataset",
        revision=FLEURS_REVISION,
        allow_patterns=[*patterns, "README.md"],
        local_dir="data/raw/fleurs",
    )
)
