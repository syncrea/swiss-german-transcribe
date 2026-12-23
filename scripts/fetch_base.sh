#!/usr/bin/env bash
# Fetches the base model, llama.cpp's converter and its release build for the processor (Linux x64).
set -euo pipefail
cd "$(dirname "$0")/.."
commit=f8437be4f0ae6876793ad85440acee0e4cdc2bf0
mkdir -p cache models

uv run hf download CohereLabs/cohere-transcribe-2.0-nano \
  --revision d99838e261282b5198596c33d7a106ca66230ff0 --local-dir models/base

# the larger model, to become the teacher
uv run hf download CohereLabs/cohere-transcribe-2.0 \
  --revision e7a14c47621a0b2f905fe22e42f601ac0e218201 --local-dir models/large

if [ ! -d cache/llama.cpp ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp cache/llama.cpp
  git -C cache/llama.cpp checkout -q "$commit"
fi

if [ ! -e cache/llama-b13558 ]; then
  url=https://github.com/ggml-org/llama.cpp/releases/download/b13558/llama-b13558-bin-ubuntu-x64.tar.gz
  curl -fL "$url" -o cache/llama-b13558.tar.gz
  tar xzf cache/llama-b13558.tar.gz -C cache
fi
