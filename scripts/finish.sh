#!/usr/bin/env bash
# Everything after a training run. Usage: scripts/finish.sh runs/<name>
# Measures <name>/best on ASGDTS and the 14 languages (GPU), converts it, runs it in llama.cpp on the processor, and
# writes <name>/final/report.md. QUICK=1 leaves out the 512 clips in llama.cpp.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?usage: $0 runs/<name>}
out=$run/final
gguf=models/gguf/$(basename "$run")
mkdir -p "$out"
export HF_HUB_OFFLINE=1

sets="asgdts-34 asgdts-512 asgdts-5238 fleurs"
clips="asgdts-34 asgdts-512"
if [ -n "${QUICK:-}" ]; then clips="asgdts-34"; fi

uv run python -m sgt.transcribe "$run/best" "$out" $sets
uv run python -m sgt.convert "$run/best" "$gguf"
: > "$out/llamacpp.jsonl"
for set in $clips; do
  uv run python -m sgt.llamacpp "$gguf" Q4_K_M "$set" | tee -a "$out/llamacpp.jsonl"
done
uv run python -m sgt.report "$out"
