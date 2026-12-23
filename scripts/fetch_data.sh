#!/usr/bin/env bash
# Downloads the FHNW data sets into data/raw. Usage: scripts/fetch_data.sh asgdts | spc
# Links from https://www.cs.technik.fhnw.ch/i4ds-datasets. The SPC archive is made on the fly by Dropbox: 40.5 GB
# (about 25 minutes at 25 MB/s), and a broken download starts again from zero.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw

fetch() {
  curl -fL --retry 3 "$2" -o "data/raw/$1.part"
  mv "data/raw/$1.part" "data/raw/$1"
  sha256sum "data/raw/$1" | tee "data/raw/$1.sha256"
}

case "${1:-}" in
  asgdts) fetch asgdts_v1.zip "https://www.dropbox.com/s/rfmjqkdjox7xstq/clickworker_collection_1.zip?dl=1" ;;
  spc) fetch spc_v2.zip "https://www.dropbox.com/sh/2iz6qcdjcqtf7mk/AAASEjhh1mj-6gZaOOGtV9bga?dl=1" ;;
  *) echo "usage: $0 asgdts | spc" >&2; exit 1 ;;
esac
