#!/usr/bin/env bash
# Downloads the RAGTIME1 English document collection (~3.4GB) used by the track.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO_ROOT/data/eng-docs.jsonl"

if [ -f "$OUT" ]; then
    echo "$OUT already exists, skipping download."
    exit 0
fi

mkdir -p "$REPO_ROOT/data"
curl -L -o "$OUT" \
    "https://huggingface.co/datasets/trec-ragtime/ragtime1/resolve/main/eng-docs.jsonl"
echo "Downloaded to $OUT"
