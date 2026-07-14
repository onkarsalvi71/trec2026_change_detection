#!/usr/bin/env bash
# Builds docs.db (SQLite) from the RAGTIME1 eng-docs.jsonl dump.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -f docs.db ]; then
    echo "docs.db already exists in $REPO_ROOT, skipping build."
    exit 0
fi

if [ ! -f data/eng-docs.jsonl ]; then
    echo "data/eng-docs.jsonl not found; run scripts/download_data.sh first." >&2
    exit 1
fi

uv run build-doc-db data/eng-docs.jsonl
