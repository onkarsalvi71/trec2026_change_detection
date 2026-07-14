#!/usr/bin/env bash
# Runs the official BM25/PyTerrier example client against the dev topics.
# Requires the API server to be running (scripts/run_server.sh) in another terminal.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source scripts/env.sh
uv run python -m cdet_api.examples.example_client "${1:-data/dev-topics.jsonl}"
