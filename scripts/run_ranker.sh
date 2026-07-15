#!/usr/bin/env bash
# Runs our own hybrid BM25+dense ranking client against the given topics file.
# Requires the API server to be running (scripts/run_server.sh) in another terminal.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source scripts/env.sh
uv run python -m ranker.run "$@"
