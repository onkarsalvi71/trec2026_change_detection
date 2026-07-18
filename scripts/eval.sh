#!/usr/bin/env bash
# Evaluate a run file against known rel_docs (ranker/eval.py).
#   scripts/eval.sh my-run.jsonl
#   scripts/eval.sh run_a.jsonl --compare run_b.jsonl
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source scripts/env.sh
uv run python -m ranker.eval "$@"
