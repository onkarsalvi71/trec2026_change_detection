#!/usr/bin/env bash
# Starts the cdet-api server locally (uvicorn), for the example/baseline client to talk to.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source scripts/env.sh
mkdir -p logs
uv run uvicorn cdet_api.server:app --host 127.0.0.1 --port 8000
