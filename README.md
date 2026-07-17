# TREC 2026 Change Detection

Submission repo for the [TREC 2026 Change Detection track](https://trec-changedet.github.io/2026/).

## Task

Process the RAGTIME1 English news collection (~1M docs, ~1,000/day) strictly
day-by-day, without looking ahead. For each topic (a tracked information
need), on days with relevant content:

- Rank the topic's analytic questions (and optionally propose new ones)
- For each question, rank up to 100 relevant documents

Runs are submitted as JSONL: a metadata record, then one record per topic
containing per-day question/document rankings. See
[cdet-api/types.py](https://github.com/trec-changedet/cdet-api/blob/main/src/cdet_api/types.py)
for the exact schema.

**Submission deadline: July 26 (AoE), via Evalbase.** Topics were released May 15.

See [`docs/problem-statement.md`](docs/problem-statement.md) for the full
task writeup, [`docs/baseline.md`](docs/baseline.md) for how the official
BM25 example client works and where it falls short, and
[`docs/implementation.md`](docs/implementation.md) for how our own `ranker/`
system works and what we learned building it.

## How this repo is wired up

We depend on the official
[`cdet-api`](https://github.com/trec-changedet/cdet-api) toolkit (installed as
a git dependency, see `pyproject.toml`) rather than vendoring it. It provides:

- A local FastAPI server that replays the RAGTIME1 collection day-by-day and
  validates/collects retrieval results
- `cdet_api.client.CDetClient` — a Python client for that server
- `cdet_api.examples.example_client` — a baseline system (BM25 via PyTerrier,
  reindexed fresh each day, top-20 docs per question)

Our own ranking system (`ranker/`) is built the same way: a client against
this local server, following the pattern in `example_client.py`. It's a
hybrid BM25 (local term frequency, global cumulative idf) + dense
(model2vec static embeddings) retriever, fused via reciprocal rank fusion,
with per-question relevance gating and a cross-day per-topic memory for
novelty scoring (so a static, already-reported story doesn't get re-surfaced
every day it happens to still be mentioned). No PyTerrier/JVM dependency —
that's only used by the reference baseline. See the module docstrings in
`ranker/` and the comments in `ranker/config.py` (gate thresholds, known
limitations) for details.

### Why a local JDK

PyTerrier (used by the baseline and available for our own indexing) needs a
real JVM via `pyjnius`/dlopen — macOS ships none, and this box has no
Homebrew. `scripts/setup_jdk.sh` downloads a Temurin JDK into `.jdk/` (no
sudo required); `scripts/env.sh` exports `JAVA_HOME` from it.

## Setup

```bash
uv sync                        # installs cdet-api, PyTerrier, etc. (Python 3.13)
scripts/setup_jdk.sh           # local JDK for PyTerrier (skips if already present)
scripts/download_data.sh       # eng-docs.jsonl, ~3.4GB (skips if already present)
scripts/build_db.sh            # builds docs.db from the jsonl dump (skips if already present)
```

Dev topics (from the upstream repo) live in `data/dev-topics.jsonl` (2 docs/question)
and `data/dev-topics-all-docs.jsonl` (extended coverage).

## Running

In one terminal:
```bash
scripts/run_server.sh          # starts the local API server on :8000
```

In another:
```bash
scripts/run_baseline.sh        # runs the official BM25 example client over dev-topics.jsonl
scripts/run_ranker.sh          # runs our own hybrid ranker over dev-topics.jsonl
```

Both produce a run file (`my-run.json` / `hybrid-v1.jsonl`) in the repo root.
Unlike the baseline (reports every topic on every day), the ranker should
show real gaps — most topic/days should have no reported results at all.

The server API key for local use is the toolkit's default, `abc123`
(see upstream README — only relevant if you host the server beyond localhost).

## Layout

```
data/           dev topic files (checked in) + eng-docs.jsonl (gitignored, fetched)
docs.db         SQLite doc store built from eng-docs.jsonl (gitignored)
logs/           server run logs (gitignored)
scripts/        setup + run helpers
.jdk/           local Temurin JDK for PyTerrier (gitignored, fetched)
```
