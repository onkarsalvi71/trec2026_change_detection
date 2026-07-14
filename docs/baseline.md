# Baseline: the official BM25 example client

Source: [`cdet_api.examples.example_client`](https://github.com/trec-changedet/cdet-api/blob/main/src/cdet_api/examples/example_client.py),
run locally via `scripts/run_baseline.sh`.

This is the reference system shipped with the toolkit. It's intentionally
simple ("shows how to execute the task, if poorly," per its own docstring)
and is our starting point before building something better.

## What it does

For each day, for every topic, independently:

1. **Fetch the day.** Call `/next_day` to get that day's ~1,000 documents
   (id + text).
2. **Build a fresh index.** Index *only that day's* documents into an
   in-memory Terrier index (`pt.terrier.TerrierIndex(..., memory=True)`),
   indexing the `text` field. The index is discarded and rebuilt from
   scratch on the next day — there's no persistent/incremental index across
   days.
3. **Search.** Use each topic's questions as literal BM25 queries against
   that day's index (`index.bm25()`), take the top 20 hits per question.
4. **Report.** For each question, wrap the hits as `QuestionResults`
   (`qid`, `question_text`, fixed `question_rank=1`, `doc_ranking`) and POST
   them via `/retrieval`.
5. Repeat until `/next_day` returns "no more days," then call
   `/finalize_run` to have the server assemble the final run JSONL.

## What it does *not* do

This baseline sidesteps essentially every hard part of the task:

- **No relevance gating.** It reports results for *every* topic on *every*
  day, even when nothing that day is actually relevant. The task explicitly
  rewards recognizing "nothing relevant today" — this baseline never does,
  so it will rack up false positives on the vast majority of days.
- **No question ranking or proposal.** `question_rank` is hardcoded to `1`
  for every question, and no new questions are ever proposed. The
  question-narrative signal ("what matters most about this topic *today*")
  is entirely unused.
- **No cross-day memory.** Because the index is rebuilt from scratch each
  day and nothing is carried forward, the system has no notion of "this
  topic was quiet for two weeks and just spiked" — the literal definition
  of *change* detection. Each day is scored in isolation.
- **Literal keyword matching only.** Questions are used verbatim as BM25
  queries (e.g. "Who is Emmanuel Macron?" as a bag-of-words query) — no
  query expansion, no semantic/embedding retrieval, no LLM-based relevance
  judgment.
- **Fixed top-20, not tuned.** The doc cutoff (20 of the allowed 100) and
  BM25 default parameters aren't tuned against the dev topics at all.

## Why it's still a useful starting point

- It proves out the full client protocol end-to-end (`start_run` → per-day
  `next_day`/`retrieval` loop → `finalize_run`) against the local API server,
  which is the part every real system has to get right regardless of
  ranking approach.
- It's a floor: any system we build should beat it, and the dev topics give
  us a way to sanity-check that (`data/dev-topics.jsonl`,
  `data/dev-topics-all-docs.jsonl` — the latter has more known-relevant docs
  per question, useful since there's no "fetch document by ID" endpoint).

## Where to improve first

Roughly in order of expected impact for effort:

1. **Day-level relevance gating** — skip reporting for a topic on days where
   no retrieved document clears a relevance/score threshold. This directly
   targets the metric's sparsity assumption.
2. **Persistent index across days** — index incrementally (or maintain a
   rolling index) instead of rebuilding per-day, so retrieval can use
   corpus statistics beyond the current day's ~1,000 docs.
3. **Better queries** — use the topic narrative in addition to (or instead
   of) the literal question text; consider dense/embedding retrieval or an
   LLM-based re-ranker over the BM25 candidate set.
4. **Question ranking and proposal** — score questions by how much
   *new* relevant material appeared that day (change signal), and consider
   surfacing new questions when a cluster of that day's relevant docs
   doesn't fit any existing question well.

See `docs/problem-statement.md` for the full task definition and scoring
details.
