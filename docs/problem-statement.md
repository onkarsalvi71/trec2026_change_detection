# Problem Statement: TREC 2026 Change Detection

Source: [trec-changedet.github.io/2026](https://trec-changedet.github.io/2026/)

## The task

A **topic** is a long-running information need about an evolving real-world
situation (e.g. "the French presidential election"). Each topic comes with a
narrative and a set of **analytic questions** — sub-questions a analyst
tracking the topic would want answered ("Who is Emmanuel Macron?", "What were
Le Pen's campaign promises?").

The system consumes the RAGTIME1 English news collection **strictly in
chronological order, one day at a time**. For each day, for each topic, the
system must:

1. Decide whether that day contains anything relevant to the topic at all —
   "on most days, there may be nothing of relevance."
2. If so, rank the topic's questions by relevance/importance for that day,
   optionally proposing *new* questions the topic should track (the news
   event evolves; new sub-questions can emerge over time — e.g. a scandal
   breaks, a new candidate enters).
3. For each ranked question, return a ranked list of up to 100 documents
   (from that day only) that answer it.

The critical constraint is **no lookahead**: the system may only use
documents from the current day and earlier. It cannot peek at tomorrow's news
to decide what mattered today. This mirrors a real analyst who has to make
judgment calls in real time as a story unfolds, not with hindsight.

## Data

- **Collection**: [RAGTIME1](https://huggingface.co/datasets/trec-ragtime/ragtime1)
  English subset — ~1,000,000 news documents, ~1,000/day, spanning ~1,093
  days. Each document: `id`, `text`, `url`, ISO `date`.
- **Topics**: JSONL, each with an identifier, a label, a narrative, and a
  list of pre-defined questions. Each question ships with 1-2 example
  relevant documents to calibrate what "relevant" means for it.
  - `dev-topics.jsonl` — 2 example docs per question (mirrors the real
    test-topic format).
  - `dev-topics-all-docs.jsonl` — a superset with more known-relevant docs
    per question, useful for development/tuning since there's no way to
    query the API for an arbitrary document by ID.

Access to the collection is mediated through a local REST API (see
[cdet-api](https://github.com/trec-changedet/cdet-api)) that serves one day's
documents at a time via `/next_day` and enforces the no-lookahead rule
server-side — retrieval results for a topic are validated against the *last
day the server actually gave you*, and it errors if you submit a document ID
that belongs to a different day.

## Output format

A run is a JSONL file:

1. **Metadata record** (first line) — `runtag` (≤20 chars,
   alphanumeric/`.`/`-`/`_`), `description`, `run_type` (`manual` or
   `automatic`), `models` (names of any LLMs used), `extern` (any data used
   beyond the topics + RAGTIME1 English collection).
2. **One record per topic** — `topic` id, and `results`: a map from day
   (`YYYY-MM-DD`) to that day's `DayResults`:
   - `results`: list of `QuestionResults`, each with `qid`, `question_rank`,
     `question_text` (may be a newly proposed question), and `doc_ranking`
     (list of `{doc_id, score}`, ≤100 entries).

The exact schema lives in
[`cdet_api/types.py`](https://github.com/trec-changedet/cdet-api/blob/main/src/cdet_api/types.py).
The local API server assembles this file for you from the sequence of API
calls you make (`/start_run` → repeated `/next_day` + `/retrieval` →
`/finalize_run`), so a compliant client never has to hand-construct the JSONL
directly.

## Evaluation

Relevance is graded on a 0/1/5/10 scale (irrelevant / some info / important /
critical) for **both** questions and documents. Scores use truncated ranking
metrics — NDCG, AP, RBP, RR variants (Liu et al. 2016) — computed per
question, averaged per day, then per topic, then per run. In other words,
getting the *right questions* ranked well matters as much as getting the
right documents under each question.

## Timeline

| Date | Milestone |
|---|---|
| May 15 | Topics released |
| **July 26 (AoE)** | **Run submissions due**, via Evalbase |
| October 15 | Scores released |

## Why this is hard

- **Streaming, not batch retrieval.** Standard ad-hoc IR assumes a fixed
  corpus known in advance; here the corpus arrives incrementally and you
  can't revisit "what would I have retrieved on day 40" with day-45
  knowledge.
- **Sparse relevance.** Most days have nothing relevant to a given topic —
  a system that fires on every day will be penalized, so day-level
  relevance detection (the actual "change detection" in the track's name)
  is itself part of the task, not just document ranking.
- **Open-ended question set.** Questions aren't fixed ahead of time — the
  system can and arguably should propose new ones as a story develops,
  which the fixed pre-defined question list doesn't capture.
