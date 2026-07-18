# Tier 2 design: entity signal + local-LLM novelty judging + new-question proposal

**Status: design only, not yet implemented.** This documents a proposed
extension to the working v1 system (see [`implementation.md`](implementation.md))
for whenever we pick it up. Nothing here has been built or tested.

## Context

v1 beats the naive baseline via gating and a per-topic novelty memory, but
`implementation.md` documents its sharpest known limitation: BM25/dense
alone can't distinguish "this entity is newsworthy today" from "this
entity is routinely mentioned" (e.g. "Who is Emmanuel Macron?" scores high
via BM25 on *any* day, since he's mentioned constantly as sitting president
independent of the election story). This caused a real bug (false-positive
gate passes poisoning topic memory) that was patched, but the underlying
ambiguity remains, and it also blocks doing new-question proposal well
(can't tell "this doc represents a new analytical angle" from "this doc
just mentions a known entity in passing").

This design targets exactly that gap: cheap local NER (spaCy) gives an
independent entity/node signal, and a local LLM (Ollama — no cloud API key
configured, chosen to run locally instead) judges the harder "genuinely new
vs. background" question on a small, gated shortlist. It also adds
new-question proposal, reusing the same machinery.

**Explicit design constraint, carried through every decision below**: v1's
tuned gate math (`gating.py`'s `relevance_score`/`passes_gate`/
`is_high_confidence`) is not touched. Tier 2 is additive — it reweights
doc rankings within already-reported questions, tightens (never loosens)
memory-write eligibility, and adds new question signals through the exact
same scoring path as predefined questions. If spaCy or Ollama are
unavailable, the whole tier no-ops and the system behaves exactly like v1.

**Hardware/lesson-learned context**: this Mac (M1, 16GB, no discrete GPU)
already produced one ~1300x toy-benchmark-vs-real-data surprise this
project (`implementation.md`'s fastembed→model2vec pivot). Every new
throughput-sensitive choice here is scoped to avoid repeating that:
NER only ever runs on small per-question shortlists (never the full daily
corpus), and the Ollama setup script includes a mandatory real-prompt
latency self-test rather than trusting an estimate.

## Architecture

**Entity signal** (`ranker/entities.py`, spaCy `en_core_web_sm`, no LLM):
extract entities from each question's text once at startup (its "node
set"), and from topic label+narrative (topic-level node set). At scoring
time, extract entities from candidate doc text and check overlap via
pragmatic string/token matching (documented as approximate, not real
coreference resolution). This is a pre-filter for what reaches the LLM,
not a scoring change.

**Ollama transport** (`ranker/llm.py`): one thin client,
`generate_structured(messages, schema) -> dict | None`, POSTing to
`/api/chat` with `format=<json schema>` for grammar-constrained output.
Plain `requests` (already a transitive dep via `cdet_api`, same pattern
`cdet_api.client.CDetClient` itself uses) — no new SDK dependency. Returns
`None` on *any* failure (daemon down, timeout, model missing, bad JSON);
every caller treats `None` identically to "not judged," never lets it
raise into the day loop.

**Novelty judging** (`ranker/novelty_judge.py`): for each already
gate-passing question, take its top `TIER2_SHORTLIST_TOPK` fused docs,
keep the ones with entity overlap, call the LLM with topic/question
context + a digest of previously-reported docs (new: `TopicMemory` gets a
parallel text-digest store alongside its embeddings) + the candidate doc
text, asking whether it's genuinely new or background/repeat. Verdicts
below `LLM_VERDICT_MIN_CONFIDENCE` are ignored (treated as no verdict).
Confirmed verdicts: reweight the doc's score for output ranking
(`LLM_NOVEL_SCORE_BOOST` / `LLM_NOT_NOVEL_SCORE_PENALTY`), and veto
(never add) memory-writes for docs judged not-novel — this directly
extends the existing `is_high_confidence` memory-write tightening from
the documented bug fix, same direction, never loosens it.

**New-question proposal** (`ranker/new_questions.py`): requires refactoring
`score_topic_day`'s per-question loop body into a reusable
`_score_question(...)` helper first (used identically for predefined and
proposed questions — no parallel scoring path). After the main loop:
1. Compute a topic-level signal via `_score_question` on a synthetic
   `{'qid': '__topic__', 'question': narrative}` — reuses the query/scoring
   machinery unmodified for a broader-than-any-single-question probe.
2. A doc is "uncovered" if it doesn't already clear gate on any predefined
   question's signal from the main loop.
3. Among uncovered docs, require: `is_high_confidence` on the topic-level
   signal (dual AND gate — reused directly, no new gating.py code needed),
   entity overlap with topic-level nodes, and reasonable novelty vs.
   `TopicMemory`. Take the top `NEW_QUESTION_LLM_DOC_COUNT` survivors.
4. Check `ProposedQuestionRegistry.find_match` (cosine on cluster centroid
   + entity Jaccard) — if an already-proposed question matches, skip (it's
   already in `effective_questions` for today via step 6 below, or will
   resume matching on its own once its drifted phrasing catches up).
5. Otherwise call the LLM to confirm the cluster is a genuinely new angle
   and phrase a question. Below-threshold confidence or `is_novel=False`
   → nothing proposed today. Otherwise mint `new_1`, `new_2`, ... (checked
   against `cdet_api.types.QuestionResults.qid` — plain `str`, no format
   constraint, and `server.py` does zero qid validation, so this is purely
   our own concern) and register it.
6. **Key simplification, not incidental**: `effective_questions =
   topic["questions"] + registry.get_questions(tid)` is built at the *top*
   of `score_topic_day`, every day, unconditionally. So once a question is
   minted on day D, it's scored like any predefined question on day D+1,
   D+2, ... via ordinary `_score_question` + gating — day-2-recurrence of
   the same story is handled for free by the existing machinery. The
   registry/dedup step is only for the rarer case of phrasing drift
   causing a temporary matching gap, not the common case.
7. If a new question is proposed, run `_score_question` once more with the
   synthesized `{qid, question}` dict, and fold its `QuestionSignal` into
   `signals` before `rank_questions` runs (same-day reporting, no lag).

A hard `MAX_PROPOSED_QUESTIONS_PER_TOPIC` cap backstops runaway minting.

## Files

**New:**
- `ranker/entities.py` — `get_nlp()` (lazy-loaded, returns `None` on any
  failure, never raises), `extract_entities(text, nlp) -> set[str]`,
  `build_question_nodes(topic, question, nlp)`, `build_topic_nodes(topic, nlp)`,
  `nodes_overlap(a, b) -> bool` (substring + token-overlap, documented
  approximate).
- `ranker/llm.py` — `OllamaClient.generate_structured(messages, schema) ->
  dict | None`. Sole Ollama transport/failure-handling point, shared by
  novelty judging and new-question proposal.
- `ranker/novelty_judge.py` — `NoveltyVerdict` (pydantic: `is_novel: bool`,
  `confidence: Literal["low","medium","high"]`, `rationale: str`, the last
  logged only, never parsed for logic), `judge_novelty(llm_client,
  topic_label, question_text, memory_digest, doc_text) -> NoveltyVerdict |
  None`. System prompt explicitly instructs the model not to use
  pretrained/outside knowledge about the entities — otherwise this
  reintroduces the same background-noise failure mode one layer up, in the
  LLM instead of BM25.
- `ranker/new_questions.py` — `ProposedQuestion`, `ProposedQuestionRegistry`
  (`get_questions`, `find_match`, `register`, `save` — JSON, inspection
  only, same non-resumed-across-restarts rule as `GlobalBM25Stats`/
  `TopicMemory`: fresh every run since `start_run` never resumes
  server-side), `find_uncovered_candidates(...)`, `maybe_propose_new_question(...)`.
- `scripts/setup_nlp.sh` — skip-if-present `en_core_web_sm` download,
  mirrors `scripts/setup_jdk.sh`'s shape.
- `scripts/setup_ollama.sh` — checks daemon reachable (starts `ollama
  serve` in background if not, with `OLLAMA_KEEP_ALIVE=30m` so the model
  stays resident across the long gaps between rare LLM-triggering days),
  pulls `OLLAMA_MODEL` if missing, and runs a **mandatory real-prompt
  latency self-test** (`scripts/ollama_latency_probe.txt` — a realistic
  topic+snippets+schema-instruction prompt, not a toy string) before
  declaring ready. Skip-if-present throughout.

**Modified:**
- `ranker/scoring.py` — extract `_score_question` helper (used for
  predefined + proposed questions identically); `effective_questions =
  topic["questions"] + registry.get_questions(tid)`; insert
  `maybe_propose_new_question(...)` between the main loop and
  `rank_questions`; in the existing post-rank doc-ranking/memory-write
  loop, add the entity-filtered LLM novelty-judging step (reweight +
  memory-write veto). New params: `day_texts`, `nlp`, `question_nodes`,
  `topic_nodes`, `llm_client`, `llm_budget`, `registry`.
- `ranker/memory.py` — `TopicMemory` gains a parallel `_digests: dict[str,
  list[str]]` (index-aligned with `_doc_ids`), `add(..., digests=None)`
  (backward compatible), `recent_digest(topic_id, k)`. `save`/`load` gain a
  companion `{topic_id}_digests.json`; `load` defaults to `[""] * len(ids)`
  if the companion is missing, so old checkpoints never error.
- `ranker/run.py` — instantiate `nlp`, `llm_client`, `registry` once
  (extend the existing "fresh every run, not loaded from checkpoint"
  comment block to cover `registry`); precompute `question_nodes`/
  `topic_nodes` once per topic before the day loop (static text only, no
  lookahead risk); build `day_texts = {d.id: d.text for d in docs}`;
  `llm_budget.reset()` once per day; extend checkpoint saves with
  `registry.save(...)`; **update `RUN_DESCRIPTION` and
  `RunMetadata(models=[...])` conditionally on whether `nlp`/`llm_client`
  actually came up** — a run's submitted metadata must reflect what it
  actually did, and this also self-documents runs where Ollama wasn't
  reachable as heuristic-only.
- `ranker/config.py` — new constants, evidence-informed-not-tuned comment
  style matching existing entries:
  ```
  SPACY_MODEL = "en_core_web_sm"
  ENTITY_MAX_CHARS = 3000

  OLLAMA_MODEL = "qwen2.5:7b-instruct"
  OLLAMA_HOST = "http://127.0.0.1:11434"
  OLLAMA_TIMEOUT_S = 45
  LLM_JUDGE_MAX_CALLS_PER_DAY = 50        # circuit breaker, not expected to bind

  TIER2_SHORTLIST_TOPK = 5
  LLM_NOVEL_SCORE_BOOST = 1.5
  LLM_NOT_NOVEL_SCORE_PENALTY = 0.5
  LLM_VERDICT_MIN_CONFIDENCE = "medium"   # "low"-confidence verdicts ignored
  MEMORY_DIGEST_TOPK = 5
  MEMORY_DIGEST_CHARS = 200

  NEW_QUESTION_LLM_DOC_COUNT = 5
  NEW_QUESTION_CONFIDENCE_THRESHOLD = "medium"
  NEW_QUESTION_DEDUP_COS_THRESHOLD = 0.65
  NEW_QUESTION_DEDUP_ENTITY_JACCARD_THRESHOLD = 0.5
  MAX_PROPOSED_QUESTIONS_PER_TOPIC = 5
  ```
- `pyproject.toml` — add `spacy>=3.7`. No new dep for Ollama (raw
  `requests`, already available — confirmed installed, 2.34.2).
- `docs/implementation.md` — follow-up "Lessons learned" entry once this
  ships, particularly the *actual measured* (not estimated) Ollama
  per-call latency, continuing this project's documented pattern of
  correcting toy-benchmark assumptions with real numbers.

## Model choice and latency

`qwen2.5:7b-instruct` (Ollama default Q4_K_M quant, ~5GB) — strong
structured-output reliability at a size that fits comfortably in 16GB
alongside the rest of the process, on a machine with Metal acceleration.
Rough estimate (must be confirmed by the setup script's real-prompt
self-test, not trusted blindly): ~5-10s/call warm. Call volume stays low by
design (gated shortlist, not the daily corpus) — dev-topic testing showed
the existing gate already passes on only ~6-9/300 topic-days, so scaling to
a full 1093-day run and adding new-question checks still lands at roughly a
few hundred LLM calls, i.e. tens of minutes of added wall-clock on a run
that otherwise finishes in under two minutes — real, but affordable inside
the remaining window. `OLLAMA_KEEP_ALIVE=30m` avoids reload penalties
between the long gaps between trigger days.

## Risks

- **Ollama unreachable / model missing / call hangs**: every path
  degrades to v1 behavior, never crashes the day loop (see `llm.py`
  above). Hard per-request timeout prevents one stuck call from stalling
  the whole run.
- **A bad "new question" is costlier than a bad reweight** — it mints a
  real qid that gets submitted and, by design, keeps getting scored for
  the rest of the run once registered. Mitigated by layering: dual
  (AND) gate on the topic-level signal (same rationale as the documented
  memory-write bug fix), entity + novelty pre-filters, LLM confidence
  threshold, and a hard per-topic cap. If false positives still show up in
  testing, the natural next lever is a 2-consecutive-day debounce before
  the LLM is even called — not built in this pass, flagged as a cheap
  follow-up if needed.
- **spaCy/Ollama absent**: both checked at startup in `run.py`, logged
  once, tier disabled entirely rather than failing per-call deep in a
  1093-day loop.
- **Old memory checkpoints without a digest sidecar**: `TopicMemory.load`
  defaults to empty digests rather than erroring.

## Verification (once built)

1. `scripts/setup_nlp.sh` and `scripts/setup_ollama.sh` — confirm both are
   idempotent (rerun cleanly) and the Ollama script's latency self-test
   prints a real number before declaring ready.
2. Unit-level sanity check (direct against `docs.db`, same pattern used in
   v1's dev-loop testing): run `_score_question` + `judge_novelty` on a
   handful of known-relevant vs. clearly-background docs for
   `cd2026_001`'s "Who is Emmanuel Macron?" question (the exact case
   `implementation.md` documents as BM25's weak point) and confirm the
   LLM verdict actually separates them where BM25 alone couldn't.
3. New-question proposal: run the day loop over a window (e.g. the known
   ~day 230-270 election window, per `implementation.md`) with a
   temporarily-shortened `topic['questions']` list (drop a real question)
   and confirm the system proposes something reasonably close to it from
   the uncovered-doc signal — a rough proxy for "does this actually detect
   real emerging angles."
4. End-to-end smoke test exactly like v1's: `scripts/run_server.sh` +
   `scripts/run_ranker.sh data/dev-topics.jsonl --stop-after-n-days <N>`,
   confirm valid output, inspect `models`/`description` in the run
   metadata reflect Tier 2 actually being active, and check wall-clock
   stayed within the estimate above (kill and fall back to v1-only if not
   — Ollama can be disabled by just not running `setup_ollama.sh`/not
   having the daemon up, since the whole tier no-ops gracefully).
5. Update `docs/implementation.md` with real measured latency and any
   new lessons, same as after v1.
