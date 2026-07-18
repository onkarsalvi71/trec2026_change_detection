# Tier 2 design: entity signal + local-LLM novelty judging + new-question proposal

**Status: design only, and now DEPRIORITIZED.** This documents a proposed
extension to the working v1 system (see [`implementation.md`](implementation.md)).
The eval harness (added after this doc was written) measured v1 at **1.1%
doc recall with 100% of misses being gating misses and 0 ranking misses** —
i.e. v1's problem is *coverage/recall*, not the *precision* ("central vs.
passing mention") that this entire tier targets. See the "Measured v1
baseline" section in `implementation.md`. Fixing the gate / novelty
suppression comes first; this precision-oriented work (entity signal, LLM
novelty judge, new-question proposal) is on hold until recall is addressed,
and a precision filter would currently make recall *worse*. Kept for
reference and for later, once recall is fixed.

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

**Entity signal — under reconsideration, see "Alternatives considered"
below.** The original design (kept here for reference, not yet ruled out):
`ranker/entities.py`, spaCy `en_core_web_sm`, no LLM — extract entities
from each question's text once at startup (its "node set"), and from topic
label+narrative (topic-level node set). At scoring time, extract entities
from candidate doc text and check overlap via pragmatic string/token
matching (documented as approximate, not real coreference resolution).
This is a pre-filter for what reaches the LLM, not a scoring change. A
zero-shot NLI cross-encoder is currently being evaluated as a replacement
— see below for why and current status.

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

## Alternatives considered for the entity signal (in progress)

The spaCy-NER-based entity matching above has a real weakness: name-variant
normalization ("Macron" / "Emmanuel Macron" / "the French president") isn't
solved by NER alone, and — more importantly — NER-based overlap doesn't
actually address the core problem the entity signal exists to solve: BM25
and dense similarity both struggle to distinguish "this entity is the
central subject of this document" from "this entity is merely mentioned,"
which is exactly the failure mode documented in `implementation.md`. Plain
string-overlap entity matching doesn't fix that distinction either — it
just confirms the entity is *present*, not that it's *central*.

Brainstormed alternatives:

- **Bi-encoder similarity** (e.g. reusing/extending the existing model2vec
  dense signal): rejected as largely redundant with what `ranker/scoring.py`
  already computes (`dense_scores`) — same class of signal, same
  presence-vs-centrality blind spot, unless paired with actual entity-span
  extraction first (which still needs NER/chunking).
- **Cross-encoder reranking**: promising as either an entity-signal
  replacement or a cheap middle tier between retrieval and the LLM judge.
  Cross-encoders jointly attend over (query, passage) pairs rather than
  compressing each independently, so they're structurally better suited to
  "is X central here" than a bi-encoder. Cost is a non-issue since it'd
  only run on the existing small shortlist, not the daily corpus.
- **SetFit-style few-shot multilabel classifier**: initially attractive
  because `problem-statement.md` confirms every question — dev or real —
  ships 1-2 example relevant documents, so real (if sparse) supervision is
  available, and SetFit's multilabel head solves the N×M inference-cost
  worry (one embedding per doc, cheap multi-output head on top, not N×M
  encoder passes). Real risks: only 2 positives per question with zero
  explicit negatives risks overfitting to superficial features of those 2
  examples; the full SetFit library's contrastive fine-tuning assumes a
  fine-tunable encoder, and our embedding model (`model2vec`) is a static,
  non-parametric embedding — compatibility unconfirmed. A lighter version
  (plain sklearn multilabel logistic regression on top of existing
  model2vec embeddings, skipping the SetFit library and its dependency
  footprint entirely) would get the same conceptual benefit with less new
  dependency risk this close to the deadline.
- **Zero-shot NLI cross-encoder — tested, does not work as hoped.**
  Evaluated `cross-encoder/nli-deberta-v3-xsmall` and
  `cross-encoder/nli-deberta-v3-base` (see
  [cross-encoder/nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base))
  framing the check as entailment — premise = document text, hypothesis =
  "This article is primarily about Emmanuel Macron." — against three
  groups built from real data: 19 known-relevant `cd2026_001` "Who is
  Emmanuel Macron?" rel_docs (CENTRAL), the 2 documents on the control day
  2021-08-01 that mention Macron only in passing re: COVID policy
  (BACKGROUND — a genuine gray-zone case, not a fabricated one), and 3
  clearly unrelated 2021-08-01 documents with no Macron mention
  (IRRELEVANT).

  **Result: no usable separation.** Entailment probabilities were
  uniformly near zero across all three groups (xsmall: CENTRAL avg 0.023,
  BACKGROUND avg 0.004, IRRELEVANT avg 0.020 — individual CENTRAL scores
  ranged 0.003-0.063, overlapping IRRELEVANT's 0.005-0.036 almost
  entirely; base: CENTRAL avg 0.010, BACKGROUND avg 0.000, IRRELEVANT avg
  0.001, similarly compressed). Initially suspected this was a
  premise-length artifact (these models are typically trained on
  single-sentence pairs, not 2000-char documents), so re-ran with much
  shorter, cleaner premises (first few non-boilerplate lines only, ~200-300
  chars) on a subset — this ruled the length hypothesis out: headlines
  that literally state "Macron fears losing majority as support for
  rivals grows..." and "EMMANUEL MACRON could be in danger" still scored
  0.007 and 0.095 respectively, barely distinguishable from IRRELEVANT
  docs scoring 0.000-0.001.

  **Likely root cause**: classic NLI entailment ("premise logically implies
  hypothesis") isn't the right relation for "is this article topically
  about X" — a headline mentioning Macron doesn't strictly *entail* the
  abstract meta-claim "this article is primarily about Macron" in the
  textbook entailment sense these models are trained on, even though a
  human reader would obviously say yes. The near-zero scores suggest most
  probability mass lands on "neutral," not "entailment," regardless of
  input. **This approach is not being pursued further as designed.** A
  natural next experiment, not yet tried: cross-encoders trained for
  *relevance* rather than *entailment* (e.g. `cross-encoder/ms-marco-*`,
  trained on MS MARCO query-passage relevance) — closer in kind to what we
  actually need, since "does this passage relate to this query" is a much
  closer match than strict logical entailment. Real academic
  entity-salience datasets remain available for a from-scratch trained
  approach if needed (NYT-Salience, WN-Salience, SEL-Wikinews — see
  [Scalable Detection of Salient Entities in News Articles](https://arxiv.org/abs/2405.20461),
  [Leveraging Contextual Information for Effective Entity Salience Detection](https://arxiv.org/abs/2309.07990)).
  Latency, for reference (M1, real 2000-char premises, batch of 24):
  xsmall ~428ms/doc, base ~1041ms/doc — both fast enough for a bounded
  shortlist, so latency was never the blocker here, quality was.

- **SetFit (generic cross-entity classifier) — tested, also failed, but
  with a diagnosable cause.** Trained `SetFitModel` on
  `sentence-transformers/paraphrase-MiniLM-L3-v2` with 20 hand-written
  synthetic examples (10 positive, 10 negative), each formatted as a single
  text input `"Query: {question}\nPassage: {passage}"`, covering 10
  diverse questions/entities (Musk, Zelensky, Xi Jinping, Jerome Powell,
  Boeing 737 Max, Amazon antitrust, etc.) — deliberately **not**
  Macron/French-election-related, to test whether the general "centrally
  about X vs. passing mention" distinction generalizes to an unseen
  domain. Training took 33.4s (cheap, as hoped). Evaluated zero-shot on
  the same held-out CENTRAL/BACKGROUND/IRRELEVANT groups as the NLI test,
  using `"Who is Emmanuel Macron?"` as the query — question-level, not
  topic-level (see note below on why that's the right granularity).

  **Result: no separation, in fact inverted.** CENTRAL avg
  p(relevant)=0.597 (range 0.41-0.714), BACKGROUND avg=0.662 (range
  0.596-0.728, *higher* than CENTRAL), IRRELEVANT avg=0.617 (range
  0.442-0.726). All three groups cluster in the same 0.5-0.7 band with
  heavy overlap — the model isn't discriminating at all, and if anything
  called the genuine background-mention docs *more* relevant than the
  real central ones.

  **Diagnosed cause, not just "didn't work"**: SetFit's contrastive
  training objective pulls same-label examples together in embedding
  space and pushes different-label examples apart. That only makes sense
  when same-label examples are actually semantically similar to each
  other — e.g. standard SetFit use cases like "sports" vs. "politics" vs.
  "tech," where every "sports" example genuinely resembles every other
  "sports" example. Here, the positive class was "centrally about
  {arbitrary entity}" across 10 completely unrelated entities/topics — a
  Musk article and a Zelensky article share label=1 but have essentially
  nothing in common topically, so there's no coherent region of embedding
  space for the contrastive loss to pull them toward. **This is a
  relational (query, passage) → label task, not a single-passage
  categorical one, and single-text SetFit's mechanism is a poor fit for
  it** — the same underlying issue (mismatched task shape, not "the model
  is bad") that likely also explains part of the NLI cross-encoder
  failure above, though for a different mechanical reason.

  **Natural next experiment, not yet tried, and architecturally sound**:
  a *topic/question-specific* classifier — train separately per topic
  using that topic's own provided rel_docs as positives (all genuinely
  similar to each other, since they're all about the same real story) and
  cross-question/cross-topic negatives (see below) as negatives. This
  matches SetFit's actual mechanism (same-label ⇒ genuinely similar)
  instead of fighting it, and is exactly the design already scoped in the
  negative-sampling section below — it just hasn't been tested yet. Not
  run in this pass; flagged as the next concrete step.

**Negative-sampling strategy, for if the zero-shot route doesn't test well
enough and a trained classifier is still needed** — in priority order,
free/no-lookahead-safest first:
1. **Cross-question, same-topic negatives** (highest value): e.g. for
   "Who is Emmanuel Macron?", use `cd2026_001`'s *other* questions' rel_docs
   (Le Pen, campaign promises, ...) as negatives. Genuinely hard negatives
   — same topic/window, adjacent-but-off-target — directly targeting the
   confounder we care about. Free (already in the topics file), no
   lookahead concern (all topics' data is given upfront like the questions
   themselves).
2. **Cross-topic negatives**: rel_docs from unrelated topics. Easier,
   still free, same no-lookahead status as #1.
3. **Random corpus background sampling** — flagged as a genuine open
   question, not assumed safe by default: `GlobalBM25Stats` deliberately
   builds IDF incrementally, day by day, specifically to avoid any hint of
   lookahead, even for "just corpus statistics." Pre-training a classifier
   before day 1 using negatives sampled from anywhere across the full
   corpus (including calendar days "in the future" relative to early days
   in the run) is arguably fine — generic unrelated text doesn't leak
   anything about a *specific* tracked story — but this should be a
   deliberate decision, not a default, given how carefully the rest of the
   system was built to avoid exactly this category of subtlety.
4. **LLM-assisted labeling of real candidate docs** (preferred over
   LLM-*generated* synthetic text): take real documents that mention the
   entity per a cheap BM25 pre-filter but aren't official rel_docs, and
   have Ollama confirm/label them as "background mention, not central" —
   same bounded-shortlist pattern as the novelty judge. Real full
   LLM-generated synthetic articles risk a domain-shift problem (RAGTIME1
   has real journalistic structure/sourcing that generated text won't
   perfectly match — the classifier could end up learning "real vs.
   generated text" instead of "relevant vs. not"), so labeling real text
   is preferred over generating fake text if LLM assistance is used at all.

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
