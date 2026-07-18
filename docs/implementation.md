# Implementation notes: the `ranker/` system

This documents what's actually built in `ranker/` (as of the v1 commit) and
what we learned building it — mostly things that turned out different from
the initial plan once tested against real data. For the task definition see
[`problem-statement.md`](problem-statement.md); for the reference system
we're beating see [`baseline.md`](baseline.md).

## Architecture

Per day, for each topic, for each question:

1. **BM25** — local term frequency (that day's ~1,000 docs only) scored
   against **global, cumulative IDF/avgdl** carried across all days
   processed so far (updated with each day's own docs before scoring that
   day — not lookahead, since the day's docs are already in hand). Built on
   an inverted index (`ranker/bm25.py`'s `DayIndex`) so a query only touches
   docs that actually contain a query term, and near-universal terms
   (idf ≈ 0) are skipped outright.
2. **Dense retrieval** — cosine similarity against `model2vec` static
   embeddings of that day's docs (`ranker/embeddings.py`, `ranker/embed_cache.py`).
3. **Fusion** — the two rankings are combined via reciprocal rank fusion
   (`ranker/fusion.py`) once a question is already known to be worth
   reporting; RRF reflects rank position, not match strength, so it's never
   used as the gating signal itself.
4. **Gating** (`ranker/gating.py`) — a question is reported if
   `max(bm25_top/BM25_SCORE_GATE, dense_top/DENSE_COS_GATE) * novelty ≥ 1.0`.
   OR between modalities (a strong hit on either axis alone is enough); a
   topic is "active" on a day iff at least one question passes.
5. **Novelty** (`ranker/memory.py`) — `1 - max cosine sim` to a per-topic
   memory of previously-*reported* docs, floored at 0.3 so an ongoing story
   isn't fully zeroed out. This is the actual change-detection mechanism —
   it's what stops the system from re-reporting a static story every day it
   happens to still be mentioned.

No LLM calls anywhere in v1 (reserved for a possible later tier); no
PyTerrier/JVM dependency (that's baseline-only — see `docs/baseline.md`).

Per the API's own constraint (`server.py`'s `/retrieval` handler 400s if a
submitted doc isn't from the current day), there is no such thing as
cross-day *retrieval* — every ranking is necessarily built from scratch over
that day's docs. What legitimately persists across days is corpus
*statistics* (global IDF) and per-topic *memory* (for novelty scoring only,
never retrieval).

## Lessons learned

### The planned embedding model was ~1300x too slow

The original plan (see `wondrous-sprouting-waterfall.md`) called for
`fastembed`/`BAAI/bge-small-en-v1.5` — a real ONNX transformer, chosen for
being asymmetric-retrieval-tuned and torch-free. It worked correctly and
produced sensible similarity scores in an isolated two-sentence test. What
that test didn't reveal: on real ~1,500-2,000 character news article text
(vs. the ~55-character test string), throughput on this machine measured at
**~2.2 docs/sec** — projecting to roughly **5 days of continuous compute**
for the full 1M-doc corpus. Not viable in a 12-day window with any margin
for iteration.

Swapping to `model2vec` (`minishlab/potion-base-8M`, static embeddings —
essentially a lookup-and-average, no transformer inference at all) measured
**~2,900 docs/sec** on identical data — the full corpus embeds in about six
minutes. Some semantic sharpness is traded away (a quick sanity check showed
good but not razor-sharp separation between relevant/irrelevant passages),
but it's the only choice that fits the timeline.

**Takeaway:** a throughput benchmark on short synthetic strings does not
predict throughput on real document-length text — the gap here was three
orders of magnitude, not a small constant factor. Benchmark on real data
before committing to an architecture that depends on it.

### A silent quadratic-ish blowup in BM25 scoring

The first version of `score_day_bm25` rebuilt a `Counter(tokens)` for every
document, on every call — and it was called once per question. With
~10-30 questions across two topics, that meant every one of a day's ~950
term-frequency counters got rebuilt from scratch 10-30 times over. A
270-day test that should have taken under two minutes was still short of
day 50 after seven minutes of wall clock.

Fixed by building a per-day inverted index once (`build_day_index`) and
reusing it across every question and topic scored against that day — a
plain engineering fix, not a design change. Same 270 days: **89 seconds**.

**Takeaway:** "call a scoring function once per question" is an innocuous
call pattern that hides an O(questions × docs) cost if the function does
any nontrivial per-document setup internally. Worth asking "what does this
recompute on every call?" before the loop count grows.

### A real feedback-loop bug in the novelty/memory mechanism

This one wasn't a performance issue — it was silently producing wrong
output. Testing against `data/dev-topics-all-docs.jsonl`'s known-relevant
documents for `cd2026_001` (the French election topic) showed recall of
only 3/47 known-relevant-doc-appearances, despite the days in question
having strong raw BM25/dense signal (bm25_top 20-40, well above gate).

Tracing a specific day (2022-03-28, inside the known-relevant window) showed
*every* question's `novelty_factor` sitting at 0.34-0.40 — nowhere near the
1.0 expected for a topic with little reporting history. The topic's memory
already held 28 docs by that point. Those 28 docs had been written earlier
by **false-positive gate passes** — the same background-entity-noise
failure mode already known from BM25 (see below): "Who is Emmanuel Macron?"
scores highly via BM25 on *any* day, because Macron was routinely in the
news as sitting president independent of the election story. Those generic
passes seeded memory with boilerplate "Macron is President of France"-style
content. Because entity-biography questions repeat similar phrasing on
*every* day regardless of newsworthiness, that generic memory then looked
"similar" to the genuinely important later coverage too — permanently
suppressing it.

In other words: noisy gate passes don't just cost a bit of precision on the
day they happen — through memory, they poison the change-detection signal
for the rest of the run, for that specific question type.

Fixed by decoupling *what gets reported* from *what gets written to
memory*: reporting stays OR-based (recall-friendly, a strong hit on either
signal is enough), but a doc only enters memory if **both** BM25 and dense
independently clear their thresholds (`gating.is_high_confidence`). Dense
similarity turned out to separate background noise from real relevance far
more cleanly than BM25 (irrelevant-day max 0.49 vs. relevant-day min 0.59,
vs. BM25's much noisier 12-41 range across both) — requiring both kept the
single-signal BM25 noise out of memory entirely. Recall improved from 3/47
to 5/47 — a real but modest fix, not a complete one; see below.

**Takeaway:** a "memory of what we've already reported" mechanism is only
as good as what gets *written* to it. If the write condition is as loose as
the report condition, any false positive doesn't just cost you that one
day — it recurs, because the mechanism designed to suppress repetition now
has bad data to compare against indefinitely. Write conditions for
persistent state generally deserve to be stricter than read/report
conditions.

### BM25 is a weak signal for entity-biography questions specifically

Both bugs above trace back to the same root cause: for a question like "Who
is Emmanuel Macron?", BM25 can't distinguish "a day when this is
newsworthy" from "a day when this person is merely mentioned," because the
term-match signal is roughly the same either way — he's mentioned constantly
regardless. This is a real, structural limitation of a bag-of-words
retrieval signal applied to standing-entity questions, not a tuning
artifact. Dense similarity does noticeably better here (cleaner separation
in the day-1-vs-relevant-day comparison in `ranker/config.py`'s comments),
but not perfectly.

This is a good candidate for the deferred LLM-judging tier: a model that can
actually read "is this article *about* the election, or does it just
mention Macron in passing" would resolve exactly this ambiguity, which
neither retrieval signal can.

### Gate thresholds are evidence-informed, not tuned

`BM25_SCORE_GATE`/`DENSE_COS_GATE` were set by comparing one known-relevant
day against one clearly-irrelevant control day for one topic — real
evidence, better than a blind guess, but nowhere near a real calibration
pass (which would sweep thresholds against the full `dev-topics-all-docs.jsonl`
label set and score precision/recall properly). This was a deliberate scope
cut for v1 given the 12-day window; see `ranker/config.py` for the exact
numbers and reasoning, and treat them as a known follow-up rather than
final.

### The local JDK works, but only for the baseline

PyTerrier needs a real JVM (via `pyjnius`), which macOS doesn't ship and
this box has no Homebrew for. `scripts/setup_jdk.sh` downloads a Temurin
JDK with no sudo required, which works fine — but it's only needed by
`scripts/run_baseline.sh` (the official reference system). `ranker/`
deliberately avoids PyTerrier/JVM entirely, both to sidestep that dependency
for our own code and because the pure-Python BM25 gives direct control over
the global-IDF design (see Architecture above), which PyTerrier's per-day
index rebuild in the baseline doesn't support.

### Measured v1 baseline (eval harness) — the number that redirects everything

We finally built the eval harness (`ranker/eval.py` + `ranker/offline_run.py`,
scored against `dev-topics-all-docs.jsonl`'s known-relevant docs; see
"limits" caveat below) and measured v1 over the full 1093-day run. The
result overturned the working assumption behind the whole Tier 2 direction:

```
DOC RECALL@100:   4/377  = 1.1%   (identical at @20 -- the few hits rank high)
MISSES:           373 gating (day/qid never reported),  0 ranking
QUESTION RECALL:  4/345 gold (tid,qid,day) cells reported = 1.2%
VOLUME:           23 topic-days, 42 qid-days, 4200 docs -- ALL within the
                  first ~270 days; v1 reports NOTHING for the remaining ~820
                  days, though relevant content exists through day 1062.
AP@100 0.0068, nDCG@100 0.0080  (deflated by incomplete judgments; relative only)
```

**The problem is entirely gating/recall, not ranking/precision.** Every
single miss is a gating miss — a day/question we never reported. When v1
*does* report a question, the relevant doc is in the top-100 every time (0
ranking misses, and recall@20 == recall@100, so they even rank in the top
20). Within-question ranking is not the bottleneck; *coverage* is. We are
staying silent on ~99% of the (question, day) cells where known-relevant
content actually exists.

**Root cause is almost certainly the novelty/memory suppression.** v1 goes
completely silent after ~day 270 — the exact signature of the
`novelty_factor` multiplier (which scales `relevance_score` down as
`TopicMemory` fills) driving every question below the gate once enough has
been reported. This is the same mechanism as the documented memory-poisoning
bug, but the eval shows its full-run impact is catastrophic, not marginal:
it doesn't just deflate novelty for a few questions, it shuts the whole
system off for three-quarters of the collection.

**Strategic consequence — the entity-signal / reranker direction was aimed
at the wrong axis.** Zero-shot NLI, SetFit, spaCy entity matching (see
`tier2-design.md`) all target *precision* ("is this doc central vs. a
passing mention"). But v1 has a >98% *recall* deficit and perfect measured
ranking precision on what it does surface — a precision filter would make
things strictly worse. That work is deprioritized. The immediate,
high-leverage work is fixing the gate: decouple novelty from the report
decision (use it for ranking/dedup, not as a gate multiplier), recalibrate
`BM25_SCORE_GATE`/`DENSE_COS_GATE` (set from a 2-day spot check, never
swept), and cap/decay memory — now measurable via the harness with
`--compare` against `v1-full.jsonl`.

Caveat carried in the harness's own output: ground truth is binary and
incomplete (dev-development rel_docs, not exhaustive graded judgments), so
recall is a fair lower-bound/relative measure but AP/nDCG absolute values
are deflated. The "0 ranking misses" claim rests on only the ~4 reported
gold cells — a small sample — whereas the gating finding rests on all 345
gold cells and is unambiguous.

## What's still open

- ~~Real calibration of the gate / decouple novelty suppression~~ —
  **DONE + VERIFIED, see [`recall-diagnosis.md`](recall-diagnosis.md)**:
  novelty decoupled from the gate (now `gating.gate_score`), gates 24/0.55.
  Measured full-run doc recall **1.1% → 69.5%**, question recall 1.2% →
  67.0%, AP 0.007 → 0.561, 0 ranking misses, real-server fidelity PASS.
  18/0.55 (85.1%) available as a recall-heavy hedge run.
- Question *ordering* quality (novelty's new home) is now the next
  measurable lever — the official metric scores question ranking too.
- Formal graded (0/1/5/10) metrics — the harness uses a binary proxy; good
  enough for relative decisions, not a substitute for the official metric.
- New-question proposal and the LLM-judging tier remain deferred — and are
  now clearly *lower* priority than fixing recall, since they don't address
  the dominant failure.
