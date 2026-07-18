# Recall diagnosis: why v1 misses 99% of known-relevant content, and the fix

**Status: measured diagnosis complete; fix recommended but not yet applied.**
All numbers below are real measurements from the eval harness
(`ranker/eval.py`) against `data/dev-topics-all-docs.jsonl`'s known-relevant
docs over the full 1093-day collection. Caveats from the harness apply
throughout: judgments are binary and incomplete, so recall is a fair
lower-bound/relative measure, but precision of *unjudged* reports is
unmeasurable.

## The problem

The task ([problem-statement.md](problem-statement.md)) asks the system to
report, per topic per day, ranked questions and up to 100 docs per question
— and to stay silent on days with nothing relevant. v1
([implementation.md](implementation.md)) gates each question on
`max(bm25_top/18, dense_top/0.55) * novelty_factor >= 1.0`, where
`novelty_factor` (floored at 0.3) shrinks as the per-topic memory of
previously-reported docs grows.

Measured v1 baseline:

```
doc recall@100:    4/377  (1.1%)        373 gating misses, 0 ranking misses
question recall:   4/345 cells (1.2%)
volume:            42 qid-days reported -- all in the first ~270 days;
                   TOTAL SILENCE for the remaining ~820 days
```

## Experiment design

Two tools (both committed):

- `ranker/variant_run.py` — produce a full run with config overrides
  (novelty floor, gate thresholds, always-report), without touching the
  committed defaults. Uses the offline runner previously verified
  byte-identical to the real submission path.
- `ranker/score_dump.py` — one instrumented pass dumping `bm25_top` and
  `dense_top` per (question, day) for all 26,232 question-days. With
  novelty disabled the gate is a pure threshold test on these two numbers
  (no path dependence through memory), so the **entire gate frontier is
  computable offline** from one dump instead of one ~hour rerun per
  threshold pair. Doc-level recall follows exactly because doc rankings
  don't depend on the gate, and the always-report run (varD) proved every
  known-relevant doc lands in the top-100 of its own cell.

## Results

| Variant | Config | Doc recall@100 | Gating / ranking misses | Qid-days reported (of 26,232) |
|---|---|---|---|---|
| v1 | novelty on (floor .3), gates 18/0.55 | **1.1%** | 373 / 0 | 42 (0.2%) |
| A | novelty **off**, gates 18/0.55 | **85.1%** | 56 / 0 | 11,566 (44%) |
| B | novelty on, gates 12/0.50 | 10.9% | 336 / 0 | 320 (1.2%) |
| C | novelty off, gates 12/0.50 | 99.5% | 2 / 0 | 24,126 (92% — degenerate) |
| D | always report (ceiling) | **100%** | 0 / 0 | 26,232 (100%) |
| H | novelty gentle (floor .7), gates 18/0.55 | 41.4% | 221 / 0 | 2,316 (8.8%) |

Gate frontier (novelty off, from the score dump; doc recall / volume%):

| bm25 \ dense | 0.55 | 0.60 | 0.65 |
|---|---|---|---|
| **18** | 85.1% / 44% | 78.8% / 37% | 76.7% / 34% |
| **24** | **69.5% / 28%** | 53.3% / 16% | 48.0% / 13% |
| **30** | 65.5% / 23% | 41.4% / 10% | 31.8% / 6% |
| **36** | 60.2% / 21% | 32.6% / 8% | 20.4% / 3% |
| **∞ (dense only)** | 54.6% / 21% | 22.0% / 7% | 3.2% / 1% |

## Root cause and findings

1. **Novelty-as-gate-multiplier is the root cause of v1's failure.**
   Removing it alone: 1.1% → 85.1%. Even a *gentle* floor of 0.7 (varH)
   still costs half the recall (41.4%). Mechanism: memory fills during the
   early days, `novelty_factor` bottoms out near its floor, and the gate
   then requires base scores ~3.3x the threshold — effectively impossible
   — producing the observed permanent silence after ~day 270. The
   change-detection *idea* (don't re-report a static story) is sound, but
   implementing it as a score multiplier inside the gate turns "suppress
   repeats" into "suppress everything, forever."

2. **Retrieval and ranking are NOT the problem — at all.** The
   always-report ceiling (varD) shows 100% of known-relevant docs already
   rank inside our top-100 (and, from the earlier baseline eval,
   recall@20 == recall@100, so they rank high). Zero ranking misses in
   every variant. This kills the premise of the precision-oriented Tier 2
   work (entity signal / NLI / SetFit / LLM reranking — see
   [tier2-design.md](tier2-design.md)): a precision filter on top of a
   coverage-starved system attacks the wrong axis.

3. **Lowering gates without touching novelty is useless** (varB: 10.9%).
   Any tuning effort spent on thresholds while the novelty multiplier
   remains in the gate is wasted.

4. **The dense arm (≥0.55) is the frontier's workhorse; the BM25 arm is
   the volume knob.** Dense-only at 0.55 gets 54.6% recall at 20.5%
   volume; raising dense to 0.60 collapses recall (54.6% → 22.0%) because
   most gold cells sit in a narrow 0.55–0.60 band of model2vec cosine.
   BM25≥18 adds ~30pts of recall but at ~24pts of volume — consistent
   with the documented BM25 background-mention weakness. So: **never raise
   the dense gate above 0.55**; adjust the BM25 gate to trade recall
   against volume.

## Recommendation — APPLIED + VERIFIED

Implemented in `ranker/gating.py` (split `gate_score`, novelty-free, from
`relevance_score`, which keeps novelty for question ordering only) and
`ranker/config.py` (`BM25_SCORE_GATE` 18 → 24). Measured full-run result
(`ranker/eval.py --compare v1-full.jsonl`):

| metric | v1 | v2 (applied) |
|---|---|---|
| doc recall@100 (micro) | 1.1% | **69.5%** |
| doc recall (macro) | 1.1% | 73.1% |
| question recall | 1.2% | 67.0% |
| AP@100 | 0.007 | 0.561 |
| nDCG@100 | 0.008 | 0.591 |
| gating misses | 373 | 115 |
| ranking misses | 0 | 0 |
| qid-days reported | 42 | 7,286 (28% volume) |

The measured 69.5% / 7,286 qid-days matches the offline frontier's
prediction (69.5% / ~7,289) exactly — confirming no memory leaks into
gating and no bug in the `gate_score`/`passes_gate` split. Real-server
fidelity re-confirmed under the new code (60-day `run.py` vs `offline_run.py`:
identical cells and rankings). `v1-full.jsonl` is retained locally as the
`--compare` baseline.

1. **Decouple novelty from the gate** — done. `gate_score` is novelty-free;
   `relevance_score = gate_score * novelty_factor` now only orders
   gate-passing questions (can reorder, never silence).
2. **Operating point**: gates **24 / 0.55** shipped as the balanced
   primary. **18 / 0.55** (85.1% at 44% volume) remains available as a
   recall-heavy hedge for a second submission — see the caveat below on why
   the right point is genuinely unknowable from our side.
3. Everything else unchanged — fusion, per-question top-100, memory-write
   rules (`is_high_confidence`) stay as-is since memory no longer influences
   gating.

### Why the operating point is a judgment call, stated honestly

The official metric's treatment of silence vs. over-reporting is the
missing variable. If (as is common in TREC) only cells with actual
judgments are scored, over-reporting unjudged days is nearly free and the
recall-heavy point strictly dominates. If reported-but-irrelevant days
actively dilute per-question averages, volume matters and the balanced
point is safer. Our binary, incomplete labels cannot distinguish these
worlds — hence the hedge recommendation rather than false precision.

## Next steps

1. ~~Apply the decoupling change + 24/0.55 defaults~~ — **done + verified**
   (see table above).
2. ~~Confirm with a full run eval-compare + real-server spot check~~ —
   **done** (69.5% recall, fidelity PASS).
3. Revisit question *ordering* (novelty's new home) — with gating fixed,
   `question_rank` quality becomes the next measurable lever since the
   official metric scores question ranking too.
4. Tier 2 (LLM judging etc.) stays deprioritized until measurements show a
   precision problem — which, per finding 2, they currently do not.
