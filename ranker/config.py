import pathlib

# BM25
BM25_K1 = 1.5
BM25_B = 0.75

# Reciprocal rank fusion
RRF_K = 60

# Gating thresholds -- lightly calibrated (not a full eval harness pass)
# by comparing cd2026_001 against a clearly-irrelevant control day
# (2021-08-01) vs a day inside its known-relevant window (2022-04-05):
#   dense_top: irrelevant day maxed at 0.49, relevant day floored at 0.59
#     -- clean separation, 0.55 sits in the gap.
#   bm25_top: irrelevant day ranged 12-24, relevant day ranged 18-41 --
#     much less separable. Entity-background questions ("Who is Emmanuel
#     Macron?") score high via BM25 even on unrelated days because Macron
#     is routinely in the news as sitting president, independent of the
#     election story. 18.0 reduces but does not eliminate false positives
#     from this failure mode. Revisit once dev-topics-all-docs.jsonl-based
#     eval or LLM-judged reranking (Tier 2) is in place.
BM25_SCORE_GATE = 18.0
DENSE_COS_GATE = 0.55
RELEVANCE_GATE_THRESHOLD = 1.0

# Novelty / topic memory
# 270-day dev-loop test (cd2026_001) surfaced a real feedback-loop bug, now
# fixed via gating.is_high_confidence: early BM25-only false-positive gate
# passes on generic/background content (see BM25_SCORE_GATE note above)
# were writing into topic memory, and because entity-biography questions
# ("Who is Emmanuel Macron?") repeat similar boilerplate phrasing on any
# day, that generic memory permanently suppressed novelty for genuinely
# important later coverage of the same question -- recall on known-relevant
# docs was 3/47 before the fix, 5/47 after (dual-signal-confirmed writes
# only). Still modest -- likely needs real threshold tuning (deferred, see
# above) or Tier 2 LLM judging to close further; not chased further here.
NOVELTY_TOP_K = 3
NOVELTY_FLOOR = 0.3
MEMORY_TOPK_PER_QUESTION = 10
MEMORY_MAX_PER_TOPIC = 2000

# Embedding
# Measured on this machine: fastembed/BAAI-bge-small-en-v1.5 (ONNX transformer)
# ran ~2.2 docs/sec on real article-length text -- ~5 days of compute for the
# full 1M-doc corpus, not viable in the time budget. model2vec's static
# embeddings (pure numpy, no transformer inference) measured ~2900 docs/sec
# on the same data (~6 minutes for the full corpus), at some cost in
# semantic sharpness -- an acceptable tradeoff here.
EMBED_MODEL_NAME = "minishlab/potion-base-8M"
EMBED_DIM = 256
EMBED_MAX_CHARS = 2000

# Output
MAX_DOCS_PER_QUESTION = 100

# Caching / checkpointing
CACHE_DIR = pathlib.Path(".ranker_cache")
CHECKPOINT_EVERY_N_DAYS = 50
